import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchaudio
import os
from tqdm import tqdm

from model_conv1d import MiniTCN


# --- Dataset pro segmenty ---

class SegmentDataset(Dataset):
    """
    Rozřeže DI a target signál na segmenty pevné délky.
    Formát: [1, segment_length] (mono kanál).
    """
    def __init__(self, di_wave, target_wave, segment_length):
        self.segment_length = segment_length
        # Oříznout na celý násobek segment_length
        num_segments = len(di_wave) // segment_length
        total = num_segments * segment_length
        self.di = di_wave[:total].reshape(num_segments, 1, segment_length)
        self.target = target_wave[:total].reshape(num_segments, 1, segment_length)

    def __len__(self):
        return len(self.di)

    def __getitem__(self, idx):
        return self.di[idx], self.target[idx]


# --- Loss funkce ---

def esr_loss(predictions, targets):
    """Error-to-Signal Ratio — měří poměr chyby k energii cílového signálu."""
    return torch.sum((targets - predictions) ** 2) / (torch.sum(targets ** 2) + 1e-8)


def combined_loss(predictions, targets, criterion_l1):
    """Kombinovaný loss: L1 + 0.5 * ESR."""
    loss_l1 = criterion_l1(predictions, targets)
    loss_esr = esr_loss(predictions, targets)
    return loss_l1 + 0.5 * loss_esr


# --- Generování testovacího audia ---

def generate_test_wav(model, di_path, output_path, device):
    """Vygeneruje testovací .wav soubor pomocí natrénovaného modelu."""
    print(f"\nGeneruji zkušební audio: {output_path} ...")
    model.eval()

    di_wave, sr = torchaudio.load(di_path)
    di_wave = di_wave[0]  # mono

    # Prvních 10 sekund
    test_length = min(sr * 10, len(di_wave))
    di_wave = di_wave[:test_length]

    # Formát pro Conv1d: [1, 1, time]
    x = di_wave.unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(x)

    output_wave = output.squeeze(0).cpu()  # [1, time]
    torchaudio.save(output_path, output_wave, sr)
    print(f"Testovaci audio ulozeno: {output_path}")


# --- Hlavní trénovací smyčka ---

def main():
    # === NASTAVENÍ ===
    di_file = "DATASET_BLACKSTAR/TRAIN_DI.wav"
    target_file = "DATASET_BLACKSTAR/TRAIN_gain8.wav"
    segment_length = 16384      # Délka segmentu ve vzorcích
    batch_size = 16
    epochs = 100
    lr = 0.001
    patience = 10               # Early stopping patience
    val_split = 0.2             # 20% dat na validaci
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # === NAČTENÍ DAT ===
    if not os.path.exists(di_file) or not os.path.exists(target_file):
        print("CHYBA: Nemohu najit soubory ve slozce DATASET_BLACKSTAR!")
        return

    print(f"Nacitam audio soubory:\n  IN:  {di_file}\n  OUT: {target_file}")
    di_wave, sr = torchaudio.load(di_file)
    target_wave, _ = torchaudio.load(target_file)
    di_wave = di_wave[0]        # mono
    target_wave = target_wave[0]

    # Zarovnání délky
    min_len = min(len(di_wave), len(target_wave))
    di_wave = di_wave[:min_len]
    target_wave = target_wave[:min_len]

    print(f"Sample rate: {sr}, Delka: {min_len} vzorku ({min_len/sr:.1f}s)")

    # === SPLIT NA TRAIN / VAL ===
    full_dataset = SegmentDataset(di_wave, target_wave, segment_length)
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"Segmenty: {len(full_dataset)} celkem ({train_size} train, {val_size} val)")
    print(f"Segment length: {segment_length} vzorku ({segment_length/sr*1000:.1f}ms)")

    # === MODEL ===
    model = MiniTCN(num_channels=16).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model: MiniTCN, {num_params} parametru")

    criterion_l1 = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    # === TRÉNOVACÍ SMYČKA ===
    best_val_loss = float('inf')
    epochs_no_improve = 0

    print(f"\nSpoustim trenink ({epochs} epoch, early stopping patience={patience})...\n")

    for epoch in range(epochs):
        # --- Train ---
        model.train()
        train_loss_sum = 0.0
        pbar = tqdm(train_loader, desc=f"Epocha [{epoch+1}/{epochs}] TRAIN")

        for batch_di, batch_target in pbar:
            batch_di = batch_di.to(device)
            batch_target = batch_target.to(device)

            optimizer.zero_grad()
            outputs = model(batch_di)
            loss = combined_loss(outputs, batch_target, criterion_l1)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.6f}")

        avg_train_loss = train_loss_sum / len(train_loader)

        # --- Validace ---
        model.eval()
        val_loss_sum = 0.0

        with torch.no_grad():
            for batch_di, batch_target in val_loader:
                batch_di = batch_di.to(device)
                batch_target = batch_target.to(device)
                outputs = model(batch_di)
                loss = combined_loss(outputs, batch_target, criterion_l1)
                val_loss_sum += loss.item()

        avg_val_loss = val_loss_sum / len(val_loader)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epocha {epoch+1}: train_loss={avg_train_loss:.6f}, val_loss={avg_val_loss:.6f}, lr={current_lr:.6f}")

        # --- Scheduler + Early Stopping ---
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), "model_conv1d_best.pth")
            print(f"  -> Novy nejlepsi model ulozen (val_loss={best_val_loss:.6f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\nEarly stopping po {epoch+1} epochach (patience={patience}).")
                break

    # === NAČTENÍ NEJLEPŠÍHO MODELU ===
    print("\nNacitam nejlepsi model pro export a testovani...")
    model.load_state_dict(torch.load("model_conv1d_best.pth", map_location=device, weights_only=True))

    # === ULOŽENÍ VAH ===
    torch.save(model.state_dict(), "model_conv1d_weights.pth")
    print("Vahy ulozeny: model_conv1d_weights.pth")

    # === TESTOVACÍ AUDIO ===
    generate_test_wav(model, di_file, "test_output_conv1d.wav", device)

    print("\nHotovo!")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
