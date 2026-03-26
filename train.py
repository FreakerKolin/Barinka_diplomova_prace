import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import auraloss
import os
import json
import time
import multiprocessing
from tqdm import tqdm

# Načtení L-NL-L architektury a datasetu
from model import HybridAmpModel
from dataset import AudioPotDataset

# Automatická detekce grafické karty (GPU) nebo pád zpět na procesor (CPU)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Globální hyperparametry pro architekturu sítě
SEGMENT_LEN = 16384  # Cca 340 ms při 48 kHz - dostatečné pro zachycení nízkých frekvencí
HIDDEN_CH = 32

# Vyvážení chybové funkce (Loss)
TARGET_ALPHA_ESR = 0.1
TARGET_BETA_STFT = 0.9

def train(args):
    # Vytvoření složek pro výsledky, pokud neexistují
    os.makedirs("model_weights", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # --- 1. PŘÍPRAVA DAT ---
    # Striktní chronologický split: train = první 80%, val = posledních 20%
    # Zabraňuje data leakage ze sousedních segmentů
    train_dataset = AudioPotDataset(
        root_dir=args.data_dir,
        segment_len=SEGMENT_LEN,
        taps_per_file=args.taps_per_file,
        split="train"
    )

    val_dataset = AudioPotDataset(
        root_dir=args.data_dir,
        segment_len=SEGMENT_LEN,
        taps_per_file=max(1, args.taps_per_file // 4),
        split="val"
    )

    num_workers = max(1, multiprocessing.cpu_count() - 2)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )

    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    # --- 2. INICIALIZACE MODELU A OPTIMALIZÁTORU ---
    # testování: Počet vrstev se nyní bere z terminálu (args.layers)
    model = HybridAmpModel(num_layers=args.layers, hidden_ch=HIDDEN_CH).to(DEVICE)

    criterion_stft = auraloss.freq.MultiResolutionSTFTLoss().to(DEVICE)
    criterion_esr = auraloss.time.ESRLoss().to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=args.lr_patience, factor=0.5, min_lr=1e-6
    )

    best_val_loss = float('inf')
    epochs_without_improvement = 0
    history = {"train_loss": [], "val_loss": [], "val_esr": [], "lr": []}

    save_path = os.path.join("model_weights", f"best_model_{args.run_name}.pth")
    start_time = time.time()

    # --- 3. TRÉNOVACÍ SMYČKA ---
    for epoch in range(args.epochs):
        warmup_epochs = 10
        current_alpha = TARGET_ALPHA_ESR * min(1.0, (epoch + 1) / warmup_epochs)

        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epocha {epoch+1}/{args.epochs} [{args.run_name.upper()}] ESR_w={current_alpha:.3f}")

        for x, y, p in pbar:
            x, y, p = x.to(DEVICE), y.to(DEVICE), p.to(DEVICE)

            optimizer.zero_grad()
            y_hat = model(x, p)

            loss_esr = criterion_esr(y_hat, y)
            loss_stft = criterion_stft(y_hat, y)
            loss = (current_alpha * loss_esr) + (TARGET_BETA_STFT * loss_stft)

            if not torch.isfinite(loss):
                continue

            loss.backward()

            torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

     # --- 4. VALIDAČNÍ FÁZE (Upraveno v train.py) ---
        model.eval()
        val_loss = 0
        val_esr_only = 0 # PŘIDÁNO: Sledování čistého ESR
        with torch.no_grad():
            for x, y, p in val_loader:
                x, y, p = x.to(DEVICE), y.to(DEVICE), p.to(DEVICE)
                y_hat = model(x, p)
                
                # Výpočet izolovaného ESR
                raw_esr = criterion_esr(y_hat, y)
                val_esr_only += raw_esr.item()
                
                # Výpočet celkové (kombinované) chyby
                v_loss = (current_alpha * raw_esr) + (TARGET_BETA_STFT * criterion_stft(y_hat, y))
                val_loss += v_loss.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_val_esr = val_esr_only / len(val_loader) # PŘIDÁNO
        
        current_lr = optimizer.param_groups[0]['lr']

        # Upravený print, aby ukazoval i čisté ESR
        print(f"Epocha {epoch+1}: Train Chyba: {avg_train_loss:.6f} | Val Chyba (Kombinovaná): {avg_val_loss:.6f} | Val Čisté ESR: {avg_val_esr:.6f} | LR: {current_lr:.2e}")

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_esr"].append(avg_val_esr) # PŘIDÁNO do historie
        history["lr"].append(current_lr)

        # Ukládáme model pořád podle celkové chyby (aby zněl dobře)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_esr_loss = avg_val_esr # PŘIDÁNO: Zapamatování ESR při nejlepším modelu
            torch.save(model.state_dict(), save_path)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        scheduler.step(avg_val_loss)

        if epochs_without_improvement >= args.early_stop_patience:
            print(f"--- Předčasné ukončení po {epoch+1} epochách, model se již nezlepšuje ---")
            break

    # --- 5. EXPORT VÝSLEDKŮ ---
    total_time = time.time() - start_time
    json_path = os.path.join("results", f"results_{args.run_name}.json")
    with open(json_path, "w") as f:
        json.dump({
            "best_val_loss": best_val_loss,
            "total_time_sec": total_time,
            "avg_epoch_time_sec": total_time / (epoch + 1),
            "history": history
        }, f)
    print(f"Trénink dokončen. Výsledky uloženy do {json_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_name', type=str, default='hybrid_test', help='Jméno pro uložení modelu a logů')
    parser.add_argument('--layers', type=int, default=5, help='Počet vrstev TCN sítě')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--taps_per_file', type=int, default=256) 
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-3)
    parser.add_argument('--lr_patience', type=int, default=15)
    parser.add_argument('--early_stop_patience', type=int, default=50)
    parser.add_argument('--data_dir', type=str, default='DATASET_BLACKSTAR')
    args = parser.parse_args()

    train(args)