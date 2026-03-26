import argparse
import torch
import torchaudio
import os
import numpy as np
import pyloudnorm as pyln
from tqdm import tqdm
from model import HybridAmpModel 

def main(args):
    # Pro inferenci vynutíme CPU - simulujeme tak prostředí VST pluginu
    DEVICE = torch.device("cpu")
    print(f"🎸 Spouštím BEZPEČNOU inferenci na: {DEVICE}")

    # --- ZPRACOVÁNÍ CEST ---
    if not os.path.exists(args.input) and not os.path.isabs(args.input):
        input_path = os.path.join("test_signals", args.input)
    else:
        input_path = args.input

    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    # --- DYNAMICKÉ POJMENOVÁNÍ VÝSTUPU ---
    input_filename = os.path.splitext(os.path.basename(input_path))[0]
    pot_val = args.param * 10 
    lufs_label = abs(int(args.lufs))
    pre_gain_str = f"PRE{args.pre_gain_db:+.1f}dB" if args.pre_gain_db != 0 else "PRE0dB"
    
    # Do názvu souboru vložíme run_name
    generated_name = f"P{pot_val:.1f}_{args.run_name}_{input_filename}_{pre_gain_str}_LUFS{lufs_label}.wav"
    output_path = os.path.join(output_dir, generated_name)

    # 1. Načtení modelu a vah
    print(f"--- Načítám model z tréninku [{args.run_name.upper()}] ---")
    # ZMĚNA: Inicializace Hybridního modelu (5 vrstev)
    model = HybridAmpModel(num_layers=5, hidden_ch=32).to(DEVICE)
    weights_path = os.path.join("model_weights", f"best_model_{args.run_name}.pth")

    if not os.path.exists(weights_path):
        print(f"❌ Chyba: Váhy nenalezeny na cestě {weights_path}")
        return

    # Načtení vah modelu
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
    model.eval() # Režim evaluace (vypne trénovací funkce)

    # 2. Načtení vstupního audia
    if not os.path.exists(input_path):
        print(f"❌ Chyba: Vstupní soubor nenalezen na {input_path}")
        return

    wav, sr = torchaudio.load(input_path)
    if wav.shape[0] > 1:
        wav = wav[0:1, :] # Převod na Mono

    # --- 2.5 VSTUPNÍ PRE-GAIN (Saturace) ---
    if args.pre_gain_db != 0.0:
        linear_gain = 10 ** (args.pre_gain_db / 20.0) 
        wav = wav * linear_gain
        print(f"🎛️ Aplikován Pre-Gain: {args.pre_gain_db:+.1f} dB")

    # 3. Zpracování po blocích (Overlap-Discard)
    chunk_size = 32768
    context_size = 8192 # Kontext zabraňující lupání na okrajích
    num_samples = wav.shape[1]
    output_wav = torch.zeros_like(wav)

    print(f"⚙️ Aplikuji efekt... (Gain parametr: {args.param:.2f}, Cíl: {args.lufs} LUFS)")

    with torch.no_grad():
        for start in tqdm(range(0, num_samples, chunk_size), desc="Zpracovávám bloky"):
            end = min(start + chunk_size, num_samples)
            start_with_context = max(0, start - context_size)
            actual_context_length = start - start_with_context

            chunk = wav[:, start_with_context:end].unsqueeze(0).to(DEVICE)
            p_tensor = torch.tensor([[args.param]], dtype=torch.float32, device=DEVICE)

            # Inference
            out_chunk = model(chunk, p_tensor)

            valid_out = out_chunk[:, :, actual_context_length:]
            output_wav[:, start:end] = valid_out.squeeze(0).cpu()

    output_stereo = output_wav.repeat(2, 1)

    # 4. LUFS Normalizace a ochrana proti clippingu
    print(f"🔊 Normalizuji na {args.lufs} LUFS...")
    audio_np = output_stereo.transpose(0, 1).numpy() 
    meter = pyln.Meter(sr)
    current_loudness = meter.integrated_loudness(audio_np)

    if not np.isinf(current_loudness):
        audio_normalized = pyln.normalize.loudness(audio_np, current_loudness, args.lufs)
        max_peak = np.max(np.abs(audio_normalized))
        if max_peak > 0.99:
            correction = 0.99 / max_peak
            audio_normalized *= correction
            print(f"🛡️  Ochrana: Zabráněno clippingu (Peak omezen na 0.99).")
    else:
        audio_normalized = audio_np

    output_final = torch.from_numpy(audio_normalized).transpose(0, 1).float()
    torchaudio.save(output_path, output_final, sr)
    print(f"\n✅ Hotovo! Soubor uložen jako: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline Inference s naší novou architekturou")
    # ZMĚNA: Místo --version je tu --run_name
    parser.add_argument("--run_name", type=str, default="hybrid_test", help="Jméno trénovacího běhu")
    parser.add_argument("--input", type=str, required=True, help="Vstupní .wav soubor")
    parser.add_argument("--param", type=float, default=0.5, help="Hodnota potenciometru (0.0 až 1.0)")
    parser.add_argument("--lufs", type=float, default=-25.0, help="Cílová hlasitost LUFS")
    parser.add_argument("--pre_gain_db", type=float, default=0.0, help="Pre-Gain v dB pro vybuzení sítě")
    args = parser.parse_args()
    main(args)