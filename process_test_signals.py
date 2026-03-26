import os
import argparse
import subprocess
import sys

def main(args):
    """
    Dávkově zpracuje všechny WAV soubory ve složce pomocí našeho nového modelu.
    """
    input_dir = "test_signals"
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    wav_files = [f for f in os.listdir(input_dir) if f.lower().endswith('.wav')]

    if not wav_files:
        print(f"⚠️ Žádné .wav soubory nenalezeny ve složce '{input_dir}'.")
        return

    print(f"🔍 Nalezeno {len(wav_files)} souborů ke zpracování.")
    print(f"🚀 Spouštím dávkové zpracování pro model: {args.run_name} | Gain: {args.param}")
    print("-" * 70)

    for wav_file in wav_files:
        print(f"\n🎧 Zpracovávám: {wav_file}")
        
        # ZMĚNA: Voláme infer_file.py s argumentem --run_name
        cmd = [
            sys.executable, "infer_file.py",
            "--run_name", args.run_name,
            "--input", wav_file,
            "--param", str(args.param),
            "--lufs", str(args.lufs),
            "--pre_gain_db", str(args.pre_gain_db)
        ]

        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            print(f"❌ Selhalo zpracování {wav_file}.")
        except KeyboardInterrupt:
            print("\n🛑 Zpracování přerušeno uživatelem.")
            return

    print(f"\n{'='*70}")
    print(f"✅ DÁVKA DOKONČENA! Výsledky najdeš ve složce '{output_dir}'.")
    print(f"{'='*70}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # ZMĚNA: argument --run_name
    parser.add_argument("--run_name", type=str, default="hybrid_test", help="Jméno modelu pro dávkové zpracování")
    parser.add_argument("--param", type=float, default=0.5)
    parser.add_argument("--lufs", type=float, default=-25.0)
    parser.add_argument("--pre_gain_db", type=float, default=0.0)
    args = parser.parse_args()
    main(args)