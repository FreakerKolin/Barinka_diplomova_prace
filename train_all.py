import subprocess
import json
import os
import sys
import argparse

def main():
    """
    Master orchestrator pro sekvenční trénink různých velikostí TCN sítě.
    Automaticky sbírá výsledky a generuje srovnávací tabulku pro diplomku.
    """
    parser = argparse.ArgumentParser(description="Master script for sequential TCN training")
    parser.add_argument('--epochs', type=int, default=150, help='Epochs per model')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size (sladěno s train.py)')
    parser.add_argument('--lr', type=float, default=5e-5, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-3, help='Weight decay')
    parser.add_argument('--lr_patience', type=int, default=15, help='LR scheduler patience')
    parser.add_argument('--early_stop_patience', type=int, default=50, help='Early stopping patience')
    parser.add_argument('--data_dir', type=str, default='DATASET_BLACKSTAR', help='Path to dataset')
    args = parser.parse_args()

    # Místo architektur nyní testujeme POČET VRSTEV (Klíčové pro C++ real-time)
    layers_to_test = [6, 7, 8]
    results = {}

    os.makedirs("results", exist_ok=True)

    # 1. START MARATONU
    print("\n" + "="*70)
    print(f"🚀 STARTUJE TRÉNOVACÍ MARATON (Hledání kompromisu CPU vs Kvalita)")
    print(f"   Nastavení: {args.epochs} Epoch | Dávka {args.batch_size} | LR {args.lr}")
    print("="*70)

    for l in layers_to_test:
        run_name = f"tcn_{l}_layers"
        print(f"\n🔄 [MODEL {run_name.upper()}] Spouštím trénink...")

        # Volání opraveného train.py se správnými argumenty
        cmd = [
            sys.executable, "-u", "train.py",
            "--run_name", run_name,
            "--layers", str(l),
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr),
            "--weight_decay", str(args.weight_decay),
            "--lr_patience", str(args.lr_patience),
            "--early_stop_patience", str(args.early_stop_patience),
            "--data_dir", args.data_dir
        ]

        try:
            subprocess.run(cmd, stdout=sys.stdout, stderr=sys.stderr, check=True)
        except (subprocess.CalledProcessError, KeyboardInterrupt):
            print(f"\n🛑 Zastaveno uživatelem nebo chybou během {run_name.upper()}")
            break

        # 3. SBĚR DAT
        res_file = os.path.join("results", f"results_{run_name}.json")
        if os.path.exists(res_file):
            with open(res_file, "r") as f:
                results[run_name] = json.load(f)
        else:
            results[run_name] = {"best_val_loss": "N/A", "total_time_sec": 0, "avg_epoch_time_sec": 0}

   # 4. GENEROVÁNÍ REPORTU PRO DIPLOMKU (Upraveno v train_all.py)
    def get_stat(run_id, key, fmt_str=".6f"):
        val = results.get(run_id, {}).get(key, "N/A")
        return f"{val:{fmt_str}}" if isinstance(val, (float, int)) else str(val)

    r6 = "tcn_6_layers"
    r7 = "tcn_7_layers"
    r8 = "tcn_8_layers"

    table = (
        "\n\n" + "*"*85 + "\n"
        "🎉 VŠECHNY TRÉNINGY DOKONČENY! SROVNÁVACÍ TABULKA PRO DIPLOMKU\n"
        + "*"*85 + "\n\n"
        "| Parameter / Feature       | 6 Vrstev (Fast) | 7 Vrstev (Mid) | 8 Vrstev (Heavy)|\n"
        "|---------------------------|-----------------|----------------|-----------------|\n"
        "| Vhodnost pro Real-Time    | Vynikající      | Dobrá          | Hraniční        |\n"
        "| Architektura              | TCN + FiLM      | TCN + FiLM     | TCN + FiLM      |\n"
        "|---------------------------|-----------------|----------------|-----------------|\n"
        f"| NEJLEPŠÍ VAL CHYBA (Comb) | {get_stat(r6, 'best_val_loss'):<15} | {get_stat(r7, 'best_val_loss'):<14} | {get_stat(r8, 'best_val_loss'):<15} |\n"
        f"| ČISTÉ ESR (Srovnání)      | {get_stat(r6, 'best_val_esr'):<15} | {get_stat(r7, 'best_val_esr'):<14} | {get_stat(r8, 'best_val_esr'):<15} |\n"
        f"| CELKOVÝ ČAS TRÉNINKU (min)| {get_stat(r6, 'total_time_sec', '.1f'):<15} | {get_stat(r7, 'total_time_sec', '.1f'):<14} | {get_stat(r8, 'total_time_sec', '.1f'):<15} |\n"
        f"| PRŮMĚRNÝ ČAS EPOCHY (sec) | {get_stat(r6, 'avg_epoch_time_sec', '.2f'):<15} | {get_stat(r7, 'avg_epoch_time_sec', '.2f'):<14} | {get_stat(r8, 'avg_epoch_time_sec', '.2f'):<15} |\n"
        "|---------------------------|-----------------|----------------|-----------------|\n"
    )

    print(table)
    with open(os.path.join("results", "layer_comparison_results.txt"), "w", encoding="utf-8") as f:
        f.write(table)
        f.write(f"\nSettings: Epochs={args.epochs}, Batch={args.batch_size}, LR={args.lr}, WD={args.weight_decay}\n")

if __name__ == "__main__":
    main()