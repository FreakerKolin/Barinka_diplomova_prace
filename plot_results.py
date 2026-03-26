import json
import os
import matplotlib.pyplot as plt

def plot_training_results(results_dir="results"):
    # Nastavení grafu pro vysokoškolskou práci (IEEE standard)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.figsize": (5, 3), # Mírně širší pro lepší čitelnost 300 epoch
        "lines.linewidth": 1.5
    })

    plt.figure()

    # Najdeme tvůj konkrétní soubor s výsledky
    run_name = "hybrid_test"
    file_path = os.path.join(results_dir, f"results_{run_name}.json")

    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            data = json.load(f)
            if "history" in data and "val_loss" in data["history"]:
                plt.plot(data["history"]["val_loss"], label=f"{run_name.upper()} (Val Loss)", color="blue")
    else:
        print(f"❌ Chyba: Nenalezen soubor {file_path}")
        return

    plt.yscale('log')
    plt.xlabel("Epocha")
    plt.ylabel("Chyba (Logaritmická škála)")
    plt.title("Konvergence L-NL-L modelu (5 vrstev)")
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5, linewidth=0.5)

    # Uložení jako PNG (pro rychlý náhled) i EPS (pro LaTeX)
    plt.savefig(os.path.join(results_dir, "konvergence.png"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(results_dir, "konvergence.eps"), format='eps', bbox_inches='tight')

    print("📈 Graf úspěšně uložen do složky 'results' jako PNG i EPS.")
    plt.show()

if __name__ == "__main__":
    if os.path.exists("results"):
        plot_training_results()
    else:
        print("❌ Složka 'results' neexistuje.")