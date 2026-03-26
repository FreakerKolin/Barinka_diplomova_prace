import json
import os
import torch
import time
import argparse
import platform
from model import HybridAmpModel

torch.set_num_threads(1)

def get_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def profile_iteration(model, b_size, device):
    input_tensor = torch.randn(1, 1, b_size).to(device)
    p_tensor = torch.full((1, 1), 0.5).to(device)

    # Zahřívací kolo
    for _ in range(20):
        _ = model(input_tensor, p_tensor)

    num_iter = 1000
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_iter):
            _ = model(input_tensor, p_tensor)

    t_proc = ((time.perf_counter() - start) / num_iter) * 1000 
    return t_proc

def main(args):
    buffers = [64, 128, 256, 512]       
    fs = 48000                          
    device = torch.device("cpu")        
    run_name = args.run_name # ZMĚNA: Název se bere z terminálu

    os.makedirs("results", exist_ok=True)
    output_lines = []

    def log(text):
        print(text)
        output_lines.append(text)

    log(f"\n{'='*110}")
    log(f"🔬 BENCHMARK: TEST REAL-TIME ZÁTĚŽE (FS: {fs/1000}kHz)")
    log(f"{'='*110}")

    try:
        # ZMĚNA: Počet vrstev se nyní bere z terminálu (args.layers)
        model = HybridAmpModel(num_layers=args.layers, hidden_ch=32).to(device)
        
        # Volitelné vylepšení: Pokusí se načíst vygenerované váhy
        weight_path = os.path.join("model_weights", f"best_model_{run_name}.pth")
        if os.path.exists(weight_path):
            model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
            
        model.eval() 
        p_count = get_params(model)
    except Exception as e:
        log(f"\n❌ Nelze načíst model: {e}")
        return

    loss_file = os.path.join("results", f"results_{run_name}.json")
    loss_val = "N/A"
    if os.path.exists(loss_file):
        with open(loss_file, "r") as f:
            loss_val = f"{json.load(f).get('best_val_loss', 0):.6f}"

    log(f"\n📦 MODEL: {run_name.upper()} ({args.layers} vrstev) | Parametry: {p_count:,} | Nejlepší Val Loss: {loss_val}")
    log(f"{'-'*110}")
    log(f"{'Buffer':<10} | {'Latence Buff':<15} | {'Čas Výpočtu':<15} | {'Celková Latence':<18} | {'Zátěž CPU':<12} | {'Status'}")
    log(f"{'-'*110}")

    best_rt_buffer = None

    for b in buffers:
        t_proc = profile_iteration(model, b, device)    
        l_buff = (b / fs) * 1000                         
        l_total = l_buff + t_proc                        
        load = (t_proc / l_buff) * 100                   

        if load < 70:
            status = "✅ BEZPEČNÝ RT"
            if best_rt_buffer is None: best_rt_buffer = b
        elif load < 100:
            status = "⚠️ RIZIKOVÝ RT"
            if best_rt_buffer is None: best_rt_buffer = b
        else:
            status = "❌ VÝPADKY (DROPOUT)"

        log(f"{b:<10} | {l_buff:>10.2f} ms | {t_proc:>10.2f} ms | {l_total:>13.2f} ms | {load:>10.1f}% | {status}")

    if best_rt_buffer:
        log(f"👉 Závěr: Vhodné pro hraní v reálném čase od velikosti bufferu {best_rt_buffer}.")
    else:
        log(f"👉 Závěr: Hardware NEZVLÁDNE tento model v reálném čase.")

    log(f"\n{'='*110}")

    output_path = os.path.join("results", f"benchmark_results_{run_name}.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # ZMĚNA: Přidány argumenty pro terminál
    parser.add_argument('--run_name', type=str, default='hybrid_test', help='Jméno testovaného modelu')
    parser.add_argument('--layers', type=int, default=5, help='Počet vrstev TCN sítě')
    args = parser.parse_args()
    
    main(args)