"""
Export HybridAmpModel do strukturovaného JSON pro RTNeural/C++ VST plugin.

Klíčové operace:
1. Baking weight normalization (weight_v + weight_g → standardní váhy)
2. Strukturovaný JSON s metadaty pro C++ loader
3. Podpora libovolného počtu vrstev

Použití:
    python export_hybrid_rtneural.py --model_path model_weights/best_model_thesis_7L.pth --layers 7
"""

import argparse
import torch
import json
import os
from model import HybridAmpModel

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def bake_weight_norm(state_dict, prefix):
    """
    Převede weight_norm parametrizaci na standardní váhy.
    PyTorch weight_norm ukládá:
      - {prefix}.parametrizations.weight.original0 = weight_g (škálování)
      - {prefix}.parametrizations.weight.original1 = weight_v (směr)
    Výsledek: w = g * v / ||v||
    """
    key_g = f"{prefix}.parametrizations.weight.original0"
    key_v = f"{prefix}.parametrizations.weight.original1"

    if key_g in state_dict and key_v in state_dict:
        g = state_dict[key_g]
        v = state_dict[key_v]
        # Normalizace přes vstupní a kernel dimenze (dim=[1,2] pro Conv1d)
        norm = torch.norm(v, dim=list(range(1, v.dim())), keepdim=True)
        w_baked = g * v / (norm + 1e-12)
        return w_baked

    # Fallback: zkusit starší formát weight_norm (torch < 2.0)
    key_g_old = f"{prefix}.weight_g"
    key_v_old = f"{prefix}.weight_v"
    if key_g_old in state_dict and key_v_old in state_dict:
        g = state_dict[key_g_old]
        v = state_dict[key_v_old]
        norm = torch.norm(v, dim=list(range(1, v.dim())), keepdim=True)
        w_baked = g * v / (norm + 1e-12)
        return w_baked

    # Žádná weight normalization — vrátit standardní váhu
    key_w = f"{prefix}.weight"
    if key_w in state_dict:
        return state_dict[key_w]

    raise KeyError(f"Nenalezeny váhy pro prefix '{prefix}'. Dostupné klíče: {[k for k in state_dict if prefix in k]}")


def export_model(model_path, num_layers, hidden_ch, kernel_size, output_path):
    # Načtení modelu
    model = HybridAmpModel(num_layers=num_layers, hidden_ch=hidden_ch)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    result = {
        "metadata": {
            "num_layers": num_layers,
            "hidden_ch": hidden_ch,
            "kernel_size": kernel_size,
            "cond_dim": 1,
            "sample_rate": 48000,
            "l1_kernel_size": model.l1_kernel_size
        }
    }

    # --- L1 pre-filter ---
    result["l1_filter"] = {
        "weight": model.l1_filter.weight.detach().tolist()
    }

    # --- TCN bloky ---
    tcn_blocks = []
    for i, layer in enumerate(model.tcn_layers):
        block = {}

        # Conv1d s baked weight normalization
        w_baked = bake_weight_norm(state_dict, f"tcn_layers.{i}.conv")
        bias_key = f"tcn_layers.{i}.conv.bias"
        block["conv"] = {
            "weight": w_baked.detach().tolist(),
            "bias": state_dict[bias_key].detach().tolist()
        }
        block["dilation"] = layer.dilation

        # FiLM vrstva
        if layer.use_film:
            film_w_key = f"tcn_layers.{i}.film.mlp.0.weight"
            film_b_key = f"tcn_layers.{i}.film.mlp.0.bias"
            block["film"] = {
                "linear_weight": state_dict[film_w_key].detach().tolist(),
                "linear_bias": state_dict[film_b_key].detach().tolist()
            }

        # Snake alpha parametr
        alpha_key = f"tcn_layers.{i}.act.alpha"
        block["snake_alpha"] = state_dict[alpha_key].detach().squeeze().tolist()

        # Residual konvoluce (1x1 projekce nebo identita)
        res_w_key = f"tcn_layers.{i}.res.weight"
        if res_w_key in state_dict:
            block["residual_conv"] = {
                "weight": state_dict[res_w_key].detach().tolist(),
                "bias": state_dict[f"tcn_layers.{i}.res.bias"].detach().tolist()
            }
        else:
            block["residual_conv"] = None  # Identita (in_ch == out_ch)

        tcn_blocks.append(block)

    result["tcn_blocks"] = tcn_blocks

    # --- Výstupní stage (nl_out_stage) ---
    # nl_out_stage = Sequential(Conv1d, Snake, Conv1d)
    result["output_stage"] = {
        "conv1": {
            "weight": state_dict["nl_out_stage.0.weight"].detach().tolist(),
            "bias": state_dict["nl_out_stage.0.bias"].detach().tolist()
        },
        "snake_alpha": state_dict["nl_out_stage.1.alpha"].detach().squeeze().tolist(),
        "conv2": {
            "weight": state_dict["nl_out_stage.2.weight"].detach().tolist(),
            "bias": state_dict["nl_out_stage.2.bias"].detach().tolist()
        }
    }

    # Uložení JSON
    with open(output_path, "w") as f:
        json.dump(result, f)

    file_size = os.path.getsize(output_path) / 1024
    print(f"Export dokoncen: {output_path} ({file_size:.1f} KB)")
    print(f"  Vrstvy: {num_layers}, Hidden: {hidden_ch}, Kernel: {kernel_size}")
    print(f"  TCN bloky: {len(tcn_blocks)}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export HybridAmpModel do RTNeural JSON")
    parser.add_argument("--model_path", type=str, required=True, help="Cesta k .pth souboru")
    parser.add_argument("--layers", type=int, default=7, help="Pocet TCN vrstev")
    parser.add_argument("--hidden_ch", type=int, default=32, help="Pocet skrytych kanalu")
    parser.add_argument("--kernel_size", type=int, default=5, help="Velikost kernelu")
    parser.add_argument("--output", type=str, default=None, help="Vystupni JSON cesta")
    args = parser.parse_args()

    if args.output is None:
        args.output = args.model_path.replace(".pth", "_rtneural.json")

    export_model(args.model_path, args.layers, args.hidden_ch, args.kernel_size, args.output)
