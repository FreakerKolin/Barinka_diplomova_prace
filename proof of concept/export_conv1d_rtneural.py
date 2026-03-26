import torch
import json
import os
from model_conv1d import MiniTCN

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# --- Načtení modelu ---
model = MiniTCN(num_channels=16)
model.load_state_dict(torch.load("model_conv1d_best.pth", map_location="cpu", weights_only=True))
model.eval()

# --- Mapování PyTorch vrstev na RTNeural názvy ---
# MiniTCN.layers je nn.Sequential:
#   0: CausalConv1d (conv1d_0)  — dilation=1
#   1: Tanh
#   2: CausalConv1d (conv1d_1)  — dilation=2
#   3: Tanh
#   4: CausalConv1d (conv1d_2)  — dilation=4
#   5: Tanh
#   6: Conv1d       (conv1d_3)  — 1x1, dilation=1

layer_mapping = {
    "layers.0.conv": "conv1d_0",   # CausalConv1d → vnitřní self.conv
    "layers.2.conv": "conv1d_1",
    "layers.4.conv": "conv1d_2",
    "layers.6":      "conv1d_3",   # Přímý nn.Conv1d (1x1)
}

# Metadata o dilataci pro každou vrstvu (potřeba v C++ jako template parametr)
layer_metadata = {
    "conv1d_0": {"kernel_size": 3, "dilation": 1, "in_ch": 1,  "out_ch": 16},
    "conv1d_1": {"kernel_size": 3, "dilation": 2, "in_ch": 16, "out_ch": 16},
    "conv1d_2": {"kernel_size": 3, "dilation": 4, "in_ch": 16, "out_ch": 16},
    "conv1d_3": {"kernel_size": 1, "dilation": 1, "in_ch": 16, "out_ch": 1},
}

# --- Převod vah ---
rtneural_dict = {"metadata": layer_metadata}

for name, param in model.named_parameters():
    # Oddělení prefixu vrstvy a suffixu (weight/bias)
    parts = name.rsplit('.', 1)
    prefix = parts[0]
    suffix = parts[1]

    # Najít odpovídající RTNeural název
    layer_name = None
    for pytorch_prefix, rtneural_name in layer_mapping.items():
        if prefix == pytorch_prefix:
            layer_name = rtneural_name
            break

    if layer_name is None:
        print(f"VAROVANI: Neznama vrstva '{name}', preskakuji.")
        continue

    if layer_name not in rtneural_dict:
        rtneural_dict[layer_name] = {}

    tensor = param.detach().cpu().numpy()

    if suffix == "weight":
        # PyTorch Conv1d weight shape: [out_ch, in_ch, kernel_size]
        # RTNeural Conv1D expects:     [out_ch][in_ch][kernel_size]
        # Žádná transpozice není potřeba — shape je shodný.
        rtneural_dict[layer_name]["weights"] = tensor.tolist()
    elif suffix == "bias":
        # Bias shape: [out_ch] — shodné
        rtneural_dict[layer_name]["bias"] = tensor.tolist()

# --- Uložení ---
out_path = "model_conv1d_rtneural.json"
with open(out_path, "w") as f:
    json.dump(rtneural_dict, f)

file_size = os.path.getsize(out_path) / 1024
print(f"Hotovo! JSON vyexportovan: {out_path} ({file_size:.1f} KB)")

# --- Výpis struktury pro kontrolu ---
print("\nStruktura JSON:")
for key, val in rtneural_dict.items():
    if key == "metadata":
        print(f"  metadata: {json.dumps(val, indent=4)}")
    elif isinstance(val, dict):
        w_shape = "?"
        b_shape = "?"
        if "weights" in val:
            w = val["weights"]
            w_shape = f"[{len(w)}][{len(w[0])}][{len(w[0][0])}]"
        if "bias" in val:
            b_shape = f"[{len(val['bias'])}]"
        print(f"  {key}: weights {w_shape}, bias {b_shape}")
