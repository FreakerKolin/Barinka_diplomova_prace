import torch
import json
import os
from model import HybridAmpModel

# Zafixování složky
os.chdir(os.path.dirname(os.path.abspath(__file__)))

print("Načítám PyTorch model...")
model = HybridAmpModel(num_layers=7, hidden_ch=32)
model.load_state_dict(torch.load("model_weights/best_model_hybrid_7L.pth", map_location="cpu", weights_only=True))

print("Převádím váhy sítě do univerzálního formátu...")
weights_dict = {}

# Projdeme všechny vrstvy a převedeme PyTorch tenzory na normální čísla (seznamy)
for name, param in model.named_parameters():
    # Numpy pole převedeme na klasický Python list, aby šel uložit do JSONu
    weights_dict[name] = param.detach().numpy().tolist()

# Uložení do JSONu
out_path = "model_weights/model_weights_7L.json"
with open(out_path, "w") as f:
    json.dump(weights_dict, f)

print(f"✅ Hotovo! Mozek sítě byl úspěšně vyexportován do: {out_path}")
print(f"Velikost souboru: {os.path.getsize(out_path) / 1024:.1f} KB")