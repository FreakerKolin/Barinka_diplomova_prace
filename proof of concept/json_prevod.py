import torch
import json
import os
from model_7_layers import Potentiometer7LayerModel

os.chdir(os.path.dirname(os.path.abspath(__file__)))

model = Potentiometer7LayerModel(input_size=64, output_size=1)
model.load_state_dict(torch.load("model_1pos_7layers_weights.pth", weights_only=True))
model.eval()

# Tento slovník už nevyžaduje "in_shape", protože máme statickou C++ šablonu
rtneural_dict = {}

layer_mapping = {
    "network.0": "dense_0",
    "network.2": "dense_1",
    "network.4": "dense_2",
    "network.6": "dense_3",
    "network.8": "dense_4",
    "network.10": "dense_5",
    "network.12": "dense_6"
}

for name, param in model.named_parameters():
    prefix = name.rsplit('.', 1)[0]
    suffix = name.rsplit('.', 1)[1]
    
    if prefix in layer_mapping:
        layer_name = layer_mapping[prefix]
        
        # 1. Vytvoření "podsložky" pro C++ (např. "dense_0": {})
        if layer_name not in rtneural_dict:
            rtneural_dict[layer_name] = {}
            
        # 2. Transpozice a překlad z "weight" na "weights"
        if suffix == "weight":
            rtneural_dict[layer_name]["weights"] = param.detach().cpu().numpy().T.tolist()
        elif suffix == "bias":
            rtneural_dict[layer_name]["bias"] = param.detach().cpu().numpy().tolist()

with open("model_1pos_7layers.json", "w") as f:
    json.dump(rtneural_dict, f)

print("✅ Ultimátní JSON vygenerován! Převedeno na vnořený formát a přidáno 's' k weights.")