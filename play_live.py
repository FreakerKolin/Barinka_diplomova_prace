import os
import sys
import time
import sounddevice as sd
import torch
import numpy as np
from model import HybridAmpModel

os.chdir(os.path.dirname(os.path.abspath(__file__)))

print("\n" + "="*60)
print("🎸 REAL-TIME NEURONOVÝ ZESILOVAČ (STUDIOVÁ VERZE) 🎸")
print("="*60)

torch.set_num_threads(1) # Turbo pro CPU

# --- DETEKCE HARDWARU ---
try:
    wasapi_info = next((api for api in sd.query_hostapis() if 'WASAPI' in api['name']), None)
    device_selection = (wasapi_info['default_input_device'], wasapi_info['default_output_device']) if wasapi_info else None
    
    in_device = sd.query_devices(device_selection[0]) if device_selection else sd.query_devices(kind='input')
    out_device = sd.query_devices(device_selection[1]) if device_selection else sd.query_devices(kind='output')
    
    SAMPLE_RATE = int(in_device['default_samplerate'])
    IN_CHANNELS = min(2, in_device['max_input_channels'])
    OUT_CHANNELS = min(2, out_device['max_output_channels'])
except Exception as e:
    print(f"❌ Chyba detekce: {e}"); sys.exit(1)

# --- NAČTENÍ MODELU ---
BUFFER_SIZE = 256
LAYERS = 7
PARAM_VAL = 0.8
device = torch.device("cpu")
model = HybridAmpModel(num_layers=LAYERS, hidden_ch=32).to(device)

try:
    model.load_state_dict(torch.load("model_weights/best_model_hybrid_7L.pth", map_location=device, weights_only=True))
    print("✅ Model 'best_model_hybrid_7L' připraven k akci!")
except FileNotFoundError:
    print("❌ Model nenalezen!"); sys.exit(1)

model.eval()
p_tensor = torch.full((1, 1), PARAM_VAL).to(device)

# --- NASTAVENÍ ZVUKU ---
INPUT_GAIN = 8.0       # Sníženo, aby tolik nezesilovalo šum ze zvukovky
CONTEXT_SIZE = 256     # Zvětšeno pro zjemnění pulzování! (Zvýší zátěž CPU)
GATE_THRESH = 0.002    # Hranice chytré brány

input_buffer = np.zeros(CONTEXT_SIZE + BUFFER_SIZE, dtype=np.float32)
last_print_time = time.time()

def audio_callback(indata, outdata, frames, time_info, status):
    global input_buffer, last_print_time

    if indata.shape[0] == 0:
        outdata.fill(0)
        return

    # Surová kytara
    guitar_input = indata[:, 1] if IN_CHANNELS >= 2 else indata[:, 0]
    
    # 1. CHYTRÁ ŠUMOVÁ BRÁNA (Soft Expander - neusekává tón!)
    block_max = np.max(np.abs(guitar_input))
    if block_max < GATE_THRESH:
        # Plynulé ztišení (fade) místo tvrdého řezu
        gain_multiplier = max(0.0, (block_max / GATE_THRESH) ** 1.5)
        guitar_input = guitar_input * gain_multiplier

    # 2. ZESÍLENÍ DO NEURONKY
    guitar_input = guitar_input * INPUT_GAIN

    # POSUN PAMĚTI
    input_buffer[:-BUFFER_SIZE] = input_buffer[BUFFER_SIZE:]
    input_buffer[-BUFFER_SIZE:] = guitar_input

    # VÝPOČET
    start_calc = time.perf_counter()

    x = torch.from_numpy(input_buffer).float().unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        y_hat = model(x, p_tensor)
    
    processed = y_hat.squeeze().numpy()[-BUFFER_SIZE:]
    
    calc_time_ms = (time.perf_counter() - start_calc) * 1000
    limit = (BUFFER_SIZE / SAMPLE_RATE) * 1000

    # Terminál mlčí, dokud nenastane problém (nebo nevyhodnotí 1x za 3 vteřiny, že žijeme)
    if time.time() - last_print_time > 3.0:
        if calc_time_ms > limit:
            print(f"⚠️ POZOR: Výpočet {calc_time_ms:.2f} ms se blíží limitu {limit:.2f} ms!", flush=True)
        last_print_time = time.time()

    for c in range(OUT_CHANNELS):
        outdata[:, c] = processed

print("-" * 60)
print(f"🚀 HRAJ! (Chytrý Gate zapnut | Zvětšená paměť sítě)")
print("Pro ukončení stiskni Ctrl+C")
print("-" * 60)

try:
    with sd.Stream(device=device_selection, samplerate=None, blocksize=BUFFER_SIZE, 
                   dtype='float32', channels=(IN_CHANNELS, OUT_CHANNELS), callback=audio_callback):
        while True:
            time.sleep(0.1)
except KeyboardInterrupt:
    print("\n🛑 Stream čistě ukončen (Ctrl+C).")
except Exception as e:
    print(f"\n❌ CHYBA: {e}")