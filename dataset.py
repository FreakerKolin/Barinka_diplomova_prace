import os
import torch
import torchaudio
import random
from torch.utils.data import Dataset
from tqdm import tqdm


class AudioPotDataset(Dataset):
    """
    Vlastní Dataset pro načítání spárovaných audio souborů (vstup vs. zpracovaný výstup)
    s podmiňovacím parametrem (hodnota potenciometru Gain).
    Implementuje striktní chronologické rozdělení (Train/Val).

    Podporuje dva formáty datasetu:
    1. DATASET_BLACKSTAR: TRAIN_DI.wav + TRAIN_gainX.wav
    2. DATASET: {technika}_input.wav + {technika}_potXX.wav
    """
    def __init__(self, root_dir, segment_len=16384, taps_per_file=256, split="train", split_ratio=0.8):
        self.segment_len = segment_len
        self.taps_per_file = taps_per_file
        self.split = split
        self.split_ratio = split_ratio
        self.data_cache = []

        all_files = [f for f in os.listdir(root_dir) if f.endswith('.wav')]

        # Detekce formátu datasetu
        has_train_di = any('TRAIN_DI' in f for f in all_files)
        has_input_files = any(f.endswith('_input.wav') for f in all_files)

        if has_train_di:
            self._load_blackstar_format(root_dir, all_files)
        elif has_input_files:
            self._load_multi_technique_format(root_dir, all_files)
        else:
            raise FileNotFoundError(
                f"Neznámý formát datasetu v {root_dir}. "
                "Očekávám buď 'TRAIN_DI.wav' + 'TRAIN_gain*.wav', "
                "nebo '*_input.wav' + '*_pot*.wav'."
            )

        print(f"[{split.upper()}] Celkem {len(self.data_cache)} párů (vstup, výstup) načteno do RAM.")

    def _load_blackstar_format(self, root_dir, all_files):
        """Formát: TRAIN_DI.wav + TRAIN_gainX.wav (jeden vstup, více gain úrovní)"""
        in_file = next(f for f in all_files if 'TRAIN_DI' in f)
        target_files = sorted([f for f in all_files if 'TRAIN_gain' in f])

        print(f"[{self.split.upper()}] Formát BLACKSTAR: 1 DI vstup + {len(target_files)} gain úrovní")

        x_raw = self._load_mono(os.path.join(root_dir, in_file))

        for target_file in tqdm(target_files, desc=f"Načítám ({self.split})"):
            y_raw = self._load_mono(os.path.join(root_dir, target_file))

            # Parsování gain hodnoty: TRAIN_gain8.wav → 0.8
            try:
                gain_str = target_file.split('gain')[-1].replace('.wav', '')
                param_val = float(gain_str) / 10.0
            except ValueError:
                param_val = 0.5

            self._add_pair(x_raw, y_raw, param_val, target_file)

    def _load_multi_technique_format(self, root_dir, all_files):
        """Formát: {technika}_input.wav + {technika}_potXX.wav (více technik, více pot úrovní)"""
        input_files = sorted([f for f in all_files if f.endswith('_input.wav')])
        print(f"[{self.split.upper()}] Formát MULTI-TECHNIQUE: {len(input_files)} technik")

        for in_file in tqdm(input_files, desc=f"Načítám ({self.split})"):
            technique = in_file.replace('_input.wav', '')
            x_raw = self._load_mono(os.path.join(root_dir, in_file))

            # Najdi všechny pot varianty pro tuto techniku
            pot_files = sorted([
                f for f in all_files
                if f.startswith(technique + '_pot') and f.endswith('.wav')
            ])

            for pot_file in pot_files:
                y_raw = self._load_mono(os.path.join(root_dir, pot_file))

                # Parsování pot hodnoty: basy_pot06.wav → 0.6
                try:
                    pot_str = pot_file.split('_pot')[-1].replace('.wav', '')
                    param_val = float(pot_str) / 10.0
                except ValueError:
                    param_val = 0.5

                self._add_pair(x_raw, y_raw, param_val, pot_file)

    def _load_mono(self, path):
        """Načte WAV a převede na mono."""
        audio, _ = torchaudio.load(path)
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        return audio

    def _add_pair(self, x_raw, y_raw, param_val, filename):
        """Přidá pár (vstup, výstup) s chronologickým splitováním."""
        min_len = min(x_raw.shape[1], y_raw.shape[1])
        x_synced = x_raw[:, :min_len]
        y_synced = y_raw[:, :min_len]

        split_idx = int(min_len * self.split_ratio)

        if self.split == "train":
            x_final = x_synced[:, :split_idx]
            y_final = y_synced[:, :split_idx]
        elif self.split == "val":
            x_final = x_synced[:, split_idx:]
            y_final = y_synced[:, split_idx:]
        else:
            raise ValueError("Argument 'split' musí být 'train' nebo 'val'")

        self.data_cache.append({
            'x': x_final,
            'y': y_final,
            'p': param_val,
            'filename': filename
        })

    def __len__(self):
        return len(self.data_cache) * self.taps_per_file

    def __getitem__(self, idx):
        file_idx = idx // self.taps_per_file
        file_data = self.data_cache[file_idx]

        x, y = file_data['x'], file_data['y']
        min_len = x.shape[1]

        half_req = self.segment_len // 2

        if min_len < self.segment_len:
            raise ValueError(
                f"Kritická chyba: Segment souboru je příliš krátký ({min_len} vzorků)."
            )

        silence_threshold = 1e-3
        max_retries = 20

        for _ in range(max_retries):
            center = random.randint(half_req, min_len - half_req - 1)
            start = center - half_req
            end = start + self.segment_len

            x_seg = x[:, start:end]
            y_seg = y[:, start:end]

            peak_amplitude = torch.max(torch.abs(y_seg))

            if peak_amplitude > silence_threshold:
                return x_seg.float(), y_seg.float(), torch.tensor([file_data['p']], dtype=torch.float32)

        return x_seg.float(), y_seg.float(), torch.tensor([file_data['p']], dtype=torch.float32)
