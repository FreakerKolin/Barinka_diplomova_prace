import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

class Snake(nn.Module):
    """
    Aktivační funkce Snake: x + (sin(alpha * x)^2) / alpha.
    Je navržena tak, aby lépe modelovala periodické signály (jako jsou zvukové vlny)
    ve srovnání se standardními funkcemi ReLU nebo GELU.
    """
    def __init__(self, in_features, alpha=1.0):
        super().__init__()
        # Alpha je parametr, který se síť učí pro každý kanál zvlášť
        self.alpha = nn.Parameter(torch.ones(1, in_features, 1) * alpha)

    def forward(self, x):
        # Ochrana proti dělení nulou nebo příliš malými hodnotami
        alpha_safe = self.alpha.clamp(min=1e-2)
        return x + (torch.sin(alpha_safe * x) ** 2) / alpha_safe


class FiLM(nn.Module):
    """
    Feature-wise Linear Modulation vrstva.
    Používá se k dynamickému škálování a posunu zvukových příznaků (features) uvnitř sítě
    na základě externího parametru 'p' (v našem případě potenciometr Gain).
    """
    def __init__(self, num_features, cond_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, num_features * 2),
            nn.GELU()
        )

        # Inicializace na nulu zajišťuje, že vrstva začíná jako "průchozí" (měřítko 1.0, posun 0.0)
        # a teprve postupně se učí reagovat na Gain.
        nn.init.zeros_(self.mlp[0].weight)
        nn.init.zeros_(self.mlp[0].bias)

    def forward(self, x, p):
        # Vygenerování měřítka (gamma) a posunu (beta) z parametru p
        cond = self.mlp(p).unsqueeze(-1)
        gamma, beta = torch.chunk(cond, 2, dim=1)
        return x * (1.0 + gamma) + beta


class TCNBlock(nn.Module):
    """
    Reziduální blok pro TCN (Temporal Convolutional Network).
    Využívá kauzální konvoluci (padding se přidává pouze zleva), což zaručuje, 
    že model "nevidí do budoucnosti". To je absolutně klíčové pro chod v reálném čase.
    """
    def __init__(self, in_ch, out_ch, dilation, cond_dim, kernel_size=5, use_film=True):
        super().__init__()
        self.dilation = dilation
        self.kernel_size = kernel_size
        self.use_film = use_film

        # Konvoluce s normalizací vah pro větší stabilitu během tréninku
        self.conv = weight_norm(nn.Conv1d(
            in_ch, out_ch, kernel_size,
            dilation=dilation, padding=0 # Padding si řešíme manuálně ve forward funkci
        ))

        if self.use_film:
            self.film = FiLM(out_ch, cond_dim)

        self.act = Snake(out_ch)
        
        # Reziduální (skip) spojení: pokud se mění počet kanálů, použije 1x1 konvoluci, jinak propustí signál beze změny
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, p=None):
        res = self.res(x)

        # MANUÁLNÍ KAUZÁLNÍ PADDING:
        # Přidáváme nuly pouze na začátek (doleva). Výstupní vzorek v čase 't'
        # tak závisí pouze na vstupních vzorcích z času 't' a starších.
        padding_l = (self.kernel_size - 1) * self.dilation
        x_pad = F.pad(x, (padding_l, 0))

        out = self.conv(x_pad)

        # Podmínění (Conditioning) pomocí Gainu přes FiLM vrstvu
        if self.use_film and p is not None:
            out = self.film(out, p)

        # Standardní tok reziduálním blokem: Aktivace(Zpracovaný signál + Původní signál)
        return self.act(out + res), out


class HybridAmpModel(nn.Module):
    """
    HLAVNÍ ARCHITEKTURA (Diferencovatelný Gray-Box / L-NL-L struktura)
    Nahrazuje původní ParametricTCN.
    Skládá se ze 3 bloků:
    1. L1: Trénovatelný vstupní ekvalizér (Pre-filter)
    2. NL: Nelineární jádro pro elektronky (TCN + FiLM) - zmenšeno pro rychlost v RT
    3. L2: Fixní výstupní akustický filtr (Reprobox / IR)
    """
    def __init__(self, num_layers=5, hidden_ch=32, cond_dim=1):
        super().__init__()
        
        # --- BLOK L1: Vstupní pre-filter (EQ) ---
        # Malá konvoluce BEZ aktivační funkce. Učí se pouze lineární frekvenční
        # úpravy před zkreslením (např. ořezání sub-basů, aby nezahlcovaly elektronku).
        # KAUZÁLNÍ padding (pouze zleva) — nutné pro real-time VST inference.
        self.l1_kernel_size = 15
        self.l1_filter = nn.Conv1d(1, 1, kernel_size=15, padding=0, bias=False)
        
        # --- BLOK NL: Nelineární jádro (TCN + FiLM) ---
        self.tcn_layers = nn.ModuleList()
        
        # První vrstva bez dilatace
        self.tcn_layers.append(TCNBlock(1, hidden_ch, dilation=1, cond_dim=cond_dim, use_film=True))
        
        # Další vrstvy s exponenciální dilatací (2, 4, 8...). 
        # ZMĚNA: Počet vrstev snížen na 5 (šetří CPU), dlouhou paměť sítě obstará vrstva L2.
        for i in range(1, num_layers):
            self.tcn_layers.append(TCNBlock(hidden_ch, hidden_ch, dilation=2**i, cond_dim=cond_dim, use_film=True))
            
        # Výstupní část nelineárního jádra - zhušťuje signál zpět do jednoho mono kanálu
        self.nl_out_stage = nn.Sequential(
            nn.Conv1d(hidden_ch, hidden_ch, kernel_size=1),
            Snake(hidden_ch),
            nn.Conv1d(hidden_ch, 1, kernel_size=1)
        )

        # --- BLOK L2: Výstupní reprobox ---
        # Při počátečním tréninku na VST efekteh (nebo čistých ampech) nedělá nic.
        # Později se pomocí funkce 'load_ir_filter' nahradí reálným změřeným IR.
        self.l2_filter = nn.Identity()

        # Automatická inicializace vah
        self._init_weights()

    def _init_weights(self):
        """Kaiming inicializace vah pro lepší konvergenci hlubokých audio sítí."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='linear')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, p):
        # 1. Standardizace tvaru vstupních dat
        if x.dim() == 4: x = x.squeeze(1)

        # Standardizace parametru 'p' (Gain) na tvar [Batch, 1]
        if p.dim() == 4:
            p = p.squeeze(-1).squeeze(-1)
        elif p.dim() == 3:
            p = p.squeeze(-1)

        # 2. Průchod Blokem L1 (Vstupní lineární EQ) — kauzální padding zleva
        x = F.pad(x, (self.l1_kernel_size - 1, 0))
        x = self.l1_filter(x)

        # 3. Průchod Blokem NL (Zkreslovací jádro reagující na Gain)
        skips = []
        out = x
        for layer in self.tcn_layers:
            # Posíláme zvuk i pozici potenciometru (p) do každého bloku
            out, skip = layer(out, p)
            skips.append(skip)

        # Globální propojení vrstev (Global Skip Connections) pro bohatší zvuk
        out = torch.stack(skips).sum(dim=0) / (len(skips) ** 0.5)
        out = self.nl_out_stage(out)

        # 4. Průchod Blokem L2 (Fixní Reprobox)
        out = self.l2_filter(out)

        return out

    def load_ir_filter(self, ir_tensor):
        """
        Zavolá se před nasazením na skutečné kombo (Blackstar).
        Vezme změřený WAV soubor (IR reproboxu) a natvrdo ho nahraje jako poslední vrstvu sítě.
        """
        # ir_tensor musí mít tvar: (1, 1, delka_vzorku)
        ir_length = ir_tensor.shape[-1]
        
        # Vytvoření konvoluční vrstvy o velikosti akustického otisku (IR)
        ir_layer = nn.Conv1d(1, 1, kernel_size=ir_length, bias=False, padding='same')
        
        # Tvrdé nahrání vah (zvuku bedny) a ZAKÁZÁNÍ trénování (aby si to síť nepřepsala)
        ir_layer.weight.data = ir_tensor
        ir_layer.weight.requires_grad = False 
        
        self.l2_filter = ir_layer
        print(f"L2: Úspěšně načten fixní IR filtr (reprobox) o délce {ir_length} vzorků.")