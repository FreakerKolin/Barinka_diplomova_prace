import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """
    Kauzální Conv1d — padding pouze zleva.
    Výstupní vzorek v čase 't' závisí pouze na vstupních vzorcích z času 't' a starších.
    """
    def __init__(self, in_ch, out_ch, kernel_size, dilation=1):
        super().__init__()
        self.pad_left = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=0)

    def forward(self, x):
        x = F.pad(x, (self.pad_left, 0))
        return self.conv(x)


class MiniTCN(nn.Module):
    """
    Mini-TCN pro proof of concept.
    3 kauzální Conv1d vrstvy s exponenciální dilatací (1, 2, 4) + 1x1 výstupní konvoluce.
    Aktivace: Tanh (nativně podporovaná RTNeural, vhodná pro audio signál).
    Receptive field: 15 vzorků.
    Parametry: ~1 649.
    """
    def __init__(self, num_channels=16):
        super().__init__()
        self.layers = nn.Sequential(
            CausalConv1d(1, num_channels, kernel_size=3, dilation=1),
            nn.Tanh(),
            CausalConv1d(num_channels, num_channels, kernel_size=3, dilation=2),
            nn.Tanh(),
            CausalConv1d(num_channels, num_channels, kernel_size=3, dilation=4),
            nn.Tanh(),
            nn.Conv1d(num_channels, 1, kernel_size=1)
        )

    def forward(self, x):
        # x shape: [batch, 1, time]
        return self.layers(x)
