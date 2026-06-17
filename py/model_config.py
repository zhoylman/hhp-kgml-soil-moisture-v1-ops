"""Model architecture for HHP KGML soil-moisture inference.

This is a 1-D U-Net-style **temporal CNN** (NOT an LSTM, despite the research
repo's `lstm`/`BiLSTM` filenames and class names). It maps a 180-day, 61-channel
forcing sequence to a 180-day VWC sequence:

    input  [B, T=180, C=61]   ->   output [B, T=180, num_classes=1]

Encoder: 4x Conv1d(kernel_size=3, padding=1), channels 61 -> 192 -> 384 -> 768
-> 1536 (max_channels). Decoder: 4x Conv1d with additive skip connections back
down to num_classes. LeakyReLU hidden activations; Softplus output (forces
VWC >= 0). padding=1 preserves the 180-day length end-to-end (no pooling).

Layer attribute names (encoder1..4, decoder0..3) are kept identical to the
research model so the trained `state_dict` loads unchanged.

Loaded by py/raster_inference.py via build_model_from_state_dict(), which calls
TemporalUNet(num_classes, input_size, max_channels, dropout).
"""

import torch.nn as nn


class TemporalUNet(nn.Module):
    """1-D U-Net temporal CNN. Constructor signature matches the research
    `uNet` class so ported weights load without renaming any layers."""

    def __init__(self, num_classes, input_size, max_channels, dropout):
        super(TemporalUNet, self).__init__()

        self.num_classes = num_classes
        self.input_size = input_size
        self.dropout = dropout

        # Dynamically compute channel sizes
        c1 = max_channels // 8
        c2 = max_channels // 4
        c3 = max_channels // 2
        c4 = max_channels

        # Encoder
        self.encoder1 = nn.Conv1d(input_size, c1, kernel_size=3, padding=1)
        self.encoder2 = nn.Conv1d(c1, c2, kernel_size=3, padding=1)
        self.encoder3 = nn.Conv1d(c2, c3, kernel_size=3, padding=1)
        self.encoder4 = nn.Conv1d(c3, c4, kernel_size=3, padding=1)

        # Decoder
        self.decoder3 = nn.Conv1d(c4, c3, kernel_size=3, padding=1)
        self.decoder2 = nn.Conv1d(c3, c2, kernel_size=3, padding=1)
        self.decoder1 = nn.Conv1d(c2, c1, kernel_size=3, padding=1)
        self.decoder0 = nn.Conv1d(c1, num_classes, kernel_size=3, padding=1)

        self.dropout_layer = nn.Dropout(dropout)
        self.relu = nn.LeakyReLU()
        self.Softplus = nn.Softplus()

    def forward(self, x):
        # x: [batch, sequence, features] -> [batch, features, sequence]
        x = x.permute(0, 2, 1)

        e1 = self.relu(self.encoder1(x))
        e2 = self.relu(self.encoder2(e1))
        e3 = self.relu(self.encoder3(e2))
        e4 = self.relu(self.encoder4(e3))

        d3 = self.relu(self.decoder3(e4)) + e3
        d2 = self.relu(self.decoder2(d3)) + e2
        d1 = self.relu(self.decoder1(d2)) + e1
        out = self.decoder0(d1)

        # [batch, num_classes, sequence] -> [batch, sequence, num_classes]
        out = out.permute(0, 2, 1)
        out = self.Softplus(out)

        return out
