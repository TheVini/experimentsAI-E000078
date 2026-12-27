import math
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2_3 = math.log2(3)


def ste(w, q):
    return w + (q - w).detach()


def quant_absmean(w):
    """BitNet b1.58 absmean quantization: scale = mean|w|, weights rounded to {-1, 0, +1} * scale."""
    g = w.abs().mean().clamp_min(1e-5)
    return g * torch.clamp(torch.round(w / g), -1, 1)


class QConv(nn.Conv2d):
    def __init__(self, *a, ternary=False, **k):
        super().__init__(*a, **k)
        self.ternary = ternary

    def forward(self, x):
        w = ste(self.weight, quant_absmean(self.weight.float()).to(self.weight.dtype)) if self.ternary else self.weight
        return self._conv_forward(x, w, self.bias)


class QLinear(nn.Linear):
    def __init__(self, *a, ternary=False, **k):
        super().__init__(*a, **k)
        self.ternary = ternary

    def forward(self, x):
        w = ste(self.weight, quant_absmean(self.weight.float()).to(self.weight.dtype)) if self.ternary else self.weight
        return F.linear(x, w, self.bias)


class Net(nn.Module):
    """CNN of E000007 (conv 64-64-128-128, 2-layer head of width 256, classifier) with every width multiplied by `wm`. 'Prunable/counted' weights are those of the three
    inner convolutions and the two head layers (ternary when `ternary`); the first convolution, the classifier, batch norms and biases stay in full precision."""

    def __init__(self, wm, ternary, init_mult=1.0):
        super().__init__()
        c = lambda n: int(round(n * wm))
        def block(cin, cout, pool, t):
            L = [QConv(cin, cout, 3, padding=1, bias=False, ternary=t), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            return L + ([nn.MaxPool2d(2)] if pool else [])
        self.trunk = nn.Sequential(*block(3, c(64), False, False), *block(c(64), c(64), True, ternary),
                                   *block(c(64), c(128), True, ternary), *block(c(128), c(128), True, ternary),
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten())
        w = c(256)
        self.head = nn.Sequential(QLinear(c(128), w, ternary=ternary), nn.BatchNorm1d(w), nn.ReLU(inplace=True),
                                  QLinear(w, w, ternary=ternary), nn.BatchNorm1d(w), nn.ReLU(inplace=True))
        self.classifier = nn.Linear(w, 10)
        for m in self.head:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=init_mult / math.sqrt(m.in_features)); nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.head(self.trunk(x)))

    def counted(self):
        """(counted weights, other parameters)."""
        n = sum(m.weight.numel() for m in self.modules() if isinstance(m, QLinear) or (isinstance(m, QConv) and m.in_channels != 3))
        return n, sum(p.numel() for p in self.parameters()) - n


def counted_weights(wm):
    return Net(wm, False).counted()[0]


# Equal total bits: the budget is that of the dense network at width 0.5 with 16 bits per counted weight. Width multipliers solve bits * counted_weights(w) * members = budget.
DENSE_WM = 0.5
BUDGET = 16.0 * counted_weights(DENSE_WM)


def width_for(members, bits=LOG2_3):
    lo, hi = 0.1, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if members * bits * counted_weights(mid) < BUDGET:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 3)


# arm -> (width multiplier, ternary, number of members)
ARMS = {
    "dense":  (DENSE_WM, False, 1),
    "single": (width_for(1), True, 1),
    "ens2":   (width_for(2), True, 2),
    "ens4":   (width_for(4), True, 4),
    "ens8":   (width_for(8), True, 8),
}


def total_bits(arm):
    wm, tern, k = ARMS[arm]
    n, other = Net(wm, tern).counted()
    return k * n * (LOG2_3 if tern else 16.0), k * other * 16.0
