"""Test extra neural anchors by interpolating log h outputs, not plotted ESS."""
import os
from pathlib import Path
import numpy as np
import torch
import evaluate_kcm_neural_20261011 as evaluation

original_tables = evaluation.learned_tables


def tables(checkpoint, device):
    ck, net, states, lh, bare, _, _ = original_tables(checkpoint, device)
    old = np.asarray(ck['anchors'])
    spacing = float(os.environ.get('KCM_ANCHOR_SPACING', '.03125'))
    anchors = np.unique(np.concatenate((old, np.arange(-1., .00001, spacing))))
    upper = np.searchsorted(old, anchors, side='right').clip(1, len(old) - 1)
    lower = upper - 1
    fraction = (anchors - old[lower]) / (old[upper] - old[lower])
    new_lh = (1 - fraction) * lh[:, lower] + fraction * lh[:, upper]

    class InterpolatedField(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = net
            self.register_buffer('lower', torch.tensor(lower, device=device))
            self.register_buffer('upper', torch.tensor(upper, device=device))
            self.register_buffer('fraction', torch.tensor(fraction, device=device))

        def forward(self, x, index):
            f = self.fraction[index]
            return (1 - f) * self.network(x, self.lower[index]) + f * self.network(x, self.upper[index])

    n = len(states)
    neighbors = np.arange(n)[:, None] ^ np.r_[0, 1 << np.arange(ck['args']['L'] - 1)][None, :]
    rates = bare[:, :, None] * np.exp(new_lh[neighbors] - new_lh[:, None, :] - anchors[None, None, :])
    assert np.isfinite(rates).all()
    copied = dict(ck, anchors=anchors)
    return copied, InterpolatedField().eval(), states, new_lh, bare, rates, rates.sum(1)


if __name__ == '__main__':
    evaluation.learned_tables = tables
    evaluation.main()
