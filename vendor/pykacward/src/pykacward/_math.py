"""Scalar math utilities for the Kac-Ward method."""

import numpy as np


def logcosh(x):
    return np.abs(x) + np.log(1 + np.exp(-2.0 * np.abs(x))) - np.log(2.0)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def logsigmoid(x):
    """Numerically stable computation of log(sigmoid(x))."""
    return np.where(x >= 0, -np.log1p(np.exp(-x)), x - np.log1p(np.exp(x)))
