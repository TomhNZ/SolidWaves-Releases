"""Time-domain views of a frequency response (the results' Time tab): impulse, step and spectral decay.

A Tier 1 response is known on a band (e.g. 10-500 Hz, log spaced). It is put on a uniform grid from 0 Hz to half the
sample rate: inside the band the magnitude is interpolated in log-log and the unwrapped phase linearly; below the
band it falls at 12 dB per octave to nothing at 0 Hz (a closed or vented box does the same); above it a half cosine
takes it to zero over half an octave. The inverse real FFT then gives the impulse response, the running sum its step
response. Spectral decay: per frequency, the envelope of the response in a third of an octave around it, against
time.
"""
from __future__ import annotations

import numpy as np


def uniform_grid(f, H, df: float = 0.5, top: float = 1.5):
    """The response on 0 .. fs / 2 in steps of df. Returns (grid, H on it, fs)."""
    f = np.asarray(f, float)
    H = np.asarray(H, complex)
    ok = np.isfinite(H) & (np.abs(H) > 0)
    f, H = f[ok], H[ok]
    f0, f1 = float(f[0]), float(f[-1])
    fs = 2 ** np.ceil(np.log2(4 * f1 * top))             # well above the band edge: a smooth impulse
    n = int(round(fs / df))
    g = np.arange(n // 2 + 1) * (fs / n)
    lm = np.log(np.abs(H))
    ph = np.unwrap(np.angle(H))
    out = np.zeros(len(g), complex)
    mid = (g >= f0) & (g <= f1)
    out[mid] = np.exp(np.interp(np.log(g[mid]), np.log(f), lm) + 1j * np.interp(g[mid], f, ph))
    low = (g > 0) & (g < f0)
    out[low] = np.abs(H[0]) * (g[low] / f0) ** 2 * np.exp(1j * ph[0])
    slope = (ph[-1] - ph[-2]) / (f[-1] - f[-2]) if len(f) > 1 else 0.0
    hi = (g > f1) & (g < f1 * top)
    w = 0.5 * (1 + np.cos(np.pi * (g[hi] - f1) / (f1 * (top - 1))))
    out[hi] = np.abs(H[-1]) * w * np.exp(1j * (ph[-1] + slope * (g[hi] - f1)))
    return g, out, float(fs)


def pre_time(f) -> float:
    """The band limit rings before the arrival too (the response is cut at the band's top): the time shown before
    t = 0, four periods of the top frequency."""
    return 4.0 / float(np.asarray(f)[-1])


def impulse(f, H, df: float = 0.5):
    """(t [s], h): the impulse response, real, in the units of H per second; t = 0 at the arrival, from -pre_time."""
    g, Hg, fs = uniform_grid(f, H, df)
    n = 2 * (len(g) - 1)
    h = np.fft.irfft(Hg, n=n) * fs
    k = int(round(pre_time(f) * fs))
    return (np.arange(n) - k) / fs, np.roll(h, k)


def step(f, H, df: float = 0.5):
    t, h = impulse(f, H, df)
    return t, np.cumsum(h) * (t[1] - t[0])


def decay_time(t, h, floor_db: float = -30.0, lo: float = 0.02, hi: float = 0.1) -> float:
    """Where the impulse's envelope stays below floor_db of its peak, kept within lo .. hi seconds."""
    a = np.abs(h)
    peak = a.max() if a.size else 0.0
    if peak <= 0:
        return lo
    above = np.nonzero((a > peak * 10 ** (floor_db / 20)) & (t < t[-1] / 2))[0]
    end = float(t[above[-1]]) if above.size else lo
    return float(np.clip(end * 1.1, lo, hi))


def spectral_decay(f, H, t_max: float | None = None, bands: int = 140, width_oct: float = 1 / 3, df: float = 0.5):
    """(centre frequencies [Hz], times [s] from the arrival, level [dB] of shape (times, bands)): for each frequency,
    the envelope of the impulse response in a band of width_oct octaves (a Gaussian in log frequency, zero phase), in
    dB of the largest value. A constant-Q decay map: smooth on a log frequency axis, each band's decay in its own
    periods."""
    g, Hg, fs = uniform_grid(f, H, df)
    n = 2 * (len(g) - 1)
    k = int(round(pre_time(f) * fs))
    if t_max is None:
        t_, h_ = impulse(f, H, df)
        t_max = decay_time(t_, h_, -40.0, 0.05, 0.3)    # the low bands ring longer than the impulse shows
    f = np.asarray(f, float)
    fc = np.geomspace(f[0], f[-1], bands)
    sig = width_oct / 2.355                              # FWHM -> standard deviation, in octaves
    lg = np.log2(np.maximum(g, 1e-9))
    i0, i1 = k, k + int(round(t_max * fs)) + 1
    step_ = max((i1 - i0) // 240, 1)
    idx = np.arange(i0, i1, step_)
    L = np.empty((len(idx), bands))
    for j, c in enumerate(fc):
        G = np.exp(-0.5 * ((lg - np.log2(c)) / sig) ** 2)
        spec = np.zeros(n, complex)                      # one-sided: the analytic signal, its magnitude the envelope
        spec[:len(g)] = 2 * Hg * G
        a = np.fft.ifft(spec) * fs
        L[:, j] = 20 * np.log10(np.maximum(np.abs(np.roll(a, k)[idx]), 1e-30))
    L -= L.max()
    return fc, (idx - k) / fs, L
