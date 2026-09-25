"""Synthetic training clips made from real ones.

Two families, both applied to raw IQ frames so the usual processing then runs unchanged:

- generic: random overall gain and extra receiver noise, plus time and velocity masking on the maps (SpecAugment);
- distance: move the scene farther or closer by whole range bins and rescale its amplitude with the radar equation.
  Measured on this data, motion power falls as about R^-4 (wave R^-3.9, sit-and-stand R^-4.5 over 1.0-1.75 m), so
  amplitude is scaled by (r / r_new)^2 per range bin. When moving farther, fresh noise is added so the noise floor
  stays at its measured level; moving closer amplifies the recorded noise too, which real data would not.
"""
from dataclasses import replace

import numpy as np

from radar.dataset import Clip

NOISE_STD = 61.5  # complex RMS noise per sample after static removal, quiet range bins of the wall_100cm still clips


def complex_noise(rng: np.random.Generator, shape, std: float) -> np.ndarray:
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * std / np.sqrt(2)


def add_gain_and_noise(frames: np.ndarray, rng: np.random.Generator, gain_db=(-3.0, 3.0), extra_noise=(0.0, 1.0)):
    gain = 10 ** (rng.uniform(*gain_db) / 20)
    extra = rng.uniform(*extra_noise) * NOISE_STD
    return frames * gain + complex_noise(rng, frames.shape, extra)


def shift_distance(frames: np.ndarray, range_m: np.ndarray, shift_bins: int, rng: np.random.Generator) -> np.ndarray:
    """Move everything `shift_bins` range bins farther (positive) or closer (negative), scaling amplitude as R^-2."""
    if shift_bins == 0:
        return frames.copy()
    step = range_m[1] - range_m[0]
    n = frames.shape[2]
    out = complex_noise(rng, frames.shape, NOISE_STD)  # bins the scene vacates hold noise only
    src = np.arange(n)
    dst = src + shift_bins
    ok = (dst >= 0) & (dst < n)
    src, dst = src[ok], dst[ok]
    scale = (range_m[src] / (range_m[src] + shift_bins * step)) ** 2
    moved = frames[:, :, src] * scale
    # Weaker signal also means weaker recorded noise; top the noise back up to its measured level.
    top_up = np.sqrt(np.clip(1 - scale**2, 0, None)) * NOISE_STD
    out[:, :, dst] = moved + complex_noise(rng, moved.shape, 1.0) * top_up
    return out


def mask_maps(doppler: np.ndarray, rng_map: np.ndarray, rng: np.random.Generator, max_time=6, max_vel=8):
    """Blank one random time span (both maps) and one random velocity band, filling with each map's median."""
    doppler, rng_map = doppler.copy(), rng_map.copy()
    t = rng.integers(0, max_time + 1)
    if t:
        t0 = rng.integers(0, doppler.shape[1] - t + 1)
        doppler[:, t0 : t0 + t] = np.median(doppler)
        rng_map[:, t0 : t0 + t] = np.median(rng_map)
    v = rng.integers(0, max_vel + 1)
    if v:
        v0 = rng.integers(0, doppler.shape[0] - v + 1)
        doppler[v0 : v0 + v, :] = np.median(doppler)
    return doppler, rng_map


def synthesise(clip: Clip, kind: str, rng: np.random.Generator, max_shift_bins: int = 8) -> tuple[Clip, bool]:
    """A synthetic copy of `clip`. Returns the clip and whether map masking should be applied after processing."""
    frames = clip.frames
    if kind in ("distance", "both"):
        frames = shift_distance(frames, clip.range_m, int(rng.integers(-max_shift_bins, max_shift_bins + 1)), rng)
    if kind in ("generic", "both"):
        frames = add_gain_and_noise(frames, rng)
    return replace(clip, clip_id=clip.clip_id + "_syn", frames=frames.astype(np.complex64)), kind in ("generic", "both")
