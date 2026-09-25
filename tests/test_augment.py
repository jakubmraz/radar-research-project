import numpy as np

from radar import augment
from radar.config import PRESETS
from radar.dataset import motion_maps

SETUP = PRESETS["body"]
RANGE_M = SETUP.range_axis_m()


def scene(rng, target_bin=5, amplitude=2000.0, frames=20):
    """Noise plus one target oscillating in velocity at `target_bin`."""
    shape = (frames, SETUP.sweeps_per_frame, SETUP.num_points)
    x = augment.complex_noise(rng, shape, augment.NOISE_STD)
    t = np.arange(SETUP.sweeps_per_frame) / SETUP.sweep_rate
    x[:, :, target_bin] += amplitude * np.exp(2j * np.pi * 150 * t)[None, :]
    return x


def test_shift_moves_target_and_scales_it_by_r_squared():
    rng = np.random.default_rng(0)
    x = scene(rng, amplitude=1e5)
    shifted = augment.shift_distance(x, RANGE_M, 6, rng)
    _, before = motion_maps(x)
    _, after = motion_maps(shifted)
    assert before.mean(axis=1).argmax() == 5
    assert after.mean(axis=1).argmax() == 11
    expected_db = 40 * np.log10(RANGE_M[5] / RANGE_M[11])
    measured_db = after.mean(axis=1)[11] - before.mean(axis=1)[5]
    assert abs(measured_db - expected_db) < 0.5


def test_shift_keeps_noise_floor():
    rng = np.random.default_rng(1)
    x = scene(rng)
    _, before = motion_maps(x)
    _, after = motion_maps(augment.shift_distance(x, RANGE_M, 8, rng))
    quiet = np.r_[0:4, 16:26]  # bins with noise only, both before and after the shift
    assert abs(np.median(after[quiet]) - np.median(before[quiet])) < 0.5


def test_synthesise_keeps_shape_and_label():
    from radar.dataset import Clip

    rng = np.random.default_rng(2)
    clip = Clip("s", "001_walk", "walk", scene(rng).astype(np.complex64), np.arange(20) * 0.081, RANGE_M)
    for kind in ["generic", "distance", "both"]:
        syn, masked = augment.synthesise(clip, kind, rng)
        assert syn.frames.shape == clip.frames.shape and syn.label == "walk"
        assert masked == (kind != "distance")
