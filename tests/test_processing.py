"""Run with: uv run --with pytest pytest -q"""
import numpy as np

from radar.config import PRESETS, WAVELENGTH_M
from radar.processing import doppler_axis_mps, doppler_profile_db, range_doppler_power


def synthetic_frame(sweeps=64, points=20, rate=1000.0, target_bin=7, doppler_hz=250.0):
    t = np.arange(sweeps) / rate
    frame = np.full((sweeps, points), 3000 + 2000j)  # strong static clutter
    frame[:, target_bin] += 500 * np.exp(2j * np.pi * doppler_hz * t)
    return frame


def test_peak_at_expected_velocity_and_range_bin():
    rate, f = 1000.0, 250.0
    power = range_doppler_power(synthetic_frame(rate=rate, doppler_hz=f))
    v = doppler_axis_mps(power.shape[0], rate)
    dop_idx, rng_idx = np.unravel_index(power.argmax(), power.shape)
    assert rng_idx == 7
    assert abs(v[dop_idx] - f * WAVELENGTH_M / 2) < 1e-6


def test_static_clutter_is_removed():
    power = range_doppler_power(synthetic_frame())
    zero_bin = power.shape[0] // 2
    assert power[zero_bin, 7] < 1e-3 * power.max()


def test_negative_doppler_is_negative_velocity():
    power = range_doppler_power(synthetic_frame(doppler_hz=-250.0))
    v = doppler_axis_mps(power.shape[0], 1000.0)
    assert v[power.max(axis=1).argmax()] < 0


def test_doppler_profile_shape():
    power = range_doppler_power(synthetic_frame())
    assert doppler_profile_db(power).shape == (64,)


def test_presets_respect_frame_rules():
    for name, setup in PRESETS.items():
        assert setup.payload_bytes <= 8192, name
        warnings = setup.warnings()
        if name == "far7":  # coarse step is deliberate: a detection-range probe, still finer than the 32 cm pulse
            assert setup.step_m < setup.fwhm_m
            warnings = [w for w in warnings if "coarse" not in w]
        assert warnings == [], (name, warnings)
