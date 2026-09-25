import numpy as np

from radar.config import PRESETS
from radar.dataset import Clip, motion_maps, resample, velocity_axis, windows
from radar.models import predict_cnn, train_cnn, window_features

SETUP = PRESETS["body"]


def test_windows_cover_the_clip():
    ws = windows(72, 37, 6)
    assert [w.start for w in ws] == [0, 6, 12, 18, 24, 30]
    assert all(w.stop - w.start == 37 for w in ws)


def test_resample_picks_frames_nearest_a_regular_grid():
    t = np.arange(100) * 0.060
    clip = Clip("p", "c", "still", np.zeros((100, 2, 2), complex), t, np.arange(2.0))
    out = resample(clip, 0.081)
    grid = np.arange(0, t[-1] + 1e-9, 0.081)
    assert len(out.t_s) == len(grid)
    assert np.abs(out.t_s - grid).max() <= 0.030 + 1e-9  # within half a source frame of its grid point


def test_maps_leave_out_zero_doppler():
    frames = np.ones((5, SETUP.sweeps_per_frame, SETUP.num_points), complex)
    doppler, rng_map = motion_maps(frames)
    vel = velocity_axis(SETUP.sweeps_per_frame, SETUP.sweep_rate)
    assert doppler.shape == (len(vel), 5) and rng_map.shape == (SETUP.num_points, 5)
    assert np.abs(vel).min() > 0


def test_features_and_cnn_run_on_window_shapes():
    rng = np.random.default_rng(0)
    vel = velocity_axis(SETUP.sweeps_per_frame, SETUP.sweep_rate)
    d = rng.normal(60, 3, (8, len(vel), 37)).astype(np.float32)
    r = rng.normal(60, 3, (8, SETUP.num_points, 37)).astype(np.float32)
    assert np.isfinite(window_features(d[0], r[0], vel, SETUP.range_axis_m())).all()
    y = np.arange(8) % 4
    model = train_cnn(d[:, None] / 60, r[:, None] / 60, y, 4, seed=0, epochs=1)
    p = predict_cnn(model, d[:, None] / 60, r[:, None] / 60)
    assert p.shape == (8, 4) and np.allclose(p.sum(axis=1), 1, atol=1e-5)
