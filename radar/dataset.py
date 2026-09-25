"""Load recorded sessions and turn clips into model inputs.

A clip's input is two motion maps over time, both in dB and with the zero-Doppler bins (leftover static signal) left
out: a Doppler-time map (velocity x frames) and a range-time map (range x frames).
"""
import csv
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import numpy as np

from radar.processing import range_doppler_power

CLASSES = ["still", "wave", "sit_stand", "walk"]
WALL_SESSIONS = {"wall_100cm": 1.0, "wall_150cm": 1.5, "wall_175cm": 1.75}  # session -> standing distance (m)
# Mislabelled: recorded while the subject walked to the keyboard to stop the recorder.
EXCLUDED = {("pilot01", "011_walk"), ("pilot01", "012_sit_stand"), ("pilot01", "012_still")}
FRAME_INTERVAL_S = 0.081  # wall sessions, recorded at 1 Mbaud
ZERO_DOPPLER_HALF_WIDTH = 1  # bins either side of zero velocity left out of the maps


@dataclass(frozen=True)
class Clip:
    session: str
    clip_id: str
    label: str
    frames: np.ndarray  # (time, sweeps, range points), complex
    t_s: np.ndarray  # frame times from the start of the clip
    range_m: np.ndarray

    @property
    def y(self) -> int:
        return CLASSES.index(self.label)


def load_session(session: str, root: Path = Path("data")) -> list[Clip]:
    folder = root / session
    clips = []
    with (folder / "manifest.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if (session, row["clip_id"]) in EXCLUDED:
            continue
        with h5py.File(folder / row["file"]) as h:
            clips.append(Clip(session, row["clip_id"], row["label"], h["frames"][:], h["host_time_s"][:], h["range_m"][:]))
    return clips


def resample(clip: Clip, interval_s: float = FRAME_INTERVAL_S) -> Clip:
    """Keep the frames nearest to a regular grid, e.g. to bring 60 ms pilot frames onto the 81 ms wall-session grid."""
    grid = np.arange(0, clip.t_s[-1] + 1e-9, interval_s)
    idx = np.unique(np.abs(clip.t_s[None, :] - grid[:, None]).argmin(axis=1))
    return replace(clip, frames=clip.frames[idx], t_s=clip.t_s[idx])


def motion_maps(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Doppler-time (velocity bins x time) and range-time (range bins x time) motion power maps in dB."""
    power = np.stack([range_doppler_power(fr) for fr in frames])  # time, doppler, range
    c = power.shape[1] // 2
    keep = np.r_[0 : c - ZERO_DOPPLER_HALF_WIDTH, c + ZERO_DOPPLER_HALF_WIDTH + 1 : power.shape[1]]
    power = power[:, keep, :]
    doppler = 10 * np.log10(power.sum(axis=2).T + 1e-3)
    rng = 10 * np.log10(power.sum(axis=1).T + 1e-3)
    return doppler.astype(np.float32), rng.astype(np.float32)


def velocity_axis(sweeps: int, sweep_rate: float) -> np.ndarray:
    from radar.processing import doppler_axis_mps

    v = doppler_axis_mps(sweeps, sweep_rate)
    c = len(v) // 2
    return np.r_[v[: c - ZERO_DOPPLER_HALF_WIDTH], v[c + ZERO_DOPPLER_HALF_WIDTH + 1 :]]


def windows(n_frames: int, length: int, hop: int) -> list[slice]:
    starts = range(0, max(n_frames - length, 0) + 1, hop)
    return [slice(s, s + length) for s in starts]
