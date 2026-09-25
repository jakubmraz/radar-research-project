"""Figures for the range probe (scripts/record_range_probe.py): how far out each activity is still visible.

    uv run python -m scripts.analyse_range_probe [--session probe7_s01]

Motion level = for each frame, the strongest (velocity, distance) cell in a gate around the person, relative to the
average empty-room cell at that distance, with the zero-speed (static) bins removed; a clip's level is the 90th
percentile over its frames. "Above empty" subtracts the empty-room clip's level in the same gate, so 0 dB = noise.
Averaging power over the whole gate instead dilutes a small moving arm into the noise, which is why peaks are used. Writes results/range_probe_walk.png, results/range_probe_doppler.png
and prints a table.
"""
import argparse
import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from radar.config import PRESETS
from radar.dataset import FRAME_INTERVAL_S, ZERO_DOPPLER_HALF_WIDTH
from radar.processing import doppler_axis_mps, range_doppler_power

INK, MUTED, GRID = "#1f1f1d", "#6b6a63", "#e4e3de"
CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
COLOURS = {"still": "#2a78d6", "wave": "#eb6834", "sit_stand": "#1baf7a", "walk": "#6b6a63"}
MARKERS = {"still": "o", "wave": "s", "sit_stand": "^"}


def load(session):
    folder = Path("data") / session
    rows = list(csv.DictReader((folder / "manifest.csv").open(newline="")))
    out = []
    for row in rows:
        with h5py.File(folder / row["file"]) as h:
            out.append({**row, "frames": h["frames"][:], "range_m": h["range_m"][:]})
    return out


def motion_power(frames):
    """(time, doppler, range) linear motion power with the zero-speed bins removed."""
    p = np.stack([range_doppler_power(f) for f in frames])
    c = p.shape[1] // 2
    keep = np.r_[0:c - ZERO_DOPPLER_HALF_WIDTH, c + ZERO_DOPPLER_HALF_WIDTH + 1:p.shape[1]]
    return p[:, keep, :]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8.5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", default="probe7_s01")
    args = p.parse_args()
    clips = load(args.session)
    setup = PRESETS["far7"]
    r = clips[0]["range_m"]
    v_all = doppler_axis_mps(setup.sweeps_per_frame, setup.sweep_rate)
    c = len(v_all) // 2
    v = np.r_[v_all[:c - ZERO_DOPPLER_HALF_WIDTH], v_all[c + ZERO_DOPPLER_HALF_WIDTH + 1:]]
    for cl in clips:
        cl["mp"] = motion_power(cl["frames"])
    empty = next(cl for cl in clips if cl["label"] == "empty")
    noise_cell = empty["mp"].mean(axis=(0, 1))  # average empty-room cell power per range bin

    def per_frame_peak(mp, g):  # dB above the average noise cell, strongest cell in the gate, per frame
        return 10 * np.log10((mp[:, :, g] / noise_cell[g]).max(axis=(1, 2)))

    def level(mp, g):
        return np.percentile(per_frame_peak(mp, g), 90)

    def gate(d):
        return (r >= d - 0.4) & (r <= d + 0.7)  # sitting moves the body back

    # ---- table: SNR per activity clip
    print(f"{'clip':<22}{'gate':>14}{'above empty (dB)':>18}")
    snr = []
    for cl in clips:
        if cl["distance_m"] in ("", None):
            continue
        d, g = float(cl["distance_m"]), gate(float(cl["distance_m"]))
        s = level(cl["mp"], g) - level(empty["mp"], g)
        snr.append((cl["label"], d, s))
        print(f"{cl['clip_id']:<22}{r[g][0]:>7.2f}-{r[g][-1]:.2f} m{s:>12.1f}")

    # ---- figure 1: walks (range-time) + SNR against distance
    walks = [cl for cl in clips if cl["label"] == "walk"]
    fig, axes = plt.subplots(1, len(walks) + 1, figsize=(5.2 * (len(walks) + 1), 4.6), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1] * len(walks) + [1.15]})
    rt_all = [10 * np.log10(w["mp"].max(axis=1).T / noise_cell[:, None]) for w in walks]
    floor = np.percentile(10 * np.log10(empty["mp"].max(axis=1) / noise_cell), 99)  # empty room rarely exceeds this
    vmax = max(np.percentile(x, 99.5) for x in rt_all)
    for ax, w, rt in zip(axes, walks, rt_all):
        t = np.arange(rt.shape[1]) * FRAME_INTERVAL_S
        im = ax.imshow(rt, origin="lower", aspect="auto", cmap=CMAP, vmin=floor, vmax=vmax, interpolation="nearest",
                       extent=(t[0], t[-1] + FRAME_INTERVAL_S, r[0] - 0.12, r[-1] + 0.12))
        ax.set_title(f"Walk out to 7 m and back ({w['clip_id']})", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Time (s)", color=INK)
        ax.set_ylabel("Distance (m)", color=INK)
        style(ax)
    fig.colorbar(im, ax=axes[:len(walks)], label="Strongest motion vs. average empty-room cell (dB)", shrink=0.85)

    ax = axes[-1]
    style(ax)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    # walk: per frame, the strongest cell anywhere, against the empty room's 99th percentile of the same
    for w in walks:
        per_bin = w["mp"].max(axis=1) / noise_cell  # time x range
        k = per_bin.argmax(axis=1)
        ax.scatter(r[k], 10 * np.log10(per_bin[np.arange(len(k)), k]) - floor, s=10, color=COLOURS["walk"],
                   alpha=0.35, linewidths=0, label="walk (strongest point, each frame)" if w is walks[0] else None)
    for label in MARKERS:
        pts = [(d, s) for lab, d, s in snr if lab == label]
        if pts:
            ax.scatter(*zip(*pts), s=60, marker=MARKERS[label], color=COLOURS[label], edgecolors="white",
                       linewidths=1.2, zorder=3, label=label)
    ax.axhline(0, color=MUTED, linewidth=1, linestyle=":")
    ax.set_xlabel("Distance (m)", color=INK)
    ax.set_ylabel("Motion level above empty room (dB)", color=INK)
    ax.set_title("Signal above the empty-room level", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)
    out = Path("results")
    fig.savefig(out / "range_probe_walk.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: Doppler-time per activity and distance (gated), shared colour scale
    acts = [a for a in MARKERS if any(lab == a for lab, _, _ in snr)]
    dists = sorted({d for _, d, _ in snr})
    fig, axes = plt.subplots(len(acts), len(dists) + 1, figsize=(3.3 * (len(dists) + 1), 2.6 * len(acts)),
                             sharey=True, constrained_layout=True)
    axes = np.atleast_2d(axes)
    maps = {}
    for cl in clips:
        if cl["distance_m"] in ("", None):
            continue
        g = gate(float(cl["distance_m"]))
        dt = 10 * np.log10((cl["mp"][:, :, g] / noise_cell[g]).max(axis=2).T)
        maps.setdefault((cl["label"], float(cl["distance_m"])), []).append(dt)
    vmax = max(np.percentile(np.hstack(m), 99.5) for m in maps.values())
    lo = 5.0  # the empty room's strongest cell in a gate usually sits a few dB above the average cell
    for i, a in enumerate(acts):
        for j, d in enumerate(dists):
            ax = axes[i, j]
            m = np.hstack(maps[(a, d)])  # both repetitions side by side
            ax.imshow(m, origin="lower", aspect="auto", cmap=CMAP, vmin=lo, vmax=vmax, interpolation="nearest",
                      extent=(0, m.shape[1] * FRAME_INTERVAL_S, v[0], v[-1]))
            ax.set_title(f"{a} at {d:g} m", loc="left", fontsize=9.5, color=INK)
            style(ax)
            if j == 0:
                ax.set_ylabel("Velocity (m/s)", color=INK)
            if i == len(acts) - 1:
                ax.set_xlabel("Time (s), two clips", color=INK)
        # empty-room reference in the same gate as the nearest distance
        ax = axes[i, -1]
        g = gate(dists[0])
        dt = 10 * np.log10((empty["mp"][:, :, g] / noise_cell[g]).max(axis=2).T)
        ax.imshow(dt, origin="lower", aspect="auto", cmap=CMAP, vmin=lo, vmax=vmax, interpolation="nearest",
                  extent=(0, dt.shape[1] * FRAME_INTERVAL_S, v[0], v[-1]))
        ax.set_title(f"empty room, {dists[0]:g} m gate", loc="left", fontsize=9.5, color=MUTED)
        style(ax)
    fig.savefig(out / "range_probe_doppler.png", dpi=150)
    plt.close(fig)
    print("wrote results/range_probe_walk.png and results/range_probe_doppler.png")


if __name__ == "__main__":
    main()
