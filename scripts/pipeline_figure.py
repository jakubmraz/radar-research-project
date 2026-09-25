"""Figure for the report: how one clip becomes CNN input (frame -> profiles -> maps -> windows -> two-branch CNN).

    uv run python -m scripts.pipeline_figure                       # default: a walk clip from wall_150cm
    uv run python -m scripts.pipeline_figure --session wall_100cm --clip 003_wave

Writes docs/figures/input_pipeline.png and .pdf. All panels show real recorded data.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from radar.dataset import FRAME_INTERVAL_S, ZERO_DOPPLER_HALF_WIDTH, load_session, motion_maps
from radar.processing import doppler_axis_mps, range_doppler_power
from radar.config import PRESETS
from scripts.experiment import HOP, WINDOW

INK, MUTED, GRID, SURFACE = "#1f1f1d", "#6b6a63", "#e4e3de", "#ffffff"
ACCENT = "#2a78d6"
# Reference sequential blue ramp, steps 100 -> 700, with a near-surface tint so "no motion" recedes.
CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def limits(a):
    return np.percentile(a, 50), np.percentile(a, 99.7)


def tidy(ax, size=8.5):
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=size, length=3)
    for s in ax.spines.values():
        s.set_color(MUTED)
        s.set_linewidth(0.8)


def arrow(fig, start, end, text=None, text_xy=None, **kw):
    fig.add_artist(FancyArrowPatch(start, end, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=14,
                                   color=MUTED, linewidth=1.4, **kw))
    if text:
        fig.text(*(text_xy or ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.015)), text, ha="center",
                 va="bottom", fontsize=8.5, color=MUTED)


def box(ax, x, y, w, h, text, fill="#eef4fc", edge=ACCENT, size=8.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02", facecolor=fill,
                                edgecolor=edge, linewidth=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.45,
            fontweight=weight)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", default="wall_150cm")
    p.add_argument("--clip", default=None, help="clip id, e.g. 004_walk (default: first walk clip)")
    p.add_argument("--out", default="docs/figures/input_pipeline")
    args = p.parse_args()

    clips = load_session(args.session)
    clip = next(c for c in clips if (c.clip_id == args.clip if args.clip else c.label == "walk"))
    setup = PRESETS["body"]
    doppler, rng = motion_maps(clip.frames)
    n_frames = doppler.shape[1]
    t = np.arange(n_frames) * FRAME_INTERVAL_S
    r = clip.range_m

    # Window to highlight: the one with the most motion; frame to show: the strongest frame inside it.
    starts = list(range(0, n_frames - WINDOW + 1, HOP))
    energy = (10 ** (doppler / 10)).sum(axis=0)
    w0 = max(starts, key=lambda s: energy[s:s + WINDOW].sum())
    f0 = w0 + int(np.argmax(energy[w0:w0 + WINDOW]))

    rd = 10 * np.log10(range_doppler_power(clip.frames[f0]) + 1e-3)  # (78 sweeps, 26 range)
    v_full = doppler_axis_mps(rd.shape[0], setup.sweep_rate)
    c = rd.shape[0] // 2
    removed = slice(c - ZERO_DOPPLER_HALF_WIDTH, c + ZERO_DOPPLER_HALF_WIDTH + 1)
    rd_kept = rd.copy()
    rd_kept[removed] = np.nan
    lin = 10 ** (rd_kept / 10)
    v_prof = 10 * np.log10(np.nansum(lin, axis=1) + 1e-3)
    v_prof[removed] = np.nan
    r_prof = 10 * np.log10(np.nansum(lin, axis=0) + 1e-3)

    dv = v_full[1] - v_full[0]
    dr = r[1] - r[0]
    v_ext = (v_full[0] - dv / 2, v_full[-1] + dv / 2)
    r_ext = (r[0] - dr / 2, r[-1] + dr / 2)
    t_ext = (-FRAME_INTERVAL_S / 2, t[-1] + FRAME_INTERVAL_S / 2)
    dlim, rlim, rdlim = limits(doppler), limits(rng), limits(rd[~np.isnan(rd_kept)])
    # Map rows of the stored 75-bin Doppler image back onto the physical axis (zero bins removed -> drawn as a gap).
    dop_full = np.full((rd.shape[0], n_frames), np.nan)
    dop_full[np.r_[0:removed.start, removed.stop:rd.shape[0]]] = doppler

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
    fig = plt.figure(figsize=(16, 6.6), facecolor=SURFACE)
    top, bottom = 0.80, 0.13
    cmap = CMAP.copy()
    cmap.set_bad("#e9e8e4")

    def heading(x, n, title, sub):
        fig.text(x, 0.94, f"{n}  {title}", fontsize=11.5, color=INK, fontweight="bold", va="bottom")
        fig.text(x, 0.905, sub, fontsize=8.8, color=MUTED, va="bottom")

    # ---- 1. one frame -> range-Doppler map -> two profiles
    heading(0.035, "1", "One radar frame", f"{setup.sweeps_per_frame} sweeps × {len(r)} distances, "
                                            f"every {FRAME_INTERVAL_S * 1000:.0f} ms")
    ax_rd = fig.add_axes([0.05, 0.36, 0.13, top - 0.36])
    ax_rd.imshow(rd_kept, origin="lower", aspect="auto", cmap=cmap, extent=(*r_ext, *v_ext), vmin=rdlim[0],
                 vmax=rdlim[1], interpolation="nearest")
    ax_rd.set_ylabel("Velocity (m/s)   − = toward radar", color=INK, fontsize=8.8)
    ax_rd.set_title("Range-Doppler map", fontsize=8.8, color=INK, loc="left")
    ax_rd.annotate("zero-speed bins\nremoved (static scene)", xy=(r_ext[1] - 0.05, 0), xytext=(r_ext[0] + 0.08, 0.55),
                   fontsize=7.5, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax_rd.tick_params(labelbottom=False)
    tidy(ax_rd)

    ax_vp = fig.add_axes([0.185, 0.36, 0.04, top - 0.36], sharey=ax_rd)
    ax_vp.plot(v_prof, v_full, color=ACCENT, linewidth=1.6)
    ax_vp.set_title(f"Σ over\ndistance\n→ {len(doppler)} values", fontsize=8, color=INK, loc="left")
    ax_vp.tick_params(labelleft=False, labelbottom=False, bottom=False)
    ax_vp.spines[["top", "right", "bottom"]].set_visible(False)
    tidy(ax_vp)

    ax_rp = fig.add_axes([0.05, bottom, 0.13, 0.18], sharex=ax_rd)
    ax_rp.plot(r, r_prof, color=ACCENT, linewidth=1.6)
    ax_rp.set_xlabel("Distance (m)", color=INK, fontsize=8.8)
    ax_rp.tick_params(labelleft=False, left=False)
    ax_rp.spines[["top", "right", "left"]].set_visible(False)
    ax_rp.text(1.04, 0.5, f"Σ over\nvelocity\n→ {len(r)} values", transform=ax_rp.transAxes, fontsize=8, color=INK,
               va="center")
    tidy(ax_rp)

    # ---- 2. stack columns over the clip
    heading(0.315, "2", "Stack frames over the clip",
            f"one column per frame; {n_frames} frames ≈ {n_frames * FRAME_INTERVAL_S:.1f} s")
    x2, w2 = 0.33, 0.225
    h_d, h_r = 0.40, 0.15
    ax_d = fig.add_axes([x2, top - h_d, w2, h_d])
    ax_r = fig.add_axes([x2, bottom + 0.04, w2, h_r], sharex=ax_d)
    ax_d.imshow(dop_full, origin="lower", aspect="auto", cmap=cmap, extent=(*t_ext, *v_ext), vmin=dlim[0],
                vmax=dlim[1], interpolation="nearest")
    ax_r.imshow(rng, origin="lower", aspect="auto", cmap=cmap, extent=(*t_ext, *r_ext), vmin=rlim[0], vmax=rlim[1],
                interpolation="nearest")
    ax_d.set_title(f"Doppler-time map  ({len(doppler)} × {n_frames})", fontsize=8.8, color=INK, loc="left")
    ax_r.set_title(f"Range-time map  ({len(r)} × {n_frames})", fontsize=8.8, color=INK, loc="left")
    ax_d.set_ylabel("Velocity (m/s)", color=INK, fontsize=8.8)
    ax_r.set_ylabel("Distance (m)", color=INK, fontsize=8.8)
    ax_r.set_xlabel("Time (s)", color=INK, fontsize=8.8)
    ax_d.tick_params(labelbottom=False)
    for ax, ext in ((ax_d, v_ext), (ax_r, r_ext)):
        tidy(ax)
        ws, we = t[w0] - FRAME_INTERVAL_S / 2, t[w0 + WINDOW - 1] + FRAME_INTERVAL_S / 2
        ax.add_patch(Rectangle((ws, ext[0]), we - ws, ext[1] - ext[0], fill=False, edgecolor=INK, linewidth=2.2))
        nxt = w0 + HOP if w0 + HOP + WINDOW <= n_frames else w0 - HOP
        ns = t[nxt] - FRAME_INTERVAL_S / 2
        ax.add_patch(Rectangle((ns, ext[0] + (ext[1] - ext[0]) * 0.015), we - ws, (ext[1] - ext[0]) * 0.97,
                               fill=False, edgecolor=MUTED, linewidth=1.2, linestyle=(0, (4, 3))))
        ax.axvline(t[f0], color="#eb6834", linewidth=1.2)
    fig.text(x2, 0.045, f"Solid box: one {WINDOW}-frame window (≈{WINDOW * FRAME_INTERVAL_S:.0f} s).  "
                        f"Dashed: the next window, {HOP} frames (≈{HOP * FRAME_INTERVAL_S:.1f} s) later.  "
                        "Orange line: the frame shown in 1.",
             fontsize=8, color=MUTED)

    # ---- 3. one training sample = aligned pair of crops
    heading(0.605, "3", "One sample", "same frames in both maps")
    x3, w3 = 0.615, 0.075
    ax_dc = fig.add_axes([x3, top - h_d, w3, h_d])
    ax_rc = fig.add_axes([x3, bottom + 0.04, w3, h_r], sharex=ax_dc)
    sl = slice(w0, w0 + WINDOW)
    ext_c = (-0.5, WINDOW - 0.5)
    ax_dc.imshow(dop_full[:, sl], origin="lower", aspect="auto", cmap=cmap, extent=(*ext_c, *v_ext), vmin=dlim[0],
                 vmax=dlim[1], interpolation="nearest")
    ax_rc.imshow(rng[:, sl], origin="lower", aspect="auto", cmap=cmap, extent=(*ext_c, *r_ext), vmin=rlim[0],
                 vmax=rlim[1], interpolation="nearest")
    ax_dc.set_title(f"{len(doppler)} × {WINDOW}", fontsize=10, color=INK, fontweight="bold")
    ax_rc.set_title(f"{len(r)} × {WINDOW}", fontsize=10, color=INK, fontweight="bold")
    ax_rc.set_xlabel("Frame", color=INK, fontsize=8.8)
    ax_dc.tick_params(labelbottom=False, labelleft=False)
    ax_rc.tick_params(labelleft=False)
    ax_rc.set_xticks([0, WINDOW - 1])
    for ax in (ax_dc, ax_rc):
        tidy(ax)
        for s in ax.spines.values():
            s.set_color(INK)
            s.set_linewidth(2.2)

    # ---- 4. two-branch CNN
    heading(0.745, "4", "Two-branch CNN", "separate weights per map, joined at the end")
    ax_n = fig.add_axes([0.735, bottom - 0.03, 0.255, top - bottom + 0.06])
    ax_n.set_xlim(0, 1)
    ax_n.set_ylim(0, 1)
    ax_n.axis("off")
    branch = "Conv 3×3, 16 + max pool\nConv 3×3, 32 + max pool\nConv 3×3, 32\nGlobal average pool"
    yd, yr, bh, bw = 0.535, 0.05, 0.30, 0.40
    box(ax_n, 0.0, yd, bw, bh, "Doppler branch\n" + branch, size=8)
    box(ax_n, 0.0, yr, bw, bh, "Range branch\n" + branch, size=8)
    box(ax_n, 0.50, 0.36, 0.14, 0.16, "concat\n64", fill="#f4f4f1", edge=MUTED)
    box(ax_n, 0.73, 0.36, 0.25, 0.16, "Dropout\n+ Linear", fill="#f4f4f1", edge=MUTED)
    for y, lbl in ((yd + bh / 2, "32"), (yr + bh / 2, "32")):
        ax_n.add_patch(FancyArrowPatch((bw + 0.01, y), (0.57, 0.44 + (0.08 if y > 0.44 else -0.08)),
                                       connectionstyle="arc3,rad=0", arrowstyle="-|>", mutation_scale=12, color=MUTED,
                                       linewidth=1.2))
        ax_n.text(bw + 0.05, y + (0.03 if y > 0.44 else -0.03), lbl, fontsize=8.5, color=MUTED,
                  va="bottom" if y > 0.44 else "top")
    ax_n.add_patch(FancyArrowPatch((0.645, 0.44), (0.725, 0.44), arrowstyle="-|>", mutation_scale=12, color=MUTED,
                                   linewidth=1.2))
    ax_n.add_patch(FancyArrowPatch((0.855, 0.355), (0.855, 0.26), arrowstyle="-|>", mutation_scale=12, color=MUTED,
                                   linewidth=1.2))
    ax_n.text(0.855, 0.24, "4 class scores\nstill · wave ·\nsit_stand · walk", ha="center", va="top", fontsize=8.5,
              color=INK, linespacing=1.45)
    ax_n.text(0.0, -0.02, "28,676 trainable parameters", fontsize=8, color=MUTED, va="top")

    # ---- arrows between stages
    arrow(fig, (0.248, 0.60), (0.292, 0.60), "per frame", (0.27, 0.615))
    arrow(fig, (0.248, 0.25), (0.292, 0.25))
    arrow(fig, (0.555, 0.60), (0.607, 0.60), "cut", (0.581, 0.615))
    arrow(fig, (0.555, 0.25), (0.607, 0.25))
    arrow(fig, (0.695, top - h_d / 2), (0.732, top - h_d / 2))
    arrow(fig, (0.695, bottom + 0.04 + h_r / 2), (0.732, bottom + 0.04 + h_r / 2))

    fig.text(0.035, 0.012, f"Real data: {clip.session}, clip {clip.clip_id} (label: {clip.label}). Colour: motion "
                           "power in dB, darker = more; grey = removed zero-speed bins.", fontsize=8, color=MUTED)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    print(f"wrote {out}.png and .pdf from {clip.session}/{clip.clip_id}, window frames {w0}-{w0 + WINDOW - 1}, "
          f"frame {f0}")


if __name__ == "__main__":
    main()
