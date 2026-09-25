"""Summarise results/runs.csv and results/predictions.csv into plots and a markdown table.

    uv run python -m scripts.analyse_results            # full grid
    uv run python -m scripts.analyse_results --quick    # the smoke-test grid

Writes results/<tag>learning_curves.png, results/<tag>cnn_learning_curves.png, results/<tag>confusion.png and results/<tag>summary.md.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radar.dataset import CLASSES, WALL_SESSIONS

CONDITIONS = ["none", "generic", "distance", "both"]
CONDITION_NAMES = {"none": "Real only", "generic": "+ generic synthetic", "distance": "+ distance synthetic",
                   "both": "+ both synthetic"}
# Reference categorical palette, slots 1-4 in fixed order; markers repeat the identity so colour is not the only cue.
COLOURS = {"none": "#2a78d6", "generic": "#eb6834", "distance": "#1baf7a", "both": "#eda100"}
MARKERS = {"none": "o", "generic": "s", "distance": "^", "both": "D"}
MODEL_NAMES = {"baseline": "Baseline (features + logistic regression)", "cnn": "Small CNN"}
TEST_NAMES = {"wall_100cm": "Test at 1.0 m", "wall_150cm": "Test at 1.5 m", "wall_175cm": "Test at 1.75 m",
              "pilot01": "Test on pilot"}
INK, MUTED, GRID = "#1f1f1d", "#6b6a63", "#e4e3de"


def load(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def grouped(runs, keys, value="clip_acc"):
    out = defaultdict(list)
    for r in runs:
        out[tuple(r[k] for k in keys)].append(float(r[value]))
    return out


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def learning_curves(runs, out: Path):
    g = grouped(runs, ["model", "condition", "test", "fraction"])
    tests = [t for t in WALL_SESSIONS if any(r["test"] == t for r in runs)]
    fractions = sorted({float(r["fraction"]) for r in runs if r["test"] in WALL_SESSIONS})
    per_class = {f: np.mean([int(r["n_train_real"]) for r in runs if float(r["fraction"]) == f and r["test"] in WALL_SESSIONS]) / len(CLASSES)
                 for f in fractions}
    conditions = [c for c in CONDITIONS if any(r["condition"] == c for r in runs)]
    fig, axes = plt.subplots(2, len(tests), figsize=(4.2 * len(tests), 7.2), sharex=True, sharey=True, constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, model in enumerate(["baseline", "cnn"]):
        for j, test in enumerate(tests):
            ax = axes[i, j]
            style(ax)
            for c in conditions:
                pts = [(per_class[f], g[(model, c, test, str(f))]) for f in fractions if g.get((model, c, test, str(f)))]
                x = np.array([p[0] for p in pts])
                m = np.array([np.mean(p[1]) for p in pts]) * 100
                s = np.array([np.std(p[1]) for p in pts]) * 100
                ax.fill_between(x, m - s, m + s, color=COLOURS[c], alpha=0.12, linewidth=0)
                ax.plot(x, m, color=COLOURS[c], marker=MARKERS[c], markersize=7, linewidth=2,
                        markeredgecolor="white", markeredgewidth=1.2, label=CONDITION_NAMES[c])
            ax.axhline(25, color=MUTED, linewidth=1, linestyle=":")
            ax.set_ylim(0, 105)
            ax.set_title(f"{MODEL_NAMES[model]}\n{TEST_NAMES[test]}", loc="left", fontsize=10.5, color=INK)
            if i == 1:
                ax.set_xlabel("Real training clips per class", color=INK)
            if j == 0:
                ax.set_ylabel("Clip accuracy on unseen distance (%)", color=INK)
    axes[0, 0].text(fractions and per_class[fractions[0]], 27, "chance", color=MUTED, fontsize=8.5, va="bottom")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(conditions), frameon=False, labelcolor=INK)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def cnn_learning_curves(runs, out: Path):
    """CNN only, real-only vs distance synthetic (the two conditions in the report): one panel per held-out distance
    plus the mean over the three."""
    runs = [r for r in runs if r["model"] == "cnn" and r["test"] in WALL_SESSIONS]
    g = grouped(runs, ["condition", "test", "fraction", "seed"])
    tests = list(WALL_SESSIONS)
    fractions = sorted({float(r["fraction"]) for r in runs})
    seeds = sorted({r["seed"] for r in runs})
    per_class = {f: np.mean([int(r["n_train_real"]) for r in runs if float(r["fraction"]) == f]) / len(CLASSES)
                 for f in fractions}
    conditions = [c for c in ["none", "distance"] if any(r["condition"] == c for r in runs)]
    fig, axes = plt.subplots(1, len(tests) + 1, figsize=(4.0 * (len(tests) + 1), 4.4), sharey=True,
                             constrained_layout=True)
    for ax, test in zip(axes, tests + ["mean"]):
        style(ax)
        for c in conditions:
            m, s = [], []
            for f in fractions:
                if test == "mean":  # per seed, average the three distances, then spread over seeds
                    v = [np.mean([g[(c, t, str(f), sd)][0] for t in tests]) for sd in seeds]
                else:
                    v = [g[(c, test, str(f), sd)][0] for sd in seeds]
                m.append(np.mean(v) * 100)
                s.append(np.std(v) * 100)
            x, m, s = np.array([per_class[f] for f in fractions]), np.array(m), np.array(s)
            ax.fill_between(x, m - s, m + s, color=COLOURS[c], alpha=0.12, linewidth=0)
            ax.plot(x, m, color=COLOURS[c], marker=MARKERS[c], markersize=7, linewidth=2,
                    markeredgecolor="white", markeredgewidth=1.2, label=CONDITION_NAMES[c])
        ax.axhline(25, color=MUTED, linewidth=1, linestyle=":")
        ax.set_ylim(0, 105)
        ax.set_xticks([round(per_class[f]) for f in fractions])
        ax.set_title("Mean of the three distances" if test == "mean" else TEST_NAMES[test],
                     loc="left", fontsize=11, color=INK, fontweight="bold" if test == "mean" else "normal")
        ax.set_xlabel("Real training clips per class", color=INK)
    axes[0].set_ylabel("Clip accuracy at the unseen distance (%)", color=INK)
    axes[0].text(per_class[fractions[0]], 27, "chance", color=MUTED, fontsize=8.5, va="bottom")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(conditions), frameon=False, labelcolor=INK)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def confusion(preds, out: Path):
    picks = [("cnn", "none"), ("cnn", "distance")]
    fig, axes = plt.subplots(1, len(picks), figsize=(10, 4.4), constrained_layout=True)
    for ax, (model, cond) in zip(axes, picks):
        rows = [p for p in preds if p["model"] == model and p["condition"] == cond and float(p["fraction"]) == 1.0
                and p["test"] in WALL_SESSIONS]
        m = np.zeros((len(CLASSES), len(CLASSES)))
        for p in rows:
            m[CLASSES.index(p["true"]), CLASSES.index(p["pred"])] += 1
        share = m / m.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (a, b), v in np.ndenumerate(share):
            ax.text(b, a, f"{v * 100:.0f}%", ha="center", va="center", fontsize=10,
                    color="white" if v > 0.55 else INK)
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("Predicted", color=INK)
        ax.set_ylabel("True", color=INK)
        ax.set_title(f"{MODEL_NAMES[model]}, {CONDITION_NAMES[cond].lower()}\nall real data, unseen distance, all seeds",
                     loc="left", fontsize=10.5, color=INK)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def summary(runs, out: Path):
    g = grouped(runs, ["model", "condition", "test", "fraction"])
    tests = list(WALL_SESSIONS) + ["pilot01"]
    lines = ["# Experiment summary", "",
             "Clip accuracy (%), mean ± standard deviation over seeds, training on 100% of the real clips. "
             "Wall columns train on the other two wall sessions; the pilot column trains on all three.", "",
             "| Model | Training data | " + " | ".join(TEST_NAMES[t] for t in tests) + " | Mean of wall tests |",
             "|---|---|" + "---|" * (len(tests) + 1)]
    for model in ["baseline", "cnn"]:
        for c in CONDITIONS:
            cells, wall = [], []
            for t in tests:
                v = g.get((model, c, t, "1.0"))
                cells.append(f"{np.mean(v) * 100:.0f} ± {np.std(v) * 100:.0f}" if v else "n/a")
                if v and t in WALL_SESSIONS:
                    wall.append(np.mean(v))
            if any(x != "n/a" for x in cells):
                lines.append(f"| {MODEL_NAMES[model]} | {CONDITION_NAMES[c]} | " + " | ".join(cells)
                             + f" | {np.mean(wall) * 100:.0f} |")
    seeds = sorted({r["seed"] for r in runs})
    lines += ["", f"{len(runs)} runs, seeds {', '.join(seeds)}. Chance is 25%."]
    out.write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--dir", default="results")
    args = p.parse_args()
    d, tag = Path(args.dir), "quick_" if args.quick else ""
    runs, preds = load(d / f"{tag}runs.csv"), load(d / f"{tag}predictions.csv")
    learning_curves(runs, d / f"{tag}learning_curves.png")
    cnn_learning_curves(runs, d / f"{tag}cnn_learning_curves.png")
    confusion(preds, d / f"{tag}confusion.png")
    summary(runs, d / f"{tag}summary.md")
    print((d / f"{tag}summary.md").read_text())


if __name__ == "__main__":
    main()
