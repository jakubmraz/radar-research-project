"""Confusion matrices for the hard cases, real only vs + distance synthetic:

- results/confusion_unseen_distance.png: 2 x 2, the two outer leave-one-distance-out folds (1.0 m, 1.75 m) as
  rows, training condition as columns. From results/predictions.csv (CNN, all real data, 5 seeds).
- results/confusion_far.png: 1 x 2, the beyond-range test (2.6-4.1 m), one panel per condition. From
  results/range26/test_predictions.csv (models trained on all three wall sessions, 5 seeds).

    uv run python -m scripts.confusion_grid
"""
from pathlib import Path

import numpy as np

from radar.dataset import CLASSES
from scripts.analyse_results import CONDITION_NAMES, INK, load, plt

CONDITIONS = ["none", "distance"]
FOLDS = [("wall_100cm", "Unseen distance: 1.0 m"), ("wall_175cm", "Unseen distance: 1.75 m")]


def draw(ax, rows, title, xlabel=True, ylabel=True) -> None:
    m = np.zeros((len(CLASSES), len(CLASSES)))
    for r in rows:
        m[CLASSES.index(r["true"]), CLASSES.index(r["pred"])] += 1
    share = m / m.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for (a, b), v in np.ndenumerate(share):
        ax.text(b, a, f"{v * 100:.0f}%", ha="center", va="center", fontsize=10, color="white" if v > 0.55 else INK)
    ax.set_title(f"{title}: {np.trace(m) / m.sum() * 100:.0f}% correct (n = {int(m.sum())})",
                 loc="left", fontsize=10, color=INK)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    if xlabel:
        ax.set_xlabel("Predicted", color=INK)
    if ylabel:
        ax.set_ylabel("True", color=INK)


def main():
    lodo = [r for r in load(Path("results/predictions.csv")) if r["model"] == "cnn" and float(r["fraction"]) == 1.0]
    far = load(Path("results/range26/test_predictions.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.6), constrained_layout=True)
    for i, cond in enumerate(CONDITIONS):
        for j, (test, label) in enumerate(FOLDS):
            # rows = distance, columns = condition (as in the test-set and far figures)
            draw(axes[j, i], [r for r in lodo if r["test"] == test and r["condition"] == cond],
                 f"{label}\n{CONDITION_NAMES[cond]}", xlabel=j == 1, ylabel=i == 0)
    fig.savefig("results/confusion_unseen_distance.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    for j, cond in enumerate(CONDITIONS):
        draw(axes[j], [r for r in far if r["condition"] == cond],
             f"Beyond training range: 2.6–4.1 m\n{CONDITION_NAMES[cond]}", ylabel=j == 0)
    fig.savefig("results/confusion_far.png", dpi=140)
    plt.close(fig)
    print("-> results/confusion_unseen_distance.png, results/confusion_far.png")


if __name__ == "__main__":
    main()
