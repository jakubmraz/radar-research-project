"""Evaluate trained CNNs on the held-out test sessions (new room, new distances, optionally a new person).

    uv run python -m scripts.evaluate_test --sessions test_s01 test_s02 --models models/seeds/*.pt

Models are grouped by their training condition (none = real only, distance = with distance-simulated clips);
accuracy is the mean ± std over the models in a group (one per seed). Clip prediction = mean of window
probabilities, as in the experiments. Writes results/test_predictions.csv, results/test_summary.md and
results/test_confusion.png.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from radar.dataset import CLASSES, FRAME_INTERVAL_S, load_session, motion_maps, resample
from radar.models import load_cnn, predict_cnn
from scripts.analyse_results import INK, plt
from radar.dataset import windows

NAMES = {"none": "Real only", "distance": "+ distance synthetic", "generic": "+ generic synthetic",
         "both": "+ both synthetic"}


def clip_probs(model, info, dm, rm):
    w = windows(dm.shape[1], info["window"], info["hop"])
    d = np.stack([(dm[:, s] - info["doppler_mean"]) / info["doppler_std"] for s in w])[:, None].astype(np.float32)
    r = np.stack([(rm[:, s] - info["range_mean"]) / info["range_std"] for s in w])[:, None].astype(np.float32)
    return predict_cnn(model, d, r).mean(axis=0)


def distance_of(session: str, clip_id: str) -> str:
    with (Path("data") / session / "manifest.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["clip_id"] == clip_id:
                return row.get("distance_m", "") or "free"
    return "?"


def on_model_grid(clip):
    """Bring clips recorded at a faster frame rate (the 1.5 Mbaud pilot, ~60 ms) onto the 81 ms training grid."""
    return resample(clip) if np.median(np.diff(clip.t_s)) < 0.9 * FRAME_INTERVAL_S else clip


def confusion_figure(rows, conds, sessions, path: Path) -> None:
    """One panel per training condition: share of each true class predicted as each class, pooled over seeds."""
    fig, axes = plt.subplots(1, len(conds), figsize=(5 * len(conds), 4.4), constrained_layout=True, squeeze=False)
    n_seeds = len({r["seed"] for r in rows})
    for ax, c in zip(axes[0], conds):
        m = np.zeros((len(CLASSES), len(CLASSES)))
        for r in rows:
            if r["condition"] == c:
                m[CLASSES.index(r["true"]), CLASSES.index(r["pred"])] += 1
        share = m / m.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (a, b), v in np.ndenumerate(share):
            ax.text(b, a, f"{v * 100:.0f}%", ha="center", va="center", fontsize=10,
                    color="white" if v > 0.55 else INK)
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("Predicted", color=INK)
        ax.set_ylabel("True", color=INK)
        ax.set_title(f"Small CNN, {NAMES[c].lower()}\ntest set ({', '.join(sessions)}), {n_seeds} seeds",
                     loc="left", fontsize=10.5, color=INK)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def pct(v):
    return f"{np.mean(v) * 100:.0f} ± {np.std(v) * 100:.0f}" if len(v) > 1 else f"{np.mean(v) * 100:.0f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sessions", nargs="+", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    clips = [(s, c, motion_maps(c.frames), distance_of(s, c.clip_id))
             for s in args.sessions for c in map(on_model_grid, load_session(s))]
    rows = []
    for path in args.models:
        model, info = load_cnn(path)
        assert info["classes"] == CLASSES
        for s, c, (dm, rm), dist in clips:
            prob = clip_probs(model, info, dm, rm)
            rows.append({"model": Path(path).name, "condition": info["condition"], "seed": info["seed"], "session": s,
                         "clip_id": c.clip_id, "distance_m": dist, "true": c.label, "pred": CLASSES[int(prob.argmax())],
                         **{f"p_{k}": round(float(v), 4) for k, v in zip(CLASSES, prob)}})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "test_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def acc(sub):  # per model, then mean ± std over models
        per = defaultdict(list)
        for r in sub:
            per[r["model"]].append(r["true"] == r["pred"])
        return [np.mean(v) for v in per.values()]

    conds = [c for c in NAMES if any(r["condition"] == c for r in rows)]
    dists = sorted({r["distance_m"] for r in rows if r["distance_m"] != "free"}, key=float) + ["free"]
    lines = ["# Held-out test sessions", "",
             f"Sessions: {', '.join(args.sessions)}. Clip accuracy (%), mean ± std over "
             f"{len({r['seed'] for r in rows})} training seeds. Models trained on all three wall sessions.", ""]
    for s in args.sessions + (["all"] if len(args.sessions) > 1 else []):
        sub_s = [r for r in rows if s == "all" or r["session"] == s]
        lines += [f"## {s}", "", "| Training data | All | " + " | ".join(CLASSES) + " |", "|---|---|" + "---|" * len(CLASSES)]
        for c in conds:
            sc = [r for r in sub_s if r["condition"] == c]
            lines.append(f"| {NAMES[c]} | **{pct(acc(sc))}** | " + " | ".join(pct(acc([r for r in sc if r['true'] == k]))
                                                                        for k in CLASSES) + " |")
        lines += ["", "| Training data | " + " | ".join(f"{d} m" if d != "free" else "walk (free)" for d in dists) + " |",
                  "|---|" + "---|" * len(dists)]
        for c in conds:
            sc = [r for r in sub_s if r["condition"] == c]
            lines.append(f"| {NAMES[c]} | " + " | ".join(pct(acc([r for r in sc if r['distance_m'] == d])) for d in dists) + " |")
        for c in conds:
            sc = [r for r in sub_s if r["condition"] == c]
            m = np.zeros((len(CLASSES), len(CLASSES)), int)
            for r in sc:
                m[CLASSES.index(r["true"]), CLASSES.index(r["pred"])] += 1
            lines += ["", f"Confusion, {NAMES[c].lower()} (rows true, columns predicted, summed over seeds):", "",
                      "| | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
            lines += [f"| {k} | " + " | ".join(str(v) for v in m[i]) + " |" for i, k in enumerate(CLASSES)]
        lines.append("")
    (out / "test_summary.md").write_text("\n".join(lines) + "\n")
    confusion_figure(rows, [c for c in ("none", "distance") if c in conds], args.sessions, out / "test_confusion.png")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
