"""Run the classification experiments: baseline vs CNN, with and without synthetic clips, at several amounts of real data.

    uv run python -m scripts.experiment                 # full grid -> results/runs.csv, results/predictions.csv
    uv run python -m scripts.experiment --quick         # one seed, fewer settings: a smoke test

Each run trains on two wall sessions and tests on the third (leave-one-distance-out). Runs at 100% real data are also
trained on all three wall sessions and tested on the pilot session, which used a different mount, day and baud rate.
Synthetic clips are made only from the run's own training clips, one per real clip (a 50/50 mix), and test clips are
always real. The real-clip subset depends only on (test session, fraction, seed), so every model and condition with the
same seed sees the same real clips.
"""
import argparse
import csv
import time
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from radar.augment import mask_maps, synthesise
from radar.config import PRESETS
from radar.dataset import CLASSES, WALL_SESSIONS, load_session, motion_maps, resample, velocity_axis, windows
from radar.models import make_baseline, predict_cnn, train_cnn, window_features

WINDOW, HOP = 37, 6  # ~3 s windows every ~0.5 s at 81 ms per frame
MODELS = ["baseline", "cnn"]
CONDITIONS = ["none", "generic", "distance", "both"]
FRACTIONS = [0.25, 0.5, 0.75, 1.0]
PILOT = "pilot01"
RUN_FIELDS = ["model", "condition", "fraction", "test", "seed", "n_train_real", "n_train_synthetic", "clip_acc",
              "window_acc", "macro_f1", "train_s"]
PRED_FIELDS = ["model", "condition", "fraction", "test", "seed", "clip_id", "true", "pred"] + [f"p_{c}" for c in CLASSES]

_DATA: dict = {}


def init_worker(device: str) -> None:
    torch.set_num_threads(1)
    clips = [c for s in WALL_SESSIONS for c in load_session(s)] + [resample(c) for c in load_session(PILOT)]
    _DATA.update(clips=clips, maps={(c.session, c.clip_id): motion_maps(c.frames) for c in clips}, device=device)
    setup = PRESETS["body"]
    _DATA["vel"] = velocity_axis(setup.sweeps_per_frame, setup.sweep_rate)


def seed_of(*parts) -> list[int]:
    return [p if isinstance(p, int) else zlib.crc32(str(p).encode()) for p in parts]


def subsample(clips, fraction, rng):
    groups = defaultdict(list)
    for c in clips:
        groups[(c.session, c.label)].append(c)
    out = []
    for key in sorted(groups):
        group = groups[key]
        order = rng.permutation(len(group))
        out += [group[i] for i in order[: max(1, round(fraction * len(group)))]]
    return out


def stack_windows(maps):
    d, r, owner = [], [], []
    for i, (dm, rm) in enumerate(maps):
        for w in windows(dm.shape[1], WINDOW, HOP):
            d.append(dm[:, w])
            r.append(rm[:, w])
            owner.append(i)
    return np.stack(d), np.stack(r), np.array(owner)


def run(spec: tuple) -> tuple[dict, list[dict]]:
    model_name, condition, fraction, test, seed = spec
    clips, cache = _DATA["clips"], _DATA["maps"]
    pool = [c for c in clips if c.session in WALL_SESSIONS and c.session != test]
    test_clips = [c for c in clips if c.session == test]
    real = subsample(pool, fraction, np.random.default_rng(seed_of(seed, test, round(fraction * 100))))

    train_maps = [cache[(c.session, c.clip_id)] for c in real]
    train_y = [c.y for c in real]
    n_syn = 0
    if condition != "none":
        rng = np.random.default_rng(seed_of(seed, test, round(fraction * 100), condition))
        for c in real:
            syn, masked = synthesise(c, condition, rng)
            dm, rm = motion_maps(syn.frames)
            train_maps.append(mask_maps(dm, rm, rng) if masked else (dm, rm))
            train_y.append(c.y)
            n_syn += 1

    d_tr, r_tr, own_tr = stack_windows(train_maps)
    y_tr = np.array(train_y)[own_tr]
    d_te, r_te, own_te = stack_windows([cache[(c.session, c.clip_id)] for c in test_clips])
    y_clip = np.array([c.y for c in test_clips])

    t0 = time.perf_counter()
    if model_name == "baseline":
        range_m = real[0].range_m
        feats = lambda d, r: np.stack([window_features(a, b, _DATA["vel"], range_m) for a, b in zip(d, r)])
        model = make_baseline(seed).fit(feats(d_tr, r_tr), y_tr)
        p_win = model.predict_proba(feats(d_te, r_te))
    else:
        # one scale per map type, from the training windows only
        md, sd, mr, sr = d_tr.mean(), d_tr.std(), r_tr.mean(), r_tr.std()
        norm = lambda a, m, s: ((a - m) / s)[:, None].astype(np.float32)
        model = train_cnn(norm(d_tr, md, sd), norm(r_tr, mr, sr), y_tr, len(CLASSES), seed, device=_DATA["device"])
        p_win = predict_cnn(model, norm(d_te, md, sd), norm(r_te, mr, sr), device=_DATA["device"])
    train_s = time.perf_counter() - t0

    p_clip = np.stack([p_win[own_te == i].mean(axis=0) for i in range(len(test_clips))])
    pred = p_clip.argmax(axis=1)
    row = {
        "model": model_name, "condition": condition, "fraction": fraction, "test": test, "seed": seed,
        "n_train_real": len(real), "n_train_synthetic": n_syn,
        "clip_acc": round(float((pred == y_clip).mean()), 4),
        "window_acc": round(float((p_win.argmax(axis=1) == y_clip[own_te]).mean()), 4),
        "macro_f1": round(float(f1_score(y_clip, pred, average="macro", labels=range(len(CLASSES)))), 4),
        "train_s": round(train_s, 2),
    }
    preds = [
        {**{k: row[k] for k in ["model", "condition", "fraction", "test", "seed"]}, "clip_id": c.clip_id,
         "true": c.label, "pred": CLASSES[p], **{f"p_{n}": round(float(q), 4) for n, q in zip(CLASSES, pc)}}
        for c, p, pc in zip(test_clips, pred, p_clip)
    ]
    return row, preds


def specs(seeds: int, fractions, conditions, models):
    out = []
    for seed in range(seeds):
        for test in list(WALL_SESSIONS) + [PILOT]:
            for fraction in fractions if test != PILOT else [1.0]:
                for condition in conditions:
                    for model in models:
                        out.append((model, condition, fraction, test, seed))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--device", default="cpu", help="cpu or mps")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    if args.quick:
        todo = specs(1, [0.5, 1.0], ["none", "both"], MODELS)
    else:
        todo = specs(args.seeds, FRACTIONS, CONDITIONS, MODELS)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    tag = "quick_" if args.quick else ""
    runs_path, preds_path = out / f"{tag}runs.csv", out / f"{tag}predictions.csv"
    print(f"{len(todo)} runs on {args.jobs} processes ({args.device}) -> {runs_path}", flush=True)

    t0 = time.perf_counter()
    with runs_path.open("w", newline="") as fr, preds_path.open("w", newline="") as fp, \
            ProcessPoolExecutor(args.jobs, initializer=init_worker, initargs=(args.device,)) as ex:
        runs_w, preds_w = csv.DictWriter(fr, RUN_FIELDS), csv.DictWriter(fp, PRED_FIELDS)
        runs_w.writeheader()
        preds_w.writeheader()
        futures = [ex.submit(run, s) for s in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            row, preds = fut.result()
            runs_w.writerow(row)
            preds_w.writerows(preds)
            fr.flush()
            fp.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done, {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"finished in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
