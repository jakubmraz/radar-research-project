"""Train the deployable classifier: the small CNN with distance-simulated clips, on all three wall sessions.

    uv run python -m scripts.train_model                      # -> models/cnn_distance.pt
    uv run python -m scripts.train_model --condition none     # real data only, for comparison

This is the best configuration from docs/findings/003. Its expected accuracy on unseen distances comes from the
leave-one-distance-out experiments; this model uses all the data, so it has no held-out test of its own.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from radar.augment import mask_maps, synthesise
from radar.dataset import CLASSES, FRAME_INTERVAL_S, WALL_SESSIONS, load_session, motion_maps
from radar.models import save_cnn, train_cnn
from scripts.experiment import HOP, WINDOW, stack_windows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", choices=["none", "generic", "distance", "both"], default="distance")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps")
    p.add_argument("--out", help="default: models/cnn_<condition>.pt")
    args = p.parse_args()

    clips = [c for s in WALL_SESSIONS for c in load_session(s)]
    maps, y = [motion_maps(c.frames) for c in clips], [c.y for c in clips]
    if args.condition != "none":
        rng = np.random.default_rng(args.seed)
        for c in clips:
            syn, masked = synthesise(c, args.condition, rng)
            dm, rm = motion_maps(syn.frames)
            maps.append(mask_maps(dm, rm, rng) if masked else (dm, rm))
            y.append(c.y)
    d, r, owner = stack_windows(maps)
    y_win = np.array(y)[owner]
    md, sd, mr, sr = (float(x) for x in (d.mean(), d.std(), r.mean(), r.std()))
    norm = lambda a, m, s: ((a - m) / s)[:, None].astype(np.float32)

    print(f"{len(clips)} real clips, {len(maps) - len(clips)} synthetic, {len(y_win)} windows; training on {args.device}")
    t0 = time.perf_counter()
    model = train_cnn(norm(d, md, sd), norm(r, mr, sr), y_win, len(CLASSES), args.seed, device=args.device)
    out = Path(args.out or f"models/cnn_{args.condition}.pt")
    out.parent.mkdir(exist_ok=True)
    save_cnn(out, model.cpu(), {
        "classes": CLASSES, "window": WINDOW, "hop": HOP, "frame_interval_s": FRAME_INTERVAL_S,
        "doppler_mean": md, "doppler_std": sd, "range_mean": mr, "range_std": sr,
        "condition": args.condition, "seed": args.seed, "sessions": list(WALL_SESSIONS), "preset": "body",
    })
    print(f"trained in {time.perf_counter() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
