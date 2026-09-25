"""Compare radar-reported range with ruler-measured distance to a static flat reflector.

    uv run python -m scripts.range_check --distances 10,20,30,40,50

1. Keep the scene EMPTY for the first ~3 s: this records a coherent background (static clutter).
2. Place a flat reflector (metal tray, foil-covered card, book) facing the sensor at the first distance,
   measured with a ruler from the sensor face, hold it still and press Enter. Press Enter for each next distance.
3. Ctrl-C (or --duration) prints a table with the range error per distance and saves a CSV in data/range/.
The target must not move: static removal is deliberately not applied here.
"""
import argparse
import csv
import dataclasses
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from radar.config import PRESETS
from scripts.live_view import Reader

BACKGROUND_FRAMES = 50


def estimate_range(amplitude: np.ndarray, range_m: np.ndarray) -> tuple[float, float]:
    """Peak position with parabolic interpolation, and peak amplitude."""
    i = int(amplitude.argmax())
    if 0 < i < len(amplitude) - 1:
        a, b, c = amplitude[i - 1], amplitude[i], amplitude[i + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
        return float(range_m[i] + shift * (range_m[1] - range_m[0])), float(b)
    return float(range_m[i]), float(amplitude[i])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="hand")
    p.add_argument("--start", type=float, help="start distance (m); default from preset")
    p.add_argument("--length", type=float, help="range window length (m); default from preset")
    p.add_argument("--distances", default="10,20,30,40,50", help="comma-separated true distances in cm")
    p.add_argument("--port")
    p.add_argument("--duration", type=float)
    p.add_argument("--log")
    args = p.parse_args()

    overrides = {k: v for k, v in {"start_m": args.start, "length_m": args.length}.items() if v is not None}
    setup = dataclasses.replace(PRESETS[args.preset], **overrides)
    truths = [float(x) / 100 for x in args.distances.split(",")]
    print(setup.summary())

    reader = Reader(setup, args.port)
    reader.start()
    reader.ready.wait(30)
    if reader.error:
        raise SystemExit(f"could not start streaming: {reader.error}")

    range_m = setup.range_axis_m()
    step = {"i": -1}
    state = {"label": "", "true": float("nan")}

    def read_enter():
        for _ in sys.stdin:
            step["i"] = min(step["i"] + 1, len(truths) - 1)
            state["true"] = truths[step["i"]]
            state["label"] = f"{truths[step['i']] * 100:.0f}cm"

    threading.Thread(target=read_enter, daemon=True).start()
    log_path = Path(args.log or f"data/range/{datetime.now():%Y%m%d_%H%M%S}.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", newline="")
    writer = csv.writer(log_file)
    writer.writerow(["t_s", "label", "true_m", "est_range_m", "peak_amplitude"])
    print(f"logging to {log_path}")
    print(f"plan (press Enter for each): {', '.join(f'{t * 100:.0f}cm' for t in truths)}")
    print("recording background: keep the scene EMPTY ...")

    background, bg_frames, rows = None, [], []
    t_start = time.time()
    try:
        while reader.error is None and (args.duration is None or time.time() - t_start < args.duration):
            if not reader.frames:
                time.sleep(0.005)
                continue
            _, frame, _, _ = reader.frames.popleft()
            mean = frame.mean(axis=0)
            if background is None:
                bg_frames.append(mean)
                if len(bg_frames) == BACKGROUND_FRAMES:
                    background = np.mean(bg_frames, axis=0)
                    print("background recorded. Place the reflector at the first distance and press Enter.")
                continue
            if not state["label"]:
                continue
            est, amp = estimate_range(np.abs(mean - background), range_m)
            row = (round(time.time() - t_start, 3), state["label"], state["true"], round(est, 4), round(amp, 1))
            rows.append(row)
            writer.writerow(row)
            print(f"\rtrue {state['label']:>5}   estimated {est * 100:5.1f} cm   amplitude {amp:8.0f}   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        log_file.close()
        reader.stop_event.set()
        reader.join(5)

    groups = defaultdict(list)
    for _, label, true, est, amp in rows:
        groups[(label, true)].append((est, amp))
    if groups:
        print(f"\n{'true':>6} {'median est':>11} {'p10-p90 (cm)':>15} {'error (cm)':>11} {'median amp':>11} {'frames':>7}")
        for (label, true), vals in groups.items():
            e = np.array([v[0] for v in vals]) * 100
            a = np.array([v[1] for v in vals])
            print(f"{label:>6} {np.median(e):>9.1f}cm {np.percentile(e, 10):>7.1f}-{np.percentile(e, 90):<7.1f} "
                  f"{np.median(e) - true * 100:>+9.1f}cm {np.median(a):>11.0f} {len(vals):>7}")
        print(f"\nsaved {len(rows)} frames to {log_path}")
    if reader.error:
        print(f"stream stopped: {type(reader.error).__name__}: {reader.error}")


if __name__ == "__main__":
    main()
