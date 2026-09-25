"""Terminal readout of motion strength (dB above the noise floor) and range, for mapping the radar's field of view.

    uv run python -m scripts.fov_probe --preset hand

Keep the scene still for the first ~3 s (noise-floor calibration), then wave a hand and read the numbers.
Label positions either by passing a plan and pressing Enter to step through it:

    uv run python -m scripts.fov_probe --labels "centre,up,down,closer,closer2"

or, without --labels, by typing a free-text label and pressing Enter. Every frame is logged to a CSV in
data/fov/ and a per-label summary is printed on exit.
"""
import argparse
import csv
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from radar.config import PRESETS
from radar.processing import range_doppler_power
from scripts.live_view import Reader

CALIBRATION_FRAMES = 50
BAR_MAX_DB = 40


def motion_power(frame: np.ndarray) -> np.ndarray:
    """Power per range point at non-zero Doppler (centre bins excluded)."""
    power = range_doppler_power(frame)
    centre = power.shape[0] // 2
    power[centre - 1 : centre + 2] = 0
    return power.sum(axis=0)


def summarise(rows):
    groups = defaultdict(list)
    for _, label, snr, peak in rows:
        groups[label].append((snr, peak))
    print(f"\n{'label':<24} {'frames':>6} {'median dB':>10} {'p90 dB':>8} {'max dB':>8} {'median peak range (m)':>22}")
    for label, vals in groups.items():
        snr = np.array([v[0] for v in vals])
        peak = np.array([v[1] for v in vals])
        print(f"{label or '(no label)':<24} {len(vals):>6} {np.median(snr):>10.1f} {np.percentile(snr, 90):>8.1f} "
              f"{snr.max():>8.1f} {np.median(peak):>22.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="hand")
    p.add_argument("--port")
    p.add_argument("--duration", type=float, help="stop after this many seconds (default: until Ctrl-C)")
    p.add_argument("--labels", help="comma-separated plan; press Enter to advance to the next label")
    p.add_argument("--log", help="CSV path (default: data/fov/<timestamp>.csv)")
    args = p.parse_args()

    setup = PRESETS[args.preset]
    print(setup.summary())
    reader = Reader(setup, args.port)
    reader.start()
    reader.ready.wait(30)
    if reader.error:
        raise SystemExit(f"could not start streaming: {reader.error}")

    range_m = setup.range_axis_m()
    calib, noise_db = [], None
    rows = []
    label = {"v": ""}

    plan = [x.strip() for x in args.labels.split(",") if x.strip()] if args.labels else None
    step = {"i": -1}

    def read_labels():
        for line in sys.stdin:
            if plan:
                step["i"] = min(step["i"] + 1, len(plan) - 1)
                label["v"] = f"{step['i'] + 1}/{len(plan)} {plan[step['i']]}"
            else:
                label["v"] = line.strip()

    threading.Thread(target=read_labels, daemon=True).start()
    log_path = Path(args.log or f"data/fov/{datetime.now():%Y%m%d_%H%M%S}.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", newline="")
    writer = csv.writer(log_file)
    writer.writerow(["t_s", "label", "snr_db", "peak_range_m"])
    print(f"logging to {log_path}")
    if plan:
        print("plan (press Enter to start each step): " + "  ->  ".join(f"{i + 1}:{x}" for i, x in enumerate(plan)))
    else:
        print("type a label + Enter to tag positions")
    t_start = time.time()
    print(f"calibrating noise floor: keep the scene still for {CALIBRATION_FRAMES * setup.est_frame_interval_s:.1f} s ...")
    try:
        while reader.error is None and (args.duration is None or time.time() - t_start < args.duration):
            if not reader.frames:
                time.sleep(0.005)
                continue
            _, frame, _, _ = reader.frames.popleft()
            per_range = motion_power(frame)
            total_db = 10 * np.log10(per_range.sum() + 1e-9)
            if noise_db is None:
                calib.append(total_db)
                if len(calib) == CALIBRATION_FRAMES:
                    noise_db = float(np.median(calib))
                    print(f"noise floor {noise_db:.1f} dB. Wave now.  (0 dB = noise floor)")
                continue
            snr = total_db - noise_db
            peak_range = range_m[int(per_range.argmax())]
            bar = "#" * int(np.clip(snr, 0, BAR_MAX_DB))
            row = (round(time.time() - t_start, 3), label["v"], round(snr, 2), round(float(peak_range), 3))
            rows.append(row)
            writer.writerow(row)
            print(f"\r{snr:6.1f} dB  peak range {peak_range:4.2f} m  |{bar:<{BAR_MAX_DB}}| {label['v']:<20}", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        log_file.close()
        reader.stop_event.set()
        reader.join(5)
    if rows:
        summarise(rows)
        print(f"\nsaved {len(rows)} frames to {log_path}")
    if reader.error:
        print(f"stream stopped: {type(reader.error).__name__}: {reader.error}")


if __name__ == "__main__":
    main()
