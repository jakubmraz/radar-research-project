"""Record labelled radar clips with spoken prompts, so you can stand away from the laptop.

    uv run python -m scripts.record --session pilot01 --subject s01 --reps 20 --notes "empty room, radar 1.1 m high"

Classes run in a shuffled order within each repetition, so class isn't tied to time or sensor drift.
A clip hit by a stream error or a frame gap is discarded and re-recorded. Ctrl-C stops at any time; rerunning the
same command resumes where it stopped. Output: data/<session>/<clip_id>.h5 plus data/<session>/manifest.csv.
"""
import argparse
import csv
import dataclasses
import json
import random
import shutil
import subprocess
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from acconeer.exptool import a121

from radar.config import PRESETS, RadarSetup
from radar.xm125 import open_client

CLASSES = {
    "still": "stand still",
    "walk": "walk toward the radar and back",
    "wave": "wave your arm",
    "sit_stand": "sit down and stand up",
}
GO_LEAD_S = 0.7  # reaction time after "go", excluded from the clip
MAX_GAP_MS = 100.0
MAX_FAILURES = 10
MANIFEST_FIELDS = [
    "clip_id", "label", "rep", "subject", "session", "started_at", "n_frames", "duration_s",
    "max_gap_ms", "n_delayed", "n_saturated", "temperature", "file", "distance_m",
]


def make_plan(classes: list[str], reps: int, seed: str) -> list[dict]:
    rng = random.Random(seed)
    plan = []
    for rep in range(1, reps + 1):
        order = list(classes)
        rng.shuffle(order)
        plan += [{"clip_id": f"{rep:03d}_{label}", "label": label, "rep": rep} for label in order]
    return plan


def completed_clips(manifest: Path) -> set[str]:
    if not manifest.exists():
        return set()
    with manifest.open(newline="") as f:
        return {row["clip_id"] for row in csv.DictReader(f)}


def say(text: str) -> None:
    print(text, flush=True)
    if shutil.which("say"):
        subprocess.Popen(["say", text])


def pump(client, seconds: float, sink: list | None = None) -> None:
    """Keep reading frames for `seconds` so the link never backs up; keep them only if sink is given."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        result = client.get_next()
        if sink is not None:
            sink.append((time.perf_counter(), result))


def write_clip(path: Path, frames: list, item: dict, setup: RadarSetup, meta: dict) -> dict:
    t = np.array([f[0] for f in frames])
    results = [f[1] for f in frames]
    gaps_ms = np.diff(t) * 1000 if len(t) > 1 else np.array([0.0])
    tmp = path.with_suffix(".tmp")
    with h5py.File(tmp, "w") as h:
        h.create_dataset("frames", data=np.stack([r.frame for r in results]).astype(np.complex64))
        h.create_dataset("host_time_s", data=t - t[0])
        h.create_dataset("tick", data=np.array([r.tick for r in results]))
        h.create_dataset("frame_delayed", data=np.array([r.frame_delayed for r in results]))
        h.create_dataset("data_saturated", data=np.array([r.data_saturated for r in results]))
        h.create_dataset("temperature", data=np.array([r.temperature for r in results]))
        h.create_dataset("range_m", data=setup.range_axis_m())
        h.attrs["label"] = item["label"]
        h.attrs["rep"] = item["rep"]
        if item.get("distance_m") not in (None, ""):
            h.attrs["distance_m"] = item["distance_m"]
        h.attrs["setup"] = json.dumps(dataclasses.asdict(setup))
        for key, value in meta.items():
            h.attrs[key] = value
    tmp.replace(path)
    return {
        "clip_id": item["clip_id"], "label": item["label"], "rep": item["rep"],
        "subject": meta["subject"], "session": meta["session"],
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "n_frames": len(frames), "duration_s": round(float(t[-1] - t[0]), 3),
        "max_gap_ms": round(float(gaps_ms.max()), 1),
        "n_delayed": sum(bool(r.frame_delayed) for r in results),
        "n_saturated": sum(bool(r.data_saturated) for r in results),
        "temperature": int(results[-1].temperature), "file": path.name,
        "distance_m": item.get("distance_m", ""),
    }


def record(plan, setup, out_dir: Path, meta: dict, clip_s: float, rest_s: float, open_fn=open_client,
           announce=say, prompts: dict | None = None) -> int:
    """Record every clip in `plan` not already in the manifest. Returns the number of clips saved."""
    prompts = prompts or CLASSES
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.csv"
    done = completed_clips(manifest)
    queue = deque(item for item in plan if item["clip_id"] not in done)
    total, saved, failures = len(plan), 0, 0

    while queue:
        client = None
        try:
            client = open_fn()
            client.setup_session(a121.SessionConfig(setup.sensor_config()))
            client.start_session()
            while queue:
                item = queue[0]
                position = total - len(queue) + 1
                announce(f"{item.get('prompt') or prompts.get(item['label'], item['label'])}. Get ready.")
                print(f"  clip {position}/{total}: {item['clip_id']}", flush=True)
                pump(client, item.get("rest_s", rest_s))
                announce("Go")
                pump(client, GO_LEAD_S)
                frames: list = []
                pump(client, item.get("clip_s", clip_s), frames)
                client.get_next()  # a stream error corrupts the frame before it, so confirm the last one is good
                announce("Stop")
                gaps_ms = np.diff([f[0] for f in frames]) * 1000
                if len(frames) < 2 or gaps_ms.max() > MAX_GAP_MS:
                    failures += 1
                    print(f"  discarded: frame gap (max {gaps_ms.max() if len(frames) > 1 else 0:.0f} ms); will redo", flush=True)
                    queue.rotate(-1)
                    if failures >= MAX_FAILURES:
                        raise SystemExit(f"stopped after {failures} failed clips; rerun to resume")
                    continue
                row = write_clip(out_dir / f"{item['clip_id']}.h5", frames, item, setup, meta)
                is_new = not manifest.exists()
                fields = MANIFEST_FIELDS
                if not is_new:  # keep an older manifest's columns so its rows stay aligned
                    with manifest.open(newline="") as f:
                        fields = next(csv.reader(f))
                with manifest.open("a", newline="") as f:
                    writer = csv.DictWriter(f, fields, extrasaction="ignore")
                    if is_new:
                        writer.writeheader()
                    writer.writerow(row)
                queue.popleft()
                saved += 1
            client.stop_session()
        except KeyboardInterrupt:
            print(f"\nstopped by you; {saved} clips saved this run. Rerun the same command to resume.")
            return saved
        except SystemExit:
            raise
        except Exception as e:
            failures += 1
            print(f"  stream error ({type(e).__name__}: {str(e)[:80]}); discarding the current clip", flush=True)
            if failures >= MAX_FAILURES:
                raise SystemExit(f"stopped after {failures} failures; rerun to resume") from e
            time.sleep(1.0)
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
    return saved


def git_commit() -> str:
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", required=True)
    p.add_argument("--subject", required=True, help="pseudonymous ID such as s01, never a name")
    p.add_argument("--classes", default=",".join(CLASSES))
    p.add_argument("--reps", type=int, default=20, help="clips per class")
    p.add_argument("--clip-seconds", type=float, default=6.0)
    p.add_argument("--rest-seconds", type=float, default=3.0)
    p.add_argument("--preset", choices=PRESETS, default="body")
    p.add_argument("--notes", default="", help="room, radar height and angle, cable, anything that may matter later")
    args = p.parse_args()

    setup = PRESETS[args.preset]
    print(setup.summary())
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    plan = make_plan(classes, args.reps, args.session)
    per_clip = args.clip_seconds + args.rest_seconds + GO_LEAD_S
    print(f"{len(plan)} clips, about {len(plan) * per_clip / 60:.0f} min in total")
    meta = {
        "session": args.session, "subject": args.subject, "notes": args.notes,
        "git_commit": git_commit(), "preset": args.preset,
    }
    out_dir = Path("data") / args.session
    saved = record(plan, setup, out_dir, meta, args.clip_seconds, args.rest_seconds)
    done = completed_clips(out_dir / "manifest.csv") & {item["clip_id"] for item in plan}
    print(f"{saved} clips saved to {out_dir}; {len(done)}/{len(plan)} complete")


if __name__ == "__main__":
    main()
