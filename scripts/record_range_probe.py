"""Hands-free range probe: how far out can the radar still see each activity? (exploration, not training data)

    uv run python -m scripts.record_range_probe --dry-run      # print the steps and timing only
    uv run python -m scripts.record_range_probe --notes "uni room, radar at ~X cm"

Uses the longest pulse (profile 5) over 1.0-7.0 m with the same sweeps and sweep rate as the body preset, so the
velocity axis matches. A voice tells you each step; every step is saved as its own clip in data/<session>/.
Ctrl-C stops; rerunning resumes. The clips are not in CLASSES order and include an empty-room clip, so don't load
this session for training or for scripts.evaluate_test.
"""
import argparse
from pathlib import Path

from radar.config import PRESETS
from scripts.record import GO_LEAD_S, completed_clips, git_commit, record

DISTANCES = [3.0, 5.0, 6.5]
ACTIVITIES = [("still", "stand still", 6.0), ("wave", "wave your arm", 8.0), ("sit_stand", "sit down and stand up", 8.0)]


def make_probe_plan(distances=DISTANCES, reps: int = 2, walks: int = 2) -> list[dict]:
    plan = [{"label": "empty", "distance_m": "", "rest_s": 20.0, "clip_s": 10.0,
             "prompt": "Empty room. Go and stand against the wall, two metres to the side of the radar, and keep still"}]
    for _ in range(walks):
        plan.append({"label": "walk", "distance_m": "", "rest_s": 12.0, "clip_s": 24.0,
                     "prompt": "Walk. Go to the 1 metre mark. On go, walk slowly out to 7 metres, turn, and walk back"})
    for d in distances:
        first = True
        for _ in range(reps):
            for label, words, seconds in ACTIVITIES:
                prompt = (f"Move the chair to {d:g} metres and stand in front of it. Then {words}" if first
                          else f"{words}, at {d:g} metres")
                plan.append({"label": label, "distance_m": d, "rest_s": 18.0 if first else 6.0, "clip_s": seconds,
                             "prompt": prompt})
                first = False
    for i, item in enumerate(plan, 1):
        cm = f"_{round(item['distance_m'] * 100)}cm" if item["distance_m"] != "" else ""
        item.update(clip_id=f"{i:02d}_{item['label']}{cm}", rep=i)
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", default="probe7_s01")
    p.add_argument("--subject", default="s01")
    p.add_argument("--notes", default="")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    setup = PRESETS["far7"]
    plan = make_probe_plan()
    total = sum(i["rest_s"] + i["clip_s"] + GO_LEAD_S + 3 for i in plan)
    print(setup.summary())
    print(f"{len(plan)} steps, about {total / 60:.0f} min:")
    for i in plan:
        print(f"  {i['clip_id']:<20} {i['clip_s']:>4.0f} s   {i['prompt']}")
    if args.dry_run:
        return
    meta = {"session": args.session, "subject": args.subject, "notes": args.notes, "git_commit": git_commit(),
            "preset": "far7"}
    out_dir = Path("data") / args.session
    saved = record(plan, setup, out_dir, meta, clip_s=6.0, rest_s=6.0)
    done = completed_clips(out_dir / "manifest.csv") & {i["clip_id"] for i in plan}
    print(f"{saved} clips saved to {out_dir}; {len(done)}/{len(plan)} complete")


if __name__ == "__main__":
    main()
