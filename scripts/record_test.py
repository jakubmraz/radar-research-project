"""Record a held-out test set at distances the model never trained on (training used 1.0, 1.5 and 1.75 m).

One class at a time. For still, wave and sit_stand you work along the floor marks from the back to the front and
back again, one clip per mark. The voice says the class and the mark, then gives you --rest-seconds (default 7 s)
to move, and the chair too for sit_stand, before "go". Walk clips aren't tied to a mark: walk toward the radar
and back in your own way, varying where you start, your pace and your path.

    uv run python -m scripts.record_test --session test_s01 --subject s01 --classes still --notes "uni room, ..."
    uv run python -m scripts.record_test --session test_s01 --subject s01 --classes wave
    ...

Same behaviour as scripts.record otherwise: bad clips are redone, Ctrl-C stops, rerunning resumes.
The mark is saved per clip (distance_m in the manifest and the .h5 file). Never train on these sessions.

Range test: --start-m 2.6 moves the 1.5 m window to 2.6-4.1 m. Pulse, step, sweeps and sweep rate stay the same,
so the trained model takes these clips unchanged and only the signal strength differs.
"""
import argparse
import dataclasses
from pathlib import Path

from radar.config import PRESETS
from scripts.record import CLASSES, GO_LEAD_S, completed_clips, git_commit, record

DEFAULT_MARKS = [1.65, 1.4, 1.25, 1.1, 0.85]  # none equal to a training distance; 0.85 is closer than any of them
FREE_CLASSES = {"walk"}
PROMPTS = {
    "still": "stand still",
    "wave": "wave your arm",
    "sit_stand": "sit down and stand up",
    "walk": "walk toward the radar and back, your own way",
}


def route(marks: list[float], passes: int = 1) -> list[float]:
    """Back to front and back again, `passes` times; each mark is visited twice per pass."""
    back_to_front = sorted(marks, reverse=True)
    return (back_to_front + back_to_front[::-1]) * passes


def make_test_plan(classes: list[str], marks: list[float], passes: int = 1) -> list[dict]:
    plan = []
    for label in classes:
        for rep, d in enumerate(route(marks, passes), 1):
            if label in FREE_CLASSES:
                plan.append({"clip_id": f"{rep:03d}_{label}", "label": label, "rep": rep, "distance_m": "",
                             "prompt": PROMPTS[label]})
            else:
                plan.append({"clip_id": f"{rep:03d}_{label}_{round(d * 100)}cm", "label": label, "rep": rep,
                             "distance_m": d, "prompt": f"{PROMPTS.get(label, label)}, at {d:g} metres"})
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", required=True, help="e.g. test_s01; keep the test_ prefix so it is never trained on")
    p.add_argument("--subject", required=True, help="pseudonymous ID such as s02, never a name")
    p.add_argument("--classes", default=",".join(CLASSES), help="run one class per command for blocked recording")
    p.add_argument("--marks", default=",".join(f"{m:g}" for m in DEFAULT_MARKS), help="floor marks in metres")
    p.add_argument("--passes", type=int, default=1, help="back-front-back passes per class")
    p.add_argument("--clip-seconds", type=float, default=6.0)
    p.add_argument("--rest-seconds", type=float, default=7.0, help="time between 'get ready' and 'go'")
    p.add_argument("--start-m", type=float, help="move the body range window (default 0.6 m) without changing anything else")
    p.add_argument("--notes", default="", help="room, radar height, anything that differs from the training sessions")
    args = p.parse_args()

    setup = PRESETS["body"]
    if args.start_m is not None:
        setup = dataclasses.replace(setup, start_m=args.start_m)
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    unknown = set(classes) - set(CLASSES)
    if unknown:
        raise SystemExit(f"unknown class {sorted(unknown)}; choose from {list(CLASSES)}")
    marks = [float(m) for m in args.marks.split(",")]
    plan = make_test_plan(classes, marks, args.passes)
    per_clip = args.clip_seconds + args.rest_seconds + GO_LEAD_S + 2
    print(setup.summary())
    print(f"{len(plan)} clips, about {len(plan) * per_clip / 60:.0f} min. Order:")
    for item in plan:
        print(f"  {item['clip_id']:<22} {item['distance_m'] and str(item['distance_m']) + ' m' or 'free'}")
    meta = {"session": args.session, "subject": args.subject, "notes": args.notes, "git_commit": git_commit(),
            "preset": "body"}
    out_dir = Path("data") / args.session
    saved = record(plan, setup, out_dir, meta, args.clip_seconds, args.rest_seconds)
    done = completed_clips(out_dir / "manifest.csv") & {item["clip_id"] for item in plan}
    print(f"{saved} clips saved to {out_dir}; {len(done)}/{len(plan)} complete")


if __name__ == "__main__":
    main()
