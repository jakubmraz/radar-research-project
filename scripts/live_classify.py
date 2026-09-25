"""Classify activities live from the radar with a model saved by scripts/train_model.py.

    uv run python -m scripts.live_classify
    uv run python -m scripts.live_classify --snapshot /tmp/live.png --duration 15   # headless check

Every ~0.5 s the latest 3 s of frames are classified; the shown result averages the last few predictions to steady it.
The model only knows the four activities it was trained on (one person, wall mount at stomach height, 1.0-1.75 m),
so it always picks one of them, including when nobody is there.
"""
import argparse
import time
from collections import deque

import matplotlib
import numpy as np

from radar.config import PRESETS
from radar.dataset import motion_maps, velocity_axis
from radar.models import load_cnn, predict_cnn
from scripts.live_view import Reader

SMOOTH = 3  # predictions averaged for display
INK, MUTED, BAR, BAR_TOP = "#1f1f1d", "#6b6a63", "#b7d3f6", "#2a78d6"


class LiveClassifier:
    def __init__(self, model, info, reader: Reader):
        self.model, self.info, self.reader = model, info, reader
        self.window, self.hop = info["window"], info["hop"]
        self.doppler = deque(maxlen=self.window)
        self.range = deque(maxlen=self.window)
        self.recent = deque(maxlen=SMOOTH)
        self.since_last = 0
        self.restarts_seen = 0
        self.frame_t = deque(maxlen=self.window)

    def push(self, frame, arrived_s: float | None = None) -> np.ndarray | None:
        """Add one frame (with its arrival time); return smoothed class probabilities when a new prediction is due."""
        if self.reader.restarts != self.restarts_seen:  # a stream restart leaves a gap: start the window again
            self.restarts_seen = self.reader.restarts
            self.doppler.clear(), self.range.clear(), self.recent.clear(), self.frame_t.clear()
        d, r = motion_maps(frame[None])
        self.doppler.append(d[:, 0])
        self.range.append(r[:, 0])
        self.frame_t.append(time.perf_counter() if arrived_s is None else arrived_s)
        self.since_last += 1
        if len(self.doppler) < self.window or self.since_last < self.hop:
            return None
        self.since_last = 0
        i = self.info
        d = ((np.stack(self.doppler, axis=1) - i["doppler_mean"]) / i["doppler_std"])[None, None].astype(np.float32)
        r = ((np.stack(self.range, axis=1) - i["range_mean"]) / i["range_std"])[None, None].astype(np.float32)
        self.recent.append(predict_cnn(self.model, d, r)[0])
        return np.mean(self.recent, axis=0)

    @property
    def frame_interval_s(self) -> float | None:
        return float(np.median(np.diff(self.frame_t))) if len(self.frame_t) > 2 else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/cnn_distance.pt")
    p.add_argument("--port")
    p.add_argument("--snapshot", help="run headless and save a PNG here after --duration seconds")
    p.add_argument("--duration", type=float, default=15.0)
    args = p.parse_args()

    model, info = load_cnn(args.model)
    classes = info["classes"]
    setup = PRESETS[info["preset"]]
    print(setup.summary())
    print(f"model {args.model}: trained on {', '.join(info['sessions'])} ({info['condition']} synthetic data)")
    if args.snapshot:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reader = Reader(setup, args.port, restart=True)
    reader.start()
    reader.ready.wait(30)
    if reader.error:
        raise SystemExit(f"could not start streaming: {type(reader.error).__name__}: {reader.error}")
    live = LiveClassifier(model, info, reader)

    vel = velocity_axis(setup.sweeps_per_frame, setup.sweep_rate)
    fig, (ax_map, ax_bar) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.4, 1]},
                                         constrained_layout=True)
    span = info["window"] * info["frame_interval_s"]
    im = ax_map.imshow(np.full((len(vel), info["window"]), np.nan), aspect="auto", origin="lower", cmap="Blues",
                       extent=[-span, 0, vel[0], vel[-1]], interpolation="nearest")
    # Fixed scale from the training data: the noise floor (~1 std below the mean) up to strong walking motion.
    floor = info["doppler_mean"] - info["doppler_std"]
    im.set_clim(floor, floor + 25)
    ax_map.set(xlabel="Time (s)", ylabel="Velocity (m/s, negative = toward radar)")
    ax_map.set_title("Doppler-time map the model sees", loc="left", color=INK)
    bars = ax_bar.barh(range(len(classes)), np.zeros(len(classes)), color=BAR, height=0.6)
    ax_bar.set_yticks(range(len(classes)), classes)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 1)
    ax_bar.set_xlabel("Probability (last ~1.5 s)", color=INK)
    for ax in (ax_map, ax_bar):
        ax.spines[["top", "right"]].set_visible(False)
    headline = fig.suptitle("collecting 3 s of frames...", x=0.01, ha="left", fontsize=15, color=INK)
    state = {"last": None, "printed": 0.0}

    def update(*_):
        while reader.frames:
            arrived, frame, _, _ = reader.frames.popleft()
            probs = live.push(frame, arrived)
            if probs is not None:
                state["last"] = probs
        if live.doppler:
            data = np.stack(live.doppler, axis=1)
            shown = np.full((len(vel), info["window"]), np.nan)
            shown[:, -data.shape[1]:] = data
            im.set_data(shown)
        probs = state["last"]
        if probs is not None:
            k = int(probs.argmax())
            for j, b in enumerate(bars):
                b.set_width(probs[j])
                b.set_color(BAR_TOP if j == k else BAR)
            dt = live.frame_interval_s
            warn = ""
            if dt and abs(dt - info["frame_interval_s"]) > 0.015:
                warn = f"   (frames every {dt * 1000:.0f} ms; model trained on {info['frame_interval_s'] * 1000:.0f} ms)"
            headline.set_text(f"{classes[k]}  {probs[k] * 100:.0f}%{warn}")
            if time.time() - state["printed"] > 1.0:
                state["printed"] = time.time()
                print(f"{classes[k]:<10} " + "  ".join(f"{c} {q * 100:3.0f}%" for c, q in zip(classes, probs)), flush=True)
        if reader.error:
            headline.set_text(f"STREAM STOPPED ({type(reader.error).__name__}): close this window and run again")
        return [im, *bars]

    try:
        if args.snapshot:
            t0 = time.time()
            while time.time() - t0 < args.duration and reader.error is None:
                time.sleep(0.05)
                update()
            fig.savefig(args.snapshot, dpi=110)
            print(f"saved {args.snapshot}")
        else:
            from matplotlib.animation import FuncAnimation

            anim = FuncAnimation(fig, update, interval=100, cache_frame_data=False)
            plt.show()
            del anim
    finally:
        reader.stop_event.set()
        reader.join(5)


if __name__ == "__main__":
    main()
