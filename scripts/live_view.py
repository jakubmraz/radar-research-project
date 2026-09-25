"""Live radar views: range-time, range-Doppler and a Doppler-time spectrogram.

    uv run python -m scripts.live_view --preset body
    uv run python -m scripts.live_view --preset hand --rate 1800
    uv run python -m scripts.live_view --preset body --snapshot /tmp/view.png --duration 8   # headless
"""
import argparse
import dataclasses
import threading
import time
from collections import deque

import matplotlib
import numpy as np

from acconeer.exptool import a121

from radar.config import PRESETS, RadarSetup
from radar.processing import (
    doppler_axis_mps,
    doppler_profile_db,
    range_doppler_power,
    range_profile_db,
    to_db,
)
from radar.xm125 import open_client

DYNAMIC_RANGE_DB = 45


class Reader(threading.Thread):
    """Owns the radar client: streams frames into a queue until asked to stop.

    With restart=True a stream error after the first frame restarts the stream instead of ending it. This suits live
    viewing; measurements that depend on a calibrated background should leave it off and stop on the error.
    """

    def __init__(self, setup: RadarSetup, port: str | None, restart: bool = False):
        super().__init__(daemon=True)
        self.setup, self.port, self.restart = setup, port, restart
        self.frames: deque = deque(maxlen=500)
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.error: Exception | None = None
        self.restarts = 0

    def run(self):
        # Retry once if the stream dies before any frame arrives (rare startup glitch on this board).
        failed_starts = 0
        while True:
            got_frame = False
            client = None
            try:
                client = open_client(self.port)
                client.setup_session(a121.SessionConfig(self.setup.sensor_config()))
                client.start_session()
                self.ready.set()
                while not self.stop_event.is_set():
                    r = client.get_next()
                    got_frame = True
                    self.frames.append((time.perf_counter(), r.frame, bool(r.frame_delayed), bool(r.data_saturated)))
                client.stop_session()
                return
            except Exception as e:  # surfaced to the main thread
                failed_starts = 0 if got_frame else failed_starts + 1
                if not self.stop_event.is_set():
                    if got_frame and self.restart:
                        self.restarts += 1
                        print(f"stream error ({type(e).__name__}); restarting")
                        time.sleep(1.0)
                        continue
                    if failed_starts == 1:
                        print(f"startup failed ({type(e).__name__}: {e}); retrying once")
                        time.sleep(1.0)
                        continue
                self.error = e
                self.ready.set()
                return
            finally:
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        pass


class Viewer:
    def __init__(self, setup: RadarSetup, reader: Reader, history: int):
        import matplotlib.pyplot as plt

        self.setup, self.reader, self.history = setup, reader, history
        S, N = setup.sweeps_per_frame, setup.num_points
        self.range_m = setup.range_axis_m()
        self.vel = doppler_axis_mps(S, setup.sweep_rate)
        self.rt = np.full((N, history), -200.0)
        self.spec = np.full((S, history), -200.0)
        self.rd = np.full((S, N), -200.0)
        self.hi = {"rt": None, "spec": None, "rd": None}
        self.last_t, self.frame_dt = None, setup.est_frame_interval_s
        self.n_frames = self.n_delayed = self.n_saturated = 0

        self.fig, (self.ax_rt, self.ax_rd, self.ax_sp) = plt.subplots(1, 3, figsize=(16, 5))
        r0, r1 = self.range_m[0], self.range_m[-1]
        v0, v1 = self.vel[0], self.vel[-1]
        kw = dict(aspect="auto", origin="lower", cmap="magma", interpolation="nearest")
        self.im_rt = self.ax_rt.imshow(self.rt, extent=[-history * self.frame_dt, 0, r0, r1], **kw)
        self.im_rd = self.ax_rd.imshow(self.rd, extent=[r0, r1, v0, v1], **kw)
        self.im_sp = self.ax_sp.imshow(self.spec, extent=[-history * self.frame_dt, 0, v0, v1], **kw)
        self.ax_rt.set(title="Range-time (static removed)", xlabel="time (s)", ylabel="range (m)")
        self.ax_rd.set(title="Range-Doppler (latest frame)", xlabel="range (m)", ylabel="velocity (m/s, sign unverified)")
        self.ax_sp.set(title="Doppler-time (range-integrated)", xlabel="time (s)", ylabel="velocity (m/s, sign unverified)")
        self.fig.tight_layout(rect=[0, 0, 1, 0.94])
        self.status = self.fig.suptitle("waiting for data...")

    def _scale(self, key, image, data):
        top = float(np.percentile(data, 99.5))
        self.hi[key] = top if self.hi[key] is None else max(top, 0.97 * self.hi[key] + 0.03 * top)
        image.set_clim(self.hi[key] - DYNAMIC_RANGE_DB, self.hi[key])

    def update(self, *_):
        new = []
        while self.reader.frames:
            new.append(self.reader.frames.popleft())
        for t, frame, delayed, saturated in new:
            if self.last_t is not None:
                self.frame_dt = 0.95 * self.frame_dt + 0.05 * (t - self.last_t)
            self.last_t = t
            self.n_frames += 1
            self.n_delayed += delayed
            self.n_saturated += saturated
            power = range_doppler_power(frame)
            self.rd = to_db(power)
            self.rt = np.roll(self.rt, -1, axis=1)
            self.rt[:, -1] = range_profile_db(frame)
            self.spec = np.roll(self.spec, -1, axis=1)
            self.spec[:, -1] = doppler_profile_db(power)
        if new:
            span = -self.history * self.frame_dt
            self.im_rt.set_data(self.rt)
            self.im_rt.set_extent([span, 0, self.range_m[0], self.range_m[-1]])
            self.im_sp.set_data(self.spec)
            self.im_sp.set_extent([span, 0, self.vel[0], self.vel[-1]])
            self.im_rd.set_data(self.rd)
            self._scale("rt", self.im_rt, self.rt[:, -min(self.n_frames, self.history):])
            self._scale("spec", self.im_sp, self.spec[:, -min(self.n_frames, self.history):])
            self._scale("rd", self.im_rd, self.rd)
            self.status.set_text(
                f"{1 / self.frame_dt:.1f} frames/s   frames {self.n_frames}   delayed {self.n_delayed}   "
                f"saturated {self.n_saturated}   restarts {self.reader.restarts}"
            )
        if self.reader.error:
            self.status.set_text(f"STREAM STOPPED ({type(self.reader.error).__name__}): close this window and run again")
        return self.im_rt, self.im_rd, self.im_sp


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="body")
    p.add_argument("--start", type=float, help="start distance (m)")
    p.add_argument("--length", type=float, help="range window length (m)")
    p.add_argument("--step", type=int, help="step length in base steps (1 = 2.5 mm)")
    p.add_argument("--sweeps", type=int, help="sweeps per frame")
    p.add_argument("--rate", type=float, help="sweep rate (Hz)")
    p.add_argument("--profile", type=int, choices=range(1, 6))
    p.add_argument("--hwaas", type=int)
    p.add_argument("--port")
    p.add_argument("--history", type=int, default=150, help="frames of scrolling history")
    p.add_argument("--snapshot", help="run headless and save a PNG here after --duration seconds")
    p.add_argument("--duration", type=float, default=8.0)
    return p.parse_args()


def main():
    args = parse_args()
    overrides = {
        "start_m": args.start, "length_m": args.length, "step_length": args.step,
        "sweeps_per_frame": args.sweeps, "sweep_rate": args.rate, "profile": args.profile, "hwaas": args.hwaas,
    }
    setup = dataclasses.replace(PRESETS[args.preset], **{k: v for k, v in overrides.items() if v is not None})
    print(setup.summary())

    if args.snapshot:
        matplotlib.use("Agg")
    reader = Reader(setup, args.port, restart=True)
    reader.start()
    reader.ready.wait(30)
    if reader.error:
        raise SystemExit(f"could not start streaming: {type(reader.error).__name__}: {reader.error}\n"
                         "If the config was rejected, try a lower --rate or --hwaas, or fewer points/sweeps.")
    viewer = Viewer(setup, reader, args.history)
    try:
        if args.snapshot:
            t0 = time.time()
            while time.time() - t0 < args.duration and reader.error is None:
                time.sleep(0.05)
                viewer.update()
            viewer.fig.savefig(args.snapshot, dpi=110)
            print(viewer.status.get_text(), "->", args.snapshot)
        else:
            import matplotlib.pyplot as plt
            from matplotlib.animation import FuncAnimation

            anim = FuncAnimation(viewer.fig, viewer.update, interval=60, cache_frame_data=False)
            plt.show()
            del anim
    finally:
        reader.stop_event.set()
        reader.join(5)
    if reader.error:
        print(f"stream stopped: {type(reader.error).__name__}: {reader.error}")


if __name__ == "__main__":
    main()
