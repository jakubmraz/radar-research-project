"""Show the frame-payload cliff: frames above 8192 bytes incur a ~55 ms blocking gap."""
import time

import numpy as np
from acconeer.exptool import a121

from radar.xm125 import find_port

CASES = [  # (num_points, sweeps_per_frame, sweep_rate)
    (30, 64, 1000), (30, 68, 1000), (30, 72, 1000), (30, 80, 1000), (30, 100, 1000),
    (20, 100, 2000), (20, 110, 1500), (15, 64, 2000),
]
print(f"{'pts':>4} {'sw/fr':>6} {'rate':>6} {'payload':>8} | {'frame_dt':>9} {'acq':>7} {'gap':>7} {'duty':>5} {'sweeps/s':>9}")
for pts, spf, sr in CASES:
    c = a121.Client.open(serial_port=find_port(), override_baudrate=1_500_000)
    try:
        c.setup_session(a121.SessionConfig(a121.SensorConfig(
            start_point=40, num_points=pts, step_length=8, profile=a121.Profile.PROFILE_3, hwaas=8,
            sweeps_per_frame=spf, sweep_rate=sr, frame_rate=None, inter_frame_idle_state=a121.IdleState.READY)))
        c.start_session(); c.get_next()
        w = []; t0 = time.perf_counter()
        while time.perf_counter() - t0 < 5:
            c.get_next(); w.append(time.perf_counter())
        c.stop_session()
        dt = float(np.mean(np.diff(w))); acq = spf / sr
        print(f"{pts:>4} {spf:>6} {sr:>6} {pts*spf*4:>7}B | {dt*1000:>7.1f}ms {acq*1000:>5.1f}ms {(dt-acq)*1000:>5.1f}ms {acq/dt*100:>4.0f}% {spf/dt:>9.0f}")
    except Exception as e:
        print(pts, spf, sr, "FAILED", type(e).__name__, str(e)[:70])
    finally:
        c.close(); time.sleep(1.2)
