"""How much of the time is the radar actually sweeping, for different frame configs at a given baud?"""
import sys
import time

import numpy as np
from acconeer.exptool import a121

from radar.xm125 import find_port

BAUD = int(sys.argv[1]) if len(sys.argv) > 1 else 1_500_000
CASES = [  # (num_points, sweeps_per_frame, sweep_rate)
    (30, 100, 1000), (30, 100, 2000), (30, 100, None),
    (30, 256, 1000), (30, 256, 2000),
    (20, 128, 1000), (20, 128, 2000),
    (60, 64, 1000),
]
print(f"baud={BAUD}, free-running frames (frame_rate=None)")
print(f"{'pts':>4} {'sw/fr':>6} {'swp_rate':>9} | {'frame_dt':>9} {'acq_t':>7} {'duty':>6} {'sweeps/s':>9} {'kB/s':>6} {'delayed':>8}")
for pts, spf, sr in CASES:
    client = a121.Client.open(serial_port=find_port(), override_baudrate=BAUD)
    try:
        client.setup_session(a121.SessionConfig(a121.SensorConfig(
            start_point=40, num_points=pts, step_length=8, profile=a121.Profile.PROFILE_3, hwaas=8,
            sweeps_per_frame=spf, sweep_rate=sr, frame_rate=None,
            inter_frame_idle_state=a121.IdleState.READY)))
        client.start_session(); client.get_next()
        wall, delayed = [], 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 6:
            r = client.get_next(); wall.append(time.perf_counter()); delayed += bool(r.frame_delayed)
        client.stop_session()
        dt = float(np.mean(np.diff(wall)))
        acq = spf / sr if sr else float("nan")
        print(f"{pts:>4} {spf:>6} {str(sr):>9} | {dt*1000:>7.1f}ms {acq*1000:>5.0f}ms {acq/dt*100:>5.0f}% {spf/dt:>9.0f} {spf*pts*4/dt/1000:>6.0f} {delayed:>8}")
    except Exception as e:
        print(f"{pts:>4} {spf:>6} {str(sr):>9} | FAILED {type(e).__name__}: {str(e)[:80]}")
    finally:
        client.close(); time.sleep(1.5)
