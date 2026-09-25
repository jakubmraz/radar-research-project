"""Stream at a fixed configuration for a while and report link/timing health."""
import sys
import time

import numpy as np
from acconeer.exptool import a121

from radar.xm125 import find_port

BAUD = int(sys.argv[1]) if len(sys.argv) > 1 else 1_500_000
DURATION_S = float(sys.argv[2]) if len(sys.argv) > 2 else 60
NUM_POINTS = 30
SWEEPS_PER_FRAME = 100
SWEEP_RATE = 1000
FRAME_RATE = 8.0

client = a121.Client.open(serial_port=find_port(), override_baudrate=BAUD)
client.setup_session(a121.SessionConfig(a121.SensorConfig(
    start_point=40, num_points=NUM_POINTS, step_length=8,
    profile=a121.Profile.PROFILE_3, hwaas=8,
    sweeps_per_frame=SWEEPS_PER_FRAME, sweep_rate=SWEEP_RATE, frame_rate=FRAME_RATE,
    inter_frame_idle_state=a121.IdleState.READY,
)))
client.start_session()
ticks, wall, delayed, saturated = [], [], 0, 0
t0 = time.perf_counter()
while time.perf_counter() - t0 < DURATION_S:
    r = client.get_next()
    ticks.append(r.tick_time if hasattr(r, "tick_time") and r.tick_time is not None else r.tick)
    wall.append(time.perf_counter())
    delayed += bool(r.frame_delayed)
    saturated += bool(r.data_saturated)
client.stop_session()
client.close()

n = len(ticks)
dt_tick = np.diff(np.array(ticks, dtype=float))
dt_wall = np.diff(np.array(wall))
print(f"baud={BAUD} points={NUM_POINTS} sweeps/frame={SWEEPS_PER_FRAME} sweep_rate={SWEEP_RATE} frame_rate={FRAME_RATE}")
print(f"frames={n} (expected ~{DURATION_S*FRAME_RATE:.0f})  delayed={delayed}  saturated={saturated}")
print(f"radar frame interval: mean={dt_tick.mean():.4f}  std={dt_tick.std():.5f}  min={dt_tick.min():.4f}  max={dt_tick.max():.4f}  (target {1/FRAME_RATE:.4f} s)")
print(f"host  frame interval: mean={dt_wall.mean():.4f}  std={dt_wall.std():.5f}  max={dt_wall.max():.4f}")
print(f"data rate: {n*SWEEPS_PER_FRAME*NUM_POINTS*4/DURATION_S/1000:.1f} kB/s")
