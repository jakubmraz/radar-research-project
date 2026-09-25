"""Measure achievable streaming throughput of the XM125 at different UART baud rates."""
import sys
import time

from acconeer.exptool import a121

from radar.xm125 import find_port

BAUDS = [115200, 460800, 921600, 1_000_000, 2_000_000]
NUM_POINTS = 60
SWEEPS_PER_FRAME = 64
DURATION_S = 5.0


def make_config() -> a121.SessionConfig:
    return a121.SessionConfig(
        a121.SensorConfig(
            start_point=20,
            num_points=NUM_POINTS,
            step_length=4,
            profile=a121.Profile.PROFILE_3,
            hwaas=8,
            sweeps_per_frame=SWEEPS_PER_FRAME,
            sweep_rate=None,
            frame_rate=None,
            inter_frame_idle_state=a121.IdleState.READY,
        )
    )


def bench(baud: int) -> dict:
    client = a121.Client.open(serial_port=find_port(), override_baudrate=baud)
    try:
        client.setup_session(make_config())
        client.start_session()
        client.get_next()  # discard first frame (includes startup)
        n = delayed = saturated = 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < DURATION_S:
            result = client.get_next()
            n += 1
            delayed += bool(result.frame_delayed)
            saturated += bool(result.data_saturated)
        elapsed = time.perf_counter() - t0
        client.stop_session()
    finally:
        client.close()
    bytes_per_frame = SWEEPS_PER_FRAME * NUM_POINTS * 4
    return {
        "baud": baud,
        "fps": n / elapsed,
        "sweeps_per_s": n * SWEEPS_PER_FRAME / elapsed,
        "kB_per_s": n * bytes_per_frame / elapsed / 1000,
        "delayed": delayed,
        "saturated": saturated,
    }


if __name__ == "__main__":
    bauds = [int(b) for b in sys.argv[1:]] or BAUDS
    print(f"{NUM_POINTS} range points x {SWEEPS_PER_FRAME} sweeps/frame, free-running, {DURATION_S}s each")
    print(f"{'baud':>9} {'frames/s':>9} {'sweeps/s':>9} {'kB/s':>8} {'delayed':>8} {'satur.':>7}")
    for baud in bauds:
        try:
            r = bench(baud)
            print(f"{r['baud']:>9} {r['fps']:>9.1f} {r['sweeps_per_s']:>9.0f} {r['kB_per_s']:>8.1f} {r['delayed']:>8} {r['saturated']:>7}")
        except Exception as e:
            print(f"{baud:>9}  FAILED: {type(e).__name__}: {e}")
        time.sleep(1.5)
