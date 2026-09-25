"""Stream for a fixed time and report link health, for comparing cables, ports or hubs.

    uv run python -m scripts.soak_test --label long-cable-dongle --minutes 10

Stream errors are counted and the stream restarted, so one error doesn't end the comparison.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from acconeer.exptool import a121

from radar.config import PRESETS
from radar.xm125 import find_port, open_client


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True)
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--preset", choices=PRESETS, default="body")
    args = p.parse_args()

    setup = PRESETS[args.preset]
    print(setup.summary())
    port = find_port()
    print(f"port {port}", flush=True)

    t_start = time.perf_counter()
    t_end = t_start + args.minutes * 60
    t_wall, delayed, saturated, errors, restarts = [], 0, 0, [], 0
    next_report = t_start + 60

    while time.perf_counter() < t_end:
        client = None
        try:
            client = open_client(port, attempts=1)  # count every failure rather than retrying silently
            client.setup_session(a121.SessionConfig(setup.sensor_config()))
            client.start_session()
            while time.perf_counter() < t_end:
                r = client.get_next()
                now = time.perf_counter()
                t_wall.append(now)
                delayed += bool(r.frame_delayed)
                saturated += bool(r.data_saturated)
                if now >= next_report:
                    print(f"{(now - t_start) / 60:4.1f} min  frames {len(t_wall)}  errors {len(errors)}", flush=True)
                    next_report += 60
            client.stop_session()
        except Exception as e:
            errors.append({"t_s": round(time.perf_counter() - t_start, 1), "type": type(e).__name__, "msg": str(e)[:120]})
            print(f"ERROR at {errors[-1]['t_s']} s: {errors[-1]['type']}: {errors[-1]['msg']}", flush=True)
            restarts += 1
            time.sleep(1.0)
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    dt = np.diff(t_wall) * 1000
    result = {
        "label": args.label,
        "port": port,
        "preset": args.preset,
        "minutes": args.minutes,
        "frames": len(t_wall),
        "frames_per_s": round(len(t_wall) / (time.perf_counter() - t_start), 2),
        "interval_ms_median": round(float(np.median(dt)), 1),
        "interval_ms_p99": round(float(np.percentile(dt, 99)), 1),
        "interval_ms_max": round(float(dt.max()), 1),
        "intervals_over_100ms": int((dt > 100).sum()),
        "delayed": delayed,
        "saturated": saturated,
        "errors": errors,
        "restarts": restarts,
    }
    path = Path(f"data/soak/{datetime.now():%Y%m%d_%H%M%S}_{args.label}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"saved to {path}")


if __name__ == "__main__":
    main()
