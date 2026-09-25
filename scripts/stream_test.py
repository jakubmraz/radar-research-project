import numpy as np
from acconeer.exptool import a121

from radar.xm125 import open_client

client = open_client()
print("server:", client.server_info)

config = a121.SessionConfig(
    a121.SensorConfig(
        start_point=20,
        num_points=60,
        step_length=4,
        profile=a121.Profile.PROFILE_3,
        hwaas=8,
        sweeps_per_frame=64,
        sweep_rate=1000,
        frame_rate=None,
        inter_frame_idle_state=a121.IdleState.READY,
    )
)
client.setup_session(config)
client.start_session()
for i in range(20):
    result = client.get_next()
    frame = result.frame
    if i % 5 == 0:
        print(f"frame {i}: shape={frame.shape} dtype={frame.dtype} |mean|={np.abs(frame).mean():.1f}")
client.stop_session()
client.close()
print("OK")
