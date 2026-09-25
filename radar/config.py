"""Radar setup description with derived limits, based on the measured XM125 link behaviour.

See docs/findings/001-xm125-streaming-throughput.md for where the constants come from.
"""
from dataclasses import dataclass

from acconeer.exptool import a121
from acconeer.exptool.a121.algo._utils import ENVELOPE_FWHM_M

BASE_STEP_M = 0.0025  # one A121 range step
WAVELENGTH_M = 0.005  # ~60.5 GHz carrier, rounded
BYTES_PER_SAMPLE = 4  # int16 I + int16 Q
FRAME_HEADER_BYTES = 250  # approximate JSON header per frame
LINK_BYTES_PER_S = 147_000  # measured effective rate at 1.5 Mbaud
DMA_LIMIT_BYTES = 8192  # frames above this stall the sensor ~55 ms
SENSOR_BUFFER_SAMPLES = 4095  # hard limit: points x sweeps per frame
FRAME_GAP_S = 0.003  # measured inter-frame gap when the DMA rule is respected
FRAME_STALL_S = 0.055  # measured gap for frames over the DMA limit (observed 46-62 ms)


@dataclass(frozen=True)
class RadarSetup:
    start_m: float
    length_m: float
    step_length: int
    sweeps_per_frame: int
    sweep_rate: float
    profile: int = 3
    hwaas: int = 8

    @property
    def start_point(self) -> int:
        return round(self.start_m / BASE_STEP_M)

    @property
    def step_m(self) -> float:
        return self.step_length * BASE_STEP_M

    @property
    def num_points(self) -> int:
        return round(self.length_m / self.step_m) + 1

    @property
    def samples_per_frame(self) -> int:
        return self.num_points * self.sweeps_per_frame

    @property
    def payload_bytes(self) -> int:
        return self.samples_per_frame * BYTES_PER_SAMPLE

    @property
    def burst_s(self) -> float:
        return self.sweeps_per_frame / self.sweep_rate

    @property
    def transfer_s(self) -> float:
        return (self.payload_bytes + FRAME_HEADER_BYTES) / LINK_BYTES_PER_S

    @property
    def est_frame_interval_s(self) -> float:
        if self.payload_bytes > DMA_LIMIT_BYTES:
            return self.burst_s + FRAME_STALL_S
        return max(self.burst_s, self.transfer_s) + FRAME_GAP_S

    @property
    def est_duty_cycle(self) -> float:
        return self.burst_s / self.est_frame_interval_s

    @property
    def max_velocity_mps(self) -> float:
        return WAVELENGTH_M * self.sweep_rate / 4

    @property
    def velocity_resolution_mps(self) -> float:
        return WAVELENGTH_M / (2 * self.burst_s)

    @property
    def fwhm_m(self) -> float:
        return ENVELOPE_FWHM_M[a121.Profile(self.profile)]

    @property
    def end_m(self) -> float:
        return (self.start_point + (self.num_points - 1) * self.step_length) * BASE_STEP_M

    @property
    def prf(self) -> a121.PRF:
        """Highest pulse repetition frequency whose maximum measurable distance covers the window.

        19.5 MHz (the SDK default) only reaches 3.1 m; longer windows need a lower PRF."""
        ok = [p for p in a121.PRF if p.mmd >= self.end_m]
        if not ok:
            raise ValueError(f"no PRF reaches {self.end_m:.1f} m")
        return max(ok, key=lambda p: p.frequency)

    def range_axis_m(self):
        import numpy as np

        return self.start_point * BASE_STEP_M + np.arange(self.num_points) * self.step_m

    def sensor_config(self) -> a121.SensorConfig:
        return a121.SensorConfig(
            start_point=self.start_point,
            num_points=self.num_points,
            step_length=self.step_length,
            profile=a121.Profile(self.profile),
            hwaas=self.hwaas,
            sweeps_per_frame=self.sweeps_per_frame,
            sweep_rate=self.sweep_rate,
            prf=self.prf,
            frame_rate=None,
            inter_frame_idle_state=a121.IdleState.READY,
        )

    def warnings(self) -> list[str]:
        out = []
        if self.samples_per_frame > SENSOR_BUFFER_SAMPLES:
            out.append(f"frame has {self.samples_per_frame} samples; sensor buffer max is {SENSOR_BUFFER_SAMPLES}")
        elif self.payload_bytes > DMA_LIMIT_BYTES:
            out.append(
                f"payload {self.payload_bytes} B exceeds {DMA_LIMIT_BYTES} B: expect ~55 ms stall per frame"
            )
        if self.step_m > self.fwhm_m / 2:
            out.append(f"step {self.step_m*100:.1f} cm is coarse for a {self.fwhm_m*100:.0f} cm pulse (aim for <= FWHM/2)")
        elif self.step_m < self.fwhm_m / 4:
            out.append(f"step {self.step_m*100:.1f} cm oversamples a {self.fwhm_m*100:.0f} cm pulse; spending link budget for little gain")
        if self.est_duty_cycle < 0.85:
            out.append(f"estimated duty cycle only {self.est_duty_cycle*100:.0f}%")
        return out

    def summary(self) -> str:
        r = self.range_axis_m()
        lines = [
            f"range        {r[0]:.2f}-{r[-1]:.2f} m, {self.num_points} points, step {self.step_m*100:.1f} cm "
            f"(profile {self.profile} pulse ~{self.fwhm_m*100:.0f} cm)",
            f"frame        {self.num_points} pts x {self.sweeps_per_frame} sweeps = {self.samples_per_frame} samples, "
            f"{self.payload_bytes} B",
            f"sweep rate   {self.sweep_rate:.0f} Hz, burst {self.burst_s*1000:.0f} ms, "
            f"~{self.est_frame_interval_s*1000:.0f} ms/frame, est. duty {self.est_duty_cycle*100:.0f}%",
            f"prf          {self.prf.frequency / 1e6:.1f} MHz (reaches {self.prf.mmd:.1f} m)",
            f"doppler      +/-{self.max_velocity_mps:.2f} m/s unambiguous, resolution {self.velocity_resolution_mps*100:.1f} cm/s",
        ]
        lines += [f"WARNING      {w}" for w in self.warnings()]
        return "\n".join(lines)


PRESETS = {
    "body": RadarSetup(start_m=0.6, length_m=1.5, step_length=24, sweeps_per_frame=78, sweep_rate=1400, profile=3),
    # Range probe: longest pulse over 1-7 m; same sweeps and sweep rate as "body", so the velocity axis matches.
    "far7": RadarSetup(start_m=1.0, length_m=6.0, step_length=96, sweeps_per_frame=78, sweep_rate=1400, profile=5),
    "hand": RadarSetup(start_m=0.15, length_m=0.5, step_length=12, sweeps_per_frame=112, sweep_rate=2000, profile=2),
}
