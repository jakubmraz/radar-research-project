"""Signal processing from raw IQ frames (sweeps x range points, complex) to Doppler views."""
import numpy as np

from radar.config import WAVELENGTH_M


def remove_static(frame: np.ndarray) -> np.ndarray:
    """Subtract the per-range-bin mean over slow time (removes stationary clutter)."""
    return frame - frame.mean(axis=0, keepdims=True)


def range_doppler_power(frame: np.ndarray) -> np.ndarray:
    """Range-Doppler power map, shape (sweeps, range points), Doppler axis centred (fftshift)."""
    x = remove_static(frame) * np.hanning(frame.shape[0])[:, None]
    spec = np.fft.fftshift(np.fft.fft(x, axis=0), axes=0)
    return np.abs(spec) ** 2


def doppler_axis_mps(num_sweeps: int, sweep_rate: float) -> np.ndarray:
    freq = np.fft.fftshift(np.fft.fftfreq(num_sweeps, 1.0 / sweep_rate))
    return freq * WAVELENGTH_M / 2


def range_profile_db(frame: np.ndarray) -> np.ndarray:
    """Mean magnitude over slow time after static removal, per range point, in dB."""
    return 20 * np.log10(np.abs(remove_static(frame)).mean(axis=0) + 1e-9)


def doppler_profile_db(power: np.ndarray) -> np.ndarray:
    """Range-integrated Doppler spectrum in dB: one spectrogram column per frame."""
    return 10 * np.log10(power.sum(axis=1) + 1e-9)


def to_db(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(power + 1e-9)
