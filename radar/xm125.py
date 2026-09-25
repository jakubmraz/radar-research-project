"""Connection helper for the SparkFun XM125 running the Acconeer exploration server.

The board's UART only answers when RTS is asserted and DTR is low. pyserial raises DTR on
open by default, so exptool's ExploreSerialLink never gets a reply; we override its connect().
"""
import glob
import platform
import time

import serial
from acconeer.exptool import a121
from acconeer.exptool._core.communication.links import serial_link

# Measured on this board: 115200 -> 0.7 fps, 1.5M -> ~9.6 fps of 64x60 frames. 921600 never
# answers after the switch and 2M corrupts frame headers, so 1.5M was the practical maximum.
# From 2026-11-10 (after a macOS 27 update and a different USB port) 1.5M times out every time
# and 1.2M corrupted a reply once, while 1M worked every time, so 1M is the default for now.
BAUDRATE = 1_000_000


_open_links: list = []


def _connect(self):
    self._ser = serial.Serial(
        timeout=self._SERIAL_PACKET_TIMEOUT,
        write_timeout=self._SERIAL_WRITE_TIMEOUT,
        exclusive=True,
    )
    self._ser.baudrate = self._baudrate
    self._ser.port = self._port
    self._ser.rtscts = False
    self._ser.dtr = False
    self._ser.rts = True
    self._ser.open()
    _open_links.append(self)
    self._buf = bytearray()

    if platform.system().lower() == "windows":
        self._ser.set_buffer_size(rx_size=10**6, tx_size=10**6)

    self.send_break()


serial_link.ExploreSerialLink.connect = _connect

_base_baudrate = serial_link.SerialLink.baudrate


def _set_baudrate(self, new_baudrate):
    """Switch baud rate, then drop the stray byte the chip emits when it re-initialises its UART.

    Left in place, that byte prefixes the next message and breaks JSON parsing (UnicodeDecodeError).
    """
    _base_baudrate.fset(self, new_baudrate)
    time.sleep(0.05)
    self._ser.reset_input_buffer()
    self._buf.clear()


serial_link.ExploreSerialLink.baudrate = property(_base_baudrate.fget, _set_baudrate)


def find_port() -> str:
    ports = sorted(glob.glob("/dev/cu.usbserial-*"))
    if not ports:
        raise RuntimeError("No /dev/cu.usbserial-* device found; is the XM125 plugged in?")
    return ports[0]


def _release_leaked_ports() -> None:
    while _open_links:
        ser = _open_links.pop()._ser
        if ser is not None and ser.is_open:
            ser.close()


def open_client(port: str | None = None, attempts: int = 3) -> a121.Client:
    """Connect, retrying on the board's intermittent startup corruption.

    If decoding fails inside Client.open, exptool never returns a client and leaves the port locked.
    """
    for attempt in range(1, attempts + 1):
        _open_links.clear()
        try:
            return a121.Client.open(serial_port=port or find_port(), override_baudrate=BAUDRATE)
        except Exception:
            _release_leaked_ports()
            if attempt == attempts:
                raise
            time.sleep(1.0)
