from types import SimpleNamespace

from radar.config import PRESETS
from scripts import live_view


class FakeClient:
    """Yields `frames` results, then raises, or asks the reader to stop if there is no `error`."""

    def __init__(self, reader_box, frames, error=None):
        self.reader_box, self.frames, self.error = reader_box, frames, error

    def setup_session(self, config):
        pass

    def start_session(self):
        pass

    def stop_session(self):
        pass

    def close(self):
        pass

    def get_next(self):
        if self.frames == 0:
            if self.error:
                raise self.error
            self.reader_box["reader"].stop_event.set()
        self.frames = max(self.frames - 1, 0)
        return SimpleNamespace(frame="frame", frame_delayed=False, data_saturated=False)


def run_reader(monkeypatch, clients, restart):
    box = {}
    opened = []

    def fake_open(port):
        opened.append(port)
        return FakeClient(box, **clients[len(opened) - 1])

    monkeypatch.setattr(live_view, "open_client", fake_open)
    monkeypatch.setattr(live_view.time, "sleep", lambda s: None)
    reader = live_view.Reader(PRESETS["body"], "/dev/x", restart=restart)
    box["reader"] = reader
    reader.run()
    return reader, opened


def test_restarts_after_a_mid_run_stream_error(monkeypatch):
    reader, opened = run_reader(
        monkeypatch,
        [{"frames": 2, "error": RuntimeError("Cannot decode header")}, {"frames": 3}],
        restart=True,
    )
    assert reader.error is None
    assert reader.restarts == 1
    assert len(opened) == 2
    assert len(reader.frames) == 6  # 2 + 3, plus the one returned as the stop is requested


def test_mid_run_error_ends_the_stream_without_restart(monkeypatch):
    error = RuntimeError("Cannot decode header")
    reader, opened = run_reader(monkeypatch, [{"frames": 2, "error": error}], restart=False)
    assert reader.error is error
    assert reader.restarts == 0
    assert len(opened) == 1


def test_gives_up_when_restarted_stream_never_delivers_a_frame(monkeypatch):
    error = RuntimeError("no frames")
    reader, opened = run_reader(monkeypatch, [{"frames": 0, "error": error}, {"frames": 0, "error": error}], restart=True)
    assert reader.error is error
    assert len(opened) == 2
