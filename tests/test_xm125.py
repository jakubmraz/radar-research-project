from types import SimpleNamespace

import pytest

from radar import xm125


def fake_link():
    ser = SimpleNamespace(is_open=True)
    ser.close = lambda: setattr(ser, "is_open", False)
    return SimpleNamespace(_ser=ser)


def test_failed_open_releases_port_and_retries(monkeypatch):
    links, calls = [], []

    def flaky_open(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            link = fake_link()
            links.append(link)
            xm125._open_links.append(link)
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
        return "client"

    monkeypatch.setattr(xm125.a121.Client, "open", flaky_open)
    monkeypatch.setattr(xm125.time, "sleep", lambda s: None)
    assert xm125.open_client("/dev/x") == "client"
    assert len(calls) == 2
    assert links[0]._ser.is_open is False


def test_gives_up_after_all_attempts(monkeypatch):
    def always_fails(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(xm125.a121.Client, "open", always_fails)
    monkeypatch.setattr(xm125.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError):
        xm125.open_client("/dev/x", attempts=2)
