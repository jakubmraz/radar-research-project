import csv
import time
from types import SimpleNamespace

import h5py
import numpy as np

from radar.config import PRESETS
from scripts.record import completed_clips, make_plan, record

SETUP = PRESETS["body"]
META = {"session": "t", "subject": "s00", "notes": "", "git_commit": "x", "preset": "body"}


class FakeClient:
    """Serves frames at a fixed rate; raises once after `fail_after` frames if set."""

    instances = 0

    def __init__(self, fail_after=None, frame_s=0.002):
        self.fail_after, self.frame_s, self.n = fail_after, frame_s, 0
        FakeClient.instances += 1

    def setup_session(self, config): pass
    def start_session(self): pass
    def stop_session(self): pass
    def close(self): pass

    def get_next(self):
        self.n += 1
        if self.fail_after is not None and self.n > self.fail_after:
            raise RuntimeError("Cannot decode header")
        time.sleep(self.frame_s)
        return SimpleNamespace(
            frame=np.ones((SETUP.sweeps_per_frame, SETUP.num_points), dtype=complex),
            tick=self.n, frame_delayed=False, data_saturated=False, temperature=25,
        )


def run(tmp_path, plan, open_fn):
    return record(plan, SETUP, tmp_path, META, clip_s=0.02, rest_s=0.0, open_fn=open_fn, announce=lambda t: None)


def test_plan_is_balanced_and_repeatable():
    plan = make_plan(["a", "b", "c"], 4, "seed")
    assert plan == make_plan(["a", "b", "c"], 4, "seed")
    for rep in range(1, 5):
        assert sorted(i["label"] for i in plan if i["rep"] == rep) == ["a", "b", "c"]
    assert [i["label"] for i in plan] != ["a", "b", "c"] * 4


def test_clip_contents_and_manifest(tmp_path):
    plan = make_plan(["a", "b"], 1, "s")
    assert run(tmp_path, plan, FakeClient) == 2
    with h5py.File(tmp_path / f"{plan[0]['clip_id']}.h5") as h:
        assert h["frames"].shape[1:] == (SETUP.sweeps_per_frame, SETUP.num_points)
        assert h["frames"].dtype == np.complex64
        assert h.attrs["label"] == plan[0]["label"]
        assert h.attrs["subject"] == "s00"
    with (tmp_path / "manifest.csv").open(newline="") as f:
        assert len(list(csv.DictReader(f))) == 2


def test_resume_skips_finished_clips(tmp_path):
    plan = make_plan(["a", "b"], 2, "s")
    assert run(tmp_path, plan[:2], FakeClient) == 2
    assert run(tmp_path, plan, FakeClient) == 2
    assert len(completed_clips(tmp_path / "manifest.csv")) == 4


def test_stream_error_discards_clip_and_redoes_it(tmp_path):
    plan = make_plan(["a", "b"], 1, "s")
    clients = iter([FakeClient(fail_after=3), FakeClient()])
    assert run(tmp_path, plan, lambda: next(clients)) == 2
    assert completed_clips(tmp_path / "manifest.csv") == {i["clip_id"] for i in plan}
    assert not list(tmp_path.glob("*.tmp"))


def test_test_plan_walks_marks_back_to_front_and_back():
    from scripts.record_test import make_test_plan

    plan = make_test_plan(["wave", "walk"], [1.1, 1.65, 0.85])
    wave = [i for i in plan if i["label"] == "wave"]
    assert [i["distance_m"] for i in wave] == [1.65, 1.1, 0.85, 0.85, 1.1, 1.65]
    assert "1.65 metres" in wave[0]["prompt"]
    assert all(i["distance_m"] == "" for i in plan if i["label"] == "walk")
    assert len({i["clip_id"] for i in plan}) == len(plan)
    assert [i["label"] for i in plan] == ["wave"] * 6 + ["walk"] * 6  # blocked, in the order given


def test_distance_saved_and_old_manifest_columns_kept(tmp_path):
    from scripts.record_test import make_test_plan

    plan = make_test_plan(["still"], [1.4])
    assert run(tmp_path, plan[:1], FakeClient) == 1
    with h5py.File(tmp_path / f"{plan[0]['clip_id']}.h5") as h:
        assert h.attrs["distance_m"] == 1.4
    rows = list(csv.DictReader((tmp_path / "manifest.csv").open(newline="")))
    assert rows[0]["distance_m"] == "1.4"
    # an older manifest without distance_m still gets aligned rows
    old = tmp_path / "old"
    old.mkdir()
    (old / "manifest.csv").write_text("clip_id,label,rep,subject,session,started_at,n_frames,duration_s,"
                                      "max_gap_ms,n_delayed,n_saturated,temperature,file\n")
    assert run(old, plan[1:], FakeClient) == 1
    rows = list(csv.reader((old / "manifest.csv").open(newline="")))
    assert len(rows[1]) == len(rows[0]) == 13
