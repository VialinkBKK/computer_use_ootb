"""RpaController journal semantics (no Gradio, no screen). Run from the repo root: python -m pytest tests/test_rpa_api.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import importlib
import os
import sys
import threading
import time

import pytest


@pytest.fixture
def rpa(tmp_path, monkeypatch):
    monkeypatch.setenv("RPA_JOURNAL_PATH", str(tmp_path / "j.sqlite"))
    monkeypatch.setenv("RPA_RUN_LEASE_S", "2")
    import computer_use_demo.rpa_api as m
    importlib.reload(m)
    return m


def make(m, step_s=0.05, calls=None, dh="ffffffffffffffff"):
    calls = calls if calls is not None else []

    def run_step(task, keys):
        calls.append(task["user_message"])
        time.sleep(step_s)
        return [[task["user_message"], None], [None, '{"v": 1}']], "[]"
    return m.RpaController(run_step_fn=run_step, dhash_fn=lambda: dh), calls


def wait_done(c, run, key):
    return c.get(run, key, wait=10)


def test_step_runs_once_and_result_is_kept(rpa):
    c, calls = make(rpa)
    fence, steps = c.attach("R1", "w1", {"anthropic": "k"})
    assert steps == {}
    assert c.submit("R1", "1", fence, {"user_message": "a"}) == "QUEUED"
    out = wait_done(c, "R1", "1")
    assert out["status"] == "DONE" and out["result"][-1][1] == '{"v": 1}'
    # a new worker re-attaches: sees the step as DONE, re-submitting does not run it again
    fence2, steps2 = c.attach("R1", "w2", {"anthropic": "k"})
    assert fence2 == fence + 1 and steps2 == {"1": "DONE"}
    assert c.submit("R1", "1", fence2, {"user_message": "a"}) == "DONE"
    assert calls == ["a"]


def test_stale_fence_is_rejected(rpa):
    c, _ = make(rpa)
    f1, _ = c.attach("R1", "w1", {"anthropic": "k"})
    f2, _ = c.attach("R1", "w2", {"anthropic": "k"})
    with pytest.raises(rpa.FenceError):
        c.submit("R1", "2", f1, {"user_message": "b"})
    assert c.submit("R1", "2", f2, {"user_message": "b"}) == "QUEUED"


def test_other_run_waits_until_first_is_released_or_idle(rpa):
    c, _ = make(rpa)
    fa, _ = c.attach("A", "w", {"anthropic": "k"})
    with pytest.raises(rpa.BusyError):
        c.attach("B", "w", {"anthropic": "k"})
    c.release("A", fa)
    c.attach("B", "w", {"anthropic": "k"})          # released -> free
    with pytest.raises(rpa.BusyError):
        c.attach("A", "w", {"anthropic": "k"})
    time.sleep(2.2)                                  # lease expired (worker vanished, nothing running)
    c.attach("A", "w", {"anthropic": "k"})


def test_running_step_becomes_interrupted_after_restart(rpa, tmp_path):
    c, _ = make(rpa, step_s=5)
    f, _ = c.attach("R", "w", {"anthropic": "k"})
    c.submit("R", "1", f, {"user_message": "slow"})
    time.sleep(0.3)
    c2, _ = make(rpa)                                # same journal file, new process
    assert c2.get("R", "1")["status"] == "INTERRUPTED"


def test_keys_lost_on_restart_asks_for_attach(rpa):
    c, _ = make(rpa)
    f, _ = c.attach("R", "w", {"anthropic": "k"})
    c2, _ = make(rpa)
    with pytest.raises(rpa.NeedAttachError):
        c2.submit("R", "2", f, {"user_message": "x"})


def test_pre_detection_failure_skips_the_step(rpa):
    calls = []
    c, _ = make(rpa, calls=calls, dh="0000000000000000")
    f, _ = c.attach("R", "w", {"anthropic": "k"})
    cfg = {"type": "DhashImageErrorDetection", "correct_image_hashes": ["ffffffffffffffff"], "correct_threshold": 10}
    c.submit("R", "1", f, {"user_message": "a", "pre_error_detection": cfg})
    out = wait_done(c, "R", "1")
    assert out["status"] == "SKIPPED_PRE_ERROR" and "correct_threshold" in out["detect"]["pre"]["message"]
    assert calls == []


def test_detection_rules_match_manuel(rpa):
    ok = {"type": "DhashImageErrorDetection", "correct_image_hashes": ["ffffffffffffff00"], "correct_threshold": 10}
    assert rpa.evaluate_detection(ok, "ffffffffffffffff") == (True, "")
    wrong = {"type": "DhashImageErrorDetection", "wrong_image_hashes": ["ffffffffffffffff"]}
    assert rpa.evaluate_detection(wrong, "ffffffffffffffff")[0] is False
    assert rpa.evaluate_detection(None, "ff") == (True, "")


def test_mask_never_returns_the_key(rpa):
    k = "sk-ant-api03-" + "x" * 80 + "AB"
    assert k not in rpa.mask(k) and rpa.mask(k).endswith("(len 95)")


def test_journal_keeps_screenshots_only_for_recent_steps(rpa, monkeypatch):
    import base64, io
    from PIL import Image
    buf = io.BytesIO(); Image.new("RGB", (64, 40), (200, 10, 10)).save(buf, format="PNG")
    tag = '<img src="data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode() + '">'
    monkeypatch.setattr(rpa, "JOURNAL_IMAGE_STEPS", 2)
    c = rpa.RpaController(run_step_fn=lambda t, k: ([[t["user_message"], None], [None, tag]], "[]"), dhash_fn=lambda: "ff")
    f, _ = c.attach("R", "w", {"anthropic": "k"})
    for i in range(4):
        c.submit("R", str(i), f, {"user_message": str(i)}); c.get("R", str(i), wait=5)
    with_img = [k for k, r in c.j.q("SELECT key, result FROM steps WHERE run_id='R'") if "data:image/webp" in r]
    assert sorted(with_img) == ["2", "3"]                      # newest two keep their (WebP) screenshot
    c.release("R", f)
    assert not [1 for (r,) in c.j.q("SELECT result FROM steps") if "data:image" in r]


def test_rerun_of_a_released_run_starts_fresh(rpa):
    c, calls = make(rpa)
    f, _ = c.attach("R", "w1", {"anthropic": "k"})
    c.submit("R", "1", f, {"user_message": "a"}); c.get("R", "1", wait=5)
    c.release("R", f)                                   # run finished normally
    f2, steps = c.attach("R", "w2", {"anthropic": "k"})  # same id again (e.g. a rerun path that reuses the id)
    assert steps == {}
    c.submit("R", "1", f2, {"user_message": "a"}); c.get("R", "1", wait=5)
    assert calls == ["a", "a"]
