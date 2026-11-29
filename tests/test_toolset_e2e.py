"""Planner + executor against a mock Claude API: computer_toolset_20260801 path, the legacy tool path,
and the frontend's FixAction/markov action dicts. No screen, no network, no key.
Run from the repo root: python -m pytest -q tests/test_toolset_e2e.py"""
import json, os, sys, platform, importlib
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _stubs; _stubs.install()            # pyautogui/screeninfo/... stand-ins (hardware-free)
sys.path.insert(0, os.path.dirname(HERE))
platform.system = lambda: "Windows"

import anthropic
if int(anthropic.__version__.split('.')[0]) >= 2:
    import httpx2 as httpx      # anthropic >= 2 ships on httpx2
else:
    import httpx
from PIL import Image
import computer_use_demo.tools.computer as comp
comp.ImageGrab.grab = lambda bbox=None, **k: Image.new("RGB", (1920, 1080), (200, 200, 200))
import pyautogui
pyautogui.position.return_value = (50, 50)
from computer_use_demo.gui_agent.planner import anthropic_agent as aa
from computer_use_demo.executor.anthropic_executor import AnthropicExecutor, TOOLSET_HALT_TEXT
from anthropic.types.beta import BetaToolUseBlock

def msg(content, stop="tool_use"):
    return {"id": "msg", "type": "message", "role": "assistant", "model": "m", "content": content,
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5}}

R1 = msg([{"type": "thinking", "thinking": "plan", "signature": "sig1"},
          {"type": "text", "text": "Clicking"},
          {"type": "tool_use", "id": "t1", "name": "left_click", "toolset_name": "computer", "input": {"coordinate": [640, 400], "text": "shift"}},
          {"type": "tool_use", "id": "t2", "name": "type", "toolset_name": "computer", "input": {"text": "hello"}},
          {"type": "tool_use", "id": "t3", "name": "key", "toolset_name": "computer", "input": {"text": "Tab", "repeat": 3}}])
R2 = msg([{"type": "tool_use", "id": "t4", "name": "zoom", "toolset_name": "computer", "input": {"region": [0, 0, 10, 10]}},
          {"type": "tool_use", "id": "t5", "name": "left_click", "toolset_name": "computer", "input": {"coordinate": [1, 1]}}])
R3 = msg([{"type": "text", "text": "done"}], stop="end_turn")


class FakeAPI:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
    def handler(self, req):
        self.requests.append({"body": json.loads(req.content), "headers": dict(req.headers)})
        return httpx.Response(200, json=self.replies.pop(0))


def make_actor(api, model=None, monkeypatch=None):
    if model:
        monkeypatch.setenv("SHOWUI_PLANNER_MODEL", model)
    else:
        monkeypatch.delenv("SHOWUI_PLANNER_MODEL", raising=False)
    orig = anthropic.Anthropic
    monkeypatch.setattr(aa, "Anthropic", lambda api_key=None, **k: orig(api_key="sk-test", http_client=httpx.Client(transport=httpx.MockTransport(api.handler))))
    return aa.AnthropicActor(model="x", provider="anthropic", system_prompt_suffix="", api_key="sk-test",
                             api_response_callback=lambda r: None, max_tokens=4096, only_n_most_recent_images=1, selected_screen=0)


def run_turn(actor, executor, messages):
    resp = actor(messages=messages)
    results = None
    for _, results in executor(resp, messages):
        pass
    if results:
        messages.append({"role": "user", "content": results})
    return results


def test_toolset_request_batch_dispatch_and_echo(monkeypatch):
    api = FakeAPI([R1, R2, R3])
    actor = make_actor(api, monkeypatch=monkeypatch)
    shown = []
    ex = AnthropicExecutor(output_callback=lambda m, **k: shown.append(m), tool_output_callback=lambda *a: None)
    pyautogui.reset_mock(); pyautogui.position.return_value = (50, 50)
    messages = [{"role": "user", "content": [{"type": "text", "text": "do it"}]}]

    res1 = run_turn(actor, ex, messages)
    req1 = api.requests[0]
    b = req1["body"]
    assert b["model"] == "claude-sonnet-5-5"
    assert b["tools"][0] == {"type": "computer_toolset_20260801", "configs": {"zoom": {"enabled": False}}}
    assert b["thinking"] == {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
    assert "budget_tokens" not in json.dumps(b["thinking"])
    assert "computer-use" not in req1["headers"].get("anthropic-beta", "")
    assert "thinking-binding-controls-2026-08-01" in req1["headers"].get("anthropic-beta", "")
    assert req1["headers"]["anthropic-version"] == "2026-10-21"

    # three blocks answered in order, each echoing toolset_name; last one carries a screenshot
    assert [r["tool_use_id"] for r in res1] == ["t1", "t2", "t3"]
    assert all(r["toolset_name"] == "computer" and not r["is_error"] for r in res1)
    assert any(c.get("type") == "image" for c in res1[-1]["content"])
    calls = [c[0] for c in pyautogui.method_calls]
    assert ("keyDown", ("shift",)) in [(c[0], c[1]) for c in pyautogui.method_calls]
    assert [c for c in pyautogui.method_calls if c[0] == "keyDown" and c[1] == ("tab",)].__len__() == 3
    assert "typewrite" in calls and "click" in calls

    # chat / tool-use logs keep the legacy shape
    tool_blocks = [m for m in shown if isinstance(m, BetaToolUseBlock)]
    assert tool_blocks[0].name == "computer" and tool_blocks[0].input["action"] == "left_click"

    # second turn: a failing member halts the rest of the batch
    res2 = run_turn(actor, ex, messages)
    assert res2[0]["is_error"] and "zoom" in json.dumps(res2[0]["content"])
    assert res2[1]["is_error"] and res2[1]["content"] == TOOLSET_HALT_TEXT
    assert all(r["toolset_name"] == "computer" for r in res2)

    # the history sent back keeps the thinking signature and the toolset_name on the tool_use blocks
    req2 = api.requests[1]["body"]["messages"]
    assistant = req2[1]["content"]
    assert assistant[0]["type"] == "thinking" and assistant[0]["signature"] == "sig1"
    assert [c.get("toolset_name") for c in assistant if c["type"] == "tool_use"] == ["computer"] * 3
    assert all(r["toolset_name"] == "computer" for r in req2[2]["content"])

    run_turn(actor, ex, messages)          # end_turn, no tool results
    assert len(api.requests) == 3


@pytest.mark.parametrize("model,tool,beta", [("claude-sonnet-4-6", "computer_20251124", "computer-use-2025-11-24"),
                                             ("claude-sonnet-4-5-20250929", "computer_20250124", "computer-use-2025-01-24")])
def test_legacy_models_keep_the_legacy_tool(monkeypatch, model, tool, beta):
    api = FakeAPI([R3])
    actor = make_actor(api, model=model, monkeypatch=monkeypatch)
    actor(messages=[{"role": "user", "content": [{"type": "text", "text": "x"}]}])
    req = api.requests[0]
    t = req["body"]["tools"][0]
    assert t["type"] == tool and t["name"] == "computer" and "display_width_px" in t
    assert beta in req["headers"]["anthropic-beta"]
    assert req["body"]["thinking"] == {"type": "enabled", "budget_tokens": 1024}


def test_frontend_action_dicts_behave_as_before():
    """FixAction / markov steps from the Manuel frontend call ComputerTool with {"action": ...}: unchanged."""
    import asyncio
    ct = comp.ComputerTool(selected_screen=0); ct.to_params()
    pyautogui.reset_mock(); pyautogui.position.return_value = (50, 50)
    r = asyncio.run(ct(action="left_click_drag", start_coordinate=[0, 0], coordinate=[100, 100]))
    assert "Dragged mouse from" in r.output                      # legacy: drag from the current position
    assert [c[0] for c in pyautogui.method_calls if c[0] in ("dragTo", "mouseDown")] == ["dragTo"]
    r = asyncio.run(ct(action="left_click", coordinate=[10, 10]))
    assert r.output == "Performed left_click"
    with pytest.raises(comp.ToolError):                          # legacy still refuses text on a click
        asyncio.run(ct(action="left_click", coordinate=[10, 10], text="shift"))
    # the toolset drag presses at start_coordinate
    pyautogui.reset_mock(); pyautogui.position.return_value = (50, 50)
    asyncio.run(ct(action="left_click_drag", start_coordinate=[0, 0], coordinate=[100, 100], _toolset=True))
    assert [c[0] for c in pyautogui.method_calls if c[0] in ("dragTo", "mouseDown", "mouseUp")] == ["mouseDown", "mouseUp"]


# ---------------------------------------------------------------- frontend FixAction compat (legacy path)
def _mouse_calls():
    return [(c[0], c[1]) for c in pyautogui.method_calls if c[0] in ("dragTo", "moveTo", "mouseDown", "mouseUp", "click")]


def _fresh_tool():
    ct = comp.ComputerTool(selected_screen=0); ct.to_params()
    pyautogui.reset_mock(); pyautogui.position.return_value = (50, 50)
    return ct


@pytest.mark.parametrize("start", [None, [0, 0], [0.0, 0.0], ["0", "0"], [], "junk"])
def test_legacy_drag_without_a_real_start_still_drags_from_the_cursor(monkeypatch, start):
    """The frontend sends [0, 0] for an empty start field: keep the old 'drag from the cursor'."""
    import asyncio
    monkeypatch.delenv("SHOWUI_DRAG_HONOR_START", raising=False)
    ct = _fresh_tool()
    r = asyncio.run(ct(action="left_click_drag", start_coordinate=start, coordinate=[100, 100]))
    assert "Dragged mouse from (50, 50)" in r.output
    assert [n for n, _ in _mouse_calls()] == ["dragTo"]


@pytest.mark.parametrize("start", [[300, 200], [300.0, 200.0], [0, 200]])
def test_legacy_drag_with_a_real_start_presses_there_first(monkeypatch, start):
    import asyncio
    monkeypatch.delenv("SHOWUI_DRAG_HONOR_START", raising=False)
    ct = _fresh_tool()
    sx, sy = ct.scale_coordinates(comp.ScalingSource.API, start[0], start[1])
    ex, ey = ct.scale_coordinates(comp.ScalingSource.API, 100, 100)
    asyncio.run(ct(action="left_click_drag", start_coordinate=start, coordinate=[100, 100]))
    assert _mouse_calls() == [("moveTo", (sx + ct.offset_x, sy + ct.offset_y)), ("mouseDown", ()),
                              ("moveTo", (ex + ct.offset_x, ey + ct.offset_y)), ("mouseUp", ())]


def test_legacy_drag_start_can_be_switched_off(monkeypatch):
    """SHOWUI_DRAG_HONOR_START=0: back to 'always from the cursor' without a rebuild."""
    import asyncio
    monkeypatch.setenv("SHOWUI_DRAG_HONOR_START", "0")
    ct = _fresh_tool()
    r = asyncio.run(ct(action="left_click_drag", start_coordinate=[300, 200], coordinate=[100, 100]))
    assert "Dragged mouse from (50, 50)" in r.output and [n for n, _ in _mouse_calls()] == ["dragTo"]


def test_legacy_triple_click():
    """Was ToolError('Invalid action: triple_click') on the legacy path."""
    import asyncio
    ct = _fresh_tool()
    x, y = ct.scale_coordinates(comp.ScalingSource.API, 10, 20)
    r = asyncio.run(ct(action="triple_click", coordinate=[10, 20]))
    assert r.output == "Performed triple_click"
    assert _mouse_calls() == [("moveTo", (x + ct.offset_x, y + ct.offset_y)), ("click", ())]
    assert [c for c in pyautogui.method_calls if c[0] == "click"][0][2] == {"clicks": 3}
    pyautogui.reset_mock()
    assert asyncio.run(ct(action="triple_click")).output == "Performed triple_click"   # at the cursor
    assert [c[2] for c in pyautogui.method_calls if c[0] == "click"] == [{"clicks": 3}]
    with pytest.raises(comp.ToolError):
        asyncio.run(ct(action="triple_click", coordinate=[10, 20], text="x"))


def test_fixaction_step_from_the_frontend(monkeypatch):
    """End to end through FixActionTool, the way a saved Manuel step reaches the PC (markovGenerator output)."""
    import asyncio
    from computer_use_demo.tools import fix_action
    async def no_sleep(*_a, **_k):
        return None
    monkeypatch.setattr(fix_action.asyncio, "sleep", no_sleep)
    monkeypatch.delenv("SHOWUI_DRAG_HONOR_START", raising=False)
    tool = fix_action.FixActionTool(name="step", description="d", input_schema={"type": "object", "properties": {}},
                                    actions=[{"action": "mouse_move", "coordinate": [40, 40]},
                                             {"action": "left_click_drag", "start_coordinate": [0, 0], "coordinate": [100, 100]},
                                             {"action": "triple_click", "coordinate": [10, 20]}])
    tool.computer = _fresh_tool()
    r = asyncio.run(tool())
    assert "Dragged mouse from" in r.output and "Performed triple_click" in r.output
    assert [n for n, _ in _mouse_calls()] == ["moveTo", "dragTo", "moveTo", "click"]
