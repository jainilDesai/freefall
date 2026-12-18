"""Live's `windows` tool: real app names and layout instead of guesses from video."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from freefall import open_windows
from freefall.config import Config
from freefall.live.agent import LIVE_PROMPT, TOOLS, LiveAgent
from freefall.live.base import LiveEvent
from freefall.live.fake import FakeLiveBackend
from freefall.server.session import Session

DISPLAY = [(0.0, 0.0, 2000.0, 1000.0)]


def win(owner, title="", x=0, w=1000, on=True, layer=0, h=1000, **extra):
    return {
        "kCGWindowOwnerName": owner,
        "kCGWindowName": title,
        "kCGWindowLayer": layer,
        "kCGWindowIsOnscreen": on,
        "kCGWindowBounds": {"X": x, "Y": 0, "Width": w, "Height": h},
        **extra,
    }


def test_rows_name_the_real_app_and_its_side():
    rows = open_windows.describe([win("Rex", "freefall", x=0), win("Ardia", "oempro", x=1000)], DISPLAY)
    assert rows == [
        {"app": "Rex", "title": "freefall", "state": "visible", "side": "left"},
        {"app": "Ardia", "title": "oempro", "state": "visible", "side": "right"},
    ]


def test_a_minimized_window_is_listed_as_not_visible():
    (row,) = open_windows.describe([win("Notes", "Groceries", on=False, w=500, h=500)], DISPLAY)
    assert row["state"] == open_windows.HIDDEN and "side" not in row


def test_system_ui_helpers_and_tiny_windows_are_left_out():
    raw = [
        win("Dock", w=2000, h=900),
        win("Ardia", layer=3),  # a panel above normal windows
        win("Raycast", on=False),  # hidden, untitled: a helper
        win("Ardia", "tooltip", w=40, h=20),
        win("Ghost", "x", kCGWindowAlpha=0),
    ]
    assert open_windows.describe(raw, DISPLAY) == []


def test_side_and_display_number():
    assert open_windows.side(0, 1900, 0, 2000) == "full width"
    assert open_windows.side(800, 400, 0, 2000) == "center"
    two = [(0.0, 0.0, 2000.0, 1000.0), (2000.0, 0.0, 1000.0, 1000.0)]
    (row,) = open_windows.describe([win("Rex", "a", x=2500, w=400)], two)
    assert row["display"] == 2 and row["side"] == "right"


def test_the_list_is_capped():
    raw = [win(f"App{i}", "t") for i in range(open_windows.MAX_WINDOWS + 5)]
    assert len(open_windows.describe(raw, DISPLAY)) == open_windows.MAX_WINDOWS


def test_other_platforms_say_it_is_mac_only(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert open_windows.list_windows() == {"ok": False, "error": "windows is only available on macOS"}


def test_live_offers_the_tool_and_says_when_to_use_it():
    assert "windows" in {t.name for t in TOOLS}
    assert "windows()" in LIVE_PROMPT and 'open "AppName"' in LIVE_PROMPT


def test_private_mode_never_lists_other_apps(monkeypatch):
    monkeypatch.setattr(open_windows, "list_windows", lambda: pytest.fail("listed windows in Private mode"))
    agent = LiveAgent(SimpleNamespace(target_app="Notes"), FakeLiveBackend(), None, None)
    assert asyncio.run(agent.tool_windows()) == {"ok": False, "error": "Private mode shares only one app"}


def test_shared_screen_returns_the_list(monkeypatch):
    monkeypatch.setattr(open_windows, "list_windows", lambda: {"ok": True, "frontmost": "Rex", "windows": []})
    agent = LiveAgent(SimpleNamespace(target_app=None), FakeLiveBackend(), None, None)
    assert asyncio.run(agent.tool_windows())["frontmost"] == "Rex"


def test_the_front_app_comes_from_the_on_screen_order(monkeypatch):
    """The full list is not front to back: it named Chrome while System Settings was in front."""
    chrome, settings, notes = win("Chrome", "a"), win("System Settings", "Sound"), win("Notes", "b", on=False)
    quartz = SimpleNamespace(
        kCGWindowListOptionAll=0,
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda o, _: [settings, chrome] if o & 1 else [chrome, notes, settings],
        CGGetActiveDisplayList=lambda *_: (0, [], 0),
    )
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    monkeypatch.setattr(sys, "platform", "darwin")
    out = open_windows.list_windows()
    assert out["frontmost"] == "System Settings"
    assert [r["app"] for r in out["windows"]] == ["System Settings", "Chrome", "Notes"]


def test_live_is_told_to_use_the_volume_keys():
    assert "press volumeup" in LIVE_PROMPT and "press mute" in LIVE_PROMPT


def run_act(monkeypatch, fronts, lines, status="{} (ok)", **session):
    """One act call against scripted front windows: the result, and how often they were read."""
    reads = []

    def front():
        reads.append(1)
        return fronts[min(len(reads), len(fronts)) - 1]

    monkeypatch.setattr(open_windows, "front_window", front)

    async def run():
        s = Session(Config(provider="fake:scripted", decider="fake"))
        s.local = False
        for k, v in session.items():
            setattr(s, k, v)
        s.live_act = AsyncMock(side_effect=lambda ls: [status.format(ls[0])])
        agent = LiveAgent(s, FakeLiveBackend(), None, None)
        await agent._tool(LiveEvent("tool_call", call_id="1", name="act", args={"lines": lines}))
        s.tasks.close()
        return agent.backend.results[0][1]

    return asyncio.run(run()), len(reads)


MUSIC, VIDEO = {"app": "Chrome", "title": "YouTube Music"}, {"app": "Chrome", "title": "YouTube"}


def test_an_act_result_names_the_window_left_in_front(monkeypatch):
    result, _ = run_act(monkeypatch, [MUSIC, MUSIC, VIDEO], ["press cmd+w"])
    assert result["ok"] and result["front_app"] == "Chrome"
    assert result["front_window"] == "YouTube" and result["window_changed"] is True


def test_an_act_that_changed_no_window_says_so(monkeypatch):
    monkeypatch.setattr("freefall.live.agent.WINDOW_WAIT_S", 0.15)
    result, reads = run_act(monkeypatch, [MUSIC], ["press cmd+w"])
    assert result["window_changed"] is False and reads > 2


def test_a_failed_act_also_names_the_window(monkeypatch):
    result, _ = run_act(monkeypatch, [MUSIC], ["press enter"], status="{} (error: no)")
    assert result["ok"] is False and result["front_window"] == "YouTube Music"


def test_volume_and_typing_do_not_wait_for_a_window(monkeypatch):
    _, reads = run_act(monkeypatch, [MUSIC], ["press volumeup", 'type "open x"'])
    assert reads == 2


def test_private_mode_never_reads_the_front_window(monkeypatch):
    result, reads = run_act(monkeypatch, [MUSIC], ["press enter"], target_app="com.example.app")
    assert reads == 0 and "front_window" not in result
