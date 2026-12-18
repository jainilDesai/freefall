"""Live: the offline checker never answers check, and a wrong app name lists the apps."""

import asyncio
import sys

import pytest

from freefall.config import Config
from freefall.decide.local import LocalDecider
from freefall.live import agent as live_agent
from freefall.live.agent import LiveAgent
from freefall.live.fake import FakeLiveBackend
from freefall.server.session import Session
from freefall.types import Frame


def test_offline_checker_does_not_answer_check():
    session = Session(Config(provider="fake:scripted", decider="local"))
    session.ring.push(Frame(b"x", 16, 16, 1.0))
    agent = LiveAgent(session, FakeLiveBackend(), None, LocalDecider())
    result = asyncio.run(agent.tool_check("Is the user logged in?"))
    session.tasks.close()
    assert not result["ok"] and "answer" not in result


@pytest.mark.skipif(sys.platform != "darwin", reason="lists macOS apps")
def test_app_names_lists_mac_apps():
    names = live_agent.app_names()
    assert "Safari" in names and all(not n.endswith(".app") for n in names)


def test_open_not_found_lists_the_apps(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import AsyncMock

    monkeypatch.setattr(live_agent, "app_names", lambda: ["Google Chrome", "cmux"])

    async def run():
        s = Session(Config(provider="fake:scripted", decider="fake"))
        s.emit = AsyncMock()
        s.live_act = AsyncMock(return_value=['open "Simox" (error: open_not_found)'])
        s.live_turn = lambda: nullcontext(True)
        agent = LiveAgent(s, FakeLiveBackend(), None, None)
        out = await agent.tool_act(['open "Simox"'])
        s.tasks.close()
        return out

    out = asyncio.run(run())
    assert not out["ok"] and out["error"].endswith("Apps on this Mac: Google Chrome, cmux")


def test_open_not_found_lists_no_apps_in_private_mode(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import AsyncMock

    monkeypatch.setattr(live_agent, "app_names", lambda: ["cmux"])

    async def run():
        s = Session(Config(provider="fake:scripted", decider="fake"))
        s.target_app = "Google Chrome"
        s.emit = AsyncMock()
        s.live_act = AsyncMock(return_value=['open "Simox" (error: open_not_found)'])
        s.live_turn = lambda: nullcontext(True)
        out = await LiveAgent(s, FakeLiveBackend(), None, None).tool_act(['open "Simox"'])
        s.tasks.close()
        return out

    assert "Apps on this Mac" not in asyncio.run(run())["error"]
