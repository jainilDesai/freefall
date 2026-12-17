"""Live: apps open with `open`, and the same lines never run twice in a row unasked."""

import asyncio
from contextlib import nullcontext
from unittest.mock import AsyncMock

import pytest

from freefall.config import Config
from freefall.live.agent import ALREADY_RAN, LiveAgent, spotlight_as_open
from freefall.live.base import LiveEvent
from freefall.live.fake import FakeLiveBackend
from freefall.server.session import Session

SPOTLIGHT = ("press cmd+space", "wait 500", 'type "chrome"', "press enter")


def test_a_spotlight_launch_becomes_open():
    assert spotlight_as_open(SPOTLIGHT) == ('open "chrome"',)


@pytest.mark.parametrize(
    "lines",
    [
        ("press cmd+space", 'type "chrome"'),
        ("press cmd+t", 'type "chrome"', "press enter"),
        (*SPOTLIGHT, "press cmd+t"),
        ('type "chrome"', "press enter"),
    ],
)
def test_other_lines_stay_as_they_are(lines):
    assert spotlight_as_open(lines) == lines


def test_the_same_lines_need_the_user_to_speak_again():
    async def run():
        s = Session(Config(provider="fake:scripted", decider="fake"))
        s.emit = AsyncMock()
        s.live_act = AsyncMock(side_effect=lambda lines: [f"{lines[0]} (ok)"])
        s.live_turn = lambda: nullcontext(True)
        s.state["frontmost_app"] = "Google Chrome"
        agent = s.live = LiveAgent(s, FakeLiveBackend(), None, None)
        first = await agent.tool_act(list(SPOTLIGHT))
        assert first == {"ok": True, "done": ['open "chrome" (ok)'], "front_app": "Google Chrome"}
        assert (await agent.tool_act(list(SPOTLIGHT)))["error"] == ALREADY_RAN
        assert s.live_act.await_count == 1
        assert (await agent.tool_act(["press cmd+t"]))["ok"]  # something else runs
        assert (await agent.tool_act(["press cmd+t"]))["error"] == ALREADY_RAN
        await agent._on_event(LiveEvent("activity", active=True))
        assert (await agent.tool_act(["press cmd+t"]))["ok"]
        assert (await agent.tool_act(["wait 300"]))["ok"] and (await agent.tool_act(["wait 300"]))["ok"]
        s.tasks.close()

    asyncio.run(run())


def test_lines_that_failed_may_be_tried_again():
    async def run():
        s = Session(Config(provider="fake:scripted", decider="fake"))
        s.emit = AsyncMock()
        s.live_act = AsyncMock(side_effect=[["press a (error: no_target_app)"], ["press a (ok)"]])
        s.live_turn = lambda: nullcontext(True)
        agent = s.live = LiveAgent(s, FakeLiveBackend(), None, None)
        assert not (await agent.tool_act(["press a"]))["ok"]
        assert (await agent.tool_act(["press a"]))["ok"]
        s.tasks.close()

    asyncio.run(run())
