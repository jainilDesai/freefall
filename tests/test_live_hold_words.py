"""Live: "wait", "ruko" or "no no no" freezes the agent until the user speaks again, on every voice model."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from freefall.audio.utterance import is_hold
from freefall.config import Config
from freefall.live.agent import HEARD_STOP, LiveAgent
from freefall.live.base import LiveEvent
from freefall.live.fake import FakeLiveBackend
from freefall.server.session import Session


@pytest.mark.parametrize(
    "text",
    [
        "No no no no no.",
        "Wait, wait, wait, wait, wait.",
        "No, no, wait, wait.",
        "Wait.",
        "Okay, wait!",
        "Ruko ruko",
        "Nahi, ruk jao.",
        "रुको",
        "नो नो नो नो",
        "नहीं नहीं नहीं",
        "ઊભો રે",
    ],
)
def test_hold_words(text):
    assert is_hold(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "No.",
        "No, no.",
        "Okay, stop it.",
        "No no no, the third tab",
        "No, no, no, no, no. no problem.",
        "Wait for the page",
        "nowait",
        "haan",
    ],
)
def test_not_hold_words(text):
    assert not is_hold(text)


def test_no_no_no_freezes_the_agent_until_the_user_speaks_again():
    async def run():
        s = Session(Config(provider="fake:scripted", decider="fake"))
        s.emit, s.stop = AsyncMock(), AsyncMock()
        backend = FakeLiveBackend()
        backend.send_tool_result = AsyncMock()
        agent = s.live = LiveAgent(s, backend, None, None)
        agent.tool_act = AsyncMock(return_value={"ok": True})

        async def call(cid):
            await agent._on_event(LiveEvent("tool_call", call_id=cid, name="act", args={"lines": ["scroll 0 600"]}))
            await asyncio.gather(*agent._tool_tasks.values(), return_exceptions=True)

        await agent._on_event(LiveEvent("activity", active=True))
        await agent._on_event(LiveEvent("transcript_in", text="No no no no no.", final=True))
        await agent._on_event(LiveEvent("activity", active=False))
        s.stop.assert_awaited_once()
        await call("1")
        agent.tool_act.assert_not_awaited()
        assert HEARD_STOP in str(backend.send_tool_result.await_args)
        await agent._on_event(LiveEvent("activity", active=True))
        await call("2")
        agent.tool_act.assert_awaited_once()
        s.tasks.close()

    asyncio.run(run())
