"""Live says "the volume is up now" but sent no action: the model is told, then the user."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from freefall.config import Config
from freefall.decide import Answer
from freefall.live import agent as live_agent
from freefall.live.agent import CLAIM_NOTE, CLAIM_SHOWN, LiveAgent
from freefall.live.base import LiveEvent
from freefall.live.fake import FakeLiveBackend
from freefall.server.session import Session


def talk(
    monkeypatch, *, p=0.95, before=None, after=None, replies=1, text_turns=True, decider="gemini-decision", status="ok"
):
    """The user asks for the volume, Live answers that it is up. Returns the
    notes the model got, the texts shown, and how often the checker was asked."""
    monkeypatch.setattr(live_agent, "CLAIM_GRACE_S", 0.02)

    async def run():
        s = Session(Config(provider="fake:scripted", decider="fake"))
        shown = []

        async def emit(kind, **f):
            if kind == "say":
                shown.append(f["text"])

        s.emit = emit
        s.live_act = AsyncMock(side_effect=lambda ls: [f"{ls[0]} ({status})"])
        checker = Mock(decide=AsyncMock(return_value=[Answer("claim", "predicate", probability=p)]))
        checker.name = decider
        backend = FakeLiveBackend()
        backend.text_turns = text_turns
        backend.send_text = AsyncMock()
        a = LiveAgent(s, backend, None, checker)
        act = LiveEvent("tool_call", call_id="1", name="act", args={"lines": ["press volumeup"]})
        await a._on_event(LiveEvent("activity", active=True))
        await a._on_event(LiveEvent("activity", active=False))
        await a._on_event(LiveEvent("transcript_in", text="Volume up.", final=True))
        if before:
            await a._on_event(act)
            await asyncio.gather(*a.tasks)
        for _ in range(replies):
            await a._on_event(LiveEvent("transcript_out", text="Yeah, the volume is up now."))
            await a._on_event(LiveEvent("turn_complete"))
            if after == "act":
                await a._on_event(act)
            elif after == "speech":
                await a._on_event(LiveEvent("activity", active=True))
            elif after == "stop":
                a.cancel_tools()  # what Esc twice and the Stop button reach
                await a._on_event(LiveEvent("turn_complete"))
            await asyncio.sleep(0.08)
        s.tasks.close()
        return [c.args[0] for c in backend.send_text.await_args_list], shown, checker.decide.await_count

    return asyncio.run(run())


def test_a_done_without_an_action_is_sent_back_to_the_model(monkeypatch):
    assert talk(monkeypatch) == ([CLAIM_NOTE], [], 1)


def test_the_second_false_done_is_shown_to_the_user(monkeypatch):
    assert talk(monkeypatch, replies=2) == ([CLAIM_NOTE], [CLAIM_SHOWN], 2)


def test_a_model_that_takes_no_text_means_the_user_is_told(monkeypatch):
    assert talk(monkeypatch, text_turns=False) == ([], [CLAIM_SHOWN], 1)


@pytest.mark.parametrize("how", [{"before": True}, {"after": "act"}, {"after": "speech"}, {"decider": "local"}])
def test_nothing_is_asked_when_an_action_ran_or_the_user_went_on(monkeypatch, how):
    assert talk(monkeypatch, **how) == ([], [], 0)


def test_a_denied_action_is_never_asked_for_again(monkeypatch):
    assert talk(monkeypatch, before=True, status="denied: not confirmed", replies=2) == ([], [], 0)


def test_stop_also_stops_the_claim_check(monkeypatch):
    assert talk(monkeypatch, after="stop", replies=2) == ([], [], 0)


def test_small_talk_is_left_alone(monkeypatch):
    assert talk(monkeypatch, p=0.1) == ([], [], 1)
