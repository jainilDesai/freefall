"""Live: a spoken yes approves a close or quit prompt, and nothing else."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from brain_host import as_brain_host

from freefall.audio.utterance import is_yes
from freefall.config import Config
from freefall.live.agent import LiveAgent
from freefall.live.base import LiveEvent
from freefall.live.fake import FakeLiveBackend
from freefall.server.session import Session


@pytest.mark.parametrize(
    "text",
    [
        "Yes.",
        "yeah",
        "Yes, please!",
        "okay yes",
        "yes yes",
        "Close it.",
        "हाँ",
        "haan ji",
        "Yes, close this tab.",
        "yes please close it",
        "Sure.",
        "Yeah, yeah, yeah. Yes, yes.",
        "I confirm.",
        "Haan, kar do.",
        "हां करो",
        "હા કરી દો",
    ],
)
def test_plain_yes(text):
    assert is_yes(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "<noise>",
        "Okay.",
        "yes but wait",
        "yes no yes",
        "yes yes wait",
        "no",
        "yesterday",
        "don't close it",
        "open a tab",
        "yes close every tab",
        "yes close the tab and quit",
    ],
)
def test_not_a_yes(text):
    assert not is_yes(text)


@pytest.fixture(autouse=True)
def mac_brain(monkeypatch):
    as_brain_host(monkeypatch, "macos")
    monkeypatch.setattr("freefall.live.agent.ANSWER_QUIET_S", (0, 0))


class Harness:
    def __init__(self):
        self.s = Session(Config(provider="fake:scripted", decider="fake"))
        self.s.cmd_id, self.s.platform = "c_1", "macos"
        self.t = 100.0
        self.s.clock.now = lambda: self.t
        self.s.emit = AsyncMock()
        self.agent = self.s.live = LiveAgent(self.s, FakeLiveBackend(), None, None)
        self.agent.backend.send_text = AsyncMock()
        self.agent.backend.send_tool_result = AsyncMock()
        self.task = None
        self.slow = False  # the approved line keeps running

    async def prompt(self, line="press cmd+w"):
        """Ask through the real gate, as a running act call."""
        from freefall.commands import parse_line
        from freefall.safety.gate import Verdict
        from freefall.server.dispatch import WireGate

        gate = WireGate(self.s, None)
        cmd = parse_line(line)

        async def act(lines=()):
            with self.s.live_turn():
                ok = await gate.ask(cmd, Verdict("confirm", "quits or closes: cmd+w"))
                if self.slow:
                    await asyncio.sleep(60)
                return {"ok": ok}

        self.agent.tool_act = act
        await self.agent._on_event(LiveEvent("tool_call", call_id="c1", name="act", args={"lines": [line]}))
        for _ in range(20):
            await asyncio.sleep(0)
            if self.s.confirming:
                break
        assert self.s.confirming
        self.task = self.agent._tool_tasks["c1"]

    async def speak(self, text, after=1.0, cancel=False):
        self.t += after
        await self.agent._on_event(LiveEvent("activity", active=True))
        if cancel:
            await self.agent._on_event(LiveEvent("tool_cancel", args={"ids": ["c1"]}))
        self.t += 0.6
        await self.agent._on_event(LiveEvent("transcript_in", text=text, final=False))
        await self.agent._on_event(LiveEvent("activity", active=False))
        for _ in range(20):
            await asyncio.sleep(0)

    @property
    def answer(self):
        """True, False, or None while the prompt still waits."""
        done = [e for e in self.agent.trace if e.get("tool") == "act"]
        return done[0]["result"]["ok"] if done else None

    async def end(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        self.s.tasks.close()


def run(scenario):
    async def main():
        h = Harness()
        try:
            await scenario(h)
        finally:
            await h.end()

    asyncio.run(main())


@pytest.mark.parametrize("line", ["press cmd+w", "press cmd+q"])
def test_yes_approves_close_and_quit(line):
    async def scenario(h):
        await h.prompt(line)
        await h.speak("Yes.")
        assert h.answer is True and h.s.confirming is None
        h.agent.backend.send_tool_result.assert_awaited_once()

    run(scenario)


@pytest.mark.parametrize(
    "line, text, approved",
    [
        ("press cmd+w", "Yes, close this tab.", True),
        ("press cmd+q", "Yes, close this tab.", False),
        ("press cmd+q", "Yes, close the window.", False),
        ("press cmd+q", "Yes, quit the app.", True),
        ("press cmd+w", "Yes, quit it.", False),
        ("press cmd+q", "Yes, close it.", True),
    ],
)
def test_a_yes_that_names_something_else_declines(line, text, approved):
    async def scenario(h):
        await h.prompt(line)
        await h.speak(text)
        assert h.answer is approved

    run(scenario)


def test_yes_survives_the_model_cancelling_the_call_it_answers():
    async def scenario(h):
        await h.prompt()
        await h.speak("Yes.", cancel=True)
        assert h.answer is True
        h.agent.backend.send_tool_result.assert_not_awaited()  # the model dropped that id
        h.agent.backend.send_text.assert_awaited_once()  # so it hears the outcome as a note

    run(scenario)


@pytest.mark.parametrize("line", ["press cmd+shift+q", "press cmd+option+w", "press cmd+return", "press cmd+delete"])
def test_yes_never_approves_anything_else(line):
    async def scenario(h):
        await h.prompt(line)
        await h.speak("Yes.")
        assert h.answer is None and h.s.confirming

    run(scenario)


@pytest.mark.parametrize("text", ["No.", "yes but wait", "open a new tab"])
def test_other_words_decline(text):
    async def scenario(h):
        await h.prompt()
        await h.speak(text)
        assert h.answer is False

    run(scenario)


def test_speech_already_on_its_way_and_noise_answer_nothing():
    async def scenario(h):
        await h.prompt()
        await h.speak("Yes.", after=0.2)
        assert h.answer is None
        await h.speak("<noise>")
        assert h.answer is None

    run(scenario)


def test_the_agents_own_voice_cannot_approve():
    async def scenario(h):
        h.agent.speak = True
        await h.prompt()
        await h.agent._on_event(LiveEvent("audio_out", audio=b"\0" * 48000 * 3))  # 3 s of speech
        await h.agent._on_event(LiveEvent("interrupted"))
        await h.speak("Yes.", after=0.6)
        assert h.answer is None
        await h.speak("Yes.", after=3.0)
        assert h.answer is True

    run(scenario)


def test_voice_that_starts_during_the_utterance_cannot_approve():
    async def scenario(h):
        h.agent.speak = True
        await h.prompt()
        h.t += 1
        await h.agent._on_event(LiveEvent("activity", active=True))
        await h.agent._on_event(LiveEvent("audio_out", audio=b"\0" * 4800))
        await h.agent._on_event(LiveEvent("transcript_in", text="Yes.", final=True))
        await h.agent._on_event(LiveEvent("activity", active=False))
        await asyncio.sleep(0.02)
        assert h.answer is None and h.s.confirming

    run(scenario)


def test_late_words_of_the_utterance_before_cannot_approve():
    async def scenario(h):
        await h.prompt()
        h.t += 0.1  # before the prompt settled: not an answer, and its words are late
        await h.agent._on_event(LiveEvent("activity", active=True))
        h.t += 0.3
        await h.agent._on_event(LiveEvent("activity", active=False))
        await asyncio.sleep(0.02)
        await h.speak("Yes.", after=0.5)
        assert h.answer is None and h.s.confirming
        await h.speak("Yes.", after=3)
        assert h.answer is True

    run(scenario)


def test_a_partial_yes_waits_for_the_rest(monkeypatch):
    monkeypatch.setattr("freefall.live.agent.ANSWER_QUIET_S", (0.05, 0.05))

    async def scenario(h):
        await h.prompt()
        await h.speak("Yes")
        assert h.answer is None
        await h.agent._on_event(LiveEvent("transcript_in", text=" but wait", final=False))
        await asyncio.sleep(0.1)
        assert h.answer is False

    run(scenario)


def test_speaking_again_stops_a_call_the_model_had_cancelled():
    async def scenario(h):
        h.slow = True
        await h.prompt()
        await h.speak("Yes.", cancel=True)
        assert h.s.confirming is None and not h.task.done()
        await h.speak("Stop.")
        assert h.task.cancelled()

    run(scenario)


def test_a_prompt_of_another_job_exempts_no_call():
    async def scenario(h):
        await h.prompt()
        h.s.acting_owner = None  # as when a delegated task asks
        await h.agent._on_event(LiveEvent("tool_cancel", args={"ids": ["c1"]}))
        await asyncio.sleep(0.02)
        assert h.task.cancelled()

    run(scenario)


@pytest.mark.parametrize("resent", ["before the answer", "after the close"])
def test_one_yes_closes_one_tab_when_the_model_sends_the_call_again(resent):
    async def scenario(h):
        from contextlib import nullcontext

        ran = []

        async def live_act(lines):
            h.s.acting_owner = asyncio.current_task()
            h.s.confirming = ("k", h.t, "w")
            h.s.pending["k"] = asyncio.get_running_loop().create_future()
            yes = await h.s.pending["k"]
            ran.append(yes)
            return [f"{lines[0]} (ok)"]

        h.s.live_act, h.s.live_turn = live_act, lambda: nullcontext(True)
        h.agent._resolve_line = AsyncMock(side_effect=lambda line: (line, None))

        async def call(cid):
            await h.agent._on_event(LiveEvent("tool_call", call_id=cid, name="act", args={"lines": ["press cmd+w"]}))
            await asyncio.sleep(0.02)

        async def yes(cid):
            h.t += 3
            await h.agent._on_event(LiveEvent("activity", active=True))
            await h.agent._on_event(LiveEvent("tool_cancel", args={"ids": [cid]}))
            if resent == "before the answer" and cid == "c1":
                await call("c2")
            h.t += 0.5
            await h.agent._on_event(LiveEvent("transcript_in", text="Yes.", final=True))
            await h.agent._on_event(LiveEvent("activity", active=False))
            await asyncio.sleep(0.02)

        await call("c1")
        h.task = h.agent._tool_tasks["c1"]
        await yes("c1")
        if resent == "after the close":
            await call("c2")
        assert ran == [True] and h.s.confirming is None
        # The user asks again: a new prompt, and a new yes closes the next one.
        h.t += 3
        await h.agent._on_event(LiveEvent("activity", active=True))
        await h.agent._on_event(LiveEvent("activity", active=False))
        await call("c3")
        assert h.s.confirming
        await yes("c3")
        assert ran == [True, True]

    run(scenario)
