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


@pytest.mark.parametrize("text", ["Yes.", "yeah", "Yes, please!", "okay yes", "yes yes", "Close it.", "हाँ", "haan ji"])
def test_plain_yes(text):
    assert is_yes(text)


@pytest.mark.parametrize(
    "text", ["", "<noise>", "Okay.", "yes but wait", "no", "yesterday", "don't close it", "open a tab"]
)
def test_not_a_yes(text):
    assert not is_yes(text)


@pytest.fixture(autouse=True)
def mac_brain(monkeypatch):
    as_brain_host(monkeypatch, "macos")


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

    async def prompt(self, line="press cmd+w"):
        """Ask through the real gate, as a running act call."""
        from freefall.commands import parse_line
        from freefall.safety.gate import Verdict
        from freefall.server.dispatch import WireGate

        gate = WireGate(self.s, None)
        cmd = parse_line(line)

        async def act(lines=()):
            return {"ok": await gate.ask(cmd, Verdict("confirm", "quits or closes: cmd+w"))}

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
