"""Live turns itself off when nobody uses it, however much the room talks."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from freefall.config import Config, load_config
from freefall.live.agent import LiveAgent
from freefall.live.base import LiveEvent
from freefall.live.fake import FakeLiveBackend
from freefall.server.session import Session


def session(limit):
    s = Session(Config(provider="fake:scripted", decider="fake", live_idle_off_s=limit))
    s.emit = AsyncMock()
    s.live = LiveAgent(s, FakeLiveBackend(), None, None)
    return s


def sent(s, kind):
    return [c.kwargs for c in s.emit.await_args_list if c.args[0] == kind]


def test_talk_alone_does_not_keep_live_on():
    async def run():
        s = session(0.2)
        agent = s.live
        await agent.start()
        for _ in range(8):
            await agent._on_event(LiveEvent("activity", active=True))
            await agent._on_event(LiveEvent("transcript_in", text="talking to a friend", final=True))
            await agent._on_event(LiveEvent("activity", active=False))
            await asyncio.sleep(0.05)
        s.tasks.close()
        assert s.live is None and agent.closed
        assert sent(s, "live.state")[-1]["on"] is False
        assert "Live is off" in sent(s, "say")[-1]["text"]

    asyncio.run(run())


@pytest.mark.parametrize("use", ["tool", "question", "job", "never"])
def test_use_keeps_live_on(use):
    async def run():
        s = session(0 if use == "never" else 0.2)
        agent = s.live
        await agent.start()
        if use == "question":
            s.confirming = ("k", 0.0, "")
        if use == "job":
            s.job = asyncio.create_task(asyncio.sleep(5))
        for _ in range(10):
            if use == "tool":
                await agent._on_event(LiveEvent("tool_call", name="say", args={"text": "hi"}))
            await asyncio.sleep(0.05)
        assert s.live is agent
        if s.job:
            s.job.cancel()
        s.confirming = None
        await s.live_stop()
        s.tasks.close()

    asyncio.run(run())


def test_a_cloned_repo_cannot_keep_the_microphone_open(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("freefall.config.CONFIG_PATHS", [tmp_path / "user.toml", tmp_path / "freefall.toml"])
    monkeypatch.setattr("freefall.config.CWD_CONFIG", tmp_path / "freefall.toml")
    (tmp_path / "freefall.toml").write_text("live_idle_off_s = 0.0\n")
    assert load_config().live_idle_off_s == 300
    (tmp_path / "user.toml").write_text("live_idle_off_s = 60.0\n")
    assert load_config().live_idle_off_s == 60
