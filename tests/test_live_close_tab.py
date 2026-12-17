"""Live: "close this tab" is the shortcut that asks first, never a click on some tab's close button."""

import asyncio
import sys
from contextlib import nullcontext
from unittest.mock import AsyncMock

import pytest

from freefall.config import Config
from freefall.live.agent import LiveAgent, close_tab_as_shortcut
from freefall.live.fake import FakeLiveBackend
from freefall.server.session import Session

CLOSE = "press ctrl+w" if sys.platform == "win32" else "press cmd+w"


@pytest.mark.parametrize(
    "target", ["Close tab", "close tab button", "Close this tab", "close the current tab", "tab close button"]
)
def test_an_unnamed_close_tab_button_becomes_the_shortcut(target):
    assert close_tab_as_shortcut(f'click @"{target}"') == CLOSE
    assert close_tab_as_shortcut(f"click '{target}'") == CLOSE


@pytest.mark.parametrize(
    "line",
    [
        'click @"Close"',
        'click @"close button"',
        'click @"YouTube tab"',
        'click @"Close Instagram tab"',
        'click @"Close all tabs"',
        'move @"Close tab"',
        'type "Close tab"',
    ],
)
def test_other_lines_stay_as_they_are(line):
    assert close_tab_as_shortcut(line) == line


def test_act_sends_the_shortcut_and_never_looks_for_the_button():
    async def run():
        s = Session(Config(provider="fake:scripted", decider="fake"))
        s.emit = AsyncMock()
        s.live_act = AsyncMock(side_effect=lambda lines: [f"{lines[0]} (ok)"])
        s.live_turn = lambda: nullcontext(True)
        agent = s.live = LiveAgent(s, FakeLiveBackend(), None, None)
        assert (await agent.tool_act(['click @"Close tab"']))["done"] == [f"{CLOSE} (ok)"]
        # The same close in other words is still a repeat.
        assert not (await agent.tool_act([CLOSE]))["ok"]
        assert s.live_act.await_count == 1
        s.tasks.close()

    asyncio.run(run())
