"""Live on real screens: scrolls land on the window, search fields and logos on the page, domains open as links."""

import asyncio
from contextlib import nullcontext
from unittest.mock import AsyncMock

import pytest

from freefall.config import Config
from freefall.live.agent import LiveAgent, domain_as_link
from freefall.live.fake import FakeLiveBackend
from freefall.live.resolve import Resolver, match_ax
from freefall.server.session import Session


def el(role, title, x, y, w=60, h=30, **more):
    return {"role": role, "title": title, "x": x, "y": y, "w": w, "h": h, **more}


CHROME = [
    el("AXRadioButton", "(1) YouTube", 1000, 2),
    el("AXTextField", "Address and search bar", 158, 30, 800),
    el("AXLink", "YouTube Home", 60, 90),
    el("AXComboBox", "", 400, 90, 400, placeholder="Search"),
]
CMUX = [el("AXButton", "", 1862, 0, 16, 28, label="New Tab (Terminal)")]


@pytest.mark.parametrize(
    "target, title",
    [
        ("YouTube logo", "YouTube Home"),
        ("YouTube tab", "(1) YouTube"),
        ("search field", ""),
        ("search input", ""),
        ("address bar", "Address and search bar"),
    ],
)
def test_page_elements_beat_the_browsers_own(target, title):
    assert match_ax(target, CHROME)[0]["title"] == title


def test_search_field_is_the_address_bar_when_the_page_has_none():
    assert match_ax("search field", CHROME[:3])[0]["title"] == "Address and search bar"


@pytest.mark.parametrize(
    "line, want",
    [
        ("scroll 0 -600", "scroll 960 560 0 -600"),
        ('scroll @"terminal" 0 -600', "scroll 960 560 0 -600"),
        ("scroll 5 5 0 600", None),  # raw coordinates stay refused
    ],
)
def test_a_scroll_lands_in_the_middle_of_the_window_in_front(line, want):
    async def run():
        s = Session(Config(provider="fake:scripted", decider="fake"))
        s.emit = AsyncMock()
        s.live_act = AsyncMock(side_effect=lambda lines: [f"{lines[0]} (ok)"])
        s.live_turn = lambda: nullcontext(True)
        s.ax_query = AsyncMock(return_value=CMUX)
        s.ax_windows = [[0, 0, 1920, 41], [0, 41, 1920, 1039], [0, 0, 800, 600]]
        agent = s.live = LiveAgent(s, FakeLiveBackend(), Resolver(s.ax_query, None, lambda: None), None)
        result = await agent.tool_act([line])
        assert result.get("done") == ([f"{want} (ok)"] if want else [])
        s.tasks.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "line, want",
    [
        ('open "youtube.com"', 'open "https://youtube.com"'),
        ("open github.com/settings", 'open "https://github.com/settings"'),
        ('open "Google Chrome"', 'open "Google Chrome"'),
        ('open "Notes.app"', 'open "Notes.app"'),
        ('type "youtube.com"', 'type "youtube.com"'),
    ],
)
def test_a_bare_domain_opens_as_a_link(line, want):
    assert domain_as_link(line) == want
