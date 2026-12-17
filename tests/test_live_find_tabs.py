"""Live: find browser tabs the way people name them (phrases from a real session)."""

import pytest

from freefall.live import match_ax


def el(role, title, x, y, w=64, h=40):
    return {"role": role, "title": title, "x": x, "y": y, "w": w, "h": h}


TABS = [
    "Inbox - Gmail",
    "Freefall - GitHub",
    "Straight Up - YouTube – Audio playing",
    "Claude",
    "ChatGPT",
    "Dispatcher",
]
CHROME = [
    *(el("AXRadioButton", t, 114 + 64 * i, 34) for i, t in enumerate(TABS)),
    el("AXButton", "New Tab", 1280, 40, 28, 28),
    el("AXLink", "You have unread notifications", 1200, 100),
    el("AXButton", "Pick a plan for Webrex: ChatGPT Pixel, Feed", 400, 500),
    el("AXRadioButton", "Monthly", 300, 600),
    el("AXRadioButton", "Yearly", 300, 640),
]


def found(target, elements=CHROME):
    m = match_ax(target, elements)
    return m and m[0]["title"]


@pytest.mark.parametrize(
    "said, title",
    [
        ("YouTube tab", TABS[2]),
        ("ChatGPT tab", "ChatGPT"),
        ("dispatcher tab", "Dispatcher"),
        ("Claude", "Claude"),
        ("first tab", TABS[0]),
        ("third tab", TABS[2]),
        ("last tab", "Dispatcher"),
        ("third tab from the last", "Claude"),
        ("the third third tab from the last", "Claude"),
        ("second tab from the right", "ChatGPT"),
        ("second tab from the left", TABS[1]),
        ("New tab", "New Tab"),
    ],
)
def test_tabs(said, title):
    assert found(said) == title


@pytest.mark.parametrize("said", ["YouTube tab", "ChatGPT tab", "ninth tab from the last"])
def test_a_tab_that_is_not_open_is_not_found(said):
    rest = [e for e in CHROME if e["title"] not in (TABS[2], "ChatGPT")]
    assert found(said, rest) is None


def test_part_of_a_word():
    els = [el("AXButton", "Settings", 0, 0), el("AXButton", "Search", 0, 50)]
    assert found("set", els) == "Settings" and found("searching", els) == "Search"
    assert found("youtube", [el("AXLink", "You have mail", 0, 0)]) is None
