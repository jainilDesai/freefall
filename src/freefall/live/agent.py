"""The always-on live session: one realtime model hears the user and watches
the screen; its function calls become Freefall line commands.

    mic PCM ──────────────┐
    screen frames (≤fps) ─┼─> LiveBackend (Gemini Live / OpenAI Realtime / Qwen)
                          │         │ tool calls          │ transcripts, audio
                          │         v                     v
                          │   act / find / check / say / task   -> client bubble, speaker
                          │     │      │      │            └─ delegate -> planner loop
                          │     │      │      └─ Decider (Decisions API)
                          │     │      └─ Resolver: AX tree -> grounding model
                          │     └─ Session.live_act -> safety gate -> computer.commands
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

from .. import draw, open_windows
from ..audio.utterance import clean_transcript, is_hold, is_stop, is_yes, yes_fits
from ..commands import POINTER, VERB_ALIASES, Command, Rejected, parse_line
from ..decide.base import Question
from ..open_links import instant_link
from ..redact import redact
from ..types import Frame, ToolSpec
from .base import PER_MINUTE, LiveBackend, LiveEvent, Usage
from .resolve import BUTTON_ROLES, Found, Resolver

LIVE_PROMPT = f"""You are Freefall, a voice and screen assistant on the user's {"Windows PC" if sys.platform == "win32" else "Mac"}. You hear the user live and see their screen as a video (about one frame per second; the newest frame is the current screen).

Act with tools as soon as the request is clear, even mid-sentence; harmless steps need no permission. Keep spoken replies to a few words and never read out coordinates.

Tools:
- act(lines): run Freefall command lines in order, one per item:
    click @"target"    double @"target"    move @"target"    scroll 0 600
    type "text"        press enter         press {"ctrl" if sys.platform == "win32" else "cmd"}+a       wait 300
    open "Google Chrome"   open "github.com"
  scroll 0 600 scrolls the window in front down by 600 pixels, scroll 0 -600 up; use about 600 for "a bit" and 3000 for "a lot". Only for one part of a window (a side list) name it: scroll @"chat list" 0 600.
  open starts an app or brings it forward, or opens a website. Always use it to get to an app: never Spotlight, cmd+tab or a click on the menu bar.
  Menu bar icons (Bluetooth, Wi-Fi, sound, battery, Control Center) cannot be clicked: for Bluetooth or Wi-Fi, open "System Settings", click @"Bluetooth" in its sidebar, then click its switch.
  To type where the cursor already is (a terminal, a chat, an editor), send type "text" at once. You need not see the box, and terminal text has no targets to click.
  @"target" is a short description of a visible element ("search field", "Search button", "second result"); Freefall locates it. A ref from find (@t1) also works. Never write pixel coordinates.
  Tab titles are often too narrow to read in the video: click @"YouTube tab" anyway, Freefall knows their full titles. @"third tab", @"last tab" and @"third tab from the last" work too. If it is not found, say so; never click another tab instead.
  To search a website, open its results page: open "https://www.youtube.com/results?search_query=lofi+music". Only the browser's own search goes in its address bar.
  To fill a field: click @"the field", then type "text", then press enter if it should submit.
  To bring an app forward (also from minimized or another desktop): open "AppName" with the exact app name from windows().
- windows(): the real windows open on this Mac: app name, title, visible or not, side (left/right/center/full width) and display. Call it when the user asks what is open or names an app or window ("go to Rex", "the left one"); never guess app names from the picture.
- find(target): check whether an element exists and where; returns a ref like t1.
- check(question): yes/no question about the current screen, answered by a fast verifier. Use it to confirm an outcome instead of guessing.
- say(text): show a short message on screen (for things the user must read).
- draw(lines): draw on the user's screen to show where, never acting, one line per item:
    circle @"target" 30    step 1 @"target" "Type here"    label @"target" "This one"    arrow 40 40 @"target"
    answer "a written answer with details"    clear
  @"target" becomes the target's centre. Drawings fade after a few seconds; Esc clears them.
- task(op, text): op "delegate" hands long or multi-app jobs to the planner (it works while you keep talking; you get a note when it ends), "add" notes a task for later, "status" lists tasks, "stop" stops the delegated job.

To close a tab or window call act with press {"ctrl" if sys.platform == "win32" else "cmd"}+w, to quit an app press {"option+f4" if sys.platform == "win32" else "cmd+q"}, at once, never the tab's small close button: Freefall itself asks the user and takes their yes or no, so never ask for a confirmation yourself. Wait for the result and never repeat the call. The shortcut closes the tab in front, so to close another one click @"its title tab" first, in the same act call. When a request has two parts, do both: "close this and open youtube.com" is one act call with press {"ctrl" if sys.platform == "win32" else "cmd"}+w, then open "https://www.youtube.com". Say something is done only after its tool returned ok.

To pause, stop or resume music or a video: act press playpause, once. press nexttrack and press previoustrack change the song. They reach whatever is playing (YouTube, YouTube Music, Spotify, Apple Music) from any app, so do not go to its tab or look for its buttons. playpause switches between the two, so never send it again to make sure. For the volume: press volumeup or press volumedown, each one step of about 6%, so put it 3 times in one act call, or 6 for "a lot"; press mute turns the sound off and on. Never open settings or drag a slider for it. For the name of the song in a browser, find "Audio playing tab": its label has the title. To play a song that is not open, open its search: open "https://music.youtube.com/search?q=lofi+beats".

An act result names the app and window in front right after it (front_app, front_window) and whether that changed (window_changed). Trust it over the video, which is a moment behind. If the wrong app or page is in front, say so or fix it, never that it worked; a web page may still be loading its title, and scrolling, typing, music and volume change no window.

If a tool fails, fix it or tell the user in a few words. If the user corrects you, follow the correction. Spelled letters ("J E V") mean that exact word."""

ACT_LINE_LIMIT = 12
OUT_RATE = 24_000  # the agent's voice, PCM16 mono, to the client
# Agent voice counts as still playing this long after its estimated end:
# the client starts playing a little after the audio arrives here.
PLAYBACK_SLACK_S = 1.0
TOOL_CLOSE_WAIT_S = 1.0  # bounded wait for cancelled tools to release Session.acting on close
NOT_PLAYING = float("-inf")
# Speech that starts this soon after a confirmation appears was not an answer
# to it (the app's pill ignores early clicks for as long).
ANSWER_SETTLE_S = 0.5
# An answer is judged once the user has stopped and no more text came for this
# long: the first when the transcript was marked final, else the second.
ANSWER_QUIET_S = (0.3, 0.8)
# Words of the utterance before may still arrive this long after it ended:
# the first when some had come but no final one, the second when none had.
LATE_WORDS_S = (1.0, 2.0)
ALREADY_RAN = (
    "not run again: these exact lines just ran and the user has not spoken since. The video is a moment behind: "
    "look at the newest frame or use check. If it did not work, do something else or tell the user"
)
ALREADY_ANSWERED = "not run again: the user's yes covered one run of these lines; wait until they ask again"
BARGED_IN = "stopped: the user started talking over you"
HEARD_STOP = "refused: the user said stop; nothing runs until they ask again"

# An act line that can put another window or tab in front, and how long its
# result waits for that. A scroll or typed text changes no title: no wait.
SWITCHES_WINDOW = re.compile(r"\s*(open\b|press\s+(cmd|command|ctrl|control|option|alt)\s*\+)", re.I)
WINDOW_WAIT_S = 0.6

# How long a reply that claims an action may wait for its tool call: the model
# often says "opening it" just before it sends one.
CLAIM_GRACE_S = 1.0
CLAIM_QUESTION = (
    "The user spoke to a voice assistant that controls their computer, and it replied without running any action. "
    "Answer yes only if both are true: the user's words ask for a new action on the computer, and the reply says "
    "that this action was done or is being done. Answer no for a question, small talk, talk about an earlier "
    "action, or a reply that asks something back, refuses or says it failed."
)
CLAIM_NOTE = (
    "[Freefall note] No action ran since the user's last words, so nothing was done. If they asked for an action, "
    "call act for it now. If you cannot, tell them it was not done."
)
CLAIM_SHOWN = "Nothing was done: Live said it did that, but ran no action. Please ask again."

TOOLS = [
    ToolSpec(
        "act",
        'Run Freefall command lines in order (click @"target", type "text", press KEY, scroll, wait). Use @"description" or a find ref instead of coordinates.',
        {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": f"One command per item, at most {ACT_LINE_LIMIT} per call.",
                }
            },
            "required": ["lines"],
        },
    ),
    ToolSpec(
        "windows",
        "List the windows open on this Mac with their real app names, titles, visible or minimized, and side of the screen.",
        {"type": "object", "properties": {}},
    ),
    ToolSpec(
        "find",
        "Locate a visible UI element by description. Returns a ref (t1, t2...) for act, or found=false.",
        {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
    ),
    ToolSpec(
        "check",
        "Ask a fast verifier a yes/no question about the current screen, e.g. 'Does the result list show Jev?'.",
        {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
    ),
    ToolSpec(
        "say",
        "Show a short message to the user on screen.",
        {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    ),
    ToolSpec(
        "draw",
        'Draw on the user\'s screen to show where (circle, arrow, step badge, label, answer card, clear). Never acts. Use @"description" for a place.',
        {
            "type": "object",
            "properties": {
                "lines": {"type": "array", "items": {"type": "string"}, "description": "One draw line per item."}
            },
            "required": ["lines"],
        },
    ),
    ToolSpec(
        "task",
        "Task list and delegation. op: delegate (planner runs a long job in the background), add, status, stop.",
        {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["delegate", "add", "status", "stop"]},
                "text": {"type": "string"},
            },
            "required": ["op"],
        },
    ),
]

_VERB = re.compile(r"^\s*(?:[-*•>]+\s*|\d+[.)]\s+|`+)?([A-Za-z_]+)\b")
REF = re.compile(r'(?:(?<=^)|(?<=[\s(,]))@(?:"([^"]+)"|\'([^\']+)\'|(t\d+)\b)')
# Lines whose @"target" / @tN become coordinates: pointer actions, and
# Guide's `point` (it shows a place, never acts), whose target is only the
# word right after it: `point "instruction"` is text and stays verbatim.
REF_VERBS = POINTER | {"point"}
RAW_TOLERANCE_PX = 16


@dataclass
class LiveMetrics:
    started_t: float = 0.0
    frames_sent: int = 0
    frames_skipped: int = 0
    crops_sent: int = 0
    audio_s: float = 0.0
    tool_calls: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    decisions: int = 0
    decision_tokens: int = 0
    interrupts: int = 0
    errors: list[str] = field(default_factory=list)
    speech_events: list[tuple[float, bool]] = field(default_factory=list)


def voiced(pcm: bytes, threshold: float = 0.01) -> bool:
    """Cheap energy check on PCM16LE (RMS over full scale)."""
    import array
    import math

    a = array.array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2][:4800])  # first 100 ms is plenty
    if not a:
        return False
    return math.sqrt(sum(x * x for x in a[::4]) / len(a[::4])) / 32768 > threshold


def diff_box(
    prev: Image.Image | None, cur: Image.Image, threshold: int = 24
) -> tuple[float, tuple[int, int, int, int] | None]:
    """(changed fraction 0..1, bounding box in `cur` pixels) between frames."""
    if prev is None or prev.size != cur.size:
        return 1.0, (0, 0, cur.width, cur.height)
    w = 160
    h = max(1, round(cur.height * w / cur.width))
    a = prev.convert("L").resize((w, h))
    b = cur.convert("L").resize((w, h))
    d = ImageChops.difference(a, b).point(lambda v: 255 if v > threshold else 0)
    box = d.getbbox()
    if box is None:
        return 0.0, None
    sx, sy = cur.width / w, cur.height / h
    full = (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx) + 1, int(box[3] * sy) + 1)
    frac = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
    return frac, full


QUEUED_AFTER_DENY = "skipped: an earlier action was denied, so this one did not run"

# Outcome words that mean the line did not run. They also appear inside text
# the user asked to type, so only the outcome is inspected, never the command.
_ACT_FAIL = ("denied", "error", "skipped", "busy", "refused")


def _escaped(text: str, i: int) -> bool:
    """Whether the quote at text[i] is escaped: an odd run of backslashes
    before it. quote() writes a name ending in a backslash as two backslashes
    and then the closing quote, which is not escaped."""
    n = 0
    while i - n - 1 >= 0 and text[i - n - 1] == "\\":
        n += 1
    return n % 2 == 1


def _trailing_group(text: str) -> str | None:
    """The text inside the last balanced parenthesis group at the end of
    `text`, or None. Parentheses inside double-quoted text (element names,
    typed text; inner quotes are backslash-escaped) do not count."""
    if not text.endswith(")"):
        return None
    depth, quoted = 0, False
    for i in range(len(text) - 1, -1, -1):
        c = text[i]
        if c == '"' and not _escaped(text, i):
            quoted = not quoted
        elif quoted:
            continue
        elif c == ")":
            depth += 1
        elif c == "(":
            depth -= 1
            if depth == 0:
                return text[i + 1 : -1]
    return None


def act_denied(status: str) -> bool:
    """True when one `act` or `draw` result says the safety gate or the user
    denied that line: a bare `denied: ...` or the brain's trailing
    `(denied: ...)` group."""
    text = (status or "").strip()
    if text.startswith("denied"):
        return True
    return (_trailing_group(text) or "").startswith("denied")


def app_names() -> list[str]:
    """Apps installed on this Mac (the brain runs on the same Mac as the app)."""
    if sys.platform != "darwin":
        return []
    names: set[str] = set()
    for d in (
        "/Applications",
        "/System/Applications",
        "/System/Applications/Utilities",
        str(Path.home() / "Applications"),
    ):
        with contextlib.suppress(OSError):
            names.update(p.stem for p in Path(d).glob("*.app"))
    return sorted(names, key=str.lower)[:300]


def act_failed(status: str) -> bool:
    """True when one `act` result says that line did not run.

    A result is either a bare outcome (`busy: ...`, `denied: ...`) or a command
    plus the outcome the brain appends (`type "busy" (ok)`,
    `click 1 2 (denied: risk 1.00 (not confirmed))`).
    """
    text = (status or "").strip()
    if not text or text == "no result":
        return True
    # Only the brain's own trailing group counts: a reason can quote an
    # element name such as button "Send (ok)", which must never read as ok.
    outcome = _trailing_group(text)
    if outcome is None or not outcome.startswith((*_ACT_FAIL, "ok", "pointer ")):
        # No outcome group the brain wrote (bare "busy: ...", or a status
        # that cannot be read): fail closed, so it never lets a batch go on.
        return not text.endswith("(ok)")
    if outcome.startswith("ok"):
        return False
    if outcome.startswith("pointer "):
        kind = outcome.split()[1].rstrip(",") if len(outcome.split()) > 1 else ""
        return kind not in {"done", "pressed"}
    return outcome.startswith(_ACT_FAIL)


def _scrubbed(value: Any) -> Any:
    """`value` with keys and URL credentials scrubbed from every string in it."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: _scrubbed(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrubbed(v) for v in value]
    return value


def spotlight_as_open(lines: tuple[str, ...]) -> tuple[str, ...]:
    """Spotlight launch (cmd+space, type "X", enter) as `open "X"`. The typed
    name and Return go to whatever app is in front when Spotlight is slow or
    the user moves on: that typed "chrome" into a web search and a terminal."""
    steps = [x.strip() for x in lines if not re.match(r"\s*wait\b", x)]
    if len(steps) != 3 or not re.fullmatch(r"press (cmd|command)\s*\+\s*space", steps[0], re.I):
        return lines
    name = re.fullmatch(r"""type\s+(["'])(.+)\1""", steps[1])
    if name is None or not re.fullmatch(r"press (enter|return)", steps[2], re.I):
        return lines
    return (f"open {name[1]}{name[2]}{name[1]}",)


_CLOSE_TAB = re.compile(
    r"""click\s+@?(["'])(the )?((this |current |active )?tab )?close( (the |this )?(current |active )?tab)?"""
    r"""( button| icon| x)?\1""",
    re.I,
)


def close_tab_as_shortcut(line: str) -> str:
    """A click on an unnamed "Close tab" as the close shortcut. Every tab has
    that button, so the click could close any of them, and without asking."""
    m = _CLOSE_TAB.fullmatch(line.strip())
    if m is None or "tab" not in line.lower():  # a plain "Close" may be a dialog's
        return line
    return "press ctrl+w" if sys.platform == "win32" else "press cmd+w"


def domain_as_link(line: str) -> str:
    """open "youtube.com" as open "https://youtube.com": the client takes a
    name without a scheme for an app or a folder."""
    m = re.fullmatch(r"""open\s+(["']?)([^\s"']+)\1""", line.strip())
    link = instant_link(m[2]) if m else None
    return f'open "{link}"' if link else line


class LiveAgent:
    _batch: tuple[str, ...] = ()  # the act lines running now
    _last_ran: tuple[str, ...] | None = None  # the last act that worked, until the user speaks again
    _approved_batch: tuple[str, ...] | None = None  # ... and those a spoken yes approved, until the user speaks again

    def __init__(
        self,
        session,
        backend: LiveBackend,
        resolver: Resolver,
        decider,
        *,
        crop_below: float = 0.3,
        keepalive_s: float = 60.0,
        idle_gap_s: float = 3.0,
        busy_hold_s: float = 4.0,
        burst_s: float = 2.0,
        speak: bool = False,
    ):
        self.s = session
        self.backend = backend
        self.resolver = resolver
        self.decider = decider
        self.crop_below = crop_below
        self.keepalive_s = keepalive_s
        # Frame pacing (LiveKit-style): the backend's max fps while the user
        # speaks or the agent acts, one frame per `idle_gap_s` otherwise.
        self.idle_gap_s = idle_gap_s
        self.busy_hold_s = busy_hold_s
        # For `burst_s` after an act line ran, changed frames go out at the
        # backend's `burst_fps` (public #71): the next step usually depends
        # on what the action just changed on screen.
        self.burst_s = burst_s
        # Spoken replies are opt-in: the model's voice goes to the client only
        # when it asked for it (live.start speak: true); transcripts always do.
        self.speak = speak
        self.last_voice_t = -1e9
        self.last_tool_t = -1e9
        self.trace: list[dict[str, Any]] = []
        self._trace_failed = False
        self.speech_t = NOT_PLAYING  # when the user's current utterance started
        self.speech_clear = True  # nothing but the user can be behind its words (a spoken yes needs that)
        self.speaking = False
        self.speech_end_t = NOT_PLAYING
        self.user_final = True  # the transcript of the last utterance is complete
        self._answer_task: asyncio.Task | None = None
        self._claim_task: asyncio.Task | None = None
        self._claim_noted = False  # the model was told once about this utterance
        # A tool that does something was called since the user last spoke, or
        # they pressed stop. Denied, failed and cut-off calls count too: the
        # model is never told to try those again.
        self._tried = False
        self.echo_until = NOT_PLAYING  # until when the mic may still hear the agent's voice
        self._kept: set[str] = set()  # calls the model cancelled that still wait for, or got, the user's answer
        self._voice_ok: set[str] = set()  # the call whose prompt a spoken yes approved, until the user speaks again
        self.metrics = LiveMetrics()
        self.refs: dict[str, Found] = {}
        self.tasks: set[asyncio.Task] = set()
        self._tool_tasks: dict[str, asyncio.Task] = {}
        self._cancelled_calls: set[str] = set()
        # Answers to finished calls by id (the newest 64): a call the
        # server delivers again, after a reconnect, gets its answer again
        # and never runs a second time.
        self._answered: dict[str, dict] = {}
        self.repeated_calls = 0
        self.loops: list[asyncio.Task] = []
        self.audio_q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=500)
        self.act_lock = asyncio.Lock()
        # Bumped when an act or draw line is denied. A call queued behind the
        # denied one (waiting on act_lock) sees it change and does not run.
        self.denials = 0
        self.last_act_t: float | None = None
        self.agent_text = ""
        self.user_text = ""
        self.closed = False
        # Full-duplex models (gemini-live-duplex-1) send no `interrupted` and
        # cancel no tool calls: the agent does both when the user talks.
        self.duplex = getattr(backend, "full_duplex", False) is True
        self.playing_until = NOT_PLAYING  # session clock: estimated end of the voice sent
        self._barged: set[str] = set()  # call ids cancelled by a barge-in
        # Set by a spoken "stop" until the user speaks again: the agent's
        # voice is dropped and its tool calls (duplex ones come late) refused.
        self.heard_stop = False

    # ---------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        await self.backend.connect(LIVE_PROMPT, TOOLS)
        self.metrics.started_t = self.s.clock.now()
        self.loops = [
            asyncio.create_task(self._events()),
            asyncio.create_task(self._frames()),
            asyncio.create_task(self._audio()),
            asyncio.create_task(self._turn_off_when_idle()),
        ]

    async def _turn_off_when_idle(self) -> None:
        """End a forgotten session. Talking does not count as use: in a room
        somebody always talks. Running work and a waiting question do."""
        limit = getattr(self.s.cfg, "live_idle_off_s", 0)
        if not limit or limit <= 0:
            return
        s = self.s
        used_t = s.clock.now()
        while True:
            await asyncio.sleep(min(5.0, limit / 4))
            now = s.clock.now()
            if self.tasks or s.confirming is not None or (s.job is not None and not s.job.done()):
                used_t = now
            if now - max(used_t, self.last_tool_t) < limit:
                continue
            if s.live is self:
                self._trace({"t": round(now, 3), "idle_off": True})
                minutes = max(1, round(limit / 60))
                await s.live_stop()
                await s.emit(
                    "say", text=f"Live is off: nothing to do for {minutes} min. Turn it on again when you need it."
                )
            return

    async def close(self) -> None:
        self.closed = True
        self._drop_answer()
        self._drop_claim()
        tools = self.cancel_tools()
        # A provider disconnect initiates shutdown from the event loop task itself.
        others = [t for t in self.loops if t is not asyncio.current_task()]
        for t in others:
            t.cancel()
        waits: list[Any] = [asyncio.gather(*others, return_exceptions=True)]
        if tools:
            # Let cancelled tool tasks unwind their finally blocks (releasing
            # Session.acting) before live_stop() returns, bounded so a stuck
            # task cannot stall closing the backend.
            waits.append(asyncio.wait(tools, timeout=TOOL_CLOSE_WAIT_S))
        try:
            await asyncio.gather(*waits)
        finally:
            await self.backend.close()

    def cancel_tools(self) -> list[asyncio.Task]:
        """Cancel the running tool calls and return them, so a caller can wait
        until they have let go of the session. The calling task is left
        alone: `task stop` is itself a tool and has to finish Session.stop
        and send its reply."""
        self._drop_claim()
        self._tried = True  # stopped: never ask the model to act again for these words
        caller = asyncio.current_task()
        cancelled = [t for t in list(self.tasks) if t is not caller and not t.done()]
        for t in cancelled:
            t.cancel()
        return cancelled

    def feed_audio(self, pcm: bytes) -> None:
        """Client mic PCM16 24 kHz. Never blocks the receive loop."""
        try:
            self.audio_q.put_nowait(pcm)
        except asyncio.QueueFull:
            pass

    # ------------------------------------------------------------------- pumps
    async def _audio(self) -> None:
        while True:
            pcm = await self.audio_q.get()
            if pcm is None:
                return
            self.metrics.audio_s += len(pcm) / 2 / 24000
            if voiced(pcm):
                self.last_voice_t = self.s.clock.now()
            await self.backend.send_audio(pcm, 24000)

    def frame_gap(self) -> float:
        """Seconds between frames right now (see __init__)."""
        now = self.s.clock.now()
        fast = 1.0 / max(0.05, self.backend.max_fps)
        if self.last_act_t is not None and now - self.last_act_t < self.burst_s:
            burst = getattr(self.backend, "burst_fps", self.backend.max_fps)
            return min(fast, 1.0 / max(0.05, burst))
        busy = now - self.last_voice_t < 1.0 or now - self.last_tool_t < self.busy_hold_s or bool(self.tasks)
        return fast if busy else max(fast, self.idle_gap_s)

    def frame_held(self, f: Frame) -> bool:
        """True while the client holds frames, or for a frame from before the
        hold cleared (Session.frame_hold): such a frame is never sent, at any
        rate. Without a session hold check, nothing counts as held."""
        hold = getattr(self.s, "frame_hold", None)
        return hold is not None and hold(f) is not None

    async def _frames(self) -> None:
        """Change-gated frames at <= the backend's fps (paced by activity);
        crops of small changes for backends that bill each image separately."""
        ring = self.s.ring
        last_seq, last_sent, prev = 0, -1e9, None
        while True:
            f = await ring.wait_for(lambda f, after=last_seq: f.seq > after, timeout=5)
            if f is None:
                f = ring.newest()
                idle = getattr(self.backend, "idle_s", 0.0)
                # While the client holds frames the newest one may be stale:
                # never resend it as if it were the screen now.
                held = getattr(self.s, "frames_held", None) is not None or (f is not None and self.frame_held(f))
                if f is not None and prev is not None and idle > self.keepalive_s and not held:
                    await self.backend.send_frame(f)  # keeps the 120 s idle timer away
                continue
            # Wait out the gap, but wake early when the user starts talking.
            while (wait := self.frame_gap() - (time.monotonic() - last_sent)) > 0:
                await asyncio.sleep(min(wait, 0.1))
            f = ring.newest()
            last_seq = f.seq
            if self.frame_held(f):
                self.metrics.frames_skipped += 1
                continue
            try:
                with Image.open(BytesIO(f.jpeg)) as im:
                    img = im.convert("RGB")
            except Exception:
                continue
            frac, box = diff_box(prev, img)
            if box is None:
                self.metrics.frames_skipped += 1
                continue
            send, note = f, ""
            if self.backend.prefers_crops and prev is not None and frac < self.crop_below:
                send, note = self._crop(f, img, box)
                self.metrics.crops_sent += 1
            if await self.backend.send_frame(send, note):
                self.metrics.frames_sent += 1
                last_sent = time.monotonic()
                prev = img

    def _crop(self, f: Frame, img: Image.Image, box) -> tuple[Frame, str]:
        x0, y0, x1, y1 = box
        pad = 24
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(img.width, x1 + pad), min(img.height, y1 + pad)
        buf = BytesIO()
        img.crop((x0, y0, x1, y1)).save(buf, "JPEG", quality=75)
        note = f"Screen update: only the region x={x0} y={y0} w={x1 - x0} h={y1 - y0} of the {img.width}x{img.height} screen changed; this image is that region."
        return Frame(
            buf.getvalue(), x1 - x0, y1 - y0, f.t, seq=f.seq, meta=dict(f.meta, crop=[x0, y0, x1 - x0, y1 - y0])
        ), note

    async def _events(self) -> None:
        async for ev in self.backend.events():
            try:
                await self._on_event(ev)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.metrics.errors.append(f"{type(exc).__name__}: {exc}"[:200])
            if ev.kind == "closed":
                if self.s.live is self:
                    await self.s.live_stop(disconnected=True)
                return

    async def _on_event(self, ev: LiveEvent) -> None:
        s = self.s
        if ev.kind == "tool_call":
            if ev.call_id and (ev.call_id in self._tool_tasks or ev.call_id in self._answered):
                # The same call again (a reconnect that resends it): never a
                # second click. A running call answers when it finishes.
                self.repeated_calls += 1
                self._trace({"t": round(s.clock.now(), 3), "repeated_call": ev.name})
                if ev.call_id in self._answered:
                    await self._reply(ev, self._answered[ev.call_id])
                return
            if self.heard_stop:
                self._trace({"t": round(s.clock.now(), 3), "refused_after_stop": ev.name})
                await self._reply(ev, {"ok": False, "error": HEARD_STOP})
                return
            t = asyncio.create_task(self._tool(ev))
            self.tasks.add(t)
            if ev.call_id:
                self._tool_tasks[ev.call_id] = t

            def _done(task: asyncio.Task, cid: str = ev.call_id) -> None:
                self.tasks.discard(task)
                if cid:
                    self._cancelled_calls.discard(cid)
                    self._barged.discard(cid)
                    self._kept.discard(cid)
                    self._voice_ok.discard(cid)
                    # Cancelled before it answered: still never run again.
                    self._answered.setdefault(cid, {"ok": False, "error": "cancelled"})
                    if self._tool_tasks.get(cid) is task:
                        self._tool_tasks.pop(cid, None)

            t.add_done_callback(_done)
        elif ev.kind == "tool_cancel":
            for cid in ev.args.get("ids") or ():
                cid_str = str(cid)
                task = self._tool_tasks.get(cid_str)
                if task is not None and not task.done():
                    if self._asking(task) or cid_str in self._voice_ok:
                        # The user's "yes" is itself speech, and speech makes
                        # the model cancel the call it answers. The answer
                        # decides, not the cancel.
                        self._kept.add(cid_str)
                        continue
                    self._cancelled_calls.add(cid_str)
                    task.cancel()
        elif ev.kind == "transcript_in":
            self.user_text = (self.user_text + ev.text) if not ev.final else ev.text
            self._trace({"t": round(s.clock.now(), 3), "user": self.user_text[-200:]})
            await s.emit("live.transcript", role="user", text=self.user_text[-400:], final=ev.final)
            if ev.final and (is_hold(ev.text) or (self.duplex and is_stop(ev.text))):
                await self._spoken_stop()
            self.user_final = ev.final
            if ev.final:
                self.speaking = False
            if not self.speaking:
                self._answer_soon()
        elif ev.kind == "transcript_out":
            if self.heard_stop:
                return
            self.agent_text += ev.text
            await s.emit("live.transcript", role="agent", text=self.agent_text[-400:], final=False)
        elif ev.kind == "audio_out":
            if self.speak and not self.heard_stop:
                now = s.clock.now()
                self.playing_until = max(now, self.playing_until) + len(ev.audio) / 2 / OUT_RATE
                self.echo_until = self.playing_until + PLAYBACK_SLACK_S
                if self.speaking:
                    self.speech_clear = False  # the mic may hear this voice too
                await s.emit_media(3, ev.audio)
        elif ev.kind == "activity":
            self.metrics.speech_events.append((s.clock.now(), ev.active))
            self._trace({"t": round(s.clock.now(), 3), "vad": "start" if ev.active else "end"})
            if ev.active:
                now = s.clock.now()
                late = not self.user_final and now < self.speech_end_t + LATE_WORDS_S[0 if self.user_text else 1]
                self.speech_clear = now >= self.echo_until and not late
                self.speaking, self.user_final = True, False
                self.user_text = ""
                self.speech_t = now
                self._drop_answer()
                self._drop_claim()
                self._claim_noted = self._tried = False
                self._last_ran = None
                self._end_exemptions()
                self.heard_stop = False
                if self.duplex:
                    await self._barge_in()
            else:
                self.speaking = False
                self.speech_end_t = s.clock.now()
                if s.confirming is not None:
                    # The app's countdown waits while the user talks: let it
                    # run again only once the answer was judged.
                    self._answer_soon()
                    return
            await s.emit("live.activity", who="user", active=ev.active)
        elif ev.kind == "interrupted":
            # Discard the partial reply before either turn_complete or the next reply arrives.
            self.agent_text = ""
            self.playing_until = NOT_PLAYING
            self.echo_until = min(self.echo_until, s.clock.now() + PLAYBACK_SLACK_S)
            self.metrics.interrupts += 1
            await s.emit("live.activity", who="agent", active=False, interrupted=True)
        elif ev.kind == "turn_complete":
            if self.agent_text.strip():
                self._trace({"t": round(s.clock.now(), 3), "agent": self.agent_text[-200:]})
                await s.emit("live.transcript", role="agent", text=self.agent_text[-400:], final=True)
                self._check_claim(self.agent_text)
            self.agent_text = ""
        elif ev.kind == "usage" and ev.usage:
            self.metrics.usage.add(ev.usage)
        elif ev.kind == "error":
            self.metrics.errors.append(ev.text[:200])

    def _drop_claim(self) -> None:
        if self._claim_task is not None:
            self._claim_task.cancel()
            self._claim_task = None

    def _did_something(self) -> bool:
        return self._tried or any(not t.done() for t in self.tasks)

    def _check_claim(self, reply: str) -> None:
        """Gemini sometimes says "the volume is up now" and sent no action at all."""
        self._drop_claim()
        # shortcut: the offline decider cannot judge this, so nothing is caught
        # without a hosted one; add a local check if people run Live that way.
        if self.heard_stop or self.decider is None or getattr(self.decider, "name", "") == "local":
            return
        if clean_transcript(self.user_text) and not self._did_something():
            self._claim_task = asyncio.create_task(self._judge_claim(self.user_text, reply))

    async def _judge_claim(self, asked: str, reply: str) -> None:
        try:
            await asyncio.sleep(CLAIM_GRACE_S)
            if self._did_something():
                return
            q = Question(name="claim", kind="predicate", instructions=CLAIM_QUESTION)
            async with asyncio.timeout(8):
                answers = await self.decider.decide([q], text=f"User: {asked[-400:]}\nReply: {reply[-400:]}")
            self.metrics.decisions += 1
            p = answers[0].probability if answers else None
            if p is None or p < 0.7 or self._did_something() or self.heard_stop:
                return
            # The model gets one chance to act; after that, or when it takes
            # no text (duplex), the user is told.
            tell_model = not self._claim_noted and getattr(self.backend, "text_turns", True)
            self._claim_noted = True
            self._trace({"t": round(self.s.clock.now(), 3), "unbacked_claim": "model" if tell_model else "user"})
            if tell_model:
                await self.backend.send_text(CLAIM_NOTE)
            else:
                await self.s.emit("say", text=CLAIM_SHOWN)
        except Exception as exc:
            self.metrics.errors.append(f"claim check: {type(exc).__name__}"[:200])

    async def _barge_in(self) -> None:
        """The user started talking on a full-duplex backend, which sends no
        `interrupted` and cancels nothing itself: tool calls still running
        stop before their next line and answer that the user talked over
        them, and while the agent's voice is still playing the client is
        told to drop it (`interrupted`), as the server does on other models."""
        s = self.s
        for cid, task in list(self._tool_tasks.items()):
            if self._asking(task):
                continue  # the user may be answering its prompt
            if not task.done():
                self._barged.add(cid)
                task.cancel()
        if s.clock.now() < self.playing_until + PLAYBACK_SLACK_S:
            self.playing_until = NOT_PLAYING
            self.agent_text = ""
            self.metrics.interrupts += 1
            self._trace({"t": round(s.clock.now(), 3), "barge_in": True})
            await s.emit("live.activity", who="agent", active=False, interrupted=True)

    def _asking(self, task: asyncio.Task) -> bool:
        """`task` is the tool call whose confirmation waits for the user."""
        return self.s.confirming is not None and self.s.acting_owner is task

    def _end_exemptions(self) -> None:
        """The user speaks again: the yes before covered one prompt only. A
        call the model already cancelled, and that waits for no answer now,
        stops here, since that cancel will not come twice."""
        self._voice_ok.clear()
        self._approved_batch = None
        for cid in list(self._kept):
            task = self._tool_tasks.get(cid)
            if task is not None and not task.done() and not self._asking(task):
                self._cancelled_calls.add(cid)
                task.cancel()

    def _drop_answer(self) -> None:
        if self._answer_task is not None:
            self._answer_task.cancel()
            self._answer_task = None

    def _answer_soon(self) -> None:
        """Judge the utterance once its transcript has gone quiet."""
        self._drop_answer()
        if self.s.confirming is not None:
            self._answer_task = asyncio.create_task(self._answer_when_quiet())

    async def _answer_when_quiet(self) -> None:
        await asyncio.sleep(ANSWER_QUIET_S[0 if self.user_final else 1])
        self._spoken_answer(self.user_text)
        await self.s.emit("live.activity", who="user", active=False)

    def _spoken_answer(self, text: str) -> None:
        """A finished utterance while a confirmation waits. A plain yes
        approves a close or quit prompt, never any other (those need the
        button). Any other words mean the user moved on: no. An utterance
        that began before the prompt, or a yes that may be the agent's own
        voice in the mic, answers nothing."""
        s = self.s
        text = re.sub(r"<[^<>]*>", " ", text)  # Gemini writes a cough as <noise>
        if s.confirming is None or not clean_transcript(text):
            return
        key, asked_t, by_voice = s.confirming
        if self.speech_t < asked_t + ANSWER_SETTLE_S:
            return
        yes = is_yes(text)
        if yes and not (by_voice and self.speech_clear):
            return
        yes = yes and yes_fits(text, by_voice)
        s.confirming = None
        if yes:
            self._voice_ok = {cid for cid, task in self._tool_tasks.items() if task is s.acting_owner}
            if self._voice_ok:
                self._approved_batch = self._batch
        self._trace({"t": round(s.clock.now(), 3), "spoken_answer": "yes" if yes else "no"})
        s.resolve(key, yes)

    async def _spoken_stop(self) -> None:
        """The user's whole utterance was a stop word ("wait", "no no no"...):
        stop like Esc twice (tools, a delegated job), drop the agent's queued
        voice, and refuse its tool calls until the user speaks again."""
        s = self.s
        self.heard_stop = True
        self.playing_until = NOT_PLAYING
        self.agent_text = ""
        self._trace({"t": round(s.clock.now(), 3), "spoken_stop": True})
        await s.emit("live.activity", who="agent", active=False, interrupted=True)
        await s.stop()

    # ------------------------------------------------------------------- tools
    async def _tool(self, ev: LiveEvent) -> None:
        t0 = self.s.clock.now()
        self.last_tool_t = t0
        acts = ev.name in {"act", "task", "draw", "say"}
        self._tried = self._tried or acts
        handler = {
            "act": self.tool_act,
            "find": self.tool_find,
            "check": self.tool_check,
            "say": self.tool_say,
            "task": self.tool_task,
            "draw": self.tool_draw,
            "windows": self.tool_windows,
        }.get(ev.name)
        try:
            before = await self._front_window() if ev.name == "act" else None
            result = await handler(**ev.args) if handler else {"ok": False, "error": f"unknown tool {ev.name}"}
            if before is not None:
                result = {**result, **await self._window_after(before, ev.args.get("lines"))}
        except asyncio.CancelledError:
            if self.closed or ev.call_id in self._cancelled_calls:
                self._cancelled_calls.discard(ev.call_id)
                self._barged.discard(ev.call_id)
                raise
            barged = ev.call_id in self._barged
            self._barged.discard(ev.call_id)
            result = {"ok": False, "error": BARGED_IN if barged else "stopped by the user"}
            await self._reply(ev, result)
            raise
        except TypeError as exc:
            result = {"ok": False, "error": f"bad arguments: {exc}"[:200]}
        except Exception as exc:
            result = {"ok": False, "error": redact(f"{type(exc).__name__}: {exc}")[:200]}
        done = self.s.clock.now()
        self.last_tool_t = done
        self._tried = self._tried or acts  # a spoken yes cleared it while this call waited
        self.metrics.tool_calls.append(
            {"t": t0, "done_t": done, "name": ev.name, "args": ev.args, "ok": bool(result.get("ok", True))}
        )
        self._trace(
            {"t": round(t0, 3), "ms": round((done - t0) * 1000), "tool": ev.name, "args": ev.args, "result": result}
        )
        if ev.call_id in self._kept:
            # The model cancelled this call, so it takes no result for it: say
            # what happened, or it would ask for the same thing again.
            self._answered[ev.call_id] = result
            what = json.dumps(result, ensure_ascii=False, default=str)
            try:
                await self.backend.send_text(f"[Freefall note] The {ev.name} call ended: {what}"[:500])
            except Exception as exc:
                self.metrics.errors.append(f"tool note: {exc}"[:200])
            return
        await self._reply(ev, result)

    async def _front_window(self) -> dict[str, str] | None:
        """The real window in front. Never in Private mode, which shares one
        app only, nor when apps are hidden from capture, nor without a client."""
        s = self.s
        hides_apps = getattr(getattr(s, "cfg", None), "exclude_bundle_ids", None)
        if getattr(s, "target_app", None) or getattr(s, "local", True) or hides_apps:
            return None
        with contextlib.suppress(Exception):
            return await asyncio.to_thread(open_windows.front_window)
        return None

    async def _window_after(self, before: dict[str, str], lines: Any) -> dict[str, Any]:
        """What an act left in front, as text: the video is up to a second
        behind, and "ok" only means that the keys were sent."""
        lines = lines.splitlines() if isinstance(lines, str) else lines or ()
        wait = any(SWITCHES_WINDOW.match(x) for x in lines if isinstance(x, str))
        until = time.monotonic() + (WINDOW_WAIT_S if wait else 0)
        while (now := await self._front_window()) == before and time.monotonic() < until:
            await asyncio.sleep(0.1)
        if now is None:
            return {}
        # front_app comes from the client's last report, from before the act.
        return {"front_app": now["app"], "front_window": now["title"], "window_changed": now != before}

    async def _reply(self, ev: LiveEvent, result: dict) -> None:
        if self.closed:
            return
        if ev.call_id:
            self._answered[ev.call_id] = result
            while len(self._answered) > 64:
                self._answered.pop(next(iter(self._answered)))
        try:
            await self.backend.send_tool_result(ev.call_id, ev.name, result)
        except Exception as exc:
            self.metrics.errors.append(f"tool reply: {exc}"[:200])

    def _ref(self, found: Found) -> str:
        key = f"t{len(self.refs) + 1}"
        self.refs[key] = found
        return key

    async def tool_find(self, target: str = "") -> dict:
        f = await self.resolver.find(target, wait_s=0.6)
        if f is None:
            return {"ok": True, "found": False, "target": target}
        await self.s.emit(
            "ink.draw",
            shape="circle",
            params={"x": f.x - 14, "y": f.y - 14, "w": 28, "h": 28},
            color="#4285ff",
            ttl_ms=900,
        )
        return {"ok": True, "found": True, "ref": self._ref(f), "label": f.label, "via": f.via}

    async def _scroll_point(self) -> Found | None:
        """The middle of the window in front, where a scroll moves its content."""
        with contextlib.suppress(Exception):
            await self.s.ax_query()  # refreshes ax_windows
        # Front to back, x y w h. Full-screen Chrome has its tab strip in a
        # low window of its own, before the page's.
        frame = self.s.ring.newest()
        rects = [r for r in self.s.ax_windows if r[3] > 150] + ([(0, 0, frame.width, frame.height)] if frame else [])
        if not rects:
            return None
        x, y, w, h = rects[0]
        return Found(x + w // 2, y + h // 2, "the window in front", "window", 0.0)

    async def _resolve_line(self, line: str) -> tuple[str | None, str | None]:
        """Replace @"target" / @tN with coordinates. Returns (line, error)."""
        m_verb = _VERB.match(line)
        verb = VERB_ALIASES.get(m_verb.group(1).lower(), m_verb.group(1).lower()) if m_verb else ""
        if m_verb and verb in {"click", "double", "move", "scroll"}:
            # The model often forgets the @ of a target: click "Play button".
            rest = line[m_verb.end() :].lstrip()
            if rest[:1] in {'"', "'"}:
                line = f"{line[: m_verb.end()]} @{rest}"
            elif verb == "scroll" and re.fullmatch(r"-?\d+ +-?\d+", rest):  # no target: the window in front
                f = await self._scroll_point()
                if f is None:
                    return None, "no window to scroll"
                self._ref(f)
                line = f"scroll {f.x} {f.y} {rest}"
        resolved = line
        if verb in REF_VERBS and REF.search(resolved):
            parts: list[str] = []
            pos = 0
            target_at = len(line) - len(line[m_verb.end() :].lstrip())
            for m in REF.finditer(resolved):
                if verb == "point" and m.start() != target_at:
                    continue
                parts.append(resolved[pos : m.start()])
                desc = m.group(1) or m.group(2)
                if desc:
                    f = await self.resolver.find(desc)
                    if f is None:
                        return None, f"could not find {desc!r} on screen"
                    if verb == "scroll" and f.role in BUTTON_ROLES - {"AXLink"}:
                        # "terminal" matched the "New Tab (Terminal)" button: nothing scrolls there.
                        f = await self._scroll_point() or f
                    self._ref(f)
                else:
                    f = self.refs.get(m.group(3))
                    if f is None:
                        return None, f"unknown ref {m.group(3)}"
                parts.append(f"{f.x} {f.y}")
                pos = m.end()
            parts.append(resolved[pos:])
            resolved = "".join(parts)
        frame = self.s.ring.newest()
        p = parse_line(resolved, width=frame.width if frame else None, height=frame.height if frame else None)
        if isinstance(p, Rejected):
            return None, f"bad line {line!r}: {p.reason}"
        if p is None:
            return None, f"not a command: {line!r}"
        if p.verb in POINTER:
            pts = (
                [(p.args["x1"], p.args["y1"]), (p.args["x2"], p.args["y2"])]
                if p.verb == "drag"
                else [(p.args["x"], p.args["y"])]
            )
            for x, y in pts:
                near = any(
                    abs(f.x - x) <= RAW_TOLERANCE_PX and abs(f.y - y) <= RAW_TOLERANCE_PX for f in self.refs.values()
                )
                if not near:
                    return None, f'{line!r}: use @"description" or a find ref, not raw coordinates'
        return resolved, None

    async def tool_act(self, lines: list[str] | str = ()) -> dict:
        if isinstance(lines, str):
            lines = [l for l in lines.splitlines() if l.strip()]
        if not lines:
            return {"ok": False, "error": "no lines"}
        # Refuse an oversized batch before taking the turn or sending a line.
        # Running only its first lines and reporting success would make the
        # model retry the whole batch and repeat the part that already ran.
        if len(lines) > ACT_LINE_LIMIT:
            return {"ok": False, "done": [], "error": f"act accepts at most {ACT_LINE_LIMIT} lines. No lines ran."}
        # The checked batch, unchanged across awaits.
        batch = tuple(domain_as_link(close_tab_as_shortcut(x)) for x in spotlight_as_open(tuple(lines)))
        done: list[str] = []
        denials = self.denials
        async with self.act_lock:
            if self.denials != denials:
                return {"ok": False, "done": done, "error": QUEUED_AFTER_DENY}
            if batch == self._approved_batch:
                # A spoken yes makes the model cancel the call it answers, and
                # it may send the same one again: that would close a second tab.
                return {"ok": False, "done": done, "error": ALREADY_ANSWERED}
            if batch == self._last_ran and not all(
                _VERB.match(x) and _VERB.match(x)[1].lower() == "wait" for x in batch
            ):
                return {"ok": False, "done": done, "error": ALREADY_RAN}
            self._batch = batch
            self._last_ran = None
            # One turn for the whole batch: a typed request, an instant
            # command or a delegated task cannot start between two lines
            # (while the next target is looked up) and act in the middle.
            with self.s.live_turn() as held:
                if not held:
                    return {
                        "ok": False,
                        "done": done,
                        "error": "busy: another action is running (task stop to cancel it)",
                    }
                for line in batch:
                    resolved, err = await self._resolve_line(line.strip())
                    if err:
                        return {"ok": False, "done": done, "error": err}
                    out = await self.s.live_act([resolved])
                    status = out[-1] if out else "no result"
                    done.append(status)
                    self.last_act_t = self.s.clock.now()
                    if act_failed(status):
                        if act_denied(status):
                            self.denials += 1
                        if "open_not_found" in status and not self.s.target_app and (names := app_names()):
                            # Speech spells app names by ear ("Seamox" for cmux): let the model pick.
                            status += ". Apps on this Mac: " + ", ".join(names)
                        return {"ok": False, "done": done, "error": status}
                    if len(done) < len(batch) and any(
                        self._tool_tasks.get(cid) is asyncio.current_task() for cid in self._kept
                    ):
                        # The model cancelled this batch while the user answered
                        # its prompt: only the confirmed line was still wanted.
                        return {"ok": False, "done": done, "error": "stopped after the confirmed line"}
        self._last_ran = batch
        front = getattr(self.s, "state", {}).get("frontmost_app")
        return {"ok": True, "done": done, **({"front_app": front} if front else {})}

    async def tool_draw(self, lines: list[str] | str = ()) -> dict:
        """Draw lines only (draw.py), through the same path as act: the brain's
        draw limits, the client's checks. @"target" becomes its centre."""
        if isinstance(lines, str):
            lines = [l for l in lines.splitlines() if l.strip()]
        if not lines:
            return {"ok": False, "error": "no lines"}
        frame = self.s.ring.newest()
        ready: list[str] = []
        for line in lines[:12]:
            line = line.strip()
            while m := REF.search(line):
                desc = m.group(1) or m.group(2)
                f = await self.resolver.find(desc) if desc else self.refs.get(m.group(3))
                if f is None:
                    return {"ok": False, "error": f"could not find {desc or m.group(3)!r} on screen"}
                if desc:
                    self._ref(f)
                line = line[: m.start()] + f"{f.x} {f.y}" + line[m.end() :]
            p = parse_line(line, width=frame.width if frame else None, height=frame.height if frame else None)
            if not isinstance(p, Command) or p.verb not in draw.ALL_DRAW_VERBS:
                reason = p.reason if isinstance(p, Rejected) else "not a draw line"
                return {"ok": False, "error": f"{line!r}: {reason}"}
            ready.append(p.raw)
        denials = self.denials
        async with self.act_lock:
            if self.denials != denials:
                return {"ok": False, "done": [], "error": QUEUED_AFTER_DENY}
            out = await self.s.live_act(ready)
            if any(act_denied(o) for o in out):
                self.denials += 1
        failed = any(o.startswith("busy") or "denied" in o or "error" in o or "not drawn" in o for o in out)
        return {"ok": not failed, "done": out}

    async def tool_check(self, question: str = "") -> dict:
        if self.act_lock.locked() or self.last_act_t is not None:
            # A backend can send act and check together. Wait for the action
            # to finish without holding the action lock while the screen catches up.
            def ready(f: Frame) -> bool:
                return not self.act_lock.locked() and (self.last_act_t is None or f.t > self.last_act_t + 0.15)

            if await self.s.ring.wait_for(ready, timeout=1.2) is None:
                return {"ok": False, "error": "no fresh screen frame after the action"}
        frame = self.s.ring.newest()
        if frame is None:
            return {"ok": False, "error": "no screen frame"}
        if getattr(self.decider, "name", "") == "local":
            # The offline checker cannot see the screen: it answered "yes" to everything.
            return {"ok": False, "error": "no screen checker is set up: look at the newest video frame yourself"}
        q = Question(name="check", kind="predicate", instructions=question or "Is the task done?")
        async with asyncio.timeout(8):
            answers = await self.decider.decide([q], images=[frame])
        self.metrics.decisions += 1
        p = answers[0].probability if answers else None
        if p is None:
            return {"ok": False, "error": "no answer"}
        return {"ok": True, "answer": "yes" if p >= 0.5 else "no", "probability": round(p, 2)}

    async def tool_windows(self) -> dict:
        if self.s.target_app:  # Private mode shares one app only: never list the others
            return {"ok": False, "error": "Private mode shares only one app"}
        return await asyncio.to_thread(open_windows.list_windows)

    async def tool_say(self, text: str = "") -> dict:
        await self.s.emit("say", text=text[:300])
        return {"ok": True}

    async def tool_task(self, op: str = "status", text: str = "") -> dict:
        s = self.s
        if op == "delegate":
            if not text.strip():
                return {"ok": False, "error": "delegate needs text"}
            try:
                # The live model wrote this text: never a user task for memory.
                t = await s.start(text, user=False)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            watcher = asyncio.create_task(self._watch_delegate(t["task_id"]))
            self.tasks.add(watcher)
            watcher.add_done_callback(self.tasks.discard)
            return {
                "ok": True,
                "task_id": t["task_id"],
                "state": t["state"],
                "note": "the planner is working; you will get a note when it ends",
            }
        if op == "add":
            t = s.tasks.add(text)
            await s.publish_tasks()
            return {"ok": True, "task_id": t.id}
        if op == "stop":
            await s.stop()
            return {"ok": True}
        return {"ok": True, "tasks": [s.describe(t) for t in s.tasks.recent(8)]}

    async def _watch_delegate(self, task_id: int) -> None:
        job = self.s.job
        if job is not None:
            await asyncio.gather(job, return_exceptions=True)
        if self.closed:
            return
        d = self.s.describe(self.s.tasks.get(task_id))
        note = (d.get("notes") or [""])[-1]
        await self.backend.send_text(f"[Freefall note] Delegated task #{task_id} ended ({d['state']}): {note}"[:500])

    # ----------------------------------------------------------------- report
    def _trace(self, entry: dict[str, Any]) -> None:
        """Keep a trace entry, and with log_sessions on also write it to the
        session's JSONL log as it happens: without it, what Live heard, said
        and did is lost when the session ends (only the bench saved it)."""
        self.trace.append(entry)
        telemetry = getattr(self.s, "telemetry", None)
        if telemetry is None:
            return
        try:
            telemetry.event("live", **_scrubbed(entry))
        except (OSError, ValueError) as exc:
            # A full disk or a closed log must never stop Live from hearing
            # "stop" or answering a tool call. Say it once.
            if not self._trace_failed:
                self._trace_failed = True
                print(f"Could not write the Live trace: {type(exc).__name__}", file=sys.stderr, flush=True)

    def summary(self) -> dict[str, Any]:
        m = self.metrics
        mins = max(1e-6, (self.s.clock.now() - m.started_t) / 60)
        return {
            "provider": self.backend.name,
            "frames_sent": m.frames_sent,
            "frames_per_min": round(m.frames_sent / mins, 1),
            "crops_sent": m.crops_sent,
            "audio_s": round(m.audio_s, 1),
            "tool_calls": len(m.tool_calls),
            "usage": json.loads(json.dumps(m.usage.__dict__)),
            "cost_usd": round(m.usage.cost(self.backend.model) + mins * PER_MINUTE.get(self.backend.model, 0.0), 5),
            "resolver": dict(self.resolver.stats),
            "decisions": m.decisions,
            "interrupts": m.interrupts,
            "errors": m.errors[-5:],
        }
