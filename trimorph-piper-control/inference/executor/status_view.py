"""Live DAgger status window: who controls the robot now, and a policy/takeover timeline.

executor.py --dagger opens it by default (--no-dagger-status turns it off). The
banner shows the current state (at start, policy running, takeover, handoff,
returning) in that state's color; the timeline below draws the current rollout
and the last few saved ones on one time axis, each span colored by who was in
control. Spans follow export_segments.control_labels, so the window shows the
labels the exported frames will get:

  policy   blue    the policy drives the robot
  takeover orange  the operator drives (arm and hand, or the hand only with
                   --dagger-hand-only, where the policy keeps the arm)
  handoff  yellow  a kinesthetic takeover before "active": the arm is held by the
                   releasing position hold and nobody drives it

render() is pure (a snapshot dict in, a BGR image out); StatusWindow shows it
with OpenCV from the main thread, rate-limited, and never raises on a missing
display: it warns once and turns itself off.
"""
from __future__ import annotations

import math
import time

import numpy as np

def resumed_label(t, takeovers, intervals, kind):
    """export_segments.control_labels for one time in a rollout whose takeovers were handed back."""
    for start, resume in takeovers:
        if start <= t and (resume is None or t < resume):
            break
    else:
        return "policy"
    within = [(a, b) for a, b in intervals if a >= start and (resume is None or a < resume)]
    if any(a <= t <= b for a, b in within):
        return "human"
    if kind != "kinesthetic":
        return "human"
    if resume is None and within and t >= min(a for a, _ in within):
        return "human"  # the final takeover: its freeze after the end pedal stays human
    return "handoff"  # before "active", or the freeze before the policy resumes


def resumed_spans(start_ns, end_ns, takeovers, intervals, kind):
    cuts = {start_ns, end_ns}
    for pair in [*takeovers, *intervals]:
        cuts.update(x for x in pair if x is not None and start_ns < x < end_ns)
    cuts = sorted(cuts)
    spans = []
    for a, b in zip(cuts, cuts[1:]):
        label = resumed_label((a + b) // 2, takeovers, intervals, kind)
        if spans and spans[-1][0] == label:
            spans[-1] = (label, spans[-1][1], b)
        else:
            spans.append((label, a, b))
    return spans


# BGR
COLORS = {"policy": (215, 130, 40), "human": (30, 140, 245), "handoff": (40, 210, 240),
          "waiting": (110, 110, 110), "returning": (150, 110, 120)}
LABEL_NAMES = {"policy": "policy", "human": "takeover", "handoff": "handoff"}
OUTCOME_COLORS = {"success": (90, 200, 70), "failure": (70, 70, 230), "discard": (150, 150, 150),
                  "interrupted": (150, 150, 150)}
BACKGROUND = (32, 32, 32)
TRACK = (60, 60, 60)
TEXT = (235, 235, 235)
DIM = (170, 170, 170)
WIDTH = 960
BANNER_H = 96
ROW_H = 30
LABEL_W = 190
HISTORY = 6
MIN_AXIS_S = 10.0


def control_spans(start_ns, end_ns, *, takeover_ns=None, intervals=(), open_interval=None, kind="kinesthetic",
                  hand_only=False, takeovers=()):
    """[(label, start_ns, end_ns)] covering [start_ns, end_ns], labeled as export_segments.control_labels.

    intervals are the closed human intervals; open_interval is the start of one
    still open, which runs to end_ns. takeovers are full takeovers [start, resume]
    (resume None: to the end); one handed back to the policy makes control alternate.
    """
    if end_ns <= start_ns:
        return []
    closed = [list(interval) for interval in intervals]
    if open_interval is not None:
        closed.append([open_interval, end_ns])
    if not hand_only and any(resume is not None for _, resume in takeovers):
        return resumed_spans(start_ns, end_ns, takeovers, closed, kind)
    if hand_only:
        # The takeover pedal toggles the hand: human within each interval, policy between.
        spans, cursor = [], start_ns
        for begin, finish in closed:
            begin, finish = max(begin, start_ns), min(finish, end_ns)
            if begin > cursor:
                spans.append(("policy", cursor, begin))
            if finish > max(begin, cursor):
                spans.append(("human", max(begin, cursor), finish))
            cursor = max(cursor, finish)
        if end_ns > cursor:
            spans.append(("policy", cursor, end_ns))
        return spans
    active = min((begin for begin, _ in closed), default=None)
    takeover = takeover_ns or active
    if takeover is None:
        return [("policy", start_ns, end_ns)]
    takeover = min(max(takeover, start_ns), end_ns)
    spans = [("policy", start_ns, takeover)] if takeover > start_ns else []
    if kind == "kinesthetic":
        # Until "active" the arm is held by the releasing hold and the hand is limp.
        handoff_end = end_ns if active is None else min(max(active, takeover), end_ns)
        if handoff_end > takeover:
            spans.append(("handoff", takeover, handoff_end))
        if end_ns > handoff_end:
            spans.append(("human", handoff_end, end_ns))
    elif end_ns > takeover:
        spans.append(("human", takeover, end_ns))
    return spans


def relative_spans(spans, start_ns):
    """Spans in seconds from the rollout start."""
    return [(label, (begin - start_ns) / 1e9, (finish - start_ns) / 1e9) for label, begin, finish in spans]


def nice_step(span_s, ticks=8):
    raw = span_s / ticks
    magnitude = 10 ** math.floor(math.log10(raw))
    for factor in (1, 2, 5, 10):
        if raw <= factor * magnitude:
            return factor * magnitude
    return 10 * magnitude


def render(snapshot, width=WIDTH):
    """BGR image of a status snapshot (see DaggerSession.status_snapshot)."""
    import cv2

    history = list(snapshot.get("history", ()))[:HISTORY]
    rows = 1 + HISTORY
    height = BANNER_H + 76 + rows * ROW_H + 44
    image = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    font, bold = cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX

    def text(value, x, y, scale=0.55, color=TEXT, face=font, thickness=1):
        cv2.putText(image, str(value), (int(x), int(y)), face, scale, color, thickness, cv2.LINE_AA)

    # Banner: the current state.
    phase = snapshot.get("phase", "waiting")
    cv2.rectangle(image, (0, 0), (width, BANNER_H), COLORS.get(phase, COLORS["waiting"]), -1)
    text(snapshot.get("title", ""), 20, 44, 1.15, (255, 255, 255), bold, 2)
    text(snapshot.get("detail", ""), 22, 78, 0.6, (255, 255, 255))

    # Info line and legend.
    counts = snapshot.get("counts", {})
    episode = snapshot.get("episode")
    info = (f"Episode {episode}  |  {snapshot.get('elapsed_s', 0.0):5.1f} s  |  " if episode is not None else "")
    info += (f"saved: {counts.get('success', 0)} success, {counts.get('failure', 0)} failure  |  "
             f"{counts.get('takeover', 0)} with a takeover  |  {counts.get('discard', 0)} discarded")
    text(info, 20, BANNER_H + 30, 0.55)
    x = 20
    for label in ("policy", "human", "handoff"):
        if label == "handoff" and not snapshot.get("show_handoff", True):
            continue
        cv2.rectangle(image, (x, BANNER_H + 46), (x + 18, BANNER_H + 62), COLORS[label], -1)
        name = LABEL_NAMES[label]
        if label == "human" and snapshot.get("hand_only"):
            name = "takeover (hand)"
        text(name, x + 26, BANNER_H + 60, 0.5, DIM)
        x += 40 + 11 * len(name)

    # Timeline: the current rollout first, then saved ones, on one time axis.
    current = snapshot.get("current")
    lengths = [snapshot.get("elapsed_s", 0.0) if current is not None else 0.0]
    lengths += [entry.get("duration_s", 0.0) for entry in history]
    axis_s = max(MIN_AXIS_S, *lengths)
    step = nice_step(axis_s)
    axis_s = math.ceil(axis_s / step) * step
    x0, x1 = LABEL_W, width - 24
    scale = (x1 - x0) / axis_s
    top = BANNER_H + 76

    def bar(row, spans, label, label_color, thick):
        y = top + row * ROW_H
        pad = 4 if thick else 8
        cv2.rectangle(image, (x0, y + pad), (x1, y + ROW_H - pad), TRACK, -1)
        for name, begin, finish in spans:
            left = x0 + int(round(begin * scale))
            right = max(left + 1, x0 + int(round(finish * scale)))
            cv2.rectangle(image, (left, y + pad), (min(right, x1), y + ROW_H - pad), COLORS[name], -1)
        text(label, 20, y + ROW_H - 9, 0.5, label_color)

    if current is not None:
        bar(0, current, f"ep {episode}  (now)", TEXT, True)
        end = x0 + int(round(snapshot.get("elapsed_s", 0.0) * scale))
        cv2.line(image, (end, top + 1), (end, top + ROW_H - 1), (255, 255, 255), 2)
    else:
        text("no rollout running", 20, top + ROW_H - 9, 0.5, DIM)
    for row, entry in enumerate(history, start=1):
        outcome = entry.get("outcome", "")
        bar(row, entry.get("spans", ()), f"ep {entry.get('index')}  {outcome}",
            OUTCOME_COLORS.get(outcome, DIM), False)
    axis_y = top + rows * ROW_H + 6
    cv2.line(image, (x0, axis_y), (x1, axis_y), DIM, 1)
    tick = 0.0
    while tick <= axis_s + 1e-9:
        tx = x0 + int(round(tick * scale))
        cv2.line(image, (tx, axis_y), (tx, axis_y + 5), DIM, 1)
        text(f"{tick:g}s", tx - 10, axis_y + 22, 0.42, DIM)
        tick += step
    return image


class StatusWindow:
    """Show status snapshots in an OpenCV window, at most every period_s; main thread only.

    New HighGUI windows open where the window manager puts them and do not take
    focus, so the wrist camera window (--show) opens almost on top of this one.
    Once `beside` (the camera window's name) has settled, this window moves to its
    right; without one, to the top left. Window managers ignore a move before a
    window's first draw, and move a new window during its first draws, hence the wait.
    """

    PLACE_WAIT_DRAWS = 30  # draws (about 3 s) to wait for the `beside` window before using the top left
    SETTLED_DRAWS = 3  # draws `beside` must keep the same position before this window moves beside it

    def __init__(self, cv2, name="DAgger status", period_s=0.1, beside=None):
        self.cv2 = cv2
        self.name = name
        self.period_s = period_s
        self.beside = beside
        self.next_update = 0.0
        self.enabled = True
        self.placed = False
        self.draws = 0
        self.beside_rect = None
        self.beside_still = 0

    @classmethod
    def open(cls, name="DAgger status", period_s=0.1, beside=None):
        """The window, or None (with a warning) when OpenCV cannot open one, e.g. without a display."""
        try:
            import cv2

            cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
            where = f"right of '{beside}'" if beside else "at the top left of the screen"
            print(f"DAgger status window open: '{name}', {where}.", flush=True)
            return cls(cv2, name, period_s, beside)
        except Exception as exc:
            print(f"WARNING: no DAgger status window ({exc!r}); continuing without it.", flush=True)
            return None

    def place(self):
        """Move clear of the `beside` window once it has drawn (see the class docstring)."""
        cv2 = self.cv2
        if self.beside:
            try:
                x, y, width, _ = cv2.getWindowImageRect(self.beside)
            except Exception:  # not created yet
                width = 0
            if width > 0:
                rect = (x, y, width)
                self.beside_still = self.beside_still + 1 if rect == self.beside_rect else 0
                self.beside_rect = rect
                if self.beside_still >= self.SETTLED_DRAWS:
                    cv2.moveWindow(self.name, x + width + 20, max(0, y - 40))
                    self.placed = True
                    return
            if self.draws < self.PLACE_WAIT_DRAWS:
                return
        cv2.moveWindow(self.name, 0, 0)
        self.placed = True

    def update(self, snapshot, force=False):
        """snapshot: a dict, or a callable returning one (only called when the window redraws)."""
        if not self.enabled:
            return
        now = time.monotonic()
        if not force and now < self.next_update:
            return
        self.next_update = now + self.period_s
        try:
            self.cv2.imshow(self.name, render(snapshot() if callable(snapshot) else snapshot))
            self.cv2.waitKey(1)  # Keys are ignored: stopping stays with Ctrl-C and the pedals.
            self.draws += 1
            if not self.placed and self.draws > 1:
                self.place()
        except Exception as exc:
            self.enabled = False
            print(f"WARNING: DAgger status window failed ({exc!r}); continuing without it.", flush=True)

    def close(self):
        if self.enabled:
            try:
                self.cv2.destroyWindow(self.name)
            except Exception:
                pass
        self.enabled = False
