"""The finger-routine pedal of kinesthetic collection (default pedal a).

With --arm-mode gravity-comp the TRIMI hand on the arm is read torque-off, so
the operator shapes the fingers by hand. The routine pedal adds:

- tap: the hand worker turns hand torque on and moves the fingers to the saved
  routine pose (at the follower motion profile), holding them there;
- tap again: hand torque off, the fingers are free to backdrive again;
- hold --hand-routine-save-hold-s (default 2 s): the current measured finger
  pose becomes the routine pose, saved in --hand-routine-file for later runs.
  The fingers do not move.

A tap acts on release, so a hold that saves never starts a move first. Every
other pedal starts, saves and deletes episodes exactly as before. Recording
continues during a hold; each episode's metadata lists the holds and releases.

The pose is in calibrated radians, so it is saved with the hand YAML's home
offsets: after a re-homing the old pose is ignored (with a warning) until a new
one is saved, instead of driving the fingers somewhere else.
"""
from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import time
from typing import Sequence

import numpy as np

ROUTINE = "routine"
EPISODE = "episode"


class StaleRoutinePose(ValueError):
    """The saved pose belongs to another homing (home offsets) of the hand."""


def home_offsets(hand_config: Path, motor_ids: Sequence[int]) -> dict[str, float]:
    """The hand YAML's home offsets (rad) by motor ID: the homing a pose is valid for."""
    from .hand_common import load_hand_config

    config = load_hand_config(Path(hand_config).expanduser(), "unused", list(motor_ids))
    return {str(int(motor_id)): float(offset) for motor_id, offset in zip(config.motor_ids, config.home_offsets_array)}


def load_pose(path: Path, motor_ids: Sequence[int], offsets: dict[str, float] | None = None) -> np.ndarray | None:
    """The saved routine pose in motor_ids order, or None if there is no file.

    With offsets, a pose saved under other home offsets raises StaleRoutinePose.
    """
    path = Path(path).expanduser()
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    saved_ids = [int(motor_id) for motor_id in payload.get("motor_ids", [])]
    if saved_ids != [int(motor_id) for motor_id in motor_ids]:
        raise ValueError(f"{path}: saved for motors {saved_ids}, but the active motors are {list(motor_ids)}; "
                         "hold the routine pedal to save a new pose, or pass another --hand-routine-file")
    pose = np.asarray(payload.get("positions_rad"), dtype=np.float64)
    if pose.shape != (len(saved_ids),) or not np.isfinite(pose).all():
        raise ValueError(f"{path}: positions_rad must be one finite value per motor")
    if offsets is not None:
        saved = payload.get("home_offsets") or {}
        changed = [motor for motor, offset in offsets.items()
                   if motor not in saved or abs(float(saved[motor]) - offset) > 1e-9]
        if changed:
            detail = ", ".join(f"motor {motor} {saved.get(motor, 'unrecorded')} -> {offsets[motor]:g}"
                               for motor in changed)
            raise StaleRoutinePose(f"{path} was saved under other home offsets ({detail})")
    return pose


def save_pose(path: Path, pose: Sequence[float], motor_ids: Sequence[int], hand_config: Path | None = None,
              offsets: dict[str, float] | None = None) -> None:
    """Write the routine pose atomically: an interrupted save keeps the previous one."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "motor_ids": [int(motor_id) for motor_id in motor_ids],
        "positions_rad": [float(value) for value in pose],
        "saved": datetime.now().isoformat(timespec="seconds"),
        "hand_config": None if hand_config is None else str(hand_config),
        "home_offsets": offsets,
    }
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def format_pose(pose: Sequence[float]) -> str:
    return " ".join(f"{float(value):.3f}" for value in pose)


class HandRoutinePedal:
    """Take the routine key's presses out of the pedal stream and act on them.

    The trigger must report every key with no debounce of its own: presses are
    debounced here per group (routine key, episode keys), so a routine tap never
    swallows an episode press. Hold and release are asked of the hand worker
    through SharedState; it owns the hand's serial bus.
    """

    def __init__(self, pedal, shared, routine_code: int, path: Path, motor_ids: Sequence[int], *,
                 save_hold_s: float, debounce_s: float, episode_code: int | None = None,
                 hand_config: Path | None = None, hold_motor_ids: Sequence[int] = ()) -> None:
        self.pedal = pedal
        self.shared = shared
        self.routine_code = int(routine_code)
        self.path = Path(path).expanduser()
        self.motor_ids = tuple(int(motor_id) for motor_id in motor_ids)
        self.save_hold_s = save_hold_s
        self.debounce_s = debounce_s
        self.episode_code = episode_code  # only this key controls episodes, if set
        self.hand_config = hand_config
        self.hold_motor_ids = tuple(int(motor_id) for motor_id in hold_motor_ids)
        self.offsets = None if hand_config is None else home_offsets(hand_config, self.motor_ids)
        try:
            self.pose = load_pose(self.path, self.motor_ids, self.offsets)  # a bad file fails before the workers start
        except StaleRoutinePose as exc:
            print(f"WARNING: ignoring the saved routine finger pose: {exc}. The hand was re-homed; "
                  "shape the fingers and hold the routine pedal to save a new pose.", flush=True)
            self.pose = None
        self.holding = False
        self.down = False  # the routine key is down and its tap or hold is undecided
        self.last_press: dict[str, float] = {}

    def describe(self) -> str:
        from scripts.piper_api.foot_pedal import KEY_NAMES

        name = KEY_NAMES.get(self.routine_code, self.routine_code)
        saved = f"saved in {self.path}" if self.pose is not None else f"none saved yet; it will go to {self.path}"
        motors = " ".join(map(str, self.hold_motor_ids)) or "none"
        return (f"pedal {name} = finger routine (tap: hold motors {motors} at the routine pose with torque on, "
                f"tap again: torque off; hold {self.save_hold_s:g} s: save the current finger pose; {saved}). "
                "Every other pedal starts, saves and deletes episodes.")

    def episode_presses(self, events):
        """The episode keys' presses among events; acts on the routine key."""
        presses = []
        for event in events:
            code = getattr(event, "code", None)
            if code != self.routine_code and self.episode_code is not None and code != self.episode_code:
                continue
            group = ROUTINE if code == self.routine_code else EPISODE
            now = time.monotonic()
            if now - self.last_press.get(group, -math.inf) < self.debounce_s:
                continue
            self.last_press[group] = now
            if group == EPISODE:
                presses.append(event)
            else:
                self.down = True
        if self.down:
            held = self.pedal.held_s(self.routine_code)  # updated by the poll that returned events
            if held is None:
                self.down = False
                self.toggle()
            elif held >= self.save_hold_s:
                self.down = False  # its release does nothing
                self.save()
        return presses

    def toggle(self) -> None:
        if self.holding:
            self.shared.request_hand_hold(None)
            self.holding = False
            print("Routine pedal: releasing the fingers (hand torque off).", flush=True)
        elif self.pose is None:
            print(f"Routine pedal: no finger pose saved yet. Shape the fingers and hold the routine pedal "
                  f"{self.save_hold_s:g} s to save it.", flush=True)
        else:
            self.shared.request_hand_hold(self.pose)
            self.holding = True
            print(f"Routine pedal: torque on for motors {' '.join(map(str, self.hold_motor_ids))}, moving them "
                  "to the routine pose and holding them; "
                  "tap again to release.", flush=True)

    def save(self) -> None:
        pose = self.shared.latest_hand_target()  # the hand worker's latest measured positions
        if pose is None:
            print("Routine pedal: no hand reading yet; nothing saved.", flush=True)
            return
        try:
            save_pose(self.path, pose, self.motor_ids, self.hand_config, self.offsets)
        except OSError as exc:  # a failed save must not stop collection
            print(f"WARNING: could not save the routine finger pose to {self.path}: {exc}", flush=True)
            return
        self.pose = np.asarray(pose, dtype=np.float64)
        print(f"Routine pedal held {self.save_hold_s:g} s: saved the current finger pose as the routine pose "
              f"in {self.path}: {format_pose(self.pose)}", flush=True)
