"""Execute 19D policy chunks on Trimorph + Piper, using collection coordinates.

By default the request/reply loop is synchronous: prediction latency remains a
pause between chunks, and the timings expose that cost. --async-inference
overlaps prediction with playback and replaces the old tail at an action boundary.
It is mutually exclusive with --rtc, which runs real-time
chunking instead (run_rtc, inference/predictor/rtc.py): the next chunk is
requested while the current one executes and is guided to continue it, so the
arm does not stop between chunks. Before the first observation the arm ramps
in joint space to the
named start --start-home (default home_4c, from collection config.py) or
--start-joints-deg or a logged --start-id, optionally offset by a random flange
pose change (--start-jitter-mm / --start-jitter-deg, off by default), then the
hand moves to that start's median demo hand pose. Every start reached is
appended to output/executor_starts.jsonl with an id that --start-id repeats;
--no-start-move skips both. While the policy runs, a foot-pedal press stops it,
returns the arm and hand to that start, and a second press resumes the policy.
--traj-view draws the dataset's demonstrated trajectories with the live EEF pose.
No leader-to-follower retargeting is used.
--dagger DATASET_ROOT (inference/executor/dagger.py) records every rollout and,
on the takeover pedal, hands the rest of the episode to the operator by
teleoperation or kinesthetic teaching (HG-DAgger). With --dagger-hand-only it
hands over only the hand and the policy keeps driving the arm.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
import csv
from datetime import datetime
import hashlib
import json
from dataclasses import replace
import math
from pathlib import Path
import select
import signal
import socket
import sys
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

CONTROL_ROOT = Path(__file__).resolve().parents[2]
if str(CONTROL_ROOT) not in sys.path:
    sys.path.insert(0, str(CONTROL_ROOT))

from inference import protocol
from inference.executor.async_predictor import AsyncPredictor
from data_collection.collection import config as defaults

MOTOR_IDS = tuple(defaults.TRIMORPH_MOTOR_IDS)
# Euclidean XYZ distance in meters, including observation -> first action.
MAX_EEF_JUMP_M = 0.15
# Hand restore at each (re)start, see RobotIO.restore_hand.
DXL_ADDR_POSITION_P_GAIN = 84  # Dynamixel X-series control table (RAM; factory value after a reboot)
HAND_REBOOT_WAIT_S = 1.0
# Independent per-action EMA for the arm pose and hand motor positions.
# filtered = alpha * target + (1 - alpha) * previous; 1.0 disables smoothing.
ARM_ACTION_EMA_ALPHA = 0.35 # action[:6]: XYZ + rotation vector
HAND_ACTION_EMA_ALPHA = 0.85  # action[6:]: 13 hand motor positions
# Scale hand displacement from each chunk's observation before EMA.
# Arm targets always retain scale 1.0.
HAND_ACTION_SCALE = 1.1
# Per-motor overrides for hand displacement scaling (before EMA).
# None inherits HAND_ACTION_SCALE; a number replaces it, rather than multiplying it.
HAND_JOINT_ACTION_SCALES: dict[int, float | None] = {
    0: None,  # Thumb
    1: None,
    2: None,
    3: None,
    4: None,  # Index
    5: None,
    6: None,
    7: 1.25 ,#1.3,  # Middle
    8: None,
    9: None,
    10: None,  # Ring
    11: None,
    12: None#1.3,
}
# --rtc: the expected inference delay is the most actions executed while waiting
# for any of this many recent replies (the paper's conservative max).
RTC_DELAY_HISTORY = 10
# TriMi on the bench rig; the collection defaults are placeholders for the glove.
DEFAULT_HAND_API_REPO = CONTROL_ROOT.parent / "trimorph_hand_api"
DEFAULT_HAND_CONFIG = CONTROL_ROOT / "config" / "xl330_test_config.yaml"
# Every start the executor reaches, one JSON object per line; --start-id repeats one.
DEFAULT_START_LOG = CONTROL_ROOT / "output" / "executor_starts.jsonl"
# One folder per run: piper.csv (one row per joint feedback frame), commands.csv, events.csv, chunks.npz.
DEFAULT_RUN_LOG_ROOT = CONTROL_ROOT / "output" / "executor_runs"
# Poll rate of the Piper log: data collection's, above the arm's joint feedback rate,
# so that deduplication on the CAN receive time keeps every frame.
PIPER_LOG_HZ = defaults.DEFAULT_PIPER_RATE_HZ
EULER_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")
PIPER_LOG_FIELDS = ("monotonic_ns", "joint_timestamp_s", "joint_rx_monotonic_ns", *(f"joint_{i}" for i in range(1, 7)),
                    *(f"vel_{i}" for i in range(1, 7)), *(f"current_{i}" for i in range(1, 7)),
                    "fw_timestamp_s", *(f"fw_{name}" for name in EULER_FIELDS),
                    "arm_status", "motion_status")
JOINT_CONTROL_FIELDS = ("sigma", "damping", "step_scale", "pos_err_mm", "rot_err_deg")
COMMAND_LOG_FIELDS = ("monotonic_ns", "cycle", "index", *(f"raw_{name}" for name in EULER_FIELDS),
                      *EULER_FIELDS, *(f"cmd_joint_{i}" for i in range(1, 7)), *JOINT_CONTROL_FIELDS)
HAND_COMMAND_LOG_FIELDS = ("monotonic_ns", "cycle", "index", "clipped_motor_ids",
                           *(f"{stage}_{i}_rad" for stage in ("policy", "reference", "scaled", "filtered", "clipped")
                             for i in MOTOR_IDS))
HAND_WRITE_LOG_FIELDS = ("started_monotonic_ns", "finished_monotonic_ns",
                        *(f"target_{i}_rad" for i in MOTOR_IDS))
HAND_TELEMETRY_LOG_FIELDS = ("started_monotonic_ns", "finished_monotonic_ns", "error",
                            *(f"{quantity}_{i}_{unit}" for quantity, unit in
                              (("position", "rad"), ("velocity", "rad_s"), ("current", "ma")) for i in MOTOR_IDS))
OBSERVATION_LOG_FIELDS = ("monotonic_ns", "cycle", "read_started_monotonic_ns", "read_finished_monotonic_ns",
                          "frame_received_monotonic_ns", "frame_age_ms", "anchor_source",
                          *(f"measured_{name}" for name in EULER_FIELDS),
                          *(f"anchor_{name}" for name in EULER_FIELDS), *(f"hand_{i}_rad" for i in MOTOR_IDS),
                          *(f"measured_hand_{i}_rad" for i in MOTOR_IDS))
EVENT_LOG_FIELDS = ("monotonic_ns", "cycle", "event", "detail")
DEFAULT_TRAJ_DATASET = CONTROL_ROOT / "data_trimorph_hand_mocap_quest_4"
DEFAULT_HAND_PORT = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTBEO9P0-if00-port0"


def write_log_csv(path, fields, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def vector(value, size, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite vector of shape ({size},)")
    return result


def pose_to_policy(pose):
    """Piper XYZ/Euler xyz radians -> policy XYZ/rotation-vector radians."""
    pose = vector(pose, 6, "Piper pose")
    return np.concatenate((pose[:3], Rotation.from_euler("xyz", pose[3:]).as_rotvec()))


def pose_to_piper(pose):
    """Policy XYZ/rotation-vector radians -> Piper XYZ/Euler xyz radians."""
    pose = vector(pose, 6, "policy pose")
    return np.concatenate((pose[:3], Rotation.from_rotvec(pose[3:]).as_euler("xyz")))


def jitter_start_joints(joints_deg, radius_m, angle_deg, rng, attempts=50):
    """Joints for a random flange pose within radius_m and angle_deg of the start's pose.

    The offset is uniform in a ball (position) and in a rotation-vector ball
    (orientation, base frame), solved by IK seeded at the start joints and checked
    with replay's joint margins, wrist margin, and Jacobian limit.
    Returns (joints_deg, offset_m, angle_deg).
    """
    joints_deg = vector(joints_deg, 6, "start joints")
    if radius_m <= 0 and angle_deg <= 0:
        return joints_deg, 0.0, 0.0
    from scipy.optimize import least_squares
    from data_collection.replay_actions import Limits, check_joints, piper_model

    fk, bounds = piper_model()
    limits = Limits()
    margin = np.radians(limits.joint_margin_deg)
    lower, upper = bounds[:, 0] + margin, bounds[:, 1] - margin
    seed = np.radians(joints_deg)
    start = fk(seed)
    start_rotation = Rotation.from_euler("xyz", start[3:])

    def ball(radius):
        direction = rng.normal(size=3)
        return direction / np.linalg.norm(direction) * radius * rng.uniform() ** (1 / 3)

    for _ in range(attempts):
        offset = ball(radius_m)
        turn = Rotation.from_rotvec(ball(np.radians(angle_deg)))
        position, rotation = start[:3] + offset, turn * start_rotation

        def residual(q):
            pose = fk(q)
            return np.r_[pose[:3] - position, .2 * (Rotation.from_euler("xyz", pose[3:]) * rotation.inv()).as_rotvec()]

        solution = least_squares(residual, np.clip(seed, lower, upper), bounds=(lower, upper), max_nfev=150,
                                 ftol=1e-10, xtol=1e-10, gtol=1e-10)
        error = residual(solution.x)
        if np.linalg.norm(error[:3]) > .0005 or np.linalg.norm(error[3:]) / .2 > np.radians(.2):
            continue
        try:
            check_joints(solution.x, bounds, fk, limits)
        except ValueError:
            continue
        return np.degrees(solution.x), float(np.linalg.norm(offset)), float(np.degrees(turn.magnitude()))
    raise RuntimeError(f"No valid IK for a random start offset in {attempts} attempts; reduce the start jitter")


def load_start_log(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_start_log(path, record):
    """Append a start record with the next id; return that id."""
    path = Path(path)
    record = {"id": len(load_start_log(path)), **record}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as log:
        log.write(json.dumps(record) + "\n")
    return record["id"]


def start_base(args):
    """Return start joints, the saved hand start, and its display label."""
    profile = getattr(args, "task_start_profile", None)
    if getattr(args, "start_profile", None) is not None:
        return vector(profile["arm"]["joints_deg"], 6, "task start joints"), profile, profile["task"]
    if args.start_joints_deg:
        return vector(args.start_joints_deg, 6, "start joints"), args.start_home, "custom"
    if args.start_id is not None:
        record = getattr(args, "saved_start_record", None)
        if record is None:
            record = load_start_log(args.start_log)[args.start_id]
        hand_start = profile if profile is not None else record["hand_start"]
        return vector(record["joints_deg"], 6, "logged start joints"), hand_start, f"start #{args.start_id}"
    return vector(defaults.PIPER_START_JOINTS_DEG[args.start_home], 6, "start joints"), args.start_home, args.start_home


def task_hand_positions(profile):
    """Map a task's measured hand start into the executor's motor order."""
    hand = profile["hand"]
    positions = dict(zip(hand["motor_ids"], hand["positions_rad"]))
    return vector([positions[motor] for motor in MOTOR_IDS], 13, "task hand start")


def validate_task_start_for_executor(args, profile):
    """Check a recorded start before connecting or enabling any actuator."""
    from data_collection.collection.hand_common import load_hand_config
    from data_collection.collection.task_start import validate_task_start
    from data_collection.replay_actions import piper_model
    from midas_hand_api.config import calibration_sha256

    profile = validate_task_start(profile)
    q = np.radians(vector(profile["arm"]["joints_deg"], 6, "task start joints"))
    _, bounds = piper_model()
    invalid = np.flatnonzero((q < bounds[:, 0]) | (q > bounds[:, 1]))
    if len(invalid):
        raise ValueError("Task start outside SDK joint limits: " + ", ".join(f"J{i+1}" for i in invalid))
    config_path = Path(args.hand_config).expanduser()
    # Includes the homing file, so a start recorded before a rehome is refused.
    actual_hash = calibration_sha256(config_path)
    if actual_hash != profile["hand"]["config_sha256"]:
        raise ValueError("Task start hand calibration differs from --hand-config (or the hand was "
                         "rehomed since); record a new task start with this calibration")
    if not args.no_hand_start:
        config = load_hand_config(config_path, args.hand_port, MOTOR_IDS)
        target = task_hand_positions(profile)
        invalid = np.flatnonzero((target < config.joint_lower_limits_array)
                                | (target > config.joint_upper_limits_array))
        if len(invalid):
            raise ValueError("Recorded task hand start exceeds YAML limits on motors "
                             + ", ".join(str(MOTOR_IDS[i]) for i in invalid)
                             + "; review the start/configuration before replay")


def load_hand_class(api_repo):
    # The Trimorph fork still exports midas_hand_api.MidasHand. Ensure that an
    # unrelated MIDAS installation cannot silently supply the implementation.
    api_repo = Path(api_repo).expanduser().resolve()
    if not (api_repo / "midas_hand_api" / "__init__.py").is_file():
        raise FileNotFoundError(f"Trimorph hand API not found: {api_repo}")
    sys.path.insert(0, str(api_repo))
    import midas_hand_api
    if not Path(midas_hand_api.__file__).resolve().is_relative_to(api_repo):
        raise RuntimeError(f"Wrong hand API loaded: {midas_hand_api.__file__}")
    print(f"Hand API: {midas_hand_api.__file__}")
    return midas_hand_api.MidasHand


class HandCommandWriter:
    """Send the latest hand target at a fixed rate; serialize access to the bus."""

    def __init__(self, hand, hz):
        self.hand = hand
        self.period = 1.0 / hz
        self.lock = threading.RLock()
        self.target = None
        self.run_log = None
        self.telemetry_period = 0.0  # Opt in: extra reads share this writer's serial lock.
        self.next_telemetry = 0.0
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name="hand-command", daemon=True)
        self.thread.start()

    def check_error(self):
        if self.error is not None:
            raise RuntimeError("Hand command writer failed") from self.error

    def submit(self, target):
        with self.lock:
            self.check_error()
            self.target = vector(target, 13, "hand target").copy()

    def pause(self):
        with self.lock:
            self.check_error()
            self.target = None

    def run(self):
        deadline = time.perf_counter()
        try:
            while not self.stop.is_set():
                with self.lock:
                    if self.target is not None:
                        started = time.monotonic_ns()
                        self.hand.set_positions(self.target, clip=True)
                        finished = time.monotonic_ns()
                        if self.run_log is not None:
                            clipped = self.hand.clip_positions(self.target.copy())
                            self.run_log.hand_writes.append({
                                "started_monotonic_ns": started, "finished_monotonic_ns": finished,
                                **{f"target_{i}_rad": float(v) for i, v in zip(MOTOR_IDS, clipped)}})
                            if self.telemetry_period and time.perf_counter() >= self.next_telemetry:
                                sample = {"started_monotonic_ns": time.monotonic_ns(), "error": ""}
                                try:
                                    readings = self.hand.read_pos_vel_cur()
                                    for (quantity, unit), values in zip(
                                            (("position", "rad"), ("velocity", "rad_s"), ("current", "ma")), readings):
                                        sample.update({f"{quantity}_{i}_{unit}": float(v)
                                                       for i, v in zip(MOTOR_IDS, vector(values, 13, quantity))})
                                except Exception as exc:
                                    # Diagnostic reads must not stop control or invent zero measurements.
                                    sample["error"] = repr(exc)
                                sample["finished_monotonic_ns"] = time.monotonic_ns()
                                self.run_log.hand_telemetry.append(sample)
                                self.next_telemetry = time.perf_counter() + self.telemetry_period
                # Skip missed ticks instead of sending catch-up bursts.
                deadline += self.period
                now = time.perf_counter()
                if deadline < now:
                    deadline = now + self.period
                self.stop.wait(max(0.0, deadline - now))
        except Exception as exc:
            self.error = exc

    def close(self):
        self.stop.set()
        self.thread.join()


class RobotIO:
    def __init__(self, args):
        from data_collection.collection.hand_common import load_hand_config, verify_connected_hand
        from scripts.piper_api.piper_api import PiperAPI

        self.hand = None
        self.hand_writer = None
        self.piper = None
        self.piper_log = None
        self.joint_control = None
        self.dt = 1.0 / args.hz
        self.commanded_pose = None
        self.sent_joint_target = None
        self.segment = None
        # move_j commands per action (joint mode): 4 at --hz 15 and --command-hz 60.
        self.substeps = max(1, round(args.command_hz / args.hz)) if args.arm_control == "joint" else 1
        self.state_note = "measured"
        self.state_anchor = args.state_anchor
        self.anchor_max_mm, self.anchor_max_deg = args.anchor_max_mm, args.anchor_max_deg
        self.hand_state, self.hand_state_max_rad = args.hand_state, args.hand_state_max_rad
        self.hand_velocity, self.hand_acceleration = args.hand_velocity, args.hand_acceleration
        self.policy_hand_target = None  # unscaled policy hand target of the action just sent
        # Set by dagger.HandOnlyTakeover (--dagger-hand-only): the operator has the hand, the policy only the arm.
        self.hand_override = False
        self.hand_state_fallback = ()
        if args.arm_control == "joint":
            from inference.executor.joint_control import JointController
            self.joint_control = JointController(args.max_joint_speed_deg_s, sigma_start=args.ik_damping_sigma,
                                                 cross_wrist=args.j5_cross_zero)
        try:
            hand_class = load_hand_class(args.hand_api_repo)
            config = load_hand_config(Path(args.hand_config).expanduser(), args.hand_port, MOTOR_IDS)
            # Match the existing Trimorph replay setup, not leader force feedback.
            config = replace(config, operating_mode=3)
            self.hand = hand_class(config=config, autoconnect=True)
            verify_connected_hand(self.hand, role="Trimorph executor")
            if tuple(self.hand.motor_ids) != MOTOR_IDS:
                raise RuntimeError("Hand motor order must be exactly 0..12")
            self.hand.configure(enable_torque=False)
            self.hand.set_motion_profile(
                profile_velocity_rad_s=args.hand_velocity,
                profile_acceleration_rad_s2=args.hand_acceleration,
            )
            self.hand.set_positions(vector(self.hand.read_pos(), 13, "hand state"), clip=True)
            # Keep fingers limp through the initial arm move. With no arm start
            # move requested, hold the measured hand pose immediately instead.
            if args.no_start_move:
                self.hand.enable_torque()
            self.piper = PiperAPI(
                firmware=args.piper_firmware, interface=args.piper_interface,
                channel=args.piper_channel, installation_pos=args.piper_installation_pos,
                payload=args.piper_payload,
            )
            if not self.piper.connect() or not self.piper.enable():
                raise RuntimeError("Piper connection/enable failed")
            if not args.no_log:
                self.piper_log = PiperFeedbackLogger(self.piper)
            if not args.no_start_move:
                self.move_to_start(args, release_hand=True)
            self.piper.set_speed_percent(args.piper_speed)
            self.hand_writer = HandCommandWriter(self.hand, args.hand_command_hz)
        except BaseException:
            self.close()
            raise

    def move_to_start(self, args, confirm=True, release_hand=False):
        writer = getattr(self, "hand_writer", None)
        if writer is not None:
            writer.pause()
        from scripts.piper_api.replay_trajectory import POSITION_MODE_SETTLE_S, read_joint_angles
        from scripts.teleop.quest_teleop import CONTROLLER_LIMITS_DEG, go_home, home_warnings

        joints, hand_name, name = start_base(args)
        for joint, (angle, (low, high)) in enumerate(zip(joints, CONTROLLER_LIMITS_DEG), start=1):
            if not low <= angle <= high:
                raise ValueError(f"Start J{joint} = {angle:g} deg is outside the controller limits {low}..{high}")
        # The jittered solution stays inside the SDK limits with replay's 3-degree margin.
        target, offset_m, angle_deg = jitter_start_joints(
            joints, args.start_jitter_mm / 1000, args.start_jitter_deg, np.random.default_rng())
        for warning in home_warnings(target):
            print(f"WARNING: start {warning}")
        current = np.degrees(read_joint_angles(self.piper))
        travel = np.max(np.abs(target - current))
        shown = name
        if offset_m or angle_deg:
            shown += f" + random {offset_m * 1000:.0f} mm, {angle_deg:.1f} deg"
        print(f"Start {shown} joints (deg): " + "  ".join(f"J{i+1} {v:7.2f}" for i, v in enumerate(target)))
        message = f"Largest joint travel {travel:.1f} deg at {args.start_speed_deg_s:g} deg/s."
        if confirm:
            input(f"{message} Clear the workspace, keep a hand near the e-stop, and press Enter to move "
                  "(Ctrl-C to abort)...")
        else:
            print(message, flush=True)
        if release_hand:
            with writer.lock if writer is not None else nullcontext():
                self.hand.disable_torque()
                self.restore_hand()
            print("Hand torque off while the arm returns to start.", flush=True)
        self.piper.set_position_mode()
        time.sleep(POSITION_MODE_SETTLE_S)
        self.piper.set_speed_percent(100)  # The ramp in go_home sets the actual speed.
        go_home(self.piper, np.radians(target), args.start_speed_deg_s, 50.0)
        print("Reached start joints.", flush=True)
        if not args.no_hand_start:
            self.move_hand_to_start(hand_name, enable_torque=release_hand)
        elif release_hand:
            # --no-hand-start: restore torque holding the relaxed, measured pose.
            with writer.lock if writer is not None else nullcontext():
                self.hand.set_positions(vector(self.hand.read_pos(), 13, "hand state"), clip=True)
                self.hand.enable_torque()
        self.log_start(args, name, joints, target, offset_m, angle_deg, None if args.no_hand_start else hand_name)

    def log_start(self, args, name, base_deg, target_deg, offset_m, angle_deg, hand_name):
        from scripts.piper_api.replay_trajectory import read_joint_angles

        pose = self.piper.get_eef_pose()
        start_id = append_start_log(args.start_log, {
            "time": datetime.now().isoformat(timespec="seconds"),
            "base": name,
            "base_joints_deg": np.round(base_deg, 3).tolist(),
            "joints_deg": (np.asarray(target_deg).tolist() if getattr(args, "task_start_profile", None) is not None
                           else np.round(target_deg, 3).tolist()),
            "random_offset_mm": round(offset_m * 1000, 1),
            "random_angle_deg": round(angle_deg, 2),
            "measured_joints_deg": np.round(np.degrees(read_joint_angles(self.piper)), 3).tolist(),
            "flange_xyz_mm": None if pose is None else np.round(np.multiply(pose[:3], 1000), 1).tolist(),
            "flange_euler_xyz_deg": None if pose is None else np.round(np.degrees(pose[3:]), 2).tolist(),
            "hand_start": hand_name["task"] if isinstance(hand_name, dict) else (hand_name or args.start_home),
            "hand_moved": hand_name is not None,
            "task_start_profile": getattr(args, "task_start_profile", None),
            "task_start_sha256": getattr(args, "task_start_sha256", None),
        })
        print(f"Start #{start_id} logged in {args.start_log}; repeat it with --start-id {start_id} "
              f"(or --start-joints-deg {' '.join(f'{v:.2f}' for v in target_deg)}).", flush=True)

    def restore_hand(self):
        """With hand torque off at a (re)start: give the next attempt the hand configured at startup.

        A motor with a hardware error (e.g. overload) stays limp until it reboots, and a rebooted or
        power-cycled motor comes back with factory RAM settings (XL330: position P gain 400, no motion
        profile) that nothing else re-applies. Reboot errored motors; if any motor rebooted or lost its
        P gain, re-apply the hand configuration and motion profile.
        """
        client = self.hand._client()
        handler, port = client.packet_handler, client.port_handler
        errors = {int(i): int(code) for i, code in self.hand.read_hardware_error_status().items() if code}
        for motor_id, code in errors.items():
            handler.reboot(port, motor_id)
            print(f"Hand: motor {motor_id} had hardware error {code}"
                  f"{' (overload)' if code & 32 else ''}; rebooted it.", flush=True)
        if errors:
            time.sleep(HAND_REBOOT_WAIT_S)
            missing = [i for i in errors if i not in self.hand.ping()]
            if missing:
                raise RuntimeError(f"Hand motors {missing} did not answer after a reboot; power-cycle the hand")
        expected = int(self.hand.config.position_p_gain)
        lost = {}
        for motor_id in self.hand.motor_ids:
            value, comm_result, _ = handler.read2ByteTxRx(port, int(motor_id), DXL_ADDR_POSITION_P_GAIN)
            if comm_result == client.dxl.COMM_SUCCESS and int(value) != expected:
                lost[int(motor_id)] = int(value)
        if not errors and not lost:
            return
        unexplained = {i: v for i, v in lost.items() if i not in errors}
        if unexplained:
            print(f"WARNING: hand motors {' '.join(map(str, unexplained))} had position P gain "
                  f"{' '.join(map(str, sorted(set(unexplained.values()))))} (configured {expected}): they restarted "
                  "since startup (power cycle?).", flush=True)
        self.hand.configure(enable_torque=False)
        self.hand.set_motion_profile(profile_velocity_rad_s=self.hand_velocity,
                                     profile_acceleration_rad_s2=self.hand_acceleration)
        print("Hand: re-applied the hand configuration (gains, operating mode, motion profile).", flush=True)

    def move_hand_to_start(self, name, tolerance_rad=0.05, timeout_s=5.0, enable_torque=False):
        # DAgger's sampler keeps reading between episodes. Serialize the entire
        # goal/torque/settle transaction with it and the background command writer.
        writer = getattr(self, "hand_writer", None)
        with writer.lock if writer is not None else nullcontext():
            self._move_hand_to_start(name, tolerance_rad, timeout_s, enable_torque)

    def _move_hand_to_start(self, name, tolerance_rad, timeout_s, enable_torque):
        # The motion profile set at startup limits the speed of this single target write.
        if isinstance(name, dict):
            target = task_hand_positions(name)
            clipped = np.asarray(self.hand.clip_positions(target.copy()))
            if not np.allclose(clipped, target, atol=1e-9, rtol=0):
                raise ValueError("Task hand start exceeds the connected hand's limits; refusing to clip the recorded start")
            name = name["task"]
        else:
            target = self.hand.clip_positions(vector(defaults.HAND_START_POSITIONS_RAD[name], 13, "hand start"))
        if enable_torque:
            # Replace the stale policy goal before torque is restored.
            self.hand.set_positions(target, clip=False)
            self.hand.enable_torque()
        try:
            self.hand.set_positions_blocking(target, clip=False, tolerance_rad=tolerance_rad, timeout_s=timeout_s)
            print(f"Reached {name} hand start.", flush=True)
        except TimeoutError:
            error = np.abs(vector(self.hand.read_pos(), 13, "hand state") - target)
            off = ", ".join(f"motor {m} {e:.3f} rad" for m, e in enumerate(error) if e > tolerance_rad)
            print(f"WARNING: hand not within {tolerance_rad:g} rad of {name} start after {timeout_s:g} s: {off}",
                  flush=True)

    def return_to_start(self, args):
        """Pedal reset: relax the hand during arm return, then restore its start."""
        self.move_to_start(args, confirm=False, release_hand=True)
        self.piper.set_speed_percent(args.piper_speed)
        if self.joint_control is not None:
            self.joint_control.q = None  # restart joint targets from the measured start
        self.commanded_pose = None  # the next observation uses the measured start
        self.policy_hand_target = None  # likewise for --hand-state command

    def eef_pose(self):
        """Measured flange pose (XYZ m + Euler xyz rad), or None if feedback is missing."""
        return self.piper.get_eef_pose()

    def read_state(self, anchor=None):
        """Observation state: arm pose (see anchored_pose) + hand positions (see hand_observation)."""
        started = time.monotonic_ns()
        pose = self.piper.get_eef_pose()
        if pose is None:
            raise RuntimeError("Piper EEF feedback unavailable")
        writer = getattr(self, "hand_writer", None)
        with writer.lock if writer is not None else nullcontext():
            if writer is not None:
                writer.check_error()
            hand = vector(self.hand.read_pos(), 13, "hand state")
        self.last_state_read = {"read_started_monotonic_ns": started,
                                "read_finished_monotonic_ns": time.monotonic_ns(),
                                **{f"measured_{name}": float(v) for name, v in zip(EULER_FIELDS, pose)},
                                **{f"measured_hand_{i}_rad": float(v) for i, v in zip(MOTOR_IDS, hand)}}
        arm = pose_to_policy(self.anchored_pose(pose, anchor))  # sets state_note
        return np.concatenate((arm, self.hand_observation(hand))).astype(np.float32)

    def hand_observation(self, measured):
        """Hand positions sent as the observation state; the predictor also adds each chunk's
        hand deltas to them.

        --hand-state measured (default) sends the measured hand. --hand-state command sends the
        unscaled policy target of the action just sent, clipped to the joint limits: the demos'
        hand state is the leader, i.e. what the follower was commanded, not where it ended up.
        The first observation after a start, and any motor farther than --hand-state-max-rad
        from its command (stalled or faulted), use the measured position.
        """
        if getattr(self, "hand_state", "measured") != "command":
            return measured
        if self.policy_hand_target is None:
            self.state_note += "; hand measured (no command yet)"
            return measured
        config = self.hand.config
        target = np.clip(vector(self.policy_hand_target, 13, "hand target"),
                         config.joint_lower_limits_array, config.joint_upper_limits_array)
        far = np.abs(target - measured) > self.hand_state_max_rad
        fallback = tuple(MOTOR_IDS[i] for i in np.flatnonzero(far))
        if fallback and fallback != self.hand_state_fallback:
            off = ", ".join(f"motor {MOTOR_IDS[i]} {abs(target[i] - measured[i]):.2f} rad" for i in np.flatnonzero(far))
            print(f"WARNING: hand far from its command ({off}); sending the measured position for "
                  f"{'that motor' if len(fallback) == 1 else 'those motors'}", flush=True)
        self.hand_state_fallback = fallback
        self.state_note += "; hand command" + (f", measured for motors {' '.join(map(str, fallback))}"
                                               if fallback else "")
        return np.where(far, measured, target)

    def anchored_pose(self, measured, anchor=None):
        """The pose the predictor anchors the next chunk to.

        This pose is used to convert window-relative predictions to absolute
        targets; it is not an arm-pose input to the observation encoder.
        --state-anchor command uses the last filtered/reachable commanded pose
        (in joint mode, FK of the action's joint endpoint). Synchronous, async
        and RTC execution all use that default reference and tracking check.
        An explicit `anchor` overrides the returned reference; its tracking
        check uses the interpolated joint target actually sent when available.
        """
        measured = vector(measured, 6, "measured pose")
        self.anchor_fallback = False
        commanded = self.commanded_pose if anchor is None else vector(anchor, 6, "anchor pose")
        if self.state_anchor != "command" or commanded is None:
            self.state_note = "measured"
            return measured
        reference = commanded
        if anchor is not None and self.commanded_pose is not None:
            reference = vector(self.commanded_pose, 6, "filtered command pose")
            sent_joints = getattr(self, "sent_joint_target", None)
            if sent_joints is not None:
                reference = vector(self.joint_control.fk(sent_joints), 6, "sent joint target pose")
        off_mm = float(np.linalg.norm(measured[:3] - reference[:3]) * 1000)
        off_deg = float(np.degrees((Rotation.from_euler("xyz", measured[3:])
                                    * Rotation.from_euler("xyz", reference[3:]).inv()).magnitude()))
        plan_note = ""
        if anchor is not None:
            plan_mm = float(np.linalg.norm(measured[:3] - commanded[:3]) * 1000)
            plan_deg = float(np.degrees((Rotation.from_euler("xyz", measured[3:])
                                         * Rotation.from_euler("xyz", commanded[3:]).inv()).magnitude()))
            plan_note = f"; raw plan off {plan_mm:.1f} mm {plan_deg:.1f} deg"
        if off_mm <= self.anchor_max_mm and off_deg <= self.anchor_max_deg:
            source = "command" if anchor is None else "action"
            self.state_note = f"{source}; measured off {off_mm:.1f} mm {off_deg:.1f} deg{plan_note}"
            return commanded
        self.state_note = f"measured; FALLBACK, off {off_mm:.1f} mm {off_deg:.1f} deg{plan_note}"
        self.anchor_fallback = True
        print(f"WARNING: arm is {off_mm:.0f} mm / {off_deg:.0f} deg from its commanded pose; "
              "sending the measured pose to the predictor", flush=True)
        return measured

    def apply_action(self, action):
        """Command the arm and hand; returns joint-control diagnostics (None with --arm-control pose)."""
        writer = getattr(self, "hand_writer", None)
        if writer is not None:
            writer.check_error()
        action = vector(action, 19, "action")
        info = None
        if self.joint_control is None:
            pose = pose_to_piper(action[:6])
            self.piper.move_eef(pose.tolist())
            self.commanded_pose = pose
        else:
            if self.joint_control.q is None:
                joints = self.piper.get_joint_angles()
                if joints is None:
                    raise RuntimeError("Piper joint feedback unavailable")
                self.joint_control.reset(joints)
            previous = self.joint_control.q.copy()
            target, info = self.joint_control.command(pose_to_piper(action[:6]), self.dt)
            # Reach the target over the action period in `substeps` evenly spaced move_j
            # commands (run() sends the rest) instead of one jump per action.
            self.segment = (previous, target)
            self.send_substep(1 / self.substeps)
            info["joints"] = target
            # Where the arm is actually being driven: reachable, after damping and speed caps.
            self.commanded_pose = np.asarray(self.joint_control.fk(target), dtype=float)
        # Positions already use leader coordinates. Signs/offsets are applied
        # exactly once by the hand API, with no follower scaling or retargeting.
        if getattr(self, "hand_override", False):
            pass  # --dagger-hand-only takeover: the operator drives the hand; drop the policy's target.
        elif writer is None:
            self.hand.set_positions(action[6:], clip=True)
        else:
            writer.submit(action[6:])
        return info

    def send_substep(self, fraction):
        """Joint target `fraction` (0..1] of the way through the current action's segment."""
        start, end = self.segment
        target = start + fraction * (end - start)
        self.piper.move_joint(target.tolist(), mode="smooth")
        self.sent_joint_target = target.copy()

    def close(self):
        try:
            if getattr(self, "hand_writer", None) is not None:
                self.hand_writer.close()
            if self.hand is not None:
                self.hand.shutdown()
        finally:
            if self.piper_log is not None:
                self.piper_log.stop()
            if self.piper is not None:
                self.piper.disconnect()


class OakCamera:
    def __init__(self, args):
        from data_collection.collection.depthai_utils import (
            apply_camera_control, import_depthai, require_depthai_device,
        )
        from data_collection.collection.depthai_task_camera_worker import flip_frame
        import cv2

        self.cv2 = cv2
        self.flip_frame = flip_frame
        self.flip = args.cam_flip
        self.timeout = args.camera_timeout
        self.latest_frame = None
        self.fps = args.cam_fps
        self.record_thread = None
        self.record_error = None
        self.record_stop = threading.Event()
        self.delivered_frame = None
        self.window = "Wrist camera (policy input; q/Esc stops)" if args.show else None
        dai = import_depthai()
        self.dai = dai  # --dagger converts frame timestamps with it
        require_depthai_device(dai)
        self.pipeline = dai.Pipeline()
        try:
            cam = self.pipeline.create(dai.node.Camera).build(sensorFps=args.cam_fps)
            # Same locked exposure/white balance as collection, so images match training.
            apply_camera_control(cam, exposure_us=args.cam_exposure_us, iso=args.cam_iso,
                                 white_balance_k=args.cam_white_balance_k)
            output = cam.requestOutput((args.cam_width, args.cam_height), dai.ImgFrame.Type.NV12,
                                       fps=args.cam_fps)
            self.queue = output.createOutputQueue()
            self.pipeline.start()
            # Match collection warmup, bounded by the configured timeout.
            self.read()
        except BaseException:
            self.close()
            raise

    def newest_bgr(self):
        """Newest queued frame, flipped like collection, or None if none is queued."""
        if getattr(self, "record_thread", None) is not None:
            self.check_recording()
            latest = self.latest_frame
            if latest is None or latest is self.delivered_frame:
                return None
            self.delivered_frame = latest
            return latest[0]
        packet = self.queue.tryGet()
        if packet is None:
            return None
        # Prefer the newest available image.
        for _ in range(100):
            newer = self.queue.tryGet()
            if newer is None:
                break
            packet = newer
        bgr = packet.getCvFrame()
        if bgr is None:
            return None
        bgr = self.flip_frame(self.cv2, bgr, self.flip)
        self.latest_frame = (bgr, time.time(), time.monotonic())
        return bgr

    def start_recording(self, path):
        """Own camera acquisition on a worker so inference waits cannot pause video."""
        self.newest_bgr()  # Discard frames queued during the robot's start move.
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        height, width = self.latest_frame[0].shape[:2]
        writer = self.cv2.VideoWriter(str(path), self.cv2.VideoWriter_fourcc(*defaults.VIDEO_CODEC),
                                      self.fps, (width, height))
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Could not open wrist video writer: {path}")

        def record():
            frames = []
            try:
                while not self.record_stop.is_set():
                    packet = self.queue.tryGet()
                    if packet is None:
                        self.record_stop.wait(0.002)
                        continue
                    bgr = packet.getCvFrame()
                    if bgr is None:
                        continue
                    bgr = self.flip_frame(self.cv2, bgr, self.flip)
                    self.latest_frame = (bgr, time.time(), time.monotonic())
                    received_ns = int(self.latest_frame[2] * 1e9)
                    writer.write(bgr)
                    frames.append({"frame_index": len(frames), "received_monotonic_ns": received_ns,
                                   "received_wall_time_s": self.latest_frame[1]})
            except Exception as exc:
                self.record_error = exc
            finally:
                writer.release()
                try:
                    write_log_csv(path.with_name(path.stem + "_timestamps.csv"),
                                  ("frame_index", "received_monotonic_ns", "received_wall_time_s"), frames)
                except Exception as exc:
                    self.record_error = self.record_error or exc

        self.record_thread = threading.Thread(target=record, name="wrist-video", daemon=True)
        self.record_thread.start()
        print(f"Recording wrist video to {path}", flush=True)

    def check_recording(self):
        if getattr(self, "record_error", None) is not None:
            raise RuntimeError("Wrist video recording failed") from self.record_error

    def read_available(self):
        """Nonblocking async observation, including frames consumed by preview()."""
        bgr = self.newest_bgr()
        if bgr is not None and self.window:
            self.show(bgr)
        if self.latest_frame is None:
            return None
        bgr, capture_time, received_at = self.latest_frame
        self.last_policy_frame_received_ns = int(received_at * 1e9)
        if time.monotonic() - received_at > self.timeout:
            raise TimeoutError("No OAK camera image within camera timeout")
        return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB), capture_time

    def show(self, bgr):
        self.cv2.imshow(self.window, bgr)
        if self.cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            raise KeyboardInterrupt

    def read(self):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            bgr = self.newest_bgr()
            if bgr is None:
                time.sleep(0.002)
                continue
            if self.window:
                self.show(bgr)
            latest = self.delivered_frame if getattr(self, "record_thread", None) is not None else self.latest_frame
            if latest is not None:
                self.last_policy_frame_received_ns = int(latest[2] * 1e9)
            return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
        raise TimeoutError("No OAK camera image within camera timeout")

    def preview(self):
        """Refresh the window between actions; the policy only sees read() frames."""
        self.check_recording()
        if self.window:
            bgr = self.newest_bgr()
            if bgr is not None:
                self.show(bgr)

    def close(self):
        if getattr(self, "record_thread", None) is not None:
            self.record_stop.set()
            self.record_thread.join()
            if self.record_error is not None:
                print(f"WARNING: wrist video recording failed: {self.record_error!r}", flush=True)
        if self.window:
            self.cv2.destroyAllWindows()
        self.pipeline.stop()


def clock_pair(attempts=3, tight_ns=100_000):
    """(monotonic_ns, wall_s) for one instant: the wall read bracketed by two monotonic reads.

    Another thread taking the GIL between two plain reads would shift a CAN receive
    time converted with them by milliseconds; the tightest of a few brackets is kept.
    """
    best = None
    for _ in range(attempts):
        before = time.monotonic_ns()
        wall_s = time.time()
        after = time.monotonic_ns()
        if best is None or after - before < best[0]:
            best = (after - before, (before + after) // 2, wall_s)
        if after - before <= tight_ns:
            break
    return best[1], best[2]


class PiperFeedbackLogger:
    """Poll the SDK's cached Piper feedback at PIPER_LOG_HZ on a background thread.

    As data collection's Piper logger does (piper_worker.run_gravity_comp_listener),
    a row is kept per new joint feedback frame, deduplicated on that frame's CAN
    receive time, which joint_rx_monotonic_ns puts on the host monotonic clock;
    monotonic_ns is when the poll saw the frame. Each row also has the motor
    velocity/current, the firmware flange pose, and the controller's motion status
    (whether MOVE P reports its target reached).
    """

    def __init__(self, api, rate_hz=PIPER_LOG_HZ):
        from data_collection.collection.piper_worker import joint_rx_monotonic_ns
        from scripts.piper_api.robot_helpers import _status_value

        self.api = api
        self.status_value = _status_value
        self.rx_monotonic_ns = joint_rx_monotonic_ns
        self.last_stamp = None
        self.last_rx_ns = None
        self.period_s = 1.0 / rate_hz
        self.rows = []
        self.errors = 0
        self.first_error = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, name="piper-feedback-log", daemon=True)
        self.thread.start()

    def run(self):
        next_t = time.monotonic()
        while not self.stop_event.is_set():
            # A failed read skips one sample; it must not end the log.
            try:
                self.sample()
            except Exception as exc:
                self.errors += 1
                self.first_error = self.first_error or repr(exc)
            next_t += self.period_s
            self.stop_event.wait(max(0.0, next_t - time.monotonic()))

    def sample(self):
        joints = self.api.get_joint_state()
        if joints is not None and joints.timestamp != self.last_stamp:
            self.last_stamp = joints.timestamp
            now_ns, wall_s = clock_pair()
            rx_ns = self.rx_monotonic_ns(float(joints.timestamp), now_ns=now_ns, wall_s=wall_s)
            if rx_ns is not None:
                if self.last_rx_ns is not None and rx_ns <= self.last_rx_ns:
                    return  # a wall-clock step; piper_fk needs strictly increasing receive times
                self.last_rx_ns = rx_ns
            row = {"monotonic_ns": now_ns, "joint_timestamp_s": f"{joints.timestamp:.6f}",
                   "joint_rx_monotonic_ns": "" if rx_ns is None else rx_ns}
            row.update({f"joint_{i}": f"{v:.9f}" for i, v in enumerate(joints.joints, start=1)})
            motors = self.api.get_motor_state()
            if motors is not None:
                row.update({f"vel_{i}": f"{v:.6f}" for i, v in enumerate(motors.velocities, start=1)})
                row.update({f"current_{i}": f"{v:.6f}" for i, v in enumerate(motors.currents, start=1)})
            eef = self.api.get_eef_state()
            if eef is not None:
                row["fw_timestamp_s"] = f"{eef.timestamp:.6f}"
                row.update({f"fw_{name}": f"{v:.9f}" for name, v in zip(EULER_FIELDS, eef.pose)})
            status = self.api.robot.get_arm_status()
            if status is not None:
                row["arm_status"] = self.status_value(status.msg.arm_status)
                row["motion_status"] = self.status_value(status.msg.motion_status)
            self.rows.append(row)

    def stop(self, timeout_s=1.0):
        """Stop polling; a read stuck in the SDK is reported, not waited on forever."""
        if self.stop_event.is_set():
            return
        self.stop_event.set()
        self.thread.join(timeout_s)
        if self.thread.is_alive():
            print(f"WARNING: Piper feedback logger stuck after {len(self.rows)} rows (an SDK read did not return)",
                  flush=True)
        if self.errors:
            print(f"WARNING: {self.errors} Piper feedback samples failed; first: {self.first_error}", flush=True)


class RunLog:
    """Commands sent, raw predictor chunks, and loop events, saved with the Piper feedback."""

    def __init__(self, root):
        self.directory = Path(root) / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.commands = []
        self.events = []
        self.chunks = []
        self.chunk_lookup = {}
        self.hand_commands = []
        self.observations = []
        self.hand_writes = []
        self.hand_telemetry = []
        self.hand_limits = None
        self.hand_configuration = None
        self.source_sha256 = {}
        self.named_start_preset = None
        self.created_wall_time_s = time.time()
        self.settings = {"arm_action_ema_alpha": ARM_ACTION_EMA_ALPHA,
                         "hand_action_ema_alpha": HAND_ACTION_EMA_ALPHA,
                         "hand_action_scale": HAND_ACTION_SCALE,
                         "hand_joint_action_scales": dict(HAND_JOINT_ACTION_SCALES),
                         "effective_hand_action_scales": hand_action_scales().tolist()}
        self.policy = None  # the predictor's checkpoint provenance, from its reply header

    def configure(self, args, robot=None):
        """Snapshot local source/calibration; never read hardware registers."""
        if not self.source_sha256:
            for path in (Path(__file__), Path(defaults.__file__), Path(args.hand_config).expanduser()):
                if path.is_file():
                    self.source_sha256[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.named_start_preset = {
                "name": args.start_home,
                "arm_joints_deg": list(defaults.PIPER_START_JOINTS_DEG[args.start_home]),
                "hand_position_rad": list(defaults.HAND_START_POSITIONS_RAD[args.start_home]),
            }
        if robot is not None and getattr(robot, "hand", None) is not None:
            config = robot.hand.config
            lower = np.asarray(config.joint_lower_limits_array, dtype=float)
            upper = np.asarray(config.joint_upper_limits_array, dtype=float)
            self.hand_limits = (lower.copy(), upper.copy())
            self.hand_configuration = {
                "motor_ids": list(robot.hand.motor_ids),
                "home_offsets_rad": np.asarray(config.home_offsets_array).tolist(),
                "joint_signs": np.asarray(config.joint_signs_array).tolist(),
                "lower_limits_rad": lower.tolist(), "upper_limits_rad": upper.tolist(),
            }
            writer = getattr(robot, "hand_writer", None)
            if writer is not None:
                with writer.lock:
                    writer.run_log = self
                    writer.telemetry_period = 1 / args.hand_telemetry_hz if args.hand_telemetry_hz else 0.0

    def note_header(self, header):
        if header.get("policy") is not None:
            self.policy = header["policy"]

    def event(self, cycle, event, detail=""):
        self.events.append({"monotonic_ns": time.monotonic_ns(), "cycle": cycle, "event": event, "detail": detail})

    def chunk(self, cycle, state, chunk):
        state, chunk = np.array(state, np.float64, copy=True), np.array(chunk, np.float64, copy=True)
        self.chunks.append((cycle, time.monotonic_ns(), state, chunk))
        self.chunk_lookup[cycle] = (state, chunk)

    def observation(self, cycle, state, robot, camera):
        now = time.monotonic_ns()
        row = {"monotonic_ns": now, "cycle": cycle,
               "anchor_source": getattr(robot, "state_note", "measured"),
               **getattr(robot, "last_state_read", {}),
               **{f"anchor_{name}": float(v) for name, v in zip(EULER_FIELDS, pose_to_piper(state[:6]))},
               **{f"hand_{i}_rad": float(v) for i, v in zip(MOTOR_IDS, state[6:])}}
        received = getattr(camera, "last_policy_frame_received_ns", None)
        if received is not None:
            row.update(frame_received_monotonic_ns=received, frame_age_ms=(now - received) / 1e6)
        self.observations.append(row)

    def command(self, cycle, index, raw, filtered, info=None):
        row = {"monotonic_ns": time.monotonic_ns(), "cycle": cycle, "index": index}
        if info is not None:  # --arm-control joint: the joint target actually sent, and IK diagnostics
            row.update({f"cmd_joint_{i}": f"{v:.9f}" for i, v in enumerate(info["joints"], start=1)})
            row.update({name: f"{info[name]:.6g}" for name in JOINT_CONTROL_FIELDS})
        row.update({f"raw_{name}": f"{v:.9f}" for name, v in zip(EULER_FIELDS, pose_to_piper(raw[:6]))})
        row.update({name: f"{v:.9f}" for name, v in zip(EULER_FIELDS, pose_to_piper(filtered[:6]))})
        self.commands.append(row)
        hand = {"monotonic_ns": row["monotonic_ns"], "cycle": cycle, "index": index}
        stages = {"scaled": raw[6:], "filtered": filtered[6:]}
        if cycle in self.chunk_lookup:
            state, chunk = self.chunk_lookup[cycle]
            stages.update(policy=chunk[index, 6:], reference=state[6:])
        if self.hand_limits is not None:
            clipped = np.clip(filtered[6:], *self.hand_limits)
            stages["clipped"] = clipped
            hand["clipped_motor_ids"] = " ".join(str(i) for i in np.flatnonzero(clipped != filtered[6:]))
        for stage, values in stages.items():
            hand.update({f"{stage}_{i}_rad": float(v) for i, v in zip(MOTOR_IDS, values)})
        self.hand_commands.append(hand)

    def save(self, args, piper_rows=None):
        if not self.commands and not self.events:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "meta.json").write_text(json.dumps(
            {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
             **self.settings, "piper_log_hz": PIPER_LOG_HZ, "log_schema_version": 2,
             "created_wall_time_s": self.created_wall_time_s,
             "policy": self.policy, "source_sha256": self.source_sha256,
             "hand_configuration": self.hand_configuration, "named_start_preset": self.named_start_preset,
             "timing": {"csv_clock": "host monotonic_ns", "video_timestamps": "host frame receive, not sensor exposure",
                        "hand_telemetry": "extra serial reads only when --hand-telemetry-hz > 0"}}, indent=2) + "\n")
        for name, fields, rows in (("commands.csv", COMMAND_LOG_FIELDS, self.commands),
                                   ("events.csv", EVENT_LOG_FIELDS, self.events),
                                   ("piper.csv", PIPER_LOG_FIELDS, piper_rows),
                                   ("hand_commands.csv", HAND_COMMAND_LOG_FIELDS, self.hand_commands),
                                   ("observations.csv", OBSERVATION_LOG_FIELDS, self.observations),
                                   ("hand_writes.csv", HAND_WRITE_LOG_FIELDS, list(self.hand_writes)),
                                   ("hand_telemetry.csv", HAND_TELEMETRY_LOG_FIELDS, list(self.hand_telemetry))):
            if rows is None:
                continue
            write_log_csv(self.directory / name, fields, rows)
        if self.chunks:
            # Ragged chunks are stored flat; chunk_cycle maps each row to its cycle.
            np.savez(self.directory / "chunks.npz",
                     cycle=np.array([c for c, *_ in self.chunks]),
                     received_monotonic_ns=np.array([t for _, t, *_ in self.chunks]),
                     state=np.stack([s for *_, s, _ in self.chunks]),
                     actions=np.concatenate([a for *_, a in self.chunks]),
                     chunk_cycle=np.concatenate([np.full(len(a), c) for c, *_, a in self.chunks]))
        print(f"Saved executor run log to {self.directory}", flush=True)

    def plot(self):
        if not (self.directory / "piper.csv").is_file() or not self.commands:
            return
        # Separate process: plotting must not touch the live --traj-view figure.
        import subprocess
        result = subprocess.run([sys.executable, str(Path(__file__).with_name("plot_run.py")), str(self.directory)])
        if result.returncode:
            print(f"WARNING: plotting failed; rerun: python inference/executor/plot_run.py {self.directory}")


class FakeRobot:
    piper_log = None

    def __init__(self):
        self.state = np.zeros(19, dtype=np.float32)

    def read_state(self, anchor=None):
        state = self.state.copy()
        if anchor is not None:
            state[:6] = pose_to_policy(anchor)
        return state

    def apply_action(self, action):
        self.state = vector(action, 19, "fake action").astype(np.float32)

    def return_to_start(self, args):
        self.state = np.zeros(19, dtype=np.float32)

    def eef_pose(self):
        return pose_to_piper(self.state[:6])

    def close(self):
        pass


class FakeCamera:
    def read(self):
        return np.zeros((240, 320, 3), dtype=np.uint8)

    def read_available(self):
        return self.read(), time.time()

    def preview(self):
        pass

    def close(self):
        pass


def pedal_pressed(pedal):
    return pedal is not None and bool(pedal.poll())


def refresh_views(robot, camera, view):
    camera.preview()
    if view is not None:
        view.update(robot.eef_pose())


def is_dagger(pedal):
    """A dagger.DaggerSession in place of the pedal (a class attribute, so a Mock never matches)."""
    return bool(getattr(type(pedal), "DAGGER", False))


def wait_for_policy_start(robot, camera, pedal, view=None, *, resume=False):
    """Hold for a fresh pedal press, keeping camera and trajectory views live."""
    if is_dagger(pedal):
        return pedal.wait_for_start(robot, camera, view, resume=resume)
    pedal.poll()  # Discard presses made while moving to the start.
    verb = "resume" if resume else "start"
    print(f"At start. Press the pedal to {verb} the policy (Ctrl-C to quit).", flush=True)
    while not pedal_pressed(pedal):
        refresh_views(robot, camera, view)
        time.sleep(0.02)
    print(f"Pedal: {'resuming' if resume else 'starting'} the policy.", flush=True)


def pause_at_start(args, robot, camera, pedal, view=None):
    """Return to the start pose, then hold until the next pedal press.

    With --dagger the pedal is a DaggerSession: a takeover or the end of the
    rollout, which also returns to the start and waits for the next rollout.
    """
    if is_dagger(pedal):
        return pedal.interrupt(args, robot, camera, view)
    print("Pedal: stopping the policy and returning the arm and hand to the start.", flush=True)
    if view is not None:
        view.set_chunk(None)
    robot.return_to_start(args)
    wait_for_policy_start(robot, camera, pedal, view, resume=True)


def ema_alphas():
    """Per-coordinate EMA weights for the policy actions: arm pose, then hand motors."""
    for name, alpha in (
        ("ARM_ACTION_EMA_ALPHA", ARM_ACTION_EMA_ALPHA),
        ("HAND_ACTION_EMA_ALPHA", HAND_ACTION_EMA_ALPHA),
    ):
        if not np.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError(f"{name} must be finite and in (0, 1]")
    return np.r_[np.full(6, ARM_ACTION_EMA_ALPHA), np.full(13, HAND_ACTION_EMA_ALPHA)]


def hand_action_scales():
    """Effective motor 0..12 gains: numeric override or the global fallback."""
    unknown = set(HAND_JOINT_ACTION_SCALES) - set(MOTOR_IDS)
    if unknown:
        raise ValueError(f"HAND_JOINT_ACTION_SCALES contains unknown motor IDs: {unknown}")
    if not np.isfinite(HAND_ACTION_SCALE) or HAND_ACTION_SCALE < 0:
        raise ValueError("HAND_ACTION_SCALE must be finite and nonnegative")
    scales = np.array([HAND_ACTION_SCALE if HAND_JOINT_ACTION_SCALES.get(i) is None
                       else HAND_JOINT_ACTION_SCALES[i] for i in MOTOR_IDS], dtype=float)
    if not np.isfinite(scales).all() or np.any(scales < 0):
        raise ValueError("HAND_JOINT_ACTION_SCALES values must be None or finite nonnegative numbers")
    return scales


def filter_action(action, filtered, alpha, hand_reference):
    """Scale hand deltas from a fixed chunk reference, then apply EMA.

    hand_reference is the hand state sent with this chunk's prediction request,
    including when async/RTC playback skips the chunk's elapsed prefix.
    """
    action = np.array(action, dtype=np.float64, copy=True)
    action[6:] = hand_reference + hand_action_scales() * (action[6:] - hand_reference)
    return action, alpha * action + (1 - alpha) * filtered


def capture(robot, camera, seq, log=None, anchor=None):
    """Wrist image and observation state for request `seq`: (image, capture time, state, observe ms)."""
    if log is not None:
        log.event(seq, "observe")
    start = time.perf_counter()
    image = camera.read()
    capture_time = time.time()
    state = vector(robot.read_state() if anchor is None else robot.read_state(anchor), 19, "robot state")
    if log is not None:
        log.event(seq, "state", getattr(robot, "state_note", "measured"))
        log.observation(seq, state, robot, camera)
    return image, capture_time, state, (time.perf_counter() - start) * 1000


def receive_chunk(sock, seq, state, log=None):
    """The reply to request `seq` as (chunk, header); None, after a warning, if the chunk jumps."""
    reply = protocol.recv_action(sock)
    if reply is None:
        raise ConnectionError("Predictor disconnected")
    reply_seq, chunk, header = reply
    if reply_seq != seq:
        raise ValueError(f"Expected reply sequence {seq}, got {reply_seq}")
    chunk = np.asarray(chunk)
    if chunk.ndim != 2 or chunk.shape[1] != 19 or not len(chunk) or not np.isfinite(chunk).all():
        raise ValueError("Predictor action chunk must be finite, nonempty [T,19]")
    if log is not None:
        log.note_header(header)
        log.chunk(seq, state, chunk)
        log.event(seq, "chunk_received", f"infer_ms={header.get('infer_ms', 0):.1f} len={len(chunk)}")
    positions = np.vstack((state[:3], chunk[:, :3]))
    jumps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    violations = np.flatnonzero(jumps > MAX_EEF_JUMP_M)
    if len(violations):
        index = int(violations[0])
        source = "observation" if index == 0 else f"action {index - 1}"
        print(
            f"WARNING: refusing entire chunk cycle={seq}: EEF jump from {source} "
            f"to action {index} is {jumps[index] * 100:.2f} cm "
            f"> {MAX_EEF_JUMP_M * 100:g} cm. No actions from this chunk executed; "
            "executor stopping.",
            flush=True,
        )
        return None
    return chunk, header


def finish_action(robot, dt, first_sent):
    """The remaining interpolated joint targets toward the action whose first one went out at first_sent."""
    substeps = getattr(robot, "substeps", 1)
    for step in range(2, substeps + 1):
        remaining = first_sent + (step - 1) / substeps * dt - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        robot.send_substep(step / substeps)


def reply_ready(sock):
    """Whether the predictor's reply has started to arrive; never blocks."""
    return bool(select.select([sock], [], [], 0)[0])


def run(args, robot, camera, sock, pedal=None, view=None, log=None):
    action_alpha = ema_alphas()
    if getattr(args, "async_inference", False):
        return run_async(args, robot, camera, sock, action_alpha, pedal, view, log)
    dt = 1.0 / args.hz
    seq = 0
    filtered_action = None
    if pedal is not None:
        pedal.poll()  # Ignore presses made during setup and the start move.
    while not args.max_cycles or seq < args.max_cycles:
        if pedal_pressed(pedal):
            if log is not None:
                log.event(seq, "pedal_reset")
            pause_at_start(args, robot, camera, pedal, view)
            filtered_action = None
        image, capture_time, state, observe_ms = capture(robot, camera, seq, log)
        send_start = time.perf_counter()
        protocol.send_obs(sock, seq, image, state, t_capture=capture_time,
                          jpeg_quality=args.jpeg_quality)
        reply = receive_chunk(sock, seq, state, log)
        if reply is None:
            return
        chunk, header = reply
        execute_steps = planned_action_steps(args, chunk)
        rtt_ms = (time.perf_counter() - send_start) * 1000
        if view is not None:
            view.set_chunk(chunk[:execute_steps, :3])
        execute_start = time.perf_counter()
        overruns = 0
        if filtered_action is None:
            filtered_action = state.copy()
        interrupted = False
        for index, action in enumerate(chunk[:execute_steps]):
            if pedal_pressed(pedal):
                interrupted = True
                break
            action, filtered_action = filter_action(action, filtered_action, action_alpha, state[6:])
            info = robot.apply_action(filtered_action)
            first_sent = time.perf_counter()  # after IK: later substeps keep even spacing from here
            if log is not None:
                log.command(seq, index, action, filtered_action, info)
            refresh_views(robot, camera, view)
            finish_action(robot, dt, first_sent)
            remaining = execute_start + (index + 1) * dt - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            else:
                overruns += 1
        print(f"cycle={seq} chunk={len(chunk)} hz={args.hz:g} observe={observe_ms:.1f}ms "
              f"infer={header.get('infer_ms', 0):.1f}ms rtt={rtt_ms:.1f}ms "
              f"execute={(time.perf_counter()-execute_start)*1000:.1f}ms overruns={overruns}"
              f"{f' interrupted after {index} actions' if interrupted else ''}", flush=True)
        if log is not None:
            log.event(seq, "chunk_done", f"overruns={overruns}{' interrupted' if interrupted else ''}")
        seq += 1
        if interrupted:
            if log is not None:
                log.event(seq, "pedal_reset")
            pause_at_start(args, robot, camera, pedal, view)
            filtered_action = None


def validate_chunk(chunk):
    chunk = np.asarray(chunk)
    if chunk.ndim != 2 or chunk.shape[1] != 19 or not len(chunk) or not np.isfinite(chunk).all():
        raise ValueError("Predictor action chunk must be finite, nonempty [T,19]")
    return chunk


def planned_action_steps(args, chunk):
    """Use a chosen prefix of the returned chunk, or all of it when uncapped."""
    limit = getattr(args, "execute_steps", 0)
    return min(limit, len(chunk)) if limit else len(chunk)


def check_chunk_jumps(seq, state, chunk, previous=None, start_index=0):
    positions = np.vstack((state[:3], chunk[:, :3]))
    jumps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    violations = np.flatnonzero(jumps > MAX_EEF_JUMP_M)
    if len(violations):
        index = int(violations[0])
        source = "observation" if index == 0 else f"action {index - 1}"
        distance = jumps[index]
    elif previous is not None and np.linalg.norm(chunk[start_index, :3] - previous[:3]) > MAX_EEF_JUMP_M:
        index, source = start_index, "last commanded action"
        distance = np.linalg.norm(chunk[start_index, :3] - previous[:3])
    else:
        return True
    print(f"WARNING: refusing entire chunk cycle={seq}: EEF jump from {source} "
          f"to action {index} is {distance * 100:.2f} cm > {MAX_EEF_JUMP_M * 100:g} cm. "
          "No actions from this chunk executed; executor stopping.", flush=True)
    return False


def async_start_index(age_s, dt):
    """First observation-relative action that has not elapsed at takeover.

    Snap roundoff at exact tick boundaries before ceil, so e.g. 2.0000000000000004
    periods does not drop an extra action. Do not clamp to the chunk's last row:
    the caller must discard predictions with no usable future actions.
    """
    if not math.isfinite(age_s) or age_s < 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Async observation age must be finite and >= 0; action period must be finite and > 0")
    steps = age_s / dt
    nearest = round(steps)
    if math.isclose(steps, nearest, rel_tol=0, abs_tol=1e-8):
        steps = nearest
    return math.ceil(steps)


def run_async(args, robot, camera, sock, action_alpha, pedal=None, view=None, log=None):
    """Overlap one prediction with playback; replace tails at policy action boundaries.

    Hardware reads/writes and GUI operations stay on this thread. JPEG encoding
    and the request/reply run on the socket worker. Complete an action's joint
    interpolation before switching chunks, without compressing the action clock.
    Replacements skip ceil(observation age / dt) actions; the initial prediction
    after startup/reset has no moving predecessor and keeps index 0.
    """
    dt = 1.0 / args.hz
    lead = args.inference_latency_ms / 1000
    predictor = AsyncPredictor(sock, args.jpeg_quality)
    seq = 0  # Number of requests submitted, including replies discarded on reset.
    chunk = None
    pending = None
    discard_pending = False
    waiting = False
    filtered_action = None
    request_at = time.perf_counter()
    camera_wait_since = request_at

    class PedalReset(Exception):
        pass

    def event(cycle, name, detail=""):
        if log is not None:
            log.event(cycle, name, detail)

    def can_request():
        return not args.max_cycles or seq < args.max_cycles

    def poll():
        nonlocal seq, pending, request_at, camera_wait_since
        if pedal_pressed(pedal):
            raise PedalReset
        predictor.check_error()
        now = time.perf_counter()
        if predictor.future is None and can_request() and now >= request_at:
            # No camera wait on the control thread. Preview caches its latest
            # frame too, so it cannot steal an observation from this request.
            observation = camera.read_available()
            if observation is None:
                if now - camera_wait_since > args.camera_timeout:
                    raise TimeoutError("No OAK camera image within camera timeout")
                return
            image, capture_time = observation
            event(seq, "observe")
            observed_at = time.perf_counter()  # state anchor time; includes state-read/encode/send delays
            state = vector(robot.read_state(), 19, "robot state")
            event(seq, "state", getattr(robot, "state_note", "measured"))
            if log is not None:
                log.observation(seq, state, robot, camera)
            pending = (seq, state, (time.perf_counter() - now) * 1000,
                       observed_at, filtered_action is not None)
            predictor.submit(seq, image, state, capture_time)
            seq += 1
            request_at = float("inf")

    def wait_until(deadline):
        while time.perf_counter() < deadline:
            poll()
            now = time.perf_counter()
            wake = min(deadline, now + 0.002)
            if predictor.future is None and can_request() and request_at > now:
                wake = min(wake, request_at)
            if wake > now:
                time.sleep(wake - now)

    def finish(reason):
        nonlocal chunk
        if chunk is None:
            return
        executed = index - start_index
        dropped = len(chunk) - executed
        print(f"cycle={cycle} chunk={len(chunk)} planned={execute_steps} hz={args.hz:g} observe={observe_ms:.1f}ms "
              f"infer={header.get('infer_ms', 0):.1f}ms rtt={rtt_ms:.1f}ms "
              f"execute={(time.perf_counter() - execute_start) * 1000:.1f}ms "
              f"executed={executed} skipped={start_index} dropped={dropped} overruns={overruns} {reason}", flush=True)
        event(cycle, "chunk_done",
              f"planned={execute_steps} executed={executed} skipped={start_index} "
              f"dropped={dropped} overruns={overruns} {reason}")
        chunk = None

    if pedal is not None:
        pedal.poll()
    try:
        while True:
            try:
                poll()
                # This is always an action boundary: the previous action and all
                # of its interpolated commands have finished before taking a reply.
                if predictor.ready():
                    reply, new_rtt_ms = predictor.take()
                    new_cycle, state, new_observe_ms, observed_at, compensate_age = pending
                    pending = None
                    if discard_pending:
                        event(new_cycle, "chunk_discarded", "pedal reset")
                        discard_pending = False
                        request_at = camera_wait_since = time.perf_counter()
                        continue
                    new_chunk = validate_chunk(reply[1])
                    if log is not None:
                        log.note_header(reply[2])
                        log.chunk(new_cycle, state, new_chunk)
                    event(new_cycle, "chunk_received",
                          f"infer_ms={reply[2].get('infer_ms', 0):.1f} len={len(new_chunk)} rtt_ms={new_rtt_ms:.1f}")
                    age = time.perf_counter() - observed_at
                    new_start = async_start_index(age, dt) if compensate_age else 0
                    new_end = planned_action_steps(args, new_chunk)
                    if new_start >= new_end:
                        detail = (f"stale age_ms={age * 1000:.1f} skipped={new_start} "
                                  f"planned={new_end} predicted={len(new_chunk)}")
                        event(new_cycle, "chunk_discarded", detail)
                        print(f"cycle={new_cycle} discarded {detail}; requesting a fresh observation", flush=True)
                        # Keep executing the old tail, or hold if exhausted. Never
                        # clamp to a stale last row or index beyond the prediction.
                        request_at = camera_wait_since = time.perf_counter()
                        continue
                    if not check_chunk_jumps(new_cycle, state, new_chunk, filtered_action, new_start):
                        finish("rejected replacement")
                        return
                    finish("replaced")
                    if waiting:
                        event(new_cycle, "wait_end")
                        waiting = False
                    cycle, chunk, index = new_cycle, new_chunk, new_start
                    hand_reference = state[6:].copy()
                    start_index = new_start
                    execute_steps = new_end
                    header, rtt_ms, observe_ms = reply[2], new_rtt_ms, new_observe_ms
                    execute_start, overruns = time.perf_counter(), 0
                    if filtered_action is None:
                        filtered_action = state.copy()
                    if view is not None:
                        view.set_chunk(chunk[start_index:execute_steps, :3])
                    event(cycle, "chunk_start",
                          f"planned={execute_steps} predicted={len(chunk)} skipped={start_index} age_ms={age * 1000:.1f}")

                if chunk is None:
                    if predictor.future is None and not can_request():
                        return
                    if not waiting:
                        event(seq, "wait_start")
                        waiting = True
                    refresh_views(robot, camera, view)
                    time.sleep(0.002)
                    continue

                action, filtered_action = filter_action(chunk[index], filtered_action, action_alpha, hand_reference)
                info = robot.apply_action(filtered_action)
                robot.policy_hand_target = np.array(chunk[index][6:], dtype=float)  # for --hand-state command
                first_sent = time.perf_counter()
                if log is not None:
                    log.command(cycle, index, action, filtered_action, info)
                index += 1
                # Recompute from actual send time: slow IK/IO shifts the forecast,
                # and a late reply never causes a burst of catch-up commands.
                next_action_at = first_sent + dt
                if predictor.future is None and can_request():
                    request_at = next_action_at + (execute_steps - index) * dt - lead
                    camera_wait_since = max(first_sent, request_at)
                refresh_views(robot, camera, view)
                substeps = getattr(robot, "substeps", 1)
                for step in range(2, substeps + 1):
                    wait_until(first_sent + (step - 1) / substeps * dt)
                    robot.send_substep(step / substeps)
                if time.perf_counter() > next_action_at:
                    overruns += 1
                wait_until(next_action_at)
                if index == execute_steps:
                    finish("complete")
            except PedalReset:
                finish("pedal reset")
                if waiting:
                    event(seq, "wait_end")
                    waiting = False
                event(seq, "pedal_reset")
                # Keep the sole socket request until its reply is drained, but
                # never execute a prediction made before returning to the start.
                discard_pending = predictor.future is not None
                pause_at_start(args, robot, camera, pedal, view)
                filtered_action = None
                request_at = camera_wait_since = time.perf_counter()
    finally:
        predictor.close()


def check_rtc_chunk(args, chunk, length=None):
    if len(chunk) < args.rtc_horizon + 2:
        raise ValueError(f"--rtc-horizon {args.rtc_horizon} needs chunks of at least {args.rtc_horizon + 2} "
                         f"actions; the predictor sent {len(chunk)}")
    if length is not None and len(chunk) != length:
        raise ValueError(f"RTC chunk length changed from {length} to {len(chunk)}")


def run_rtc(args, robot, camera, sock, pedal=None, view=None, log=None):
    """Real-time chunking: the arm does not wait for the predictor (inference/predictor/rtc.py).

    Chunk index 0 is the observation (the policy's actions are relative to the
    observed state), so every chunk is executed from index 1, one action per
    tick at --hz. Once --rtc-horizon of its actions have run (counting those run
    from the previous chunk while this one was predicted), the next request goes
    out right after action k0 is commanded: the arm reference is the filtered/
    reachable commanded pose, as in run_async, and the request carries the
    previous absolute targets chunk[k0:] and the expected
    delay d, the most actions run while waiting for any of the last
    RTC_DELAY_HISTORY replies. The predictor expresses the overlap relative to
    this reference without moving its absolute targets. If the arm is too far
    from the commanded pose, the measured pose goes out with no
    chunk: the policy replans from the arm
    instead of continuing the plan. The arm keeps executing the old chunk; the new
    one, whose index i continues old step k0 + i, takes over at the first tick
    after its reply arrives: at index m + 1 after m more old actions. If the old
    chunk runs out first, the arm holds its last target. Only the first chunk
    after the start or a pedal reset is waited for, with the arm at rest.
    """
    action_alpha = ema_alphas()
    dt = 1.0 / args.hz
    seq = 0
    if pedal is not None:
        pedal.poll()  # Ignore presses made during setup and the start move.
    while not args.max_cycles or seq < args.max_cycles:
        image, capture_time, state, observe_ms = capture(robot, camera, seq, log)
        send_start = time.perf_counter()
        protocol.send_obs(sock, seq, image, state, t_capture=capture_time, jpeg_quality=args.jpeg_quality,
                          rtc={"prev_chunk": np.zeros((0, 19)), "delay": 0, "max_guidance": args.rtc_max_guidance})
        reply = receive_chunk(sock, seq, state, log)
        if reply is None:
            return
        chunk, header = reply
        rtt = time.perf_counter() - send_start
        check_rtc_chunk(args, chunk)
        print(f"cycle={seq} rtc first chunk={len(chunk)} hz={args.hz:g} observe={observe_ms:.1f}ms "
              f"infer={header.get('infer_ms', 0):.1f}ms rtt={rtt * 1000:.1f}ms", flush=True)
        delays = deque([math.ceil(rtt / dt)], maxlen=RTC_DELAY_HISTORY)
        chunk_seq, index, seq = seq, 1, seq + 1
        filtered_action = state.copy()
        hand_reference = state[6:].copy()
        pending = None
        overruns = starved = 0
        interrupted = False
        if view is not None:
            view.set_chunk(chunk[:, :3])
        next_tick = time.perf_counter()
        while True:
            if pedal_pressed(pedal):
                interrupted = True
                break
            if pending is not None and reply_ready(sock):
                m, k0 = pending["executed"], pending["k0"]
                if log is not None:
                    log.event(chunk_seq, "chunk_done", f"overruns={overruns} starved={starved}")
                reply = receive_chunk(sock, pending["seq"], pending["state"], log)
                if reply is None:
                    return
                new, header = reply
                check_rtc_chunk(args, new, len(chunk))
                if not check_chunk_jumps(pending["seq"], pending["state"], new,
                                         filtered_action, m + 1):
                    return
                delays.append(m)
                # The last old action run is chunk[k0 + m]; new[m + 1] follows it.
                step_mm = np.linalg.norm(new[m + 1, :3] - chunk[k0 + m, :3]) * 1000
                old_step_mm = (np.linalg.norm(chunk[k0 + m + 1, :3] - chunk[k0 + m, :3]) * 1000
                               if k0 + m + 1 < len(chunk) else float("nan"))
                ran = np.arange(1, m + 1)  # new steps whose old counterparts ran during inference
                ran_mm = np.linalg.norm(new[ran, :3] - chunk[k0 + ran, :3], axis=1).max() * 1000 if m else 0.0
                print(f"cycle={pending['seq']} rtc delay={m} (expected {pending['delay']}) "
                      f"infer={header.get('infer_ms', 0):.1f}ms "
                      f"wait={(time.perf_counter() - pending['sent']) * 1000:.0f}ms "
                      f"takeover step={step_mm:.1f}mm (old plan {old_step_mm:.1f}mm) "
                      f"off executed={ran_mm:.1f}mm overruns={overruns} starved={starved}", flush=True)
                if log is not None:
                    log.event(pending["seq"], "rtc_takeover",
                              f"delay={m} expected={pending['delay']} step_mm={step_mm:.2f} "
                              f"old_step_mm={old_step_mm:.2f} off_executed_mm={ran_mm:.2f}")
                chunk, chunk_seq, index = new, pending["seq"], m + 1
                hand_reference = pending["state"][6:].copy()
                pending = None
                overruns = starved = 0
                if view is not None:
                    view.set_chunk(chunk[:, :3])
            first_sent = None
            if index < len(chunk):
                action, filtered_action = filter_action(chunk[index], filtered_action, action_alpha, hand_reference)
                info = robot.apply_action(filtered_action)
                robot.policy_hand_target = np.array(chunk[index][6:], dtype=float)  # for --hand-state command
                first_sent = time.perf_counter()  # after IK: later substeps keep even spacing from here
                if log is not None:
                    log.command(chunk_seq, index, action, filtered_action, info)
                index += 1
                if pending is not None:
                    pending["executed"] += 1
            elif pending is None:
                break  # --max-cycles reached and its last chunk executed
            else:
                starved += 1  # the old chunk ran out first: hold the last target
            if (pending is None and index - 1 >= args.rtc_horizon
                    and (not args.max_cycles or seq < args.max_cycles)):
                k0 = index - 1  # the action just commanded
                image, capture_time, state, _ = capture(robot, camera, seq, log)
                # Match async's reference selection. The overlap remains absolute:
                # the predictor converts it relative to this state, including SE(3)
                # rotation. A reference different from the raw action is expected;
                # only a tracking fallback (translation or rotation) drops guidance.
                keep_overlap = not getattr(robot, "anchor_fallback", False)
                prev = chunk[k0:] if keep_overlap else chunk[:0]
                delay = max(delays)
                protocol.send_obs(sock, seq, image, state, t_capture=capture_time, jpeg_quality=args.jpeg_quality,
                                  rtc={"prev_chunk": prev, "delay": delay, "max_guidance": args.rtc_max_guidance})
                pending = {"seq": seq, "k0": k0, "state": state, "delay": delay, "executed": 0,
                           "sent": time.perf_counter()}
                seq += 1
            refresh_views(robot, camera, view)
            if first_sent is not None:
                finish_action(robot, dt, first_sent)
            next_tick += dt
            remaining = next_tick - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            else:
                overruns += 1
                next_tick = time.perf_counter()  # late: continue from now instead of rushing to catch up
        if log is not None:
            log.event(chunk_seq, "chunk_done",
                      f"overruns={overruns} starved={starved}{' interrupted' if interrupted else ''}")
        if not interrupted:
            return
        # Its chunk continues motion the reset abandoned: drain it unexecuted. A
        # DAgger takeover must not wait for the predictor, so it drains afterwards.
        drain_after = pending is not None and is_dagger(pedal)
        if pending is not None and not drain_after:
            protocol.recv_action(sock)
        if log is not None:
            log.event(seq, "pedal_reset")
        pause_at_start(args, robot, camera, pedal, view)
        if drain_after:
            protocol.recv_action(sock)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictor", required=True, help="GPU predictor hostname/IP")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--hz", type=float, default=15.0, help="Match camera sync rate / training stride")
    p.add_argument("--execute-steps", type=int, default=0,
                   help="Maximum actions to execute from each returned chunk; 0 uses the whole chunk (default). "
                        "Async timing uses this count, capped to the returned length")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--async-inference", action="store_true",
                   help="Predict during playback and replace remaining actions when the reply is ready")
    p.add_argument("--inference-latency-ms", type=float, default=70.0,
                   help="Async request lead time before the estimated chunk end (default: %(default)s ms)")
    p.add_argument("--max-cycles", type=int, default=0)
    p.add_argument("--timeout", type=float, default=30.0, help="TCP timeout in seconds")
    p.add_argument("--jpeg-quality", type=int, default=85)
    p.add_argument("--fake", action="store_true", help="Synthetic observations; no hardware imports/connections")
    p.add_argument("--hand-api-repo", type=Path, default=DEFAULT_HAND_API_REPO)
    p.add_argument("--hand-config", type=Path, default=DEFAULT_HAND_CONFIG)
    p.add_argument("--hand-port", default=DEFAULT_HAND_PORT)
    p.add_argument("--hand-velocity", type=float, default=defaults.FOLLOWER_PROFILE_VELOCITY_RAD_S)
    p.add_argument("--hand-acceleration", type=float, default=defaults.FOLLOWER_PROFILE_ACCELERATION_RAD_S2)
    p.add_argument("--hand-command-hz", type=float, default=100.0,
                   help="Send the latest hand target at this rate, independently of --hz (default: %(default)s)")
    p.add_argument("--hand-telemetry-hz", type=float, default=0.0,
                   help="Optional position/velocity/current log rate, 0..50 Hz (default: 0, no extra serial reads). "
                        "Shares the hand writer and may reduce its achieved write rate")
    for name, default in (
        ("interface", defaults.DEFAULT_PIPER_INTERFACE), ("channel", defaults.DEFAULT_PIPER_CHANNEL),
        ("firmware", defaults.DEFAULT_PIPER_FIRMWARE), ("installation-pos", defaults.DEFAULT_PIPER_INSTALLATION_POS),
        ("payload", defaults.DEFAULT_PIPER_PAYLOAD),
    ):
        p.add_argument(f"--piper-{name}", default=default)
    p.add_argument("--piper-speed", type=int, default=100)
    p.add_argument("--arm-control", choices=("joint", "pose"), default="joint",
                   help="joint: local damped IK with joint speed caps, sent with move_j (default); "
                        "pose: firmware Cartesian move_p (previous behavior)")
    p.add_argument("--max-joint-speed-deg-s", type=float, nargs=6, metavar="DEG_S",
                   default=None, help="Joint speed caps J1..J6 for --arm-control joint "
                                      "(default: inference/executor/joint_control.py)")
    p.add_argument("--command-hz", type=float, default=60.0,
                   help="With --arm-control joint, send interpolated move_j targets at about this rate "
                        "(rounded to a whole number per action: 4 per action at --hz 15); "
                        "set it to --hz for one jump per action")
    modes.add_argument("--rtc", action="store_true",
                   help="Real-time chunking: request the next chunk while executing the current one, guided to "
                        "continue it, so the arm does not wait for the predictor (needs this repo's predictor)")
    p.add_argument("--rtc-horizon", type=int, default=8,
                   help="With --rtc, actions executed from each chunk (including those run while it was "
                        "predicted) before the next request")
    p.add_argument("--rtc-max-guidance", type=float, default=20.0,
                   help="With --rtc, clip of the guidance toward the previous chunk (the RTC paper's beta, "
                        "inference/predictor/rtc.py); 0 disables guidance")
    p.add_argument("--state-anchor", choices=("command", "measured"), default="command",
                   help="Arm pose sent as the observation state, which the predictor anchors each chunk to: "
                        "the last commanded pose (default) or the measured pose (previous behavior)")
    p.add_argument("--anchor-max-mm", type=float, default=50.0,
                   help="With --state-anchor command, send the measured pose instead when the arm is "
                        "farther than this from the commanded pose")
    p.add_argument("--anchor-max-deg", type=float, default=20.0,
                   help="Same fallback for orientation")
    p.add_argument("--hand-state", choices=("measured", "command"), default="measured",
                   help="Hand positions sent as the observation state, which the predictor also adds each "
                        "chunk's hand deltas to: the measured hand (default, previous behavior) or the unscaled "
                        "policy target of the action just sent, like the leader hand recorded in the demos")
    p.add_argument("--hand-state-max-rad", type=float, default=1.5,
                   help="With --hand-state command, send the measured position for any motor farther than "
                        "this from its command (a stalled or faulted motor)")
    p.add_argument("--ik-damping-sigma", type=float, default=None,
                   help="IK damping starts when the Jacobian's smallest singular value is below this "
                        "(default: inference/executor/joint_control.py; 0 = exact IK)")
    p.add_argument("--j5-cross-zero", action="store_true",
                   help="With --arm-control joint, let the IK move J5 through zero (the wrist singularity), "
                        "as the demonstrations do, instead of keeping it on its starting side at least "
                        "10 deg from zero; the joint speed caps and IK damping still bound each step")
    p.add_argument("--start-home", choices=sorted(defaults.PIPER_START_JOINTS_DEG),
                   default=defaults.DEFAULT_EXECUTOR_START,
                   help="Named joint-space start before the first observation (default: %(default)s)")
    p.add_argument("--start-profile", type=Path,
                   help="Recorded task-specific arm and hand start JSON; overrides the default named start")
    p.add_argument("--start-joints-deg", type=float, nargs=6, metavar="DEG", default=None,
                   help="Explicit J1..J6 start in degrees; overrides --start-home")
    p.add_argument("--start-speed-deg-s", type=float, default=10.0,
                   help="Speed of the fastest-moving joint during the start move")
    p.add_argument("--start-id", type=int, default=None,
                   help="Repeat a start logged in --start-log (its joints and hand start)")
    p.add_argument("--start-log", type=Path, default=DEFAULT_START_LOG,
                   help="Every start reached is appended here (default: %(default)s)")
    p.add_argument("--start-jitter-mm", type=float, default=0.0,
                   help="Random flange position offset (up to this radius) around the start; logged; default off")
    p.add_argument("--start-jitter-deg", type=float, default=0.0,
                   help="Random flange orientation offset (up to this angle) around the start; logged; default off")
    p.add_argument("--no-start-move", action="store_true", help="Start from wherever the arm and hand are")
    p.add_argument("--no-hand-start", action="store_true",
                   help="Move only the arm; the hand holds its position (hand start always follows --start-home)")
    p.add_argument("--cam-width", type=int, default=defaults.TASK_CAMERA_WIDTH)
    p.add_argument("--cam-height", type=int, default=defaults.TASK_CAMERA_HEIGHT)
    p.add_argument("--cam-flip", default=defaults.TASK_CAMERA_FLIP,
                   choices=["none", "horizontal", "vertical", "both", "180"])
    p.add_argument("--cam-fps", type=int, default=defaults.TASK_CAMERA_FPS)
    p.add_argument("--cam-exposure-us", type=int, default=defaults.TASK_CAMERA_EXPOSURE_US)
    p.add_argument("--cam-iso", type=int, default=defaults.TASK_CAMERA_ISO)
    p.add_argument("--cam-white-balance-k", type=int, default=defaults.TASK_CAMERA_WHITE_BALANCE_K)
    p.add_argument("--camera-timeout", type=float, default=5.0)
    p.add_argument("--no-pedal", action="store_true",
                   help="Run without the foot pedal (no pedal return-to-start); implied by --fake")
    p.add_argument("--foot-pedal-device", help="Foot pedal input device (default: auto-detect)")
    p.add_argument("--traj-view", nargs="?", type=Path, const=DEFAULT_TRAJ_DATASET, default=None,
                   metavar="DATASET",
                   help="Show demonstrated trajectories and the live EEF pose in 3D "
                        f"(default dataset: {DEFAULT_TRAJ_DATASET.name})")
    p.add_argument("--show", action="store_true",
                   help="Show the wrist camera live while executing; q/Esc stops like Ctrl-C")
    p.add_argument("--record-video", action="store_true",
                   help="Record the flipped wrist view to wrist.mp4 in the run folder, including inference waits and pedal pauses")
    p.add_argument("--log-root", type=Path, default=DEFAULT_RUN_LOG_ROOT,
                   help="Save each run's Piper feedback (200 Hz), commands, and chunks under here "
                        "(default: %(default)s)")
    p.add_argument("--no-log", action="store_true", help="Do not save the run log")
    from inference.executor import dagger as dagger_mode
    dagger_mode.add_arguments(p)
    args = p.parse_args(argv)
    raw_args = sys.argv[1:] if argv is None else argv
    dagger_mode.apply_defaults(args, raw_args)
    args.task_start_profile = None
    args.task_start_sha256 = None
    args.saved_start_record = None
    if args.start_profile is not None:
        if args.start_joints_deg or args.start_id is not None or any(
                value == "--start-home" or value.startswith("--start-home=") for value in raw_args):
            p.error("Use --start-profile alone, without --start-home, --start-joints-deg, or --start-id")
        try:
            from data_collection.collection.task_start import validate_task_start
            args.start_profile = args.start_profile.expanduser().resolve()
            profile_bytes = args.start_profile.read_bytes()
            args.task_start_profile = validate_task_start(json.loads(profile_bytes))
            args.task_start_sha256 = hashlib.sha256(profile_bytes).hexdigest()
            validate_task_start_for_executor(args, args.task_start_profile)
        except (OSError, ValueError, KeyError) as exc:
            p.error(str(exc))
    dagger_mode.check_arguments(p, args)
    if args.record_video and args.fake:
        p.error("--record-video requires the real wrist camera; remove --fake")
    if not np.isfinite(args.hand_telemetry_hz) or not 0 <= args.hand_telemetry_hz <= 50:
        p.error("--hand-telemetry-hz must be finite and in [0, 50]")
    if args.hand_telemetry_hz and (args.no_log or args.fake):
        p.error("--hand-telemetry-hz requires logging and real hardware mode")
    if args.execute_steps < 0:
        p.error("--execute-steps must be nonnegative (0 uses the whole chunk)")
    if not np.isfinite(args.inference_latency_ms) or args.inference_latency_ms < 0:
        p.error("--inference-latency-ms must be finite and nonnegative")
    if args.rtc and args.execute_steps:
        p.error("--execute-steps applies to synchronous/async playback; use --rtc-horizon with --rtc")
    for name in ("hz", "timeout", "camera_timeout", "hand_velocity", "hand_acceleration", "hand_command_hz", "start_speed_deg_s"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be finite and positive")
    from inference.executor.joint_control import DAMPING_SIGMA, DEFAULT_MAX_JOINT_SPEED_DEG_S
    if args.max_joint_speed_deg_s is None:
        args.max_joint_speed_deg_s = list(DEFAULT_MAX_JOINT_SPEED_DEG_S)
    if args.ik_damping_sigma is None:
        args.ik_damping_sigma = DAMPING_SIGMA
    if not all(0 < v <= 180 for v in args.max_joint_speed_deg_s) or not 0 <= args.ik_damping_sigma <= 0.2:
        p.error("Require --max-joint-speed-deg-s in (0, 180] and --ik-damping-sigma in [0, 0.2]")
    if not args.hz <= args.command_hz <= 200:
        p.error("Require --hz <= --command-hz <= 200")
    if args.rtc_horizon < 1 or not 0 <= args.rtc_max_guidance <= 1000:
        p.error("Require --rtc-horizon >= 1 and --rtc-max-guidance in [0, 1000]")
    if args.rtc and args.state_anchor != "command":
        p.error("--rtc continues the commanded plan from the action just sent; use --state-anchor command")
    if not args.anchor_max_mm > 0 or not args.anchor_max_deg > 0:
        p.error("Require positive --anchor-max-mm and --anchor-max-deg")
    if not args.hand_state_max_rad > 0:
        p.error("Require positive --hand-state-max-rad")
    if args.hand_state == "command" and (getattr(args, "dagger", None) is not None
                                         or getattr(args, "takeover", None) is not None):
        p.error("--hand-state command is for policy-only rollouts: DAgger takeovers move the hand "
                "outside the policy, so its last command would be stale")
    if args.start_speed_deg_s > 30:
        p.error("--start-speed-deg-s above 30 is not allowed")
    if not 0 <= args.start_jitter_mm <= 100 or not 0 <= args.start_jitter_deg <= 30:
        p.error("Require --start-jitter-mm 0..100 and --start-jitter-deg 0..30")
    if args.start_id is not None:
        if args.start_joints_deg:
            p.error("Use either --start-id or --start-joints-deg")
        logged = load_start_log(args.start_log)
        if not 0 <= args.start_id < len(logged):
            p.error(f"--start-id {args.start_id} is not in {args.start_log} ({len(logged)} starts logged)")
        args.saved_start_record = logged[args.start_id]
        saved_profile = args.saved_start_record.get("task_start_profile")
        if saved_profile is not None:
            try:
                validate_task_start_for_executor(args, saved_profile)
            except (OSError, ValueError, KeyError) as exc:
                p.error(str(exc))
            args.task_start_profile = saved_profile
            args.task_start_sha256 = logged[args.start_id].get("task_start_sha256")
    if args.max_cycles < 0 or not 1 <= args.jpeg_quality <= 100 or not 1 <= args.piper_speed <= 100:
        p.error("Require max-cycles >= 0, jpeg-quality 1..100, piper-speed 1..100")
    if args.cam_fps <= 0 or not 0 < args.cam_exposure_us <= 1_000_000 / args.cam_fps:
        p.error("Require cam-fps > 0 and cam-exposure-us within one frame")
    if not 100 <= args.cam_iso <= 1600 or not 1000 <= args.cam_white_balance_k <= 12000:
        p.error("Require cam-iso 100..1600 and cam-white-balance-k 1000..12000")
    hand_action_scales()  # Reject invalid configured gains before any hardware connection.
    return args


def main():
    args = parse_args()
    robot = camera = sock = pedal = view = session = None
    log = None if args.no_log else RunLog(args.log_root)
    if log is not None:
        log.configure(args)
    try:
        # Establish predictor connectivity before enabling any actuators.
        sock = socket.create_connection((args.predictor, args.port), timeout=args.timeout)
        protocol.set_low_latency(sock)
        prepared = None
        if args.dagger is not None:
            from inference.executor import dagger as dagger_mode
            # Calibrations load before any hardware moves, so a bad one fails early.
            prepared = dagger_mode.prepare(args)
            pedal = dagger_mode.create_pedals(args)
            print(f"Foot pedals on {pedal.trigger.active_device}: {pedal.describe()}.")
        elif not args.no_pedal and not args.fake:
            from scripts.piper_api.foot_pedal import FootPedalTrigger
            pedal = FootPedalTrigger(args.foot_pedal_device, debounce_s=0.3)
            pedal.start()
            print(f"Foot pedal: {pedal.active_device}. Press it during the policy to return to the start.")
        if args.traj_view is not None:
            from inference.executor.trajectory_view import TrajectoryView
            view = TrajectoryView(args.traj_view)
            view.update()
        camera = FakeCamera() if args.fake else OakCamera(args)
        robot = FakeRobot() if args.fake else RobotIO(args)
        if log is not None:
            log.configure(args, robot)
        if args.dagger is not None:
            session = pedal = dagger_mode.create_session(args, prepared, robot, camera, pedal, log)
        if pedal is not None:
            wait_for_policy_start(robot, camera, pedal, view)
        if args.record_video:
            directory = log.directory if log is not None else RunLog(args.log_root).directory
            camera.start_recording(directory / "wrist.mp4")
        (run_rtc if args.rtc else run)(args, robot, camera, sock, pedal, view, log)
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        if session is not None:
            # Saves a rollout still in progress; needs the Piper log, so before it stops.
            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                session.close()
            except Exception as exc:
                print(f"WARNING: closing the DAgger session failed: {exc!r}", flush=True)
            finally:
                signal.signal(signal.SIGINT, previous)
        # Save before closing hardware, with Ctrl-C ignored: a second Ctrl-C or a
        # stuck close must not lose the log.
        if log is not None:
            hand_writer = getattr(robot, "hand_writer", None)
            if hand_writer is not None:
                hand_writer.close()  # Freeze write/telemetry rows before saving.
            piper_log = getattr(robot, "piper_log", None)
            if piper_log is not None:
                piper_log.stop()
            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                log.save(args, None if piper_log is None else list(piper_log.rows))
            except Exception as exc:
                print(f"WARNING: saving the run log failed: {exc!r}", flush=True)
            finally:
                signal.signal(signal.SIGINT, previous)
        try:
            if robot is not None:
                robot.close()
        finally:
            try:
                if camera is not None:
                    camera.close()
            finally:
                try:
                    if sock is not None:
                        sock.close()
                finally:
                    if pedal is not None:
                        pedal.stop()
                    if view is not None:
                        view.close()
                    if log is not None:
                        log.plot()


if __name__ == "__main__":
    main()
