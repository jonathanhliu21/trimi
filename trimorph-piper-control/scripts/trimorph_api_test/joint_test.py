"""Hardware bring-up CLI for an XL330 or XM335 finger test fixture.

The commands mirror ``xl330_hand_test.py``, but every bus operation is limited
to the motor IDs for the finger selected by ``--test-finger``. Most commands
default to ``finger-1`` (motor IDs 4, 5, and 6). The ``home`` and ``goto``
commands select every configured motor when ``--test-finger`` is omitted.

Run from the repository root, for example:

    .venv/bin/python scripts/trimorph_api_test/two_joint_test.py record
    .venv/bin/python scripts/trimorph_api_test/two_joint_test.py record --motors 5
    .venv/bin/python scripts/trimorph_api_test/two_joint_test.py profile_move_sequential
    .venv/bin/python scripts/trimorph_api_test/two_joint_test.py profile_move --motors 4
    .venv/bin/python scripts/trimorph_api_test/two_joint_test.py stream_move --motors 4,5
    .venv/bin/python scripts/trimorph_api_test/two_joint_test.py measure_current --motors 4,5
    .venv/bin/python scripts/trimorph_api_test/two_joint_test.py measure_position_error --motors 4,5
    .venv/bin/python scripts/trimorph_api_test/two_joint_test.py detect_contact --motors 4,5
    .venv/bin/python scripts/trimorph_api_test/joint_test.py goto
    .venv/bin/python scripts/trimorph_api_test/two_joint_test.py home

Use ``--test-finger`` before the command to select the motors under test:

    .venv/bin/python scripts/trimorph_api_test/two_joint_test.py \
        --test-finger thumb record

To home only one finger while preserving every other saved home offset:

    .venv/bin/python scripts/trimorph_api_test/two_joint_test.py \
        --test-finger thumb home

Add ``--joints`` after ``home`` to home only motor IDs from that finger:

    .venv/bin/python scripts/trimorph_api_test/two_joint_test.py \
        --test-finger thumb home --joints 0 2

The ``motor_model`` in the selected YAML determines whether the fixture uses
XL330-M077-T or XM335-T323-T motors. Use a model-specific configuration so the
baud rate, gains, current limit, calibration, and joint limits match the
physical fixture. A single invocation expects all selected motors to be the
same configured model.

Review the YAML and the motion constants below before running ``home`` or a
motion command. Every command attempts to disable torque before closing the
serial port.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import yaml

# Direct ``python scripts/.../two_joint_test.py`` execution only places this
# script's directory on sys.path. Add the repository root for the shared
# data_collection package.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from data_collection.collection.contact_detection import (
    CONTACT_ENTER_THRESHOLD,
    CONTACT_EXIT_THRESHOLD,
    CONTACT_MAX_VELOCITY_RAD_S,
    CONTACT_MOTION_CURRENT_THRESHOLD_MA,
    CONTACT_VIRTUAL_SPRING_STIFFNESS,
    ContactStateMachine,
    contact_feedback,
)
from data_collection.collection.hand_common import is_compatible_dynamixel_model
from midas_hand_api import HandConfig, MidasHand, home_hand


DEFAULT_CONFIG_PATH = REPOSITORY_ROOT / "config" / "xl330_test_config.yaml"
SUPPORTED_MOTOR_MODELS = ("xl330-m077-t", "xm335-t323-t")
TEST_FINGER_MOTOR_IDS = {
    "thumb": (0, 1, 2, 3),
    "finger-1": (4, 5, 6),
    "finger-2": (7, 8, 9),
    "finger-3": (10, 11, 12),
    "all": range(0, 13)
}
DEFAULT_TEST_FINGER = "finger-1"

# Review these calibrated targets before moving hardware. The YAML joint signs
# must make these calibrated targets move each joint in the intended direction.
# TODO fix this for trimorph thumb
OPEN_ANGLES_RAD = (
    0.0,
    0.0,
    0.8,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
)
CLOSE_ANGLES_RAD = (
    -1.4,
    -1.4,
    -0.1,
    1.5,
    -1.5,
    -1.4,
    0.0,
    -1.5,
    -1.4,
    0.0,
    -1.5,
    -1.4,
    0.0,
)

# Calibrated joint pose captured from the final printed row of a full-hand
# ``record`` run. Keys are Dynamixel motor IDs and values are radians.
GOTO_JOINTS = {
    0: -2.799,
    1: -2.779,
    2: 1.393,
    3: -0.430,
    4: -0.025,
    5: -0.194,
    6: -0.034,
    7: 0.059,
    8: -0.807,
    9: 0.052,
    10: 0.562,
    11: -1.022,
    12: 1.949,
}

MOTOR_LABELS = {
    0: "Thumb IP",
    1: "Thumb MCP",
    2: "Thumb CMC side",
    3: "Thumb CMC roll",
    4: "Index PIP",
    5: "Index MCP flex",
    6: "Index MCP abduct",
    7: "Middle PIP",
    8: "Middle MCP flex",
    9: "Middle MCP abduct",
    10: "Ring PIP",
    11: "Ring MCP flex",
    12: "Ring MCP abduct",
}

PROFILE_MOVE_VELOCITY_RAD_S = 3.0
PROFILE_MOVE_ACCELERATION_RAD_S2 = 50.0
POSITION_TOLERANCE_RAD = 0.1
PROFILE_MOVE_TIMEOUT_S = 4.0
STREAM_MOVE_RATE_HZ = 30.0
STREAM_MOVE_DURATION_S = 2.0
STREAM_MOVE_SETTLE_S = 0.5
MEASUREMENT_POSITIONS_RAD = {
    0: 0.0,
    1: 0.0,
    2: 0.0,
    3: 1.0,
    4: -0.1,  # Index PIP
    5: -0.5,  # Index MCP flex
    6: -0.5,  # Index MCP abduct
    7: -0.1,  # Index PIP
    8: -0.5,  # Index MCP flex
    9: -0.5,  # Index MCP abduct
    10: -0.1,  # Index PIP
    11: -0.5,  # Index MCP flex
    12: -0.5,  # Index MCP abduct
}
class _CurrentRecorder:
    """Collect selected motor currents only when explicitly sampled."""

    def __init__(self, hand: MidasHand, motor_ids: Sequence[int]) -> None:
        self._hand = hand
        self.motor_ids = tuple(motor_ids)
        self._indices = tuple(hand.motor_ids.index(motor_id) for motor_id in motor_ids)
        self._start_time: Optional[float] = None
        self._trial = 1
        self.trials: list[int] = []
        self.times_s: list[float] = []
        self.currents_ma: list[list[float]] = []
        self.target_positions_rad: list[list[float]] = []
        self.actual_positions_rad: list[list[float]] = []
        self.target_velocities_rad_s: list[list[float]] = []
        self.actual_velocities_rad_s: list[list[float]] = []
        self._previous_time_s: Optional[float] = None
        self._previous_targets: Optional[np.ndarray] = None
        self.latest_actual_velocities_rad_s: Optional[np.ndarray] = None
        self.latest_currents_ma: Optional[np.ndarray] = None

    def start_trial(self, trial: int) -> None:
        self._trial = trial
        self._start_time = None
        self._previous_time_s = None
        self._previous_targets = None

    def sample(
        self,
        target_positions_rad: Sequence[float],
        elapsed_s: Optional[float] = None,
        target_velocities_rad_s: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        now = time.monotonic()
        if self._start_time is None:
            self._start_time = now
        sample_time_s = now - self._start_time if elapsed_s is None else elapsed_s
        targets = np.asarray(target_positions_rad, dtype=float)
        if target_velocities_rad_s is None:
            if self._previous_time_s is None or self._previous_targets is None:
                target_velocities = np.zeros_like(targets)
            else:
                delta_t = sample_time_s - self._previous_time_s
                target_velocities = (targets - self._previous_targets) / delta_t
        else:
            target_velocities = np.asarray(target_velocities_rad_s, dtype=float)

        actual_positions, actual_velocities, currents = self._hand.read_pos_vel_cur()
        self.latest_actual_velocities_rad_s = np.asarray(actual_velocities, dtype=float)
        self.latest_currents_ma = np.asarray(currents, dtype=float)
        self.trials.append(self._trial)
        self.times_s.append(sample_time_s)
        self.currents_ma.append([float(currents[index]) for index in self._indices])
        self.target_positions_rad.append(
            [float(targets[index]) for index in self._indices]
        )
        self.actual_positions_rad.append(
            [float(actual_positions[index]) for index in self._indices]
        )
        self.target_velocities_rad_s.append(
            [float(target_velocities[index]) for index in self._indices]
        )
        self.actual_velocities_rad_s.append(
            [float(actual_velocities[index]) for index in self._indices]
        )
        self._previous_time_s = sample_time_s
        self._previous_targets = np.array(targets, copy=True)
        return actual_positions


def _output_current_csv(recorder: _CurrentRecorder, output: Path) -> None:
    if not recorder.times_s:
        raise RuntimeError("No movement current samples were recorded")

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    header = ["trial", "elapsed_s"]
    for motor_id in recorder.motor_ids:
        header.extend(
            (
                f"motor_{motor_id}_current_ma",
                f"motor_{motor_id}_target_position_rad",
                f"motor_{motor_id}_actual_position_rad",
                f"motor_{motor_id}_target_velocity_rad_s",
                f"motor_{motor_id}_actual_velocity_rad_s",
            )
        )

    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for sample_index, elapsed_s in enumerate(recorder.times_s):
            row = [recorder.trials[sample_index], elapsed_s]
            for motor_index in range(len(recorder.motor_ids)):
                row.extend(
                    (
                        recorder.currents_ma[sample_index][motor_index],
                        recorder.target_positions_rad[sample_index][motor_index],
                        recorder.actual_positions_rad[sample_index][motor_index],
                        recorder.target_velocities_rad_s[sample_index][motor_index],
                        recorder.actual_velocities_rad_s[sample_index][motor_index],
                    )
                )
            writer.writerow(row)
    print(f"Saved movement telemetry CSV to {output}")


def _parse_motor_ids(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "motor IDs must be comma-separated integers"
        ) from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one motor ID is required")
    if len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("motor IDs must be unique")
    return result


def _motion_angles(motor_id: int) -> tuple[float, float]:
    """Return the joint-specific open and closed targets for a motor."""

    return OPEN_ANGLES_RAD[motor_id], CLOSE_ANGLES_RAD[motor_id]


def _load_config(
    path: Path,
    motor_ids: Optional[Sequence[int]] = None,
) -> HandConfig:
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    if isinstance(data, dict) and "homed_motor_ids" in data and "motor_model" not in data:
        raise ValueError(
            f"{path} is a homing results sidecar, not a hand configuration. "
            "Use --config config/xl330_test_config.yaml; its home_offsets_file "
            "loads the saved offsets automatically."
        )
    full_config = HandConfig.load(path)
    if full_config.motor_model not in SUPPORTED_MOTOR_MODELS:
        raise ValueError(
            f"This script supports only XL330-M077-T and XM335-T323-T, but "
            f"{path} selects {full_config.motor_model}"
        )
    if motor_ids is None:
        return full_config
    return full_config.subset(motor_ids)


def _require_reviewed_config(path: Path) -> None:
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    if data.get("placeholders_unreviewed", True):
        raise RuntimeError(
            "Motion refused: review joint limits, joint signs, homing directions, "
            "CAD offsets and the motion angle constants in this script, then "
            "set placeholders_unreviewed: false in the YAML."
        )


def _require_homing_entries(config: HandConfig) -> None:
    homing_ids = {
        entry[0]
        for entry in config.thumb_homing_table + config.finger_homing_table
    }
    missing = sorted(set(config.motor_ids) - homing_ids)
    if missing:
        raise ValueError(
            "No homing entry is configured for selected motor IDs "
            f"{missing}; refusing to move toward an unknown hard stop"
        )


def _validate_home_joints(
    joints: Optional[Sequence[int]],
    test_finger: Optional[str],
) -> None:
    if joints is None or test_finger is None:
        return
    allowed_ids = set(TEST_FINGER_MOTOR_IDS[test_finger])
    invalid_ids = sorted(set(joints) - allowed_ids)
    if invalid_ids:
        raise ValueError(
            f"Home joints {invalid_ids} do not belong to {test_finger}; "
            f"allowed motor IDs are {sorted(allowed_ids)}"
        )


def _verify_bus(hand: MidasHand) -> None:
    models = hand.ping()
    missing = sorted(set(hand.motor_ids) - set(models))
    wrong_models = {
        motor_id: model_number
        for motor_id, model_number in models.items()
        if not is_compatible_dynamixel_model(
            model_number, hand.config.expected_model_number
        )
    }
    if missing:
        raise OSError(f"Configured motors did not respond: {missing}")
    if wrong_models:
        raise OSError(f"Unexpected Dynamixel model numbers: {wrong_models}")


def _confirm_motion(action: str, assume_yes: bool) -> None:
    if assume_yes:
        return
    response = input(
        f"{action} will move physical hardware. Type MOVE to continue: "
    ).strip()
    if response != "MOVE":
        raise RuntimeError("Motion cancelled")


def _run_home(args: argparse.Namespace, config: HandConfig) -> None:
    _require_reviewed_config(args.config)
    _require_homing_entries(config)
    selected_ids = list(config.motor_ids) if args.joints is None else args.joints
    action = f"Homing motor IDs {selected_ids}"
    _confirm_motion(action, args.yes)
    hand = MidasHand(config, autoconnect=False)
    try:
        hand.connect()
        _verify_bus(hand)
        hand.configure(enable_torque=False)
        home_hand(
            hand,
            save=True,
            config_path=args.config,
            joints=args.joints,
            force_save=args.force_save,
            current_threshold_ma=args.current_threshold_ma,
            homing_velocity_rad_s=args.velocity_rad_s,
        )
        homed = f"motor IDs {selected_ids}"
        destination = config.home_offsets_file or args.config
        print(f"Homing complete; measured offsets for {homed} saved to {destination}")
    finally:
        if hand.is_connected:
            hand.shutdown()


def _wait_for_motor(
    hand: MidasHand,
    motor_id: int,
    target_rad: float,
    timeout_s: float,
    sample_motion: Optional[Callable[[], Sequence[float]]] = None,
    skip_target_safety: bool = False,
) -> bool:
    motor_index = hand.motor_ids.index(motor_id)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        positions = hand.read_pos() if sample_motion is None else sample_motion()
        measured = float(positions[motor_index])
        if abs(measured - target_rad) <= POSITION_TOLERANCE_RAD:
            return True
        time.sleep(0.02)
    measured = float(hand.read_pos()[motor_index])
    message = (
        f"Motor {motor_id} did not reach {target_rad:.3f} rad; "
        f"last reading was {measured:.3f} rad"
    )
    if skip_target_safety:
        print(f"WARNING: {message}; continuing because --skip-target-safety is set")
        return False
    raise TimeoutError(message)


def _check_move_target(config: HandConfig, motor_id: int, target: float) -> None:
    index = config.motor_ids.index(motor_id)
    lower = float(config.joint_lower_limits[index])
    upper = float(config.joint_upper_limits[index])
    if not lower <= target <= upper:
        raise ValueError(
            f"Motor {motor_id} target {target:.3f} is outside configured "
            f"limits [{lower:.3f}, {upper:.3f}]"
        )


def _selected_motor_ids(
    args: argparse.Namespace,
    config: HandConfig,
) -> tuple[int, ...]:
    selected = config.motor_ids if args.motors is None else args.motors
    unknown_ids = sorted(set(selected) - set(config.motor_ids))
    if unknown_ids:
        raise ValueError(
            f"Selected motor IDs {unknown_ids} are not in the fixture "
            f"{list(config.motor_ids)}"
        )
    return tuple(selected)


def _print_selected_values(
    elapsed_s: float,
    values: Sequence[float],
    selected_indices: Sequence[int],
) -> None:
    formatted = "[{}]".format(
        " ".join(f"{float(values[index]):8.3f}" for index in selected_indices)
    )
    print(f"{elapsed_s:8.3f}s {formatted}")


def _run_profile_move(args: argparse.Namespace, config: HandConfig) -> None:
    _require_reviewed_config(args.config)
    # if not any(abs(offset) > 1e-9 for offset in config.home_offsets):
    #     raise RuntimeError(
    #         "All selected home_offsets are zero; run and review homing first"
    #     )

    test_motor_ids = _selected_motor_ids(args, config)
    for motor_id in test_motor_ids:
        open_angle, close_angle = _motion_angles(motor_id)
        _check_move_target(config, motor_id, close_angle)
        _check_move_target(config, motor_id, open_angle)
    print(f"Selected motor IDs = {list(test_motor_ids)}")
    print(
        "Open angles (rad)  = "
        f"{[_motion_angles(motor_id)[0] for motor_id in test_motor_ids]}"
    )
    print(
        "Close angles (rad) = "
        f"{[_motion_angles(motor_id)[1] for motor_id in test_motor_ids]}"
    )
    if args.skip_target_safety:
        print("WARNING: target timeout failures will not stop this movement sequence")
    _confirm_motion("Profile move testing", args.yes)

    hand = MidasHand(config, autoconnect=False)
    current_recorder: Optional[_CurrentRecorder] = None
    try:
        hand.connect()
        _verify_bus(hand)
        hand.configure(enable_torque=False)
        if args.output_current is not None:
            current_recorder = _CurrentRecorder(hand, test_motor_ids)

        for trial in range(1, args.trials + 1):
            print(f"Trial {trial}/{args.trials}")
            if current_recorder is not None:
                current_recorder.start_trial(trial)
            for motor_id in test_motor_ids:
                motor_index = hand.motor_ids.index(motor_id)
                label = MOTOR_LABELS.get(motor_id, "unlabelled joint")
                open_angle, close_angle = _motion_angles(motor_id)
                print(
                    f"Motor {motor_id} ({label}): closing to "
                    f"{close_angle:.3f} rad, then opening to "
                    f"{open_angle:.3f} rad"
                )
                try:
                    # Establish a non-jumping goal before enabling this motor alone.
                    hold_position = hand.read_pos()
                    hand.set_positions(hold_position, clip=True)
                    hand.set_motion_profile(
                        profile_velocity_rad_s=args.profile_velocity_rad_s,
                        profile_acceleration_rad_s2=args.profile_acceleration_rad_s2,
                        motor_ids=[motor_id],
                    )
                    hand.enable_torque([motor_id])

                    target = np.array(hold_position, copy=True)
                    target[motor_index] = close_angle
                    target_velocity = np.zeros_like(target)
                    target_velocity[motor_index] = (
                        np.sign(close_angle - hold_position[motor_index])
                        * args.profile_velocity_rad_s
                    )
                    hand.set_positions(target)
                    _wait_for_motor(
                        hand,
                        motor_id,
                        close_angle,
                        args.timeout_s,
                        None
                        if current_recorder is None
                        else lambda: current_recorder.sample(
                            target,
                            target_velocities_rad_s=target_velocity,
                        ),
                        args.skip_target_safety,
                    )
                    time.sleep(args.pause_s)

                    target[motor_index] = open_angle
                    target_velocity[motor_index] = (
                        np.sign(open_angle - close_angle)
                        * args.profile_velocity_rad_s
                    )
                    hand.set_positions(target)
                    _wait_for_motor(
                        hand,
                        motor_id,
                        open_angle,
                        args.timeout_s,
                        None
                        if current_recorder is None
                        else lambda: current_recorder.sample(
                            target,
                            target_velocities_rad_s=target_velocity,
                        ),
                        args.skip_target_safety,
                    )
                    time.sleep(args.pause_s)
                finally:
                    hand.disable_torque([motor_id])
    finally:
        if hand.is_connected:
            hand.shutdown()
    if current_recorder is not None:
        _output_current_csv(current_recorder, args.output_current)


def _run_stream_move(args: argparse.Namespace, config: HandConfig) -> None:
    """Stream equally spaced targets from open to closed and back to open."""

    _require_reviewed_config(args.config)
    test_motor_ids = _selected_motor_ids(args, config)
    open_angles = np.array(
        [_motion_angles(motor_id)[0] for motor_id in test_motor_ids]
    )
    close_angles = np.array(
        [_motion_angles(motor_id)[1] for motor_id in test_motor_ids]
    )
    for motor_id in test_motor_ids:
        open_angle, close_angle = _motion_angles(motor_id)
        _check_move_target(config, motor_id, open_angle)
        _check_move_target(config, motor_id, close_angle)
    sample_count = max(2, int(round(args.duration_s * args.rate_hz)) + 1)
    leg_times = np.linspace(0.0, args.duration_s, sample_count)
    close_samples = np.linspace(open_angles, close_angles, sample_count)
    open_samples = np.linspace(close_angles, open_angles, sample_count)

    # Do not send the closed endpoint twice at the turnaround. Keeping one copy
    # also preserves the requested setpoint interval across both legs.
    sample_times = np.concatenate((leg_times, args.duration_s + leg_times[1:]))
    samples = np.concatenate((close_samples, open_samples[1:]), axis=0)

    print(f"Selected motor IDs = {list(test_motor_ids)}")
    print(f"Open angles (rad)  = {open_angles.tolist()}")
    print(f"Close angles (rad) = {close_angles.tolist()}")
    if args.skip_target_safety:
        print("WARNING: target timeout failures will not stop this movement sequence")
    print(
        f"Stream             = open -> close -> open, {sample_count} points per "
        f"leg over {args.duration_s:.3f}s per leg at approximately "
        f"{args.rate_hz:.1f}Hz"
    )
    print(
        "Motion profile     = "
        + (
            f"enabled ({PROFILE_MOVE_VELOCITY_RAD_S:g} rad/s, "
            f"{PROFILE_MOVE_ACCELERATION_RAD_S2:g} rad/s^2)"
            if args.motion_profile
            else "disabled"
        )
    )
    print(
        f"Contact detection  = entry {CONTACT_ENTER_THRESHOLD:g} rad, "
        f"exit {CONTACT_EXIT_THRESHOLD:g} rad, motion suppressed above "
        f"{CONTACT_MAX_VELOCITY_RAD_S:g} rad/s"
    )
    _confirm_motion("Stream move testing", args.yes)

    hand = MidasHand(config, autoconnect=False)
    current_recorder: Optional[_CurrentRecorder] = None
    try:
        hand.connect()
        _verify_bus(hand)
        hand.configure(enable_torque=False)
        if args.output_current is not None:
            current_recorder = _CurrentRecorder(hand, test_motor_ids)

        selected_indices = [
            hand.motor_ids.index(motor_id) for motor_id in test_motor_ids
        ]
        hold_position = hand.read_pos()
        hand.set_positions(hold_position, clip=False)
        hand.enable_torque(test_motor_ids)

        open_target = np.array(hold_position, copy=True)
        open_target[selected_indices] = open_angles
        for trial in range(1, args.trials + 1):
            print(f"Trial {trial}/{args.trials}")
            hand.set_motion_profile(
                profile_velocity_rad_s=(
                    PROFILE_MOVE_VELOCITY_RAD_S if args.motion_profile else None
                ),
                profile_acceleration_rad_s2=(
                    PROFILE_MOVE_ACCELERATION_RAD_S2
                    if args.motion_profile
                    else None
                ),
                motor_ids=test_motor_ids,
            )
            hand.set_positions(open_target)
            for motor_id, open_angle in zip(test_motor_ids, open_angles):
                _wait_for_motor(
                    hand,
                    motor_id,
                    float(open_angle),
                    args.preposition_timeout_s,
                    skip_target_safety=args.skip_target_safety,
                )
            if args.settle_s > 0:
                time.sleep(args.settle_s)

            # Write the requested profile state again before streaming so the
            # test never depends on register values inherited from prior runs.
            hand.set_motion_profile(
                profile_velocity_rad_s=(
                    PROFILE_MOVE_VELOCITY_RAD_S if args.motion_profile else None
                ),
                profile_acceleration_rad_s2=(
                    PROFILE_MOVE_ACCELERATION_RAD_S2
                    if args.motion_profile
                    else None
                ),
                motor_ids=test_motor_ids,
            )

            if current_recorder is not None:
                current_recorder.start_trial(trial)
            target = np.array(open_target, copy=True)
            previous_target = np.array(target, copy=True)
            previous_sample_t: Optional[float] = None
            contact_detectors = {
                index: ContactStateMachine() for index in selected_indices
            }
            start_t = time.monotonic()
            for tick, (sample_t, angles_rad) in enumerate(zip(sample_times, samples)):
                target[selected_indices] = angles_rad
                commanded_velocities = np.zeros_like(target)
                if previous_sample_t is not None:
                    sample_dt = float(sample_t) - previous_sample_t
                    commanded_velocities = (target - previous_target) / sample_dt
                hand.set_positions(target)
                if current_recorder is not None:
                    actual_positions = current_recorder.sample(
                        target,
                        float(sample_t),
                        target_velocities_rad_s=commanded_velocities,
                    )
                    actual_velocities = (
                        current_recorder.latest_actual_velocities_rad_s
                    )
                    if actual_velocities is None:
                        raise RuntimeError("Current recorder did not capture velocity")
                    actual_currents = current_recorder.latest_currents_ma
                    if actual_currents is None:
                        raise RuntimeError("Current recorder did not capture current")
                else:
                    actual_positions, actual_velocities, actual_currents = (
                        hand.read_pos_vel_cur()
                    )

                candidate_feedback = contact_feedback(
                    target - actual_positions,
                    thresholds=CONTACT_EXIT_THRESHOLD,
                )
                feedback = np.zeros_like(candidate_feedback)
                now_s = time.monotonic()
                for index, detector in contact_detectors.items():
                    feedback[index] = detector.update(
                        commanded_velocity_rad_s=float(
                            commanded_velocities[index]
                        ),
                        measured_velocity_rad_s=float(actual_velocities[index]),
                        measured_current_ma=float(actual_currents[index]),
                        candidate_feedback=float(candidate_feedback[index]),
                        now_s=now_s,
                    )
                if np.any(feedback[selected_indices] != 0.0):
                    _print_selected_values(
                        now_s - start_t,
                        feedback,
                        selected_indices,
                    )

                previous_target = np.array(target, copy=True)
                previous_sample_t = float(sample_t)

                if tick + 1 < len(samples):
                    next_tick_t = start_t + float(sample_times[tick + 1])
                    sleep_s = next_tick_t - time.monotonic()
                    if sleep_s > 0:
                        time.sleep(sleep_s)

            print(f"Trial {trial} stream move complete.")
    finally:
        if hand.is_connected:
            hand.shutdown()
    if current_recorder is not None:
        _output_current_csv(current_recorder, args.output_current)


def _run_record(args: argparse.Namespace, config: HandConfig) -> None:
    record_motor_ids = _selected_motor_ids(args, config)
    record_indices = [
        config.motor_ids.index(motor_id) for motor_id in record_motor_ids
    ]
    record_motor_id_set = set(record_motor_ids)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not any(abs(offset) > 1e-9 for offset in config.home_offsets):
        print(
            "WARNING: all selected home_offsets are zero; recorded values will not "
            "be meaningful calibrated joint angles until homing is complete."
        )

    hand = MidasHand(config, autoconnect=False)
    sample_period = 1.0 / args.rate_hz
    sample_count = 0
    start_monotonic = time.monotonic()

    try:
        hand.connect()
        _verify_bus(hand)
        hand.disable_torque()
        print("Torque is disabled. Move the joints manually; press Ctrl-C to stop.")
        print(f"Recording calibrated actuator angles and velocities to {output}")

        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["elapsed_s", "unix_time_s"]
                + [f"motor_{motor_id}_rad" for motor_id in record_motor_ids]
                + [
                    f"motor_{motor_id}_velocity_rad_s"
                    for motor_id in record_motor_ids
                ]
            )
            next_sample = time.monotonic()
            while (
                args.duration_s is None
                or time.monotonic() - start_monotonic < args.duration_s
            ):
                now = time.monotonic()
                if now < next_sample:
                    time.sleep(next_sample - now)
                elapsed = time.monotonic() - start_monotonic
                positions, velocities, _ = hand.read_pos_vel_cur()
                writer.writerow(
                    [elapsed, time.time()]
                    + [float(positions[index]) for index in record_indices]
                    + [float(velocities[index]) for index in record_indices]
                )
                stream.flush()
                sample_count += 1
                if args.print_every and sample_count % args.print_every == 0:
                    formatted = "[{}]".format(
                        " ".join(
                            f"{float(position):8.3f}"
                            if motor_id in record_motor_id_set
                            else " " * 8
                            for motor_id, position in zip(hand.motor_ids, positions)
                        )
                    )
                    print(f"{elapsed:8.3f}s {formatted}")
                next_sample += sample_period
    except KeyboardInterrupt:
        print("\nRecording stopped by user.")
    finally:
        if hand.is_connected:
            hand.shutdown()
    print(f"Saved {sample_count} samples to {output}")


def _run_goto(args: argparse.Namespace, config: HandConfig) -> None:
    """Move the configured motors to ``GOTO_JOINTS`` and hold the pose."""

    _require_reviewed_config(args.config)
    missing_motor_ids = sorted(set(config.motor_ids) - GOTO_JOINTS.keys())
    if missing_motor_ids:
        raise ValueError(
            f"No goto position is configured for motor IDs {missing_motor_ids}; "
            "add them to GOTO_JOINTS"
        )

    goto_positions = np.asarray(
        [GOTO_JOINTS[motor_id] for motor_id in config.motor_ids],
        dtype=float,
    )
    for motor_id, position in zip(config.motor_ids, goto_positions):
        _check_move_target(config, motor_id, float(position))

    print(f"Selected motor IDs = {list(config.motor_ids)}")
    print(f"Goto positions (rad) = {goto_positions.tolist()}")
    _confirm_motion("Goto", args.yes)

    hand = MidasHand(config, autoconnect=False)
    try:
        hand.connect()
        _verify_bus(hand)
        hand.configure(enable_torque=False)

        # Hold the measured pose before enabling torque, then command the goto
        # pose with a bounded velocity and acceleration profile.
        hold_position = hand.read_pos()
        hand.set_positions(hold_position, clip=False)
        hand.set_motion_profile(
            profile_velocity_rad_s=PROFILE_MOVE_VELOCITY_RAD_S,
            profile_acceleration_rad_s2=PROFILE_MOVE_ACCELERATION_RAD_S2,
            motor_ids=config.motor_ids,
        )
        hand.enable_torque(config.motor_ids)
        hand.set_positions(goto_positions)

        for motor_id, position in zip(config.motor_ids, goto_positions):
            _wait_for_motor(
                hand,
                motor_id,
                float(position),
                args.timeout_s,
            )

        print("Goto pose reached; torque is enabled. Press Ctrl-C to release.")
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nGoto hold stopped by user.")
    finally:
        if hand.is_connected:
            hand.shutdown()


def _run_continuous_measurement(
    args: argparse.Namespace,
    config: HandConfig,
    *,
    measurement: str,
) -> None:
    """Move selected motors to the measurement pose and print samples until stopped."""

    _require_reviewed_config(args.config)
    measure_motor_ids = _selected_motor_ids(args, config)
    missing_target_ids = sorted(
        set(measure_motor_ids) - MEASUREMENT_POSITIONS_RAD.keys()
    )
    if missing_target_ids:
        raise ValueError(
            "No measurement position is configured for motor IDs "
            f"{missing_target_ids}; add them to MEASUREMENT_POSITIONS_RAD"
        )
    measure_positions = np.array(
        [MEASUREMENT_POSITIONS_RAD[motor_id] for motor_id in measure_motor_ids]
    )
    for motor_id, position in zip(measure_motor_ids, measure_positions):
        _check_move_target(config, motor_id, float(position))

    print(f"Selected motor IDs = {list(measure_motor_ids)}")
    print(f"Measurement positions (rad) = {measure_positions.tolist()}")
    measurement_names = {
        "current": "Current",
        "position_error": "Position error",
        "contact": "Contact feedback",
    }
    measurement_name = measurement_names[measurement]
    _confirm_motion(f"{measurement_name} measurement", args.yes)

    hand = MidasHand(config, autoconnect=False)
    try:
        hand.connect()
        _verify_bus(hand)
        hand.configure(enable_torque=False)

        # Establish a non-jumping goal for every configured motor before enabling
        # only the motors selected for this measurement.
        target = np.array(hand.read_pos(), copy=True)
        measure_indices = [
            hand.motor_ids.index(motor_id) for motor_id in measure_motor_ids
        ]
        target[measure_indices] = measure_positions
        hand.set_positions(target, clip=False)
        hand.set_motion_profile(
            profile_velocity_rad_s=PROFILE_MOVE_VELOCITY_RAD_S,
            profile_acceleration_rad_s2=PROFILE_MOVE_ACCELERATION_RAD_S2,
            motor_ids=measure_motor_ids,
        )
        hand.enable_torque(measure_motor_ids)
        hand.set_positions(target)

        for motor_id, position in zip(measure_motor_ids, measure_positions):
            _wait_for_motor(
                hand,
                motor_id,
                float(position),
                args.timeout_s,
            )

        units = {
            "current": "mA",
            "position_error": "rad",
            "contact": "virtual spring units",
        }[measurement]
        print(
            f"{measurement_name} ({units}), motor IDs {list(measure_motor_ids)}. "
            "Press Ctrl-C to stop."
        )
        if measurement == "contact":
            print(
                f"Contact entry/exit thresholds = {CONTACT_ENTER_THRESHOLD:g}/"
                f"{CONTACT_EXIT_THRESHOLD:g} rad; motion speed threshold = "
                f"{CONTACT_MAX_VELOCITY_RAD_S:g} rad/s; current entry = "
                f"{CONTACT_MOTION_CURRENT_THRESHOLD_MA:g} mA; virtual spring "
                f"stiffness = {CONTACT_VIRTUAL_SPRING_STIFFNESS:g}"
            )
        contact_detectors = {
            index: ContactStateMachine() for index in measure_indices
        }
        sample_period = 1.0 / args.rate_hz
        start_monotonic = time.monotonic()
        next_sample = start_monotonic
        while True:
            now = time.monotonic()
            if now < next_sample:
                time.sleep(next_sample - now)
            elapsed = time.monotonic() - start_monotonic
            positions, velocities, currents = hand.read_pos_vel_cur()
            position_errors = target - positions
            if measurement == "current":
                values = currents
            elif measurement == "position_error":
                values = position_errors
            else:
                candidate_feedback = contact_feedback(
                    position_errors,
                    thresholds=CONTACT_EXIT_THRESHOLD,
                )
                values = np.zeros_like(candidate_feedback)
                sample_time_s = time.monotonic()
                for index, detector in contact_detectors.items():
                    values[index] = detector.update(
                        commanded_velocity_rad_s=0.0,
                        measured_velocity_rad_s=float(velocities[index]),
                        measured_current_ma=float(currents[index]),
                        candidate_feedback=float(candidate_feedback[index]),
                        now_s=sample_time_s,
                    )
                if not np.any(values[measure_indices] != 0.0):
                    next_sample += sample_period
                    continue
            _print_selected_values(elapsed, values, measure_indices)
            next_sample += sample_period
    except KeyboardInterrupt:
        print(f"\n{measurement_name} measurement stopped by user.")
    finally:
        if hand.is_connected:
            hand.shutdown()


def _run_measure_current(args: argparse.Namespace, config: HandConfig) -> None:
    _run_continuous_measurement(args, config, measurement="current")


def _run_measure_position_error(
    args: argparse.Namespace,
    config: HandConfig,
) -> None:
    _run_continuous_measurement(args, config, measurement="position_error")


def _run_detect_contact(args: argparse.Namespace, config: HandConfig) -> None:
    _run_continuous_measurement(args, config, measurement="contact")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=(
            "XL330-M077-T or XM335-T323-T YAML configuration "
            f"(default: {DEFAULT_CONFIG_PATH})"
        ),
    )
    parser.add_argument(
        "--test-finger",
        choices=tuple(TEST_FINGER_MOTOR_IDS),
        default=None,
        help=(
            "Finger whose motors may be tested and torque-enabled; for home "
            "and goto, omit this option to select every configured motor "
            f"(other commands default to {DEFAULT_TEST_FINGER})"
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    home = commands.add_parser(
        "home",
        help=(
            "Home every configured motor, or only the finger selected by "
            "--test-finger"
        ),
    )
    home.add_argument(
        "--joints",
        nargs="+",
        type=int,
        metavar="MOTOR_ID",
        help=(
            "Motor IDs to home (default: all motors selected by --test-finger, "
            "or all configured motors when --test-finger is omitted)"
        ),
    )
    home.add_argument("--current-threshold-ma", type=float, default=200.0)
    home.add_argument("--velocity-rad-s", type=float, default=1.5)
    home.add_argument("--yes", action="store_true", help="Skip the MOVE prompt")
    home.add_argument(
        "--force-save",
        action="store_true",
        help="Save measured home offsets even if moving to software zero times out",
    )

    profile_move = commands.add_parser(
        "profile_move",
        help="Move one or more fixture motors closed then open",
    )
    profile_move.add_argument(
        "--motors",
        type=_parse_motor_ids,
        default=None,
        help="Fixture motor IDs to test (default: all configured motors)",
    )
    _add_profile_move_arguments(profile_move)

    profile_move_sequential = commands.add_parser(
        "profile_move_sequential",
        help="Profile-move all fixture motors sequentially to verify mapping",
    )
    profile_move_sequential.set_defaults(motors=None)
    _add_profile_move_arguments(profile_move_sequential)

    stream_move = commands.add_parser(
        "stream_move",
        help="Stream equally spaced targets open to closed and back to open",
    )
    stream_move.add_argument(
        "--motors",
        type=_parse_motor_ids,
        default=None,
        help="Fixture motor IDs to stream together (default: all configured motors)",
    )
    stream_move.add_argument(
        "--rate-hz",
        type=float,
        default=STREAM_MOVE_RATE_HZ,
        help=f"Setpoint streaming rate (default: {STREAM_MOVE_RATE_HZ:g} Hz)",
    )
    stream_move.add_argument(
        "--duration-s",
        type=float,
        default=STREAM_MOVE_DURATION_S,
        help=f"Duration of each close/open leg (default: {STREAM_MOVE_DURATION_S:g}s)",
    )
    stream_move.add_argument(
        "--preposition-timeout-s",
        type=float,
        default=PROFILE_MOVE_TIMEOUT_S,
        help="Timeout while moving to each joint's open angle before streaming",
    )
    stream_move.add_argument(
        "--settle-s",
        type=float,
        default=STREAM_MOVE_SETTLE_S,
        help=f"Pause at the open pose before streaming (default: {STREAM_MOVE_SETTLE_S:g}s)",
    )
    stream_move.add_argument(
        "--motion-profile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable or disable the configured Dynamixel velocity/acceleration "
            "profile (default: enabled; disable with --no-motion-profile)"
        ),
    )
    stream_move.add_argument(
        "--yes",
        action="store_true",
        help="Skip the MOVE prompt",
    )
    _add_output_current_argument(stream_move)
    _add_skip_target_safety_argument(stream_move)
    _add_trials_argument(stream_move)

    record = commands.add_parser(
        "record",
        help="Disable torque and record selected calibrated actuator angles to CSV",
    )
    record.add_argument(
        "--motors",
        type=_parse_motor_ids,
        default=None,
        help="Fixture motor IDs to record (default: all configured motors)",
    )
    record.add_argument(
        "--output",
        type=Path,
        default=Path("two_joint_angles.csv"),
    )
    record.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite the output path if it already exists",
    )
    record.add_argument("--rate-hz", type=float, default=20.0)
    record.add_argument(
        "--duration-s",
        type=float,
        default=None,
        help="Stop after this duration; otherwise record until Ctrl-C",
    )
    record.add_argument(
        "--print-every",
        type=int,
        default=10,
        help="Print every Nth sample; use 0 to disable",
    )

    goto = commands.add_parser(
        "goto",
        help="Move to GOTO_JOINTS and hold the pose with torque enabled",
    )
    goto.add_argument(
        "--timeout-s",
        type=float,
        default=PROFILE_MOVE_TIMEOUT_S,
        help="Timeout while moving each selected motor to its goto position",
    )
    goto.add_argument("--yes", action="store_true", help="Skip the MOVE prompt")

    measure_current = commands.add_parser(
        "measure_current",
        help=(
            "Move selected motors to MEASUREMENT_POSITIONS_RAD and print currents"
        ),
    )
    _add_measurement_arguments(measure_current, "Current")

    measure_position_error = commands.add_parser(
        "measure_position_error",
        help=(
            "Move selected motors to MEASUREMENT_POSITIONS_RAD and print "
            "target-minus-current position errors"
        ),
    )
    _add_measurement_arguments(measure_position_error, "Position error")

    detect_contact = commands.add_parser(
        "detect_contact",
        help=(
            "Move selected motors to MEASUREMENT_POSITIONS_RAD and print "
            "virtual-spring feedback while contact is detected"
        ),
    )
    _add_measurement_arguments(detect_contact, "Contact")
    return parser


def _add_measurement_arguments(
    parser: argparse.ArgumentParser,
    quantity: str,
) -> None:
    parser.add_argument(
        "--motors",
        type=_parse_motor_ids,
        default=None,
        help="Fixture motor IDs to measure (default: all configured motors)",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=PROFILE_MOVE_TIMEOUT_S,
        help="Timeout while moving each selected motor to the measurement position",
    )
    parser.add_argument(
        "--rate-hz",
        type=float,
        default=20.0,
        help=f"{quantity} sampling and print rate (default: 20 Hz)",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the MOVE prompt",
    )


def _add_profile_move_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--profile-velocity-rad-s",
        type=float,
        default=PROFILE_MOVE_VELOCITY_RAD_S,
    )
    parser.add_argument(
        "--profile-acceleration-rad-s2",
        type=float,
        default=PROFILE_MOVE_ACCELERATION_RAD_S2,
    )
    parser.add_argument("--timeout-s", type=float, default=PROFILE_MOVE_TIMEOUT_S)
    parser.add_argument("--pause-s", type=float, default=0.5)
    parser.add_argument("--yes", action="store_true", help="Skip the MOVE prompt")
    _add_output_current_argument(parser)
    _add_skip_target_safety_argument(parser)
    _add_trials_argument(parser)


def _add_trials_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of movement trials to run sequentially (default: 1)",
    )


def _add_skip_target_safety_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--skip-target-safety",
        action="store_true",
        help=(
            "Continue after a target is not reached by its timeout; communication "
            "and other hardware errors remain fatal"
        ),
    )


def _add_output_current_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-current",
        nargs="?",
        const=Path("output/current.csv"),
        type=Path,
        metavar="PATH",
        help=(
            "Write movement-only current and position telemetry to CSV; "
            "optionally provide an output path (default: output/current.csv)"
        ),
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite the --output-current path if it already exists",
    )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if not args.config.is_file():
        parser.error(f"configuration file does not exist: {args.config}")
    if args.command in ("profile_move", "profile_move_sequential", "stream_move"):
        if args.trials <= 0:
            parser.error("--trials must be positive")
        if (
            args.output_current is not None
            and args.output_current.expanduser().exists()
            and not args.force
        ):
            parser.error(
                f"output current path already exists: {args.output_current}; "
                "use -f or --force to overwrite it"
            )
    if args.command == "record":
        if args.output.expanduser().exists() and not args.force:
            parser.error(
                f"output path already exists: {args.output}; "
                "use -f or --force to overwrite it"
            )
        if args.rate_hz <= 0:
            parser.error("--rate-hz must be positive")
        if args.duration_s is not None and args.duration_s <= 0:
            parser.error("--duration-s must be positive")
        if args.print_every < 0:
            parser.error("--print-every must be non-negative")
    elif args.command == "goto":
        if args.timeout_s <= 0:
            parser.error("--timeout-s must be positive")
    elif args.command in (
        "measure_current",
        "measure_position_error",
        "detect_contact",
    ):
        if args.timeout_s <= 0:
            parser.error("--timeout-s must be positive")
        if args.rate_hz <= 0:
            parser.error("--rate-hz must be positive")
    elif args.command == "stream_move":
        if args.rate_hz <= 0:
            parser.error("--rate-hz must be positive")
        if args.duration_s <= 0:
            parser.error("--duration-s must be positive")
        if args.preposition_timeout_s <= 0:
            parser.error("--preposition-timeout-s must be positive")
        if args.settle_s < 0:
            parser.error("--settle-s must be non-negative")
    elif args.command in ("profile_move", "profile_move_sequential"):
        if args.timeout_s <= 0:
            parser.error("--timeout-s must be positive")
        if args.pause_s < 0:
            parser.error("--pause-s must be non-negative")

    try:
        if args.command == "home":
            _validate_home_joints(args.joints, args.test_finger)
        if args.command in ("home", "goto") and args.test_finger is None:
            motor_ids = None
        else:
            test_finger = args.test_finger or DEFAULT_TEST_FINGER
            motor_ids = TEST_FINGER_MOTOR_IDS[test_finger]
        config = _load_config(args.config, motor_ids)
        if args.command == "home":
            _run_home(args, config)
        elif args.command in ("profile_move", "profile_move_sequential"):
            _run_profile_move(args, config)
        elif args.command == "stream_move":
            _run_stream_move(args, config)
        elif args.command == "record":
            _run_record(args, config)
        elif args.command == "goto":
            _run_goto(args, config)
        elif args.command == "measure_current":
            _run_measure_current(args, config)
        elif args.command == "measure_position_error":
            _run_measure_position_error(args, config)
        else:
            _run_detect_contact(args, config)
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
