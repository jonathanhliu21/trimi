from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FollowerContactSnapshot:
    motor_ids: tuple[int, ...]
    contact_feedback: tuple[float, ...]
    normalized_joint_difference: tuple[float, ...]


@dataclass(frozen=True)
class TrackerSample:
    """Latest pose of a tracked object; count increases with every sample."""

    monotonic_ns: int
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]
    lost: bool
    count: int


@dataclass(frozen=True)
class ArmHealth:
    """Latest Piper feedback health: ok while every drive is enabled with no error code."""

    monotonic_ns: int
    ok: bool
    problem: str
    rate_hz: float
    joints: tuple[float, ...] | None = None


@dataclass(frozen=True)
class PiperJointSample:
    """Latest measured joints (radians), timestamped at feedback receipt."""

    monotonic_ns: int
    joints: tuple[float, ...]


@dataclass(frozen=True)
class PiperControllerStatus:
    monotonic_ns: int
    arm_status: str
    err_code: int | None


class SharedState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tracker_samples: dict[str, TrackerSample] = {}
        self._latest_hand_target: np.ndarray | None = None
        self._latest_follower_position_error: np.ndarray | None = None
        self._latest_follower_motor_ids: tuple[int, ...] | None = None
        self._latest_follower_contact_snapshot: FollowerContactSnapshot | None = None
        self._latest_tactile_contacts: tuple[bool, ...] | None = None
        self._latest_task_bgr: np.ndarray | None = None
        self._latest_arm_health: ArmHealth | None = None
        self._latest_piper_joints: PiperJointSample | None = None
        self._latest_piper_controller_status: PiperControllerStatus | None = None
        # Routine pedal -> leader hand worker, the only thread on the hand's bus:
        # (pose,) holds the fingers at pose, (None,) releases them, None: nothing pending.
        self._hand_hold_request: tuple[np.ndarray | None] | None = None
        self.shutdown = threading.Event()

    def request_hand_hold(self, pose: np.ndarray | None) -> None:
        """Ask the hand worker to hold the fingers at pose (torque on), or with None to release them."""
        with self._lock:
            self._hand_hold_request = (None if pose is None else np.asarray(pose, dtype=np.float64).copy(),)

    def take_hand_hold_request(self) -> tuple[np.ndarray | None] | None:
        """The latest hold request, once; a newer request replaces an untaken one."""
        with self._lock:
            request, self._hand_hold_request = self._hand_hold_request, None
            return request

    def set_piper_controller_status(self, status: PiperControllerStatus) -> None:
        with self._lock:
            self._latest_piper_controller_status = status

    def latest_piper_controller_status(self) -> PiperControllerStatus | None:
        with self._lock:
            return self._latest_piper_controller_status

    def set_piper_joints(self, sample: PiperJointSample) -> None:
        with self._lock:
            self._latest_piper_joints = sample

    def latest_piper_joints(self) -> PiperJointSample | None:
        with self._lock:
            return self._latest_piper_joints

    def set_arm_health(self, health: ArmHealth) -> None:
        with self._lock:
            self._latest_arm_health = health

    def latest_arm_health(self) -> ArmHealth | None:
        with self._lock:
            return self._latest_arm_health

    def set_hand_target(self, target: np.ndarray) -> None:
        value = np.asarray(target, dtype=np.float64)
        with self._lock:
            self._latest_hand_target = value.copy()

    def latest_hand_target(self) -> np.ndarray | None:
        with self._lock:
            if self._latest_hand_target is None:
                return None
            return self._latest_hand_target.copy()

    def set_follower_position_error(
        self,
        position_error: np.ndarray,
        motor_ids: tuple[int, ...] | list[int] | None = None,
    ) -> None:
        """Publish threshold-adjusted follower error in follower motor order."""

        value = np.asarray(position_error, dtype=np.float64)
        ids = (
            None
            if motor_ids is None
            else tuple(int(motor_id) for motor_id in motor_ids)
        )
        if ids is not None and len(ids) != len(value):
            raise ValueError("Follower motor IDs and position error must align")
        with self._lock:
            self._latest_follower_position_error = value.copy()
            self._latest_follower_motor_ids = ids

    def latest_follower_position_error(self) -> np.ndarray | None:
        with self._lock:
            if self._latest_follower_position_error is None:
                return None
            return self._latest_follower_position_error.copy()

    def latest_follower_position_error_by_motor_id(self) -> dict[int, float]:
        with self._lock:
            if (
                self._latest_follower_position_error is None
                or self._latest_follower_motor_ids is None
            ):
                return {}
            return {
                motor_id: float(error)
                for motor_id, error in zip(
                    self._latest_follower_motor_ids,
                    self._latest_follower_position_error,
                )
            }

    def set_follower_contact_snapshot(
        self,
        motor_ids: tuple[int, ...] | list[int],
        contact_feedback: np.ndarray | tuple[float, ...] | list[float],
        normalized_joint_difference: np.ndarray | tuple[float, ...] | list[float],
    ) -> None:
        ids = tuple(int(motor_id) for motor_id in motor_ids)
        feedback = tuple(float(value) for value in contact_feedback)
        normalized = tuple(float(value) for value in normalized_joint_difference)
        if not len(ids) == len(feedback) == len(normalized):
            raise ValueError("Follower contact snapshot vectors must align")
        snapshot = FollowerContactSnapshot(ids, feedback, normalized)
        with self._lock:
            self._latest_follower_contact_snapshot = snapshot

    def latest_follower_contact_snapshot(
        self,
    ) -> FollowerContactSnapshot | None:
        with self._lock:
            return self._latest_follower_contact_snapshot

    def set_tactile_contacts(
        self, contacts: tuple[bool, ...] | list[bool] | None
    ) -> None:
        """Publish fingertip contacts in index, middle, ring, thumb order."""

        value = (
            None
            if contacts is None
            else tuple(bool(contact) for contact in contacts)
        )
        if value is not None and len(value) != 4:
            raise ValueError("Tactile contacts must contain three fingers and a thumb")
        with self._lock:
            self._latest_tactile_contacts = value

    def latest_tactile_contacts(self) -> tuple[bool, ...] | None:
        with self._lock:
            return self._latest_tactile_contacts

    def set_tracker_pose(
        self,
        name: str,
        monotonic_ns: int,
        position,
        quaternion,
        *,
        lost: bool = False,
    ) -> None:
        """Publish a tracker pose (meters, quaternion x, y, z, w) for live display."""

        with self._lock:
            previous = self._tracker_samples.get(name)
            self._tracker_samples[name] = TrackerSample(
                monotonic_ns=int(monotonic_ns),
                position=tuple(float(value) for value in position),
                quaternion=tuple(float(value) for value in quaternion),
                lost=bool(lost),
                count=1 if previous is None else previous.count + 1,
            )

    def latest_tracker_poses(self) -> dict[str, TrackerSample]:
        with self._lock:
            return dict(self._tracker_samples)

    def set_task_frame(self, bgr: np.ndarray) -> None:
        with self._lock:
            self._latest_task_bgr = bgr.copy()

    def latest_task_frame(self) -> np.ndarray | None:
        with self._lock:
            if self._latest_task_bgr is None:
                return None
            return self._latest_task_bgr.copy()
