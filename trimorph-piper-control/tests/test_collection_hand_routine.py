"""The kinesthetic collection finger-routine pedal (mock pedal and hand only)."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from data_collection.collect_hand_only import FootPedalCollectionController
from data_collection.collection.config import ARM_MODE_GRAVITY_COMP, HandOnlyCollectionConfig
from data_collection.collection.episode import RecordingManager
from data_collection.collection.hand_routine import HandRoutinePedal, load_pose, save_pose
from data_collection.collection.leader_hand_worker import run_leader_hand_worker
from data_collection.collection.shared_state import SharedState

A, B, C = 30, 48, 46
MOTORS = list(range(13))


class ScriptedPedal:
    """FootPedalTrigger stand-in: one batch of presses per poll, and the keys held down."""

    active_device = "/dev/input/test-pedal"

    def __init__(self):
        self.batches, self.held = [], {}

    def press(self, *codes, held=None):
        self.batches.append([SimpleNamespace(code=code) for code in codes])
        self.held.update(held or {})

    def poll(self):
        return self.batches.pop(0) if self.batches else []

    def held_s(self, code):
        return self.held.get(code)

    def current_hold_s(self):
        raise AssertionError("with a routine, episode holds are timed per key")


def make_config(directory, **kwargs):
    return HandOnlyCollectionConfig(
        dataset_root=Path(directory), hand_config=Path("config/xl330_new_hand_transparent.yaml"),
        hand_port="/dev/ttyUSB0", hand_measure_rate_hz=1000.0, warmup_time=0.0, episode_time=30.0,
        use_foot_pedal=True, hand_operating_mode=3, hand_routine_key_code=A,
        hand_routine_file=Path(directory) / "routine.json", **kwargs)


class HandRoutinePedalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "routine.json"
        self.pedal = ScriptedPedal()
        self.shared = SharedState()
        self.output = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def tearDown(self):
        self.directory.cleanup()

    def routine(self, pose=None, debounce_s=0.0):
        if pose is not None:
            save_pose(self.path, pose, MOTORS)
        return HandRoutinePedal(self.pedal, self.shared, A, self.path, MOTORS, save_hold_s=2.0,
                                debounce_s=debounce_s)

    def test_tap_holds_the_saved_pose_and_a_second_tap_releases(self):
        pose = np.linspace(-1.0, -0.2, 13)
        routine = self.routine(pose)
        self.pedal.press(A)  # pressed and released within one poll: a tap
        self.assertEqual(routine.episode_presses(self.pedal.poll()), [])
        request = self.shared.take_hand_hold_request()
        np.testing.assert_allclose(request[0], pose)
        self.pedal.press(A)
        routine.episode_presses(self.pedal.poll())
        self.assertEqual(self.shared.take_hand_hold_request(), (None,))

    def test_tap_acts_on_release(self):
        routine = self.routine(np.zeros(13))
        self.pedal.press(A, held={A: 0.1})
        routine.episode_presses(self.pedal.poll())
        self.assertIsNone(self.shared.take_hand_hold_request())
        self.pedal.held.pop(A)
        routine.episode_presses(self.pedal.poll())
        self.assertIsNotNone(self.shared.take_hand_hold_request())

    def test_other_pedals_pass_through_as_episode_presses(self):
        routine = self.routine(np.zeros(13))
        self.pedal.press(B, C)
        self.assertEqual([event.code for event in routine.episode_presses(self.pedal.poll())], [B, C])
        self.assertIsNone(self.shared.take_hand_hold_request())

    def test_tap_without_a_saved_pose_does_nothing(self):
        routine = self.routine()
        self.pedal.press(A)
        routine.episode_presses(self.pedal.poll())
        self.assertIsNone(self.shared.take_hand_hold_request())
        self.assertIn("no finger pose saved yet", self.output.getvalue())

    def test_long_hold_saves_the_measured_pose_without_moving(self):
        measured = np.linspace(-2.0, -0.5, 13)
        self.shared.set_hand_target(measured)
        routine = self.routine()
        self.pedal.press(A, held={A: 0.5})
        routine.episode_presses(self.pedal.poll())
        self.assertFalse(self.path.exists())
        self.pedal.held[A] = 2.1
        routine.episode_presses(self.pedal.poll())
        np.testing.assert_allclose(load_pose(self.path, MOTORS), measured)
        self.pedal.held.pop(A)  # the release after a save does nothing
        routine.episode_presses(self.pedal.poll())
        self.assertIsNone(self.shared.take_hand_hold_request())
        self.pedal.press(A)  # the next tap holds the pose just saved
        routine.episode_presses(self.pedal.poll())
        np.testing.assert_allclose(self.shared.take_hand_hold_request()[0], measured)

    def test_routine_and_episode_keys_debounce_separately(self):
        routine = self.routine(np.zeros(13), debounce_s=10.0)
        self.pedal.press(A, B)
        self.assertEqual([event.code for event in routine.episode_presses(self.pedal.poll())], [B])
        self.assertIsNotNone(self.shared.take_hand_hold_request())
        self.pedal.press(B)
        self.assertEqual(routine.episode_presses(self.pedal.poll()), [])  # inside b's debounce

    def test_a_pose_from_another_homing_is_ignored_until_a_new_one_is_saved(self):
        hand_yaml = Path("config/xl330_new_hand_transparent.yaml")
        from data_collection.collection.hand_routine import home_offsets
        offsets = home_offsets(hand_yaml, MOTORS)
        self.assertEqual(offsets["0"], 5.406)  # motor 0 re-homed on 2026-11-26
        save_pose(self.path, np.zeros(13), MOTORS, hand_yaml, {**offsets, "0": 5.271})
        routine = HandRoutinePedal(self.pedal, self.shared, A, self.path, MOTORS, save_hold_s=2.0,
                                   debounce_s=0.0, hand_config=hand_yaml)
        self.assertIsNone(routine.pose)
        self.assertIn("motor 0 5.271 -> 5.406", self.output.getvalue())
        self.shared.set_hand_target(np.full(13, -0.5))
        self.pedal.press(A, held={A: 2.5})
        routine.episode_presses(self.pedal.poll())  # save under the current homing
        self.assertEqual(json.loads(self.path.read_text())["home_offsets"], offsets)
        np.testing.assert_allclose(load_pose(self.path, MOTORS, offsets), -0.5)

    def test_pose_file_must_match_the_active_motors(self):
        save_pose(self.path, np.zeros(12), list(range(12)))
        with self.assertRaisesRegex(ValueError, "active motors"):
            load_pose(self.path, MOTORS)


class CollectionControllerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.config = make_config(self.directory.name, ready_seconds=0.0)
        self.pedal = ScriptedPedal()
        self.shared = SharedState()
        save_pose(self.config.hand_routine_file, np.zeros(13), MOTORS)
        routine = HandRoutinePedal(self.pedal, self.shared, A, self.config.hand_routine_file, MOTORS,
                                   save_hold_s=2.0, debounce_s=0.0)
        self.recorder = RecordingManager()
        self.controller = FootPedalCollectionController(self.config, self.recorder, self.pedal, routine=routine)
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def tearDown(self):
        self.recorder.stop("test")
        self.directory.cleanup()

    def start_recording(self):
        self.pedal.press(B)
        self.controller.poll()  # ready delay starts
        self.controller.poll()  # ready_seconds 0: recording
        self.assertTrue(self.recorder.is_recording())

    def test_routine_tap_while_recording_keeps_the_episode_going(self):
        self.start_recording()
        self.pedal.press(A)
        self.controller.poll()
        self.assertTrue(self.recorder.is_recording())
        self.assertIsNotNone(self.shared.take_hand_hold_request())

    def test_episode_pedal_saves_on_release_and_deletes_on_hold(self):
        self.start_recording()
        session = self.recorder.current()
        self.pedal.press(C, held={C: 0.1, A: 5.0})  # a routine pedal held down is not timed
        self.controller.poll()
        self.assertTrue(self.recorder.is_recording())
        self.pedal.held[C] = 2.5
        with patch("data_collection.collect_hand_only.shutil.rmtree") as remove:
            self.controller.poll()
        remove.assert_called_once_with(session.paths.episode_dir, ignore_errors=True)
        self.assertFalse(self.recorder.is_recording())
        self.pedal.held.clear()
        self.start_recording()
        self.pedal.press(B)
        with patch("data_collection.collect_hand_only.stop_episode") as stop:
            self.controller.poll()
        stop.assert_called_once_with(self.recorder, "foot_pedal")


class LeaderWorkerHoldTests(unittest.TestCase):
    def run_worker(self, requests, sessions):
        """One request (or None) and one recorder.current() per hand read."""
        shared = SharedState()
        hand = Mock()
        hand.motor_ids = MOTORS
        hand.port = "/dev/ttyUSB0"
        hand.config = SimpleNamespace(joint_signs_array=np.ones(13), home_offsets_array=np.zeros(13),
                                      current_unit_ma=1.0, max_current_limit_ma=1700.0,
                                      motor_model="xl330-m077-t", baudrate=1_000_000)
        hand.clip_positions.side_effect = lambda q: np.clip(q, -2.9, 0.0)
        requests, sessions = list(requests), list(sessions)

        def read_pos():
            if requests:
                request = requests.pop(0)
                if isinstance(request, str):  # "release"
                    shared.request_hand_hold(None)
                elif request is not None:
                    shared.request_hand_hold(request)
            if not requests:
                shared.shutdown.set()
            return np.zeros(13)

        hand.read_pos.side_effect = read_pos
        recorder = Mock()
        recorder.current.side_effect = lambda: sessions.pop(0) if sessions else None
        from midas_hand_api import HandConfig
        yaml_config = HandConfig.load(Path("config/xl330_new_hand_transparent.yaml"))
        with tempfile.TemporaryDirectory() as directory, \
             patch("midas_hand_api.MidasHand", return_value=hand), \
             patch("data_collection.collection.leader_hand_worker.load_hand_config", return_value=yaml_config), \
             patch("data_collection.collection.leader_hand_worker.verify_connected_hand"), \
             contextlib.redirect_stdout(io.StringIO()):
            run_leader_hand_worker(make_config(directory), shared, recorder, init_done=threading.Event())
        return hand

    def test_hold_drives_only_middle_and_ring_and_rewrites_the_goal_after_torque_on(self):
        session = Mock()
        session.elapsed_s.return_value = 0.0
        pose = np.full(13, -1.0)
        pose[7] = 0.5  # beyond the limit: clipped
        hand = self.run_worker([None, pose, None, "release"], [session] * 4)
        names = [name for name, _args, _kwargs in hand.mock_calls]
        self.assertLess(names.index("configure"), names.index("set_motion_profile"))
        hand.set_positions.assert_not_called()
        held = [7, 8, 9, 10, 11, 12]
        start = names.index("_client().write_desired_pos")
        self.assertEqual(names[start:start + 3],
                         ["_client().write_desired_pos", "enable_torque", "_client().write_desired_pos"])
        hand.enable_torque.assert_called_once_with(held)
        writes = hand._client().write_desired_pos.call_args_list
        self.assertEqual(len(writes), 2)
        for call in writes:
            self.assertEqual(call.args[0], held)
            np.testing.assert_allclose(call.args[1], [0.0, -1, -1, -1, -1, -1])  # sign 1, offset 0 in the fake
        events = [call.args[0] for call in session.append_hand_routine_event.call_args_list]
        self.assertEqual([event["event"] for event in events], ["hold", "release"])
        self.assertEqual(events[0]["motor_ids"], held)
        # Released: torque off for the held motors only, before the shutdown restore.
        hand.disable_torque.assert_any_call(held)
        self.assertIn("disable_torque", names[names.index("enable_torque") + 1:names.index("dxl_client.sync_write")])

    def test_a_hold_carried_into_the_next_episode_is_recorded_at_its_start(self):
        first, second = Mock(), Mock()
        for session in (first, second):
            session.elapsed_s.return_value = 0.0
            session.start_ns = 123
        # The first read is before the loop; the loop then sees episode 1, no episode, episode 2.
        self.run_worker([np.full(13, -1.0), None, None, None], [first, None, second])
        self.assertEqual(first.append_hand_routine_event.call_args.args[0]["event"], "hold")
        event = second.append_hand_routine_event.call_args.args[0]
        self.assertEqual((event["event"], event["monotonic_ns"]), ("holding_at_start", 123))


class EpisodeMetadataTests(unittest.TestCase):
    def test_routine_events_are_saved_with_the_episode(self):
        from data_collection.collect_hand_only import start_episode, stop_episode
        from data_collection.collection.leader_hand_worker import hand_routine_event

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
             patch("data_collection.collection.episode._hand_metadata", return_value={}):
            config = make_config(directory, arm_mode=ARM_MODE_GRAVITY_COMP)
            recorder = RecordingManager()
            session = start_episode(config, recorder)
            session.append_hand_routine_event(hand_routine_event("hold", np.full(13, -1.0)))
            session.append_hand_routine_event(hand_routine_event("release", None))
            stop_episode(recorder, "foot_pedal")
            metadata = json.loads(session.paths.metadata_path.read_text())
        routine = metadata["trimorph"]["hand_routine"]
        self.assertTrue(routine["enabled"])
        self.assertEqual(routine["pedal_key_code"], A)
        self.assertEqual([event["event"] for event in routine["events"]], ["hold", "release"])
        self.assertEqual(routine["events"][0]["positions_rad"], [-1.0] * 13)
        self.assertEqual(metadata["flags"], [])


if __name__ == "__main__":
    unittest.main()
