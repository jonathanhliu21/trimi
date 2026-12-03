import json
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from data_collection.collection.config import (
    DATA_COLLECTION_MODE,
    DEFAULT_DATASET_NAME,
    DEFAULT_FOLLOWER_MEASURE_RATE_HZ,
    DEFAULT_FORCE_FEEDBACK_RATE_HZ,
    DEFAULT_HAND_MEASURE_RATE_HZ,
    FORCE_FEEDBACK_FULL_SCALE_ERROR_RAD,
    FORCE_FEEDBACK_MAX_CURRENT_MA,
    RETARGET_ONLY_MODE,
    TACTILE_FORCE_FEEDBACK_CURRENT_MA,
    HandOnlyCollectionConfig,
)
from data_collection.collect_hand_only import (
    main,
    parse_args,
    run_hand_only,
    start_episode,
    stop_episode,
    worker_specs,
)
from data_collection.collection.episode import RecordingManager, next_dataset_root
from data_collection.collection.config import TRIMORPH_MOTOR_IDS
from data_collection.collection.config import (
    ARM_MODE_DRAG_TEACH,
    ARM_MODE_GRAVITY_COMP,
    DEFAULT_GRAV_COMP_CALIB,
    DEFAULT_HAND_CONFIG,
    DEFAULT_HAND_PORT,
    KINESTHETIC_HAND_CONFIG,
    KINESTHETIC_HAND_PORT,
)


class HandOnlyCollectionTests(unittest.TestCase):
    def test_bus_rates_default_to_reduced_values(self):
        config = HandOnlyCollectionConfig(
            dataset_root=Path("data_trimorph"),
            hand_config=Path("config/hand.yaml"),
            hand_port="/dev/hand",
            hand_measure_rate_hz=DEFAULT_HAND_MEASURE_RATE_HZ,
            warmup_time=0.0,
            episode_time=30.0,
        )

        self.assertEqual(config.hand_measure_rate_hz, 50.0)
        self.assertEqual(config.force_feedback_rate_hz, 50.0)
        self.assertEqual(config.follower_measure_rate_hz, 100.0)
        self.assertEqual(DEFAULT_FORCE_FEEDBACK_RATE_HZ, 50.0)
        self.assertEqual(DEFAULT_FOLLOWER_MEASURE_RATE_HZ, 100.0)

    def test_force_feedback_tuning_lives_in_hand_only_config(self):
        config = HandOnlyCollectionConfig(
            dataset_root=Path("data_trimorph"),
            hand_config=Path("config/hand.yaml"),
            hand_port="/dev/hand",
            hand_measure_rate_hz=100.0,
            warmup_time=0.0,
            episode_time=30.0,
        )

        self.assertEqual(
            config.force_feedback_max_current_ma,
            FORCE_FEEDBACK_MAX_CURRENT_MA,
        )
        self.assertEqual(
            config.force_feedback_full_scale_error_rad,
            FORCE_FEEDBACK_FULL_SCALE_ERROR_RAD,
        )
        self.assertEqual(
            config.tactile_force_feedback_current_ma,
            TACTILE_FORCE_FEEDBACK_CURRENT_MA,
        )

    def test_joint_command_scales_default_to_configured_values(self):
        config = HandOnlyCollectionConfig(
            dataset_root=Path("data_trimorph"),
            hand_config=Path("config/hand.yaml"),
            hand_port="/dev/hand",
            hand_measure_rate_hz=100.0,
            warmup_time=0.0,
            episode_time=30.0,
        )

        self.assertEqual(
            config.follower_joint_command_scales,
            {
                motor_id: (0.6 if motor_id in (4, 7, 10) else
                           0.5 if motor_id in (5, 8, 11) else 1.0)
                for motor_id in TRIMORPH_MOTOR_IDS
            },
        )

    def test_joint_command_offsets_default_to_calibrated_midas_pose(self):
        config = HandOnlyCollectionConfig(
            dataset_root=Path("data_trimorph"),
            hand_config=Path("config/hand.yaml"),
            hand_port="/dev/hand",
            hand_measure_rate_hz=100.0,
            warmup_time=0.0,
            episode_time=30.0,
        )

        self.assertEqual(
            config.follower_joint_command_offsets,
            {motor_id: 0.262 if motor_id == 12 else 0.0 for motor_id in TRIMORPH_MOTOR_IDS},
        )

    def test_cli_modes_default_to_data_collection(self):
        with patch("sys.argv", ["collect_hand_only.py"]):
            self.assertEqual(parse_args().mode, DATA_COLLECTION_MODE)
        with patch("sys.argv", ["collect_hand_only.py", "--retarget-only"]):
            self.assertEqual(parse_args().mode, RETARGET_ONLY_MODE)
        with patch("sys.argv", ["collect_hand_only.py", "--data-collection"]):
            self.assertEqual(parse_args().mode, DATA_COLLECTION_MODE)

    def test_joint_level_piper_settings_are_exposed(self):
        with (
            patch(
                "sys.argv",
                ["collect_hand_only.py", "--use-piper", "--joint-level",
                 "--piper-rate-hz", "300", "--piper-channel", "can1"],
            ),
            patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run,
        ):
            self.assertEqual(main(), 0)
        config = run.call_args.args[0]
        self.assertTrue(config.piper_joint_level)
        self.assertEqual(config.piper_rate_hz, 300.0)
        self.assertEqual(config.piper_channel, "can1")

    def test_next_dataset_root_uses_next_free_index(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.assertEqual(next_dataset_root(root / "pick"), root / "pick_0")
            for name in ("pick_0", "pick_2", "pick_x", "pick2_7"):
                (root / name).mkdir()
            (root / "pick_9").touch()
            self.assertEqual(next_dataset_root(root / "pick"), root / "pick_3")
            self.assertEqual(next_dataset_root(root / "new" / "pick"), root / "new" / "pick_0")
            self.assertFalse((root / "new").exists())

    def test_main_saves_each_run_to_a_named_numbered_folder(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            name = Path(temp_dir) / "cup"
            (Path(temp_dir) / "cup_0").mkdir()
            with (
                patch("sys.argv", ["collect_hand_only.py", "--dataset-name", str(name)]),
                patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run,
            ):
                self.assertEqual(main(), 0)
            self.assertEqual(run.call_args.args[0].dataset_root, Path(temp_dir) / "cup_1")

    def test_default_dataset_name_and_explicit_root(self):
        with patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run:
            with patch("sys.argv", ["collect_hand_only.py"]):
                main()
            self.assertRegex(
                run.call_args.args[0].dataset_root.name,
                rf"^{re.escape(DEFAULT_DATASET_NAME)}_\d+$",
            )
            with patch("sys.argv", ["collect_hand_only.py", "--dataset-root", "existing"]):
                main()
            self.assertEqual(run.call_args.args[0].dataset_root, Path("existing"))
        with (
            patch("sys.argv", ["collect_hand_only.py", "--dataset-root", "a", "--dataset-name", "b"]),
            patch("sys.stderr"),
            self.assertRaises(SystemExit),
        ):
            parse_args()

    def test_joint_position_alias_enables_piper_joint_recording(self):
        with (
            patch("sys.argv", ["collect_hand_only.py", "--use-piper", "--joint-position"]),
            patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run,
        ):
            self.assertEqual(main(), 0)
        self.assertTrue(run.call_args.args[0].piper_joint_level)

    def test_cli_parses_disabled_force_feedback_motors(self):
        with patch(
            "sys.argv",
            [
                "collect_hand_only.py",
                "--disable-force-feedback-motors",
                "8",
                "11",
            ],
        ):
            args = parse_args()

        self.assertEqual(args.disable_force_feedback_motors, [8, 11])

    def test_main_copies_disabled_force_feedback_motors_to_config(self):
        with (
            patch(
                "sys.argv",
                [
                    "collect_hand_only.py",
                    "--disable-force-feedback-motors",
                    "8",
                    "8",
                    "11",
                ],
            ),
            patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run,
        ):
            self.assertEqual(main(), 0)

        self.assertEqual(
            run.call_args.args[0].disabled_force_feedback_motor_ids,
            (8, 11),
        )

    def test_disabled_force_feedback_motor_must_be_active(self):
        with patch(
            "sys.argv",
            [
                "collect_hand_only.py",
                "--active-motors",
                "4",
                "5",
                "--disable-force-feedback-motors",
                "8",
            ],
        ):
            with self.assertRaisesRegex(ValueError, "not active: \\[8\\]"):
                main()

    def test_show_ui_flag_is_opt_in(self):
        with patch("sys.argv", ["collect_hand_only.py"]):
            self.assertFalse(parse_args().show_ui)
        with patch("sys.argv", ["collect_hand_only.py", "--show-ui"]):
            self.assertTrue(parse_args().show_ui)

    def test_camera_flag_is_on_by_default(self):
        with patch("sys.argv", ["collect_hand_only.py"]):
            self.assertTrue(parse_args().add_camera)
        with patch("sys.argv", ["collect_hand_only.py", "--add-camera"]):
            self.assertTrue(parse_args().add_camera)
        with patch("sys.argv", ["collect_hand_only.py", "--no-camera"]):
            self.assertFalse(parse_args().add_camera)

    def test_mocap_flag_is_on_by_default_when_recording(self):
        with patch("sys.argv", ["collect_hand_only.py"]):
            self.assertTrue(parse_args().use_mocap)
        with patch("sys.argv", ["collect_hand_only.py", "--no-mocap"]):
            self.assertFalse(parse_args().use_mocap)
        with patch("sys.argv", ["collect_hand_only.py", "--retarget-only"]):
            self.assertFalse(parse_args().use_mocap)
        with patch("sys.argv", ["collect_hand_only.py", "--retarget-only", "--use-mocap"]):
            self.assertTrue(parse_args().use_mocap)
        with (
            patch("sys.argv", ["collect_hand_only.py", "--no-mocap", "--mocap-topic", "/hand"]),
            patch("sys.stderr"),
            self.assertRaises(SystemExit),
        ):
            parse_args()

    def test_default_streams_are_hand_camera_quest_and_mocap(self):
        with (
            patch("sys.argv", ["collect_hand_only.py"]),
            patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run,
        ):
            self.assertEqual(main(), 0)
        self.assertEqual(
            [name for name, _ in worker_specs(run.call_args.args[0])],
            ["task_camera", "quest", "mocap", "leader_hand"],
        )

    def test_piper_flag_is_opt_in(self):
        with patch("sys.argv", ["collect_hand_only.py"]):
            self.assertFalse(parse_args().use_piper)
        with patch("sys.argv", ["collect_hand_only.py", "--use-piper"]):
            self.assertTrue(parse_args().use_piper)

    def test_piper_without_mocap_uses_only_camera_arm_and_hand(self):
        with (patch("sys.argv", ["collect_hand_only.py", "--use-piper", "--no-mocap"]),
              patch("data_collection.collect_hand_only.run_hand_only") as run):
            main()
        config = run.call_args.args[0]
        self.assertFalse(config.use_quest)
        self.assertFalse(config.use_mocap)
        self.assertFalse(config.piper_joint_level)
        self.assertEqual([name for name, _ in worker_specs(config)],
                         ["task_camera", "piper", "leader_hand"])

    def test_quest_flag_is_on_by_default_and_mutually_exclusive_with_piper(self):
        with patch("sys.argv", ["collect_hand_only.py"]):
            self.assertTrue(parse_args().use_quest)
        with patch("sys.argv", ["collect_hand_only.py", "--use-quest"]):
            self.assertTrue(parse_args().use_quest)
        with patch("sys.argv", ["collect_hand_only.py", "--no-quest"]):
            self.assertFalse(parse_args().use_quest)
        with patch("sys.argv", ["collect_hand_only.py", "--retarget-only"]):
            self.assertFalse(parse_args().use_quest)
        with patch("sys.argv", ["collect_hand_only.py", "--use-piper"]):
            args = parse_args()
            self.assertTrue(args.use_piper)
            self.assertFalse(args.use_quest)
        with patch(
            "sys.argv", ["collect_hand_only.py", "--use-piper", "--use-quest"]
        ):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                parse_args()

    def test_camera_worker_is_conditional(self):
        config = HandOnlyCollectionConfig(
            dataset_root=Path("data_trimorph"),
            hand_config=Path("config/hand.yaml"),
            hand_port="/dev/hand",
            hand_measure_rate_hz=100.0,
            warmup_time=0.0,
            episode_time=30.0,
        )
        self.assertEqual([name for name, _ in worker_specs(config)], ["leader_hand"])
        config = replace(config, add_camera=True)
        self.assertEqual(
            [name for name, _ in worker_specs(config)],
            ["task_camera", "leader_hand"],
        )

    def test_piper_worker_is_conditional(self):
        config = HandOnlyCollectionConfig(
            dataset_root=Path("data_trimorph"),
            hand_config=Path("config/hand.yaml"),
            hand_port="/dev/hand",
            hand_measure_rate_hz=100.0,
            warmup_time=0.0,
            episode_time=30.0,
        )
        self.assertNotIn("piper", [name for name, _ in worker_specs(config)])
        config = replace(config, use_piper=True)
        self.assertEqual(
            [name for name, _ in worker_specs(config)],
            ["piper", "leader_hand"],
        )

    def test_quest_worker_is_conditional(self):
        config = HandOnlyCollectionConfig(
            dataset_root=Path("data_trimorph"),
            hand_config=Path("config/hand.yaml"),
            hand_port="/dev/hand",
            hand_measure_rate_hz=100.0,
            warmup_time=0.0,
            episode_time=30.0,
        )
        self.assertNotIn("quest", [name for name, _ in worker_specs(config)])
        config = replace(config, use_quest=True)
        self.assertEqual(
            [name for name, _ in worker_specs(config)],
            ["quest", "leader_hand"],
        )

    def test_main_copies_quest_flag_and_defaults_to_config(self):
        with (
            patch("sys.argv", ["collect_hand_only.py", "--use-quest"]),
            patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run,
        ):
            self.assertEqual(main(), 0)

        config = run.call_args.args[0]
        self.assertTrue(config.use_quest)
        self.assertEqual(config.quest_host, "0.0.0.0")
        self.assertEqual(config.quest_port, 5005)
        self.assertEqual(config.quest_startup_timeout_s, 5.0)

    def test_quest_jump_threshold_is_configurable_and_validated(self):
        with (patch("sys.argv", ["collect_hand_only.py", "--use-quest", "--quest-jump-threshold", "0.1"]),
              patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run):
            self.assertEqual(main(), 0)
        self.assertEqual(run.call_args.args[0].quest_jump_threshold, .1)
        self.assertFalse(run.call_args.args[0].use_piper)
        self.assertTrue(run.call_args.args[0].add_camera)
        for value in ("0", "-1", "nan", "inf"):
            with (self.subTest(value=value),
                  patch("sys.argv", ["collect_hand_only.py", "--use-quest", "--quest-jump-threshold", value]),
                  self.assertRaisesRegex(ValueError, "quest-jump-threshold")):
                main()

    def test_main_copies_piper_flag_to_config(self):
        with (
            patch("sys.argv", ["collect_hand_only.py", "--use-piper"]),
            patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run,
        ):
            self.assertEqual(main(), 0)

        self.assertTrue(run.call_args.args[0].use_piper)

    def test_piper_start_pose_options_are_copied_to_config(self):
        joints = ["-17.8", "112.3", "-73.9", "45", "-39.4", "25"]
        with (
            patch("sys.argv", ["collect_hand_only.py", "--use-quest", "--piper-start-joints-deg", *joints]),
            patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run,
        ):
            self.assertEqual(main(), 0)
        self.assertEqual(run.call_args.args[0].piper_start_joints_deg, tuple(map(float, joints)))
        self.assertEqual(run.call_args.args[0].piper_start_speed_deg_s, 10.0)

        with (
            patch("sys.argv", ["collect_hand_only.py", "--piper-start-home"]),
            patch("scripts.teleop.quest_teleop.saved_home_deg", return_value=(1, 2, 3, 4, 5, 6)),
            patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run,
        ):
            self.assertEqual(main(), 0)
        self.assertEqual(run.call_args.args[0].piper_start_joints_deg, (1, 2, 3, 4, 5, 6))

        with patch("sys.argv", ["collect_hand_only.py"]):
            self.assertIsNone(parse_args().piper_start_joints_deg)

    def test_tactile_options_are_opt_in(self):
        with patch("sys.argv", ["collect_hand_only.py"]):
            args = parse_args()
        self.assertFalse(args.add_tactile)
        self.assertIsNone(args.paxini_port)
        self.assertIsNone(args.tactile_debug_log)

        with patch(
            "sys.argv",
            [
                "collect_hand_only.py",
                "--add-tactile",
                "--paxini-port",
                "/dev/paxini",
                "--tactile-debug-log",
                "output/tactile.log",
            ],
        ):
            args = parse_args()
        self.assertTrue(args.add_tactile)
        self.assertEqual(args.paxini_port, "/dev/paxini")
        self.assertEqual(args.tactile_debug_log, Path("output/tactile.log"))

    def test_paxini_port_implicitly_enables_tactile_worker(self):
        with (
            patch(
                "sys.argv",
                [
                    "collect_hand_only.py",
                    "--show-ui",
                    "--follower-config",
                    "config/midas_hand_config.yaml",
                    "--follower-port",
                    "/dev/follower",
                    "--paxini-port",
                    "/dev/paxini",
                ],
            ),
            patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run,
        ):
            self.assertEqual(main(), 0)

        config = run.call_args.args[0]
        self.assertTrue(config.add_tactile)
        self.assertEqual(config.paxini_port, "/dev/paxini")

    def test_omitted_paxini_port_does_not_conflict_with_omitted_follower(self):
        with (
            patch("sys.argv", ["collect_hand_only.py"]),
            patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run,
        ):
            self.assertEqual(main(), 0)

        self.assertFalse(run.call_args.args[0].add_tactile)

    def test_show_ui_requires_follower_configuration(self):
        with patch("sys.argv", ["collect_hand_only.py", "--show-ui"]):
            with self.assertRaisesRegex(ValueError, "--show-ui requires"):
                main()

    def test_episode_flushes_empty_camera_and_piper_csvs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir),
                hand_config=Path("config/hand.yaml"),
                hand_port="/dev/hand",
                hand_measure_rate_hz=100.0,
                warmup_time=0.0,
                episode_time=30.0,
            )
            recorder = RecordingManager()
            session = start_episode(config, recorder)
            session.append_leader_hand(
                {"sample_idx": 0, "monotonic_ns": session.start_ns, "elapsed_s": "0.0"}
            )

            with patch("data_collection.collection.episode._hand_metadata", return_value={}):
                saved = stop_episode(recorder, "duration_complete")

            self.assertIs(saved, session)
            self.assertEqual(session.paths.camera_timestamps_path.read_text(), "")
            self.assertEqual(session.paths.piper_path.read_text(), "")
            self.assertTrue(session.paths.leader_hand_path.read_text())
            metadata = json.loads(session.paths.metadata_path.read_text())
            self.assertEqual(metadata["counts"]["camera_frames"], 0)
            self.assertEqual(metadata["counts"]["piper_samples"], 0)
            self.assertEqual(metadata["counts"]["leader_hand_samples"], 1)
            self.assertEqual(metadata["paths"]["leader_hand_csv"], "leader_hand.csv")
            self.assertIsNone(metadata["camera"]["device"])
            self.assertIsNone(metadata["piper"]["mode"])
            self.assertIsNone(metadata["piper"]["target_rate_hz"])

    def test_piper_metadata_is_populated_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir),
                hand_config=Path("config/hand.yaml"),
                hand_port="/dev/hand",
                hand_measure_rate_hz=100.0,
                warmup_time=0.0,
                episode_time=30.0,
                use_piper=True,
            )
            recorder = RecordingManager()
            session = start_episode(config, recorder)
            session.append_piper(
                {"sample_idx": 0, "monotonic_ns": session.start_ns, "elapsed_s": "0"}
            )
            with patch("data_collection.collection.episode._hand_metadata", return_value={}):
                stop_episode(recorder, "duration_complete")

            metadata = json.loads(session.paths.metadata_path.read_text())
            self.assertEqual(metadata["piper"]["mode"], "passive_drag_teach_logging")
            self.assertEqual(metadata["piper"]["eef_source"], "arm_flange_pose_feedback")
            self.assertEqual(metadata["piper"]["eef_frame"], "piper_base")
            self.assertEqual(metadata["piper"]["eef_orientation"], "Euler xyz radians")
            self.assertEqual(metadata["piper"]["target_rate_hz"], 250.0)
            self.assertEqual(metadata["counts"]["piper_samples"], 1)
            self.assertIsNone(metadata["piper"]["start_pose"])

    def test_piper_start_pose_is_recorded_in_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir),
                hand_config=Path("config/hand.yaml"),
                hand_port="/dev/hand",
                hand_measure_rate_hz=100.0,
                warmup_time=0.0,
                episode_time=30.0,
                use_quest=True,
                piper_start_joints_deg=(-17.8, 112.3, -73.9, 45.0, -39.4, 25.0),
                piper_start_pose=(0.41, -0.18, 0.25, 1.63, 0.5, 0.82),
            )
            recorder = RecordingManager()
            session = start_episode(config, recorder)
            with patch("data_collection.collection.episode._hand_metadata", return_value={}):
                stop_episode(recorder, "duration_complete")

            metadata = json.loads(session.paths.metadata_path.read_text())
            self.assertEqual(metadata["piper"]["start_joints_deg"], [-17.8, 112.3, -73.9, 45.0, -39.4, 25.0])
            self.assertEqual(metadata["piper"]["start_pose"], [0.41, -0.18, 0.25, 1.63, 0.5, 0.82])

    def test_quest_csv_and_metadata_are_written_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir),
                hand_config=Path("config/hand.yaml"),
                hand_port="/dev/hand",
                hand_measure_rate_hz=100.0,
                warmup_time=0.0,
                episode_time=30.0,
                use_quest=True,
            )
            recorder = RecordingManager()
            session = start_episode(config, recorder)
            session.append_quest(
                {
                    "sample_idx": 0,
                    "monotonic_ns": session.start_ns,
                    "wall_time_s": "1.0",
                    "elapsed_s": "0.0",
                    "seq": 1,
                    "px": 0.1,
                    "py": 0.2,
                    "pz": 0.3,
                    "qx": 0.0,
                    "qy": 0.0,
                    "qz": 0.0,
                    "qw": 1.0,
                }
            )
            with patch("data_collection.collection.episode._hand_metadata", return_value={}):
                stop_episode(recorder, "duration_complete")

            self.assertTrue(session.paths.quest_path.read_text())
            metadata = json.loads(session.paths.metadata_path.read_text())
            self.assertEqual(metadata["paths"]["quest_csv"], "quest.csv")
            self.assertEqual(metadata["counts"]["quest_samples"], 1)
            self.assertEqual(metadata["quest"]["mode"], "udp_pose_logging")
            self.assertEqual(metadata["quest"]["bind_host"], "0.0.0.0")
            self.assertEqual(metadata["quest"]["port"], 5005)
            self.assertEqual(metadata["quest"]["startup_timeout_s"], 5.0)
            self.assertEqual(
                metadata["quest"]["raw_fields"],
                ["seq", "px", "py", "pz", "qx", "qy", "qz", "qw"],
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir),
                hand_config=Path("config/hand.yaml"),
                hand_port="/dev/hand",
                hand_measure_rate_hz=100.0,
                warmup_time=0.0,
                episode_time=30.0,
            )
            recorder = RecordingManager()
            session = start_episode(config, recorder)
            with patch("data_collection.collection.episode._hand_metadata", return_value={}):
                stop_episode(recorder, "duration_complete")

            self.assertFalse(session.paths.quest_path.exists())
            metadata = json.loads(session.paths.metadata_path.read_text())
            self.assertIsNone(metadata["paths"]["quest_csv"])
            self.assertEqual(metadata["counts"]["quest_samples"], 0)
            self.assertIsNone(metadata["quest"]["mode"])

    def test_camera_metadata_is_populated_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir),
                hand_config=Path("config/hand.yaml"),
                hand_port="/dev/hand",
                hand_measure_rate_hz=100.0,
                warmup_time=0.0,
                episode_time=30.0,
                add_camera=True,
                task_camera_exposure_us=5829,
            )
            recorder = RecordingManager()
            session = start_episode(config, recorder)
            session.append_camera(
                {"frame_idx": 0, "monotonic_ns": session.start_ns, "elapsed_s": "0"}
            )
            session.video_done.set()
            with patch("data_collection.collection.episode._hand_metadata", return_value={}):
                stop_episode(recorder, "duration_complete")

            metadata = json.loads(session.paths.metadata_path.read_text())
            self.assertEqual(metadata["camera"]["device"], "oak1_depthai")
            self.assertEqual(metadata["camera"]["exposure_us"], 5829)
            self.assertEqual(metadata["camera"]["iso"], 100)
            self.assertEqual(metadata["camera"]["white_balance_k"], 2634)
            self.assertEqual(metadata["counts"]["camera_frames"], 1)

    def test_run_hand_only_owns_timing_and_episode_lifecycle(self):
        class FinishedThread:
            def join(self, timeout=None):
                return None

        with tempfile.TemporaryDirectory() as temp_dir:
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir),
                hand_config=Path("config/hand.yaml"),
                hand_port="/dev/hand",
                hand_measure_rate_hz=100.0,
                warmup_time=0.0,
                episode_time=0.0,
            )
            with (
                patch("data_collection.collect_hand_only.initialize_worker", return_value=FinishedThread()),
                patch("data_collection.collection.episode._hand_metadata", return_value={}),
            ):
                self.assertEqual(run_hand_only(config), 0)

            episode_dir = Path(temp_dir) / "raw" / "episode_000000"
            self.assertTrue((episode_dir / "leader_hand.csv").exists())
            self.assertEqual((episode_dir / "camera_timestamps.csv").read_text(), "")
            self.assertEqual((episode_dir / "piper.csv").read_text(), "")

    def test_retarget_only_does_not_create_an_episode(self):
        class FinishedThread:
            def join(self, timeout=None):
                return None

        def initialize_and_stop(config, shared, recorder, errors):
            shared.shutdown.set()
            return [FinishedThread()]

        with tempfile.TemporaryDirectory() as temp_dir:
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir),
                hand_config=Path("config/hand.yaml"),
                hand_port="/dev/hand",
                hand_measure_rate_hz=100.0,
                warmup_time=0.0,
                episode_time=30.0,
                mode=RETARGET_ONLY_MODE,
            )
            with patch(
                "data_collection.collect_hand_only.initialize_worker", side_effect=initialize_and_stop
            ):
                self.assertEqual(run_hand_only(config), 0)

            self.assertFalse((Path(temp_dir) / "raw").exists())

    def test_ui_close_uses_normal_collection_cleanup(self):
        class FinishedThread:
            def join(self, timeout=None):
                return None

        with tempfile.TemporaryDirectory() as temp_dir:
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir),
                hand_config=Path("config/hand.yaml"),
                hand_port="/dev/hand",
                hand_measure_rate_hz=100.0,
                warmup_time=0.0,
                episode_time=30.0,
                show_ui=True,
                follower_hand_config=Path("config/midas_hand_config.yaml"),
                follower_hand_port="/dev/follower",
            )
            with (
                patch("data_collection.collect_hand_only.initialize_worker", return_value=FinishedThread()),
                patch(
                    "data_collection.collect_hand_only.run_follower_contact_ui",
                    return_value="ui_closed",
                ) as run_ui,
                patch("data_collection.collection.episode._hand_metadata", return_value={}),
            ):
                self.assertEqual(run_hand_only(config), 0)

            run_ui.assert_called_once()
            metadata = json.loads(
                (Path(temp_dir) / "raw" / "episode_000000" / "metadata.json").read_text()
            )
            self.assertEqual(metadata["stop_reason"], "ui_closed")



class GravityCompCollectionTests(unittest.TestCase):
    def parse(self, *argv):
        with patch("sys.argv", ["collect_hand_only.py", *argv]):
            return parse_args()

    def assert_rejected(self, *argv, message):
        with (patch("sys.argv", ["collect_hand_only.py", *argv]),
              patch("sys.stderr") as stderr, self.assertRaises(SystemExit)):
            parse_args()
        self.assertIn(message, "".join(call.args[0] for call in stderr.write.call_args_list))

    def test_gravity_comp_implies_a_listening_piper_without_mocap_or_quest(self):
        args = self.parse("--arm-mode", "gravity-comp")
        self.assertEqual(args.arm_mode, ARM_MODE_GRAVITY_COMP)
        self.assertTrue(args.use_piper)
        self.assertFalse(args.use_mocap)
        self.assertFalse(args.use_quest)
        self.assertEqual((args.piper_installation_pos, args.piper_payload), ("unchanged", "unchanged"))
        self.assertEqual(args.piper_rate_hz, 1000.0)
        self.assertEqual((args.hand_config, args.hand_port), (KINESTHETIC_HAND_CONFIG, KINESTHETIC_HAND_PORT))
        self.assertEqual(args.grav_comp_calib, DEFAULT_GRAV_COMP_CALIB)
        self.assertTrue(args.show_tracking_monitor)
        # An explicit "unchanged" is what gravity-comp does anyway.
        self.assertEqual(self.parse("--arm-mode", "gravity-comp", "--piper-payload", "unchanged").piper_payload,
                         "unchanged")
        self.assertTrue(self.parse("--arm-mode", "gravity-comp", "--use-mocap").use_mocap)

    def test_drag_teach_defaults_are_unchanged(self):
        args = self.parse("--use-piper")
        self.assertEqual(args.arm_mode, ARM_MODE_DRAG_TEACH)
        self.assertEqual((args.piper_installation_pos, args.piper_payload), ("horizontal", "half"))
        self.assertEqual(args.piper_rate_hz, 250.0)
        self.assertEqual((args.hand_config, args.hand_port), (DEFAULT_HAND_CONFIG, DEFAULT_HAND_PORT))
        self.assertIsNone(args.grav_comp_calib)
        self.assertEqual(self.parse().arm_mode, ARM_MODE_DRAG_TEACH)

    def test_gravity_comp_refuses_anything_that_would_transmit_or_move(self):
        gc = ("--arm-mode", "gravity-comp")
        self.assert_rejected(*gc, "--piper-start-home", message="never moves the arm")
        self.assert_rejected(*gc, "--piper-start-joints-deg", *["0"] * 6, message="never moves the arm")
        self.assert_rejected(*gc, "--piper-payload", "half", message="remove --piper-payload")
        self.assert_rejected(*gc, "--piper-installation-pos", "right", message="remove --piper-installation-pos")
        self.assert_rejected(*gc, "--use-quest", message="remove --use-quest")
        self.assert_rejected(*gc, "--follower-config", "f.yaml", "--follower-port", "/dev/f",
                             message="no follower")
        self.assert_rejected(*gc, "--show-ui", message="no follower")

    def test_gravity_comp_only_options_need_gravity_comp(self):
        self.assert_rejected("--use-piper", "--grav-comp-calib", "c.json", message="requires --arm-mode gravity-comp")
        self.assert_rejected("--use-piper", "--drag-session-id", "s", message="requires --arm-mode gravity-comp")
        self.assert_rejected("--arm-mode", "drag-teach", message="--arm-mode requires --use-piper")
        self.assert_rejected("--grav-comp-passive-j6", message="requires --arm-mode gravity-comp")
        self.assert_rejected("--grav-comp-passive-j5-j6", message="requires --arm-mode gravity-comp")
        self.assert_rejected("--arm-mode", "gravity-comp", "--grav-comp-passive-j6",
                             "--grav-comp-disable-j6", message="not allowed with argument")
        for other in ("--grav-comp-passive-j6", "--grav-comp-disable-j6"):
            self.assert_rejected("--arm-mode", "gravity-comp", "--grav-comp-passive-j5-j6",
                                 other, message="not allowed with argument")

    def test_main_copies_passive_j5_j6_without_disabling_any_drive(self):
        with (patch("sys.argv", ["collect_hand_only.py", "--arm-mode", "gravity-comp",
                                 "--no-camera", "--grav-comp-passive-j5-j6"]),
              patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run):
            self.assertEqual(main(), 0)
        config = run.call_args.args[0]
        self.assertTrue(config.grav_comp_passive_j5_j6)
        self.assertFalse(config.grav_comp_passive_j6)
        self.assertFalse(config.grav_comp_disable_j6)

    def test_passive_j5_j6_episode_records_both_zero_torque_joints(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir), use_piper=True,
                warmup_time=0.0, episode_time=30.0,
                hand_config=Path("config/xl330_new_hand_transparent.yaml"),
                hand_port="/dev/ttyUSB0", hand_measure_rate_hz=50.0,
                arm_mode=ARM_MODE_GRAVITY_COMP, grav_comp_passive_j5_j6=True,
            )
            recorder = RecordingManager()
            session = start_episode(config, recorder)
            stop_episode(recorder, "test")
            gravity = json.loads(session.paths.metadata_path.read_text())["piper"]["gravity_comp"]
        self.assertTrue(gravity["passive_j5_j6"])
        self.assertFalse(gravity["passive_j6"])
        self.assertEqual(gravity["zero_torque_joints"], [5, 6])
        self.assertEqual(gravity["disabled_joints"], [])
        self.assertFalse(gravity["sends_can_frames"])

    def test_main_copies_gravity_comp_settings_to_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            calib = Path(temp_dir) / "calib.json"
            calib.write_text("{}")
            with (
                patch("sys.argv", ["collect_hand_only.py", "--arm-mode", "gravity-comp", "--no-camera",
                                   "--grav-comp-calib", str(calib), "--drag-session-id", "20261122_1530",
                                   "--grav-comp-passive-j6"]),
                patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run,
            ):
                self.assertEqual(main(), 0)
            config = run.call_args.args[0]
            self.assertEqual(config.arm_mode, ARM_MODE_GRAVITY_COMP)
            self.assertEqual(config.grav_comp_calib, calib)
            self.assertEqual(config.drag_session_id, "20261122_1530")
            self.assertTrue(config.grav_comp_passive_j6)
            self.assertFalse(config.grav_comp_disable_j6)
            self.assertEqual(config.hand_operating_mode, 3)
            self.assertEqual((config.piper_installation_pos, config.piper_payload), ("unchanged", "unchanged"))
            self.assertEqual(worker_specs(config)[0][0], "piper")

            with (
                patch("sys.argv", ["collect_hand_only.py", "--arm-mode", "gravity-comp",
                                   "--grav-comp-calib", str(Path(temp_dir) / "missing.json")]),
                patch("data_collection.collect_hand_only.run_hand_only", return_value=0),
                self.assertRaisesRegex(ValueError, "calibration not found"),
            ):
                main()

        with (patch("sys.argv", ["collect_hand_only.py", "--use-piper"]),
              patch("data_collection.collect_hand_only.run_hand_only", return_value=0) as run):
            main()
        self.assertIsNone(run.call_args.args[0].hand_operating_mode)

    def test_gravity_comp_episode_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            calib = Path(temp_dir) / "calib.json"
            calib.write_text('{"gravity": {}}')
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir),
                hand_config=Path("config/xl330_new_hand_transparent.yaml"),
                hand_port="/dev/ttyUSB0",
                hand_measure_rate_hz=50.0,
                warmup_time=0.0,
                episode_time=30.0,
                use_piper=True,
                arm_mode=ARM_MODE_GRAVITY_COMP,
                piper_rate_hz=1000.0,
                piper_installation_pos="unchanged",
                piper_payload="unchanged",
                grav_comp_calib=calib,
                drag_session_id="20261122_1530",
                grav_comp_passive_j6=True,
                hand_operating_mode=3,
            )
            recorder = RecordingManager()
            session = start_episode(config, recorder)
            hand_row = {f"pos_{motor}": "0.0" for motor in range(13)}
            # Motor 8 is limited to +/-0.01 and motor 11 to <= 0 in the transparent YAML.
            session.append_leader_hand({**hand_row, "pos_8": "0.2"})
            session.append_leader_hand({**hand_row, "pos_8": "-0.2", "pos_11": "0.3"})
            session.append_piper({"sample_idx": 0, "elapsed_s": "0.000", "arm_ok": 1, "ctrl_mode": "CAN_CTRL",
                                  "arm_status": "NORMAL", "err_code": 0, "x": ""})
            session.append_piper({"sample_idx": 1, "elapsed_s": "0.005", "arm_ok": 0, "ctrl_mode": "CAN_CTRL",
                                  "arm_status": "NORMAL", "err_code": 256, "x": "0.3"})
            calib.write_text('{"gravity": {"changed": true}}')
            stop_episode(recorder, "keyboard_interrupt")

            metadata = json.loads(session.paths.metadata_path.read_text())
        self.assertEqual(metadata["flags"], ["arm_not_ok"])
        piper = metadata["piper"]
        self.assertEqual(piper["mode"], "gravity_comp_kinesthetic")
        self.assertTrue(piper["joint_level_recording"])
        self.assertIsNone(piper["target_rate_hz"])
        gravity = piper["gravity_comp"]
        self.assertFalse(gravity["sends_can_frames"])
        self.assertEqual(gravity["poll_rate_hz"], 1000.0)
        self.assertEqual(gravity["calibration_path"], str(calib.resolve()))
        self.assertEqual(len(gravity["calibration_sha256"]), 64)
        self.assertTrue(gravity["calibration_changed_during_episode"])
        self.assertEqual(gravity["drag_session_id"], "20261122_1530")
        self.assertTrue(gravity["passive_j6"])
        self.assertEqual(gravity["disabled_joints"], [])
        self.assertEqual(gravity["zero_torque_joints"], [6])
        self.assertEqual(gravity["arm_health"]["not_ok_samples"], 1)
        self.assertEqual(gravity["arm_health"]["first_not_ok_elapsed_s"], 0.005)
        self.assertEqual(gravity["arm_health"]["err_codes"], ["0", "256"])
        self.assertEqual(gravity["arm_health"]["eef_samples"], 1)
        trimorph = metadata["trimorph"]
        self.assertEqual(trimorph["read_operating_mode"], 3)
        self.assertEqual(trimorph["torque"], "off")
        self.assertEqual(trimorph["samples_outside_yaml_limits"]["8"], {"below": 1, "above": 1})
        self.assertEqual(trimorph["samples_outside_yaml_limits"]["11"], {"below": 0, "above": 1})
        self.assertEqual(trimorph["samples_outside_yaml_limits"]["0"], {"below": 0, "above": 0})
        hand = trimorph["hand"]
        self.assertEqual(hand["operating_mode"], 5)
        self.assertEqual(hand["home_offsets"]["0"], 5.271)
        self.assertEqual(hand["joint_signs"]["2"], -1.0)
        self.assertEqual((hand["joint_lower_limits"]["8"], hand["joint_upper_limits"]["8"]), (-0.01, 0.01))

    def test_base_pose_set_before_start_is_saved_in_episode_metadata(self):
        base = {"set_utc": "2026-12-01T00:00:00Z", "joints_deg": [1., 2., 3., 4., 5., 6.],
                "position_tolerance_m": .05, "orientation_tolerance_deg": 15.}
        with tempfile.TemporaryDirectory() as temp_dir, \
                patch("data_collection.collection.episode._hand_metadata", return_value={}):
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir), hand_config=Path("config/xl330_test_config.yaml"),
                hand_port="/dev/ttyUSB0", hand_measure_rate_hz=50.0, warmup_time=0.0,
                episode_time=30.0, use_piper=True, arm_mode=ARM_MODE_GRAVITY_COMP,
                piper_rate_hz=1000.0, piper_installation_pos="unchanged",
                piper_payload="unchanged", hand_operating_mode=3)
            recorder = RecordingManager()
            first = start_episode(config, recorder)
            stop_episode(recorder, "keyboard_interrupt")
            recorder.set_base_pose(base)
            second = start_episode(config, recorder)
            base["joints_deg"][0] = 99.  # The episode keeps the base as it was at start.
            stop_episode(recorder, "keyboard_interrupt")
            gravity = [json.loads(s.paths.metadata_path.read_text())["piper"]["gravity_comp"]
                       for s in (first, second)]
        self.assertIsNone(gravity[0]["base_pose"])
        self.assertEqual(gravity[1]["base_pose"]["joints_deg"], [1., 2., 3., 4., 5., 6.])
        self.assertEqual(gravity[1]["base_pose"]["position_tolerance_m"], .05)

    def test_episode_without_arm_samples_is_flagged(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = HandOnlyCollectionConfig(
                dataset_root=Path(temp_dir), hand_config=Path("config/xl330_new_hand_transparent.yaml"),
                hand_port="/dev/ttyUSB0", hand_measure_rate_hz=50.0, warmup_time=0.0, episode_time=30.0,
                use_piper=True, arm_mode=ARM_MODE_GRAVITY_COMP, grav_comp_calib=None,
            )
            recorder = RecordingManager()
            session = start_episode(config, recorder)
            stop_episode(recorder, "keyboard_interrupt")
            metadata = json.loads(session.paths.metadata_path.read_text())
        self.assertEqual(metadata["flags"], ["no_piper_samples"])
        self.assertIsNone(metadata["piper"]["gravity_comp"]["calibration_sha256"])


if __name__ == "__main__":
    unittest.main()
