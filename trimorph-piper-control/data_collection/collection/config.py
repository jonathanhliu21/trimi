"""Shared collection/replay hardware defaults, retargeting settings, and configuration."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence


TRIMORPH_MOTOR_IDS = tuple(range(13))
RAW_EEF_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")
QUEST_PACKET_FIELDS = ("seq", "px", "py", "pz", "qx", "qy", "qz", "qw")
DEFAULT_QUEST_HOST = "0.0.0.0"
DEFAULT_QUEST_PORT = 5005
DEFAULT_QUEST_JUMP_THRESHOLD = 0.05
DEFAULT_QUEST_STARTUP_TIMEOUT_S = 5.0
FOLLOWER_PROFILE_VELOCITY_RAD_S = 3.0
FOLLOWER_PROFILE_ACCELERATION_RAD_S2 = 50.0
TASK_CAMERA_WIDTH = 1280
TASK_CAMERA_HEIGHT = 720
TASK_CAMERA_FPS = 30
# One of: "none", "horizontal", "vertical", "both", or "180".
# "180" is the readable alias for flipping both axes.
TASK_CAMERA_FLIP = "both"
# Fixed exposure, sensitivity and white balance (auto-exposure and auto white
# balance are off). Measured from the auto values under the lab lighting on
# 2026-11-01; no frame-to-frame flicker at this exposure.
# TASK_CAMERA_EXPOSURE_US = 5829
TASK_CAMERA_EXPOSURE_US = 7000
TASK_CAMERA_ISO = 100
TASK_CAMERA_WHITE_BALANCE_K = 2634
TASK_VIEW_WINDOW_NAME = "trimorph_task_view"
VIDEO_CODEC = "mp4v"


DEFAULT_DATASET_ROOT = Path("data_trimorph")
# Each collection run saves to the next free <name>_<n> folder (n = 0, 1, 2, ...).
DEFAULT_DATASET_NAME = "data_collection_1"
PIPER_JOINT_FIELDS = tuple(f"joint_{joint}" for joint in range(1, 7))
# gravity-comp rows: high-speed motor feedback, driver enable bits and arm status.
PIPER_VELOCITY_FIELDS = tuple(f"vel_{joint}" for joint in range(1, 7))
PIPER_CURRENT_FIELDS = tuple(f"current_{joint}" for joint in range(1, 7))
PIPER_TORQUE_FIELDS = tuple(f"torque_{joint}" for joint in range(1, 7))
PIPER_ENABLE_FIELDS = tuple(f"enable_{joint}" for joint in range(1, 7))
PIPER_STATUS_FIELDS = ("ctrl_mode", "arm_status", "mode_feedback", "err_code")
# gravity-comp logs the firmware end pose only while its frames are this close
# in time to the joint frame; otherwise the SDK still holds an old cached pose.
EEF_FRESH_S = 0.1


WORKER_INIT_TIMEOUT_S = 60.0
VIDEO_FLUSH_TIMEOUT_S = 5.0
DEFAULT_DEMONSTRATION_DURATION_S = 30.0
DEFAULT_WARMUP_TIME_S = 5.0
DEFAULT_HAND_MEASURE_RATE_HZ = 50.0
DEFAULT_FOLLOWER_MEASURE_RATE_HZ = 100.0
DEFAULT_FORCE_FEEDBACK_RATE_HZ = 50.0
DEFAULT_PIPER_RATE_HZ = 250.0
DEFAULT_PIPER_INTERFACE = "socketcan"
DEFAULT_PIPER_CHANNEL = "can0"
DEFAULT_PIPER_FIRMWARE = "v183"
DEFAULT_PIPER_INSTALLATION_POS = "horizontal"
DEFAULT_PIPER_PAYLOAD = "half"
# --arm-mode. drag-teach: the firmware drag-teach button moves the arm and the
# collector polls its flange pose. gravity-comp: gravity_comp.drag_mode (midas-
# piper-control) holds the arm in MIT torque mode and the collector only listens.
ARM_MODE_DRAG_TEACH = "drag-teach"
ARM_MODE_GRAVITY_COMP = "gravity-comp"
ARM_MODES = (ARM_MODE_DRAG_TEACH, ARM_MODE_GRAVITY_COMP)
# gravity-comp polls the SDK's cache this fast and keeps one row per new joint
# feedback frame (about 200 Hz), so no frame is missed or repeated.
DEFAULT_GRAVITY_COMP_POLL_HZ = 1000.0
DEFAULT_GRAV_COMP_CALIB = (
    Path(__file__).resolve().parents[2] / "scripts" / "grav_comp" / "calib" / "robot1_trimi.json"
)
# The hand and YAML the rollout uses, read in the executor's operating mode
# (inference/executor/executor.py sets operating_mode=3), torque off.
KINESTHETIC_HAND_CONFIG = Path("config/xl330_test_config.yaml")
KINESTHETIC_HAND_PORT = "/dev/ttyUSB0"
KINESTHETIC_HAND_OPERATING_MODE = 3
# Kinesthetic routine pedal (collection/hand_routine.py): tap = hold the saved finger
# pose with hand torque on, tap again = torque off; hold = save the current pose.
DEFAULT_HAND_ROUTINE_KEY = "a"
DEFAULT_HAND_ROUTINE_FILE = Path(__file__).resolve().parents[2] / "output" / "hand_routine_pose.json"
DEFAULT_HAND_ROUTINE_SAVE_HOLD_S = 2.0
# Only these motors get torque during a hold: middle (7 PIP, 8 MCP, 9 ABAD) and ring (10-12).
DEFAULT_HAND_ROUTINE_MOTOR_IDS = (7, 8, 9, 10, 11, 12)
# Defaults applied only to --dagger kinesthetic rollouts; CLI overrides win.
DAGGER_ALLOW_UNDERPOWERED = True
DAGGER_GRAVITY_FORCE = True
# Named Piper start configurations (J1..J6 degrees), each the IK solution of a
# dataset's median start flange pose. quest_0: data_trimorph_hand_mocap_quest_0,
# flange about (144, -202, 270) mm. data_trimorph_hand_mocap_quest_4 starts form
# two groups: home_4a, mostly episodes 0-94, flange (230, -170, 349) mm; home_4b,
# episodes 95-220, flange (434, -224, 221) mm. home_4c and home_4d are executor
# starts #1 and #6 of 2026-11-03 (random offsets around home_4b) that worked for
# the policy: flange (418, -232, 198) mm, Euler xyz (165, 33, 97) deg, and
# (453, -229, 203) mm, (157, 27, 88) deg. home_cube1: data_trimorph_hand_mocap_quest_5
# (Vicon poses, one start group), median flange (370, -198, 245) mm, mean Euler xyz
# (-175, 53, 103) deg; starts spread ~30 mm / ~10 deg around it. home_unscrew1:
# data_trimorph_unscrew_cap_0 (Vicon poses, one start group), median flange
# (229, -249, 130) mm, mean Euler xyz (163, -1, 84) deg; starts spread ~20 mm / ~6 deg.
PIPER_START_JOINTS_DEG = {
    # data_trimorph_multiobject_new2: equal-weight first synchronized starts of
    # 199 episodes (000000..000199, no 000048). Mean XYZ mm
    # (269.948015, -46.994749, 192.312618); SO(3) mean Euler xyz deg
    # (95.969764, -2.722774, 81.386926). Bounded SDK MDH IK seeded from
    # mean measured joints. Then shifted -30 mm along Piper base Z, orientation
    # fixed: target XYZ mm (269.948015, -46.994749, 162.312618).
    # Joint/wrist/Jacobian margins pass (sigma=0.080203).
    # Original mean: scripts/dataset/analyze_multiobject_new2_start.py.
    "home_multiobject_new2": (-10.638335, 97.231147, -23.065146, -2.573525, -63.221450, 93.657611),
    # data_trimorph_multiobject_new: equal-weight first synchronized starts of
    # 200 episodes (000000..000200, no 000064). Mean XYZ mm
    # (140.085599, -3.505010, 225.264334); SO(3) mean Euler xyz deg
    # (105.541389, 11.549198, 90.839863). Bounded SDK MDH IK seeded from
    # mean measured joints; joint/wrist margins pass, Jacobian sigma=0.006660.
    # Reproduce with scripts/dataset/analyze_multiobject_new_start.py.
    "home_multiobject_new": (0.099464, 42.744976, -10.841010, 11.517608, -11.904783, 67.391223),
    # data_trimorph_multiobject10: mean first synchronized EEF XYZ of all 206
    # episodes, equal weights; SO(3) orientation mean. XYZ (87.508437, 7.468888,
    # 276.180863) mm; Euler xyz (109.082122, 73.471087, 111.557653) deg.
    # Bounded SDK MDH IK, seeded by mean measured joints. Joint/wrist margins
    # pass; Jacobian sigma=0.002502 is below replay's 0.005 threshold.
    # Reproduce with scripts/dataset/analyze_multiobject10_start.py.
    # "home_multiobject10": (-39.024849, 19.404507, -16.567134, 79.771604, 42.848988, -65.333488),
    # Captured from receive-only can0 joint feedback, 2026-12-01 12:04:29 PST.
    # Median of 400 coherent snapshots over 2 s; all six joints stationary.
    # J1..J6 degrees (CAN millidegrees divided by 1000).
    # "home_multiobject10": (6.956, 61.969, -66.645, -9.269, 37.576, 7.497),
    # Captured pose shifted +10 mm along Piper base Y, orientation fixed.
    # SDK MDH IK; flange XYZ mm (224.556374, 28.392497, 412.356093).
    # "home_multiobject10": (10.844404, 62.271478, -66.825829, -14.768425, 38.256227, 13.642003),
    # Shifted another +10 mm along Piper base Y (+20 mm from captured pose).
    # Orientation fixed; SDK MDH IK; flange XYZ mm (224.556376, 38.392494, 412.356095).
    # "home_multiobject10": (14.634411, 62.702724, -67.086790, -19.907216, 39.208841, 19.427840),
    # Measured first synchronized arm joints of multiobject10 episode 000156,
    # closest to the 206 starts' per-joint median after IQR scaling.
    # Flange (81.723, 8.060, 272.004) mm; 7.16 mm / 2.23 deg from the mean start.
    # Near-singular: J5=9.664 deg (<10 deg replay margin), sigma=0.000963
    # (<0.005 replay threshold). No hardware/collision validation.
    # Reproduce with scripts/dataset/select_multiobject10_start.py.
    "home_multiobject10": (2.405, 17.611, -15.874, 17.614, 9.664, -2.151),
    # data_trimorph_multiobject8: mean first synchronized Piper EEF pose of all
    # 149 episodes, equal weights; SO(3) orientation mean. XYZ mm
    # (85.251423, 3.499960, 275.492710); Euler xyz deg (115.937128, 68.656614,
    # 116.487452). SDK MDH IK seeded from mean recorded joints; joint/wrist
    # margins checked. Near-singular Jacobian sigma=0.000711 (replay min=0.005).
    "home_multiobject8": (-2.310846, 19.405292, -17.792634, 19.343969, 13.300406, -0.207002),
    # Previous arm pose captured receive-only on can0, 2026-11-29 14:15:32 PST.
    # Median of 301 fresh snapshots over 1.5 s; all six joints stationary.
    # "home_dagger_unscrew": (33.955, 78.267, -53.385, 97.670, -15.551, -73.680),
    # data_trimorph_unscrew_cap_pick_place: mean first synchronized flange pose
    # of all 151 episodes (000000..000150), equal weights; SO(3) orientation mean.
    # XYZ (240.421, 110.691, 325.308) mm; Euler xyz (126.509, 64.555, 141.615) deg.
    # SDK MDH IK seeded from mean recorded joints, checked with replay limits.
    "home_dagger_unscrew": (28.115266, 68.243464, -46.538971, 80.565983, -10.052048, -56.844093),
    # data_trimorph_cocovita_palm: first piper.csv joint sample of episode_000147
    # (2026-11-26 03:03:39 UTC, training split), the start closest on average to
    # the 150 trained episodes' start flange poses (mean 38 mm / 10 deg; starts
    # spread ~49 mm / ~12 deg). Flange (125, 48, 291) mm, Euler xyz (131, 66, 150) deg.
    # J5 sits near the wrist singularity in this dataset, so J4/J6 vary between
    # episodes; a per-joint median is not used.
    "home_cocovita_palm": (21.334, 36.224, -24.940, -2.551, 9.395, 21.350),
    # Captured from receive-only can0 joint feedback, 2026-11-25 11:03:39 PST.
    # Median of 599 coherent snapshots over 1 s; J5 range 0.262 deg, others stationary.
    # J1..J6 degrees (CAN millidegrees divided by 1000).
    # "home_multi_color": (21.311, 97.730, -28.593, 7.549, -51.241, 97.278),
    # Captured from receive-only can0 joint feedback, 2026-11-25 11:17:19 PST.
    # Median of 899 coherent snapshots over 1.5 s; all six joints stationary.
    # J1..J6 degrees (CAN millidegrees divided by 1000).
    "home_multi_color": (23.956, 96.956, -26.080, 12.320, -54.012, 97.292),
    # Captured from passive can0 joint feedback, 2026-11-24 11:38:22 PST.
    # J1..J6 degrees (CAN millidegrees divided by 1000).
    # close to first obj
    # "home_multi": (37.111, 98.764, -36.960, 43.384, -53.799, 83.866),
    # Captured from passive can0 joint feedback, 2026-11-24 13:38:02 PST.
    # J1..J6 degrees (CAN millidegrees divided by 1000).
    "home_multi": (40.973, 106.673, -36.233, 47.489, -60.137, 82.627),
    # Captured from passive can0 joint feedback, 2026-11-24 12:31:07 PST.
    # J1..J6 degrees (CAN millidegrees divided by 1000).
    # "home_multi": (48.450, 100.123, -30.767, 71.215, -64.472, 76.677),
    # home_cube_newhw geometry, checked with robot1_trimi.json on 2026-11-22:
    # |g/alpha| J1=5.002, J2=3.110 N*m (<6.5). Validate again at launch.
    "kinesthetic": (-42.630, 98.166, -69.691, -29.638, 50.366, 55.604),
    # Captured from passive can0 joint feedback, 2026-11-21 14:29:22 PST.
    # J1..J6 degrees (CAN millidegrees divided by 1000).
    "home_m3": (-34.219, 141.620, -97.148, -8.942, -38.237, 127.376),
    "quest_0": (-59.0, 73.0, -49.0, 20.0, 39.0, 19.0),
    "home_4a": (-34.6, 78.6, -72.0, -7.4, 52.9, 57.4),
    "home_4b": (-24.0, 124.9, -106.4, -24.7, 47.8, 72.2),
    "home_4c": (-25.59, 123.74, -98.71, -27.68, 41.75, 69.21),
    "home_4d": (-24.49, 129.76, -111.17, -18.44, 45.25, 71.11),
    # "home_cube1": (-19.14, 111.94, -85.65, -58.96, 57.24, 89.30),
    # Captured from passive can0 joint feedback, 2026-11-06 17:06:24 PST.
    # J1..J6 degrees (CAN millidegrees divided by 1000).
    "home_cube1": (-26.452, 116.559, -78.024, -45.641, 50.068, 76.868),
    # Captured from passive can0 joint feedback, 2026-11-17 17:49:28 PST.
    # J1..J6 degrees (CAN millidegrees divided by 1000).
    # "home_cube_newhw": (-40.798, 105.741, -81.698, -25.353, 60.771, 51.247),
    # Captured from passive can0 joint feedback, 2026-11-18 13:43:16 PST.
    # J1..J6 degrees (CAN millidegrees divided by 1000).
    "home_cube_newhw": (-42.630, 98.166, -69.691, -29.638, 50.366, 55.604),
    # Previous home_unscrew1:
    # "home_unscrew1": (-50.73, 108.65, -58.83, 22.08, 36.01, 28.63),
    # Previous measured start: flange XYZ m (0.227855, -0.244662, 0.176002),
    # RPY rad (2.742192, 0.222076, 1.525819); joint radians converted to degrees.
    # "home_unscrew1": (-49.281017, 99.637991, -56.605022, 17.635011, 28.350983, 26.896988),
    # Captured from passive can0 joint feedback, 2026-11-05 16:26:01 PST.
    # J1..J6 degrees; FK flange XYZ m (0.223944, -0.248475, 0.134394),
    # RPY rad (2.782407, -0.008860, 1.643781).
    # "home_unscrew1": (-52.634, 107.729, -58.056, 29.162, 37.810, 11.204),
    # Manually repositioned closer to the cap; supplied J1..J6 radians:
    # (-0.768416, 1.874920, -1.088108, -0.096604, 0.440364, 0.641827).
    # Converted to J1..J6 degrees.
    # "home_unscrew1": (-44.026994, 107.425003, -62.343996, -5.535001, 25.230999, 36.773978),
    # Captured from passive can0 joint feedback, 2026-11-05 20:14:41 PST.
    # J1..J6 degrees.
    # (-56.611, 123.110, -91.104, 17.215, 61.315, 31.695)
    "home_unscrew1": (-52.563, 115.735, -75.717, 10.739, 48.295, 34.348),
}
# Median first processed_encoder_t row (motors 0..12, leader radians) of the same episodes.
HAND_START_POSITIONS_RAD = {
    # Same 199 first synchronized starts, motors 0..12 in current calibrated
    # radians. All saved offsets/signs match xl330_test_config.yaml + homing
    # sidecar. Motors 4/7 means +0.316586/+0.090805 clipped to -0.01 rad.
    # Calibration SHA256 and full statistics: output/multiobject_new2_start_analysis/statistics.json.
    "home_multiobject_new2": (-0.110747, 0.184258, 2.207213, -1.517663, -0.010000,
                              -0.362490, -0.307031, -0.010000, -0.351521, -0.077656,
                              -0.091214, -0.303297, -0.418257),
    # Same 200 starts, motors 1..12 converted from each saved calibration into
    # current xl330_test_config.yaml + homing sidecar. Motor 7 mean +0.258146
    # clipped to -0.01 rad. Motor 0 uses only the latest calibration epoch
    # (144 starts, 000056..000200): current-calibration mean -0.055511 rad.
    # Earlier motor 0 counts cross a calibration/raw-turn-frame discontinuity;
    # they cannot establish a physical mean in the current homing frame.
    # Current calibration SHA256 and per-epoch drift: output/multiobject_new_start_analysis/statistics.json.
    "home_multiobject_new": (-6.32, 0.095402, 1.976935, -1.102760, -0.058483,
                             -0.367526, -0.129413, -0.010000, -0.186448, 0.064198,
                             -0.032313, -0.169835, -0.097058),
    # Same 206 episodes; motors 1..12 retain the calibration-converted means.
    # Motor 7 clipped from +0.239815 to its upper limit -0.01 rad.
    # Motor 0 uses the recorded mean calibrated start (-0.055462 rad), near
    # the measured post-rehome start (-0.049 rad, 20261201_114343). Its old
    # -2.459209 target predates rehoming and is invalid in position mode with
    # the new 1.346835 rad offset (negative raw goal). Physical grip alignment
    # across homings still needs validation; do not reuse old raw turn counts.
    "home_multiobject10": (-0.055462, -0.060616, 1.813399, -1.134477, -0.022459,
                           -0.705855, -0.085719, -0.010000, -0.337237, 0.116910,
                           -0.120797, -0.232577, -0.068612),
    # Mean first synchronized hand sample of the same 149 multiobject8 episodes,
    # motors 0..12, radians; converted to current xl330_new_hand_transparent.yaml.
    # Motor 0 offset changed 5.406 -> 4.476835554808013: recorded mean -0.983708
    # becomes -0.054544 rad. Motors 4/7 clipped to zero (means +0.005848/+0.022865).
    "home_multiobject8": (-0.054544, -0.057006, -3.608688, -7.794011, 0.0,
                          -0.488479, 0.032464, 0.0, -0.324374, 0.028260,
                          -0.006085, -0.104211, 1.701315),
    # Mean first synchronized hand sample of 151 data_trimorph_unscrew_cap_pick_place
    # episodes, equal weights; calibrated radians, motors 0..12.
    # Recorded offsets/signs match xl330_new_hand_transparent.yaml. Motors 0/7
    # clipped to its upper limit of zero (means +3.664632/+0.021568 rad).
    "home_dagger_unscrew": (-0.02, 0.299962, -3.318300, -7.704418, -0.073965,
                            -0.545063, 0.068170, 0.0, -0.232943, 0.009031,
                            -0.014171, -0.192785, 1.659936),
    # Median first processed_encoder_t row of the 150 trained
    # data_trimorph_cocovita_palm episodes; xl330_new_hand_transparent.yaml.
    # Motors 0/4/7/10 clipped to the YAML upper limit of zero (<=0.023 rad change).
    "home_cocovita_palm": (0.0, 0.079379, -3.427796, -7.742437, 0.0,
                           -0.721592, -0.051359, 0.0, -0.390252, 0.032214,
                           0.0, -0.070417, 1.703456),
    # Thumb motors 0..3: read-only capture, 2026-11-25 11:03:39 PST.
    # Motors 4..12: median first synchronized sample of the 151 color-task episodes.
    # Motors 0..12, calibrated radians; xl330_new_hand_transparent.yaml.
    # Motors 4/7/10 clipped to the YAML upper limit of zero (<=0.021 rad change).
    "home_multi_color": (-0.207329, -0.376980, -3.143243, -8.612971, 0.0,
                         -0.054311, -0.336679, 0.0, -0.356505, -0.309864,
                         0.0, -0.092660, 1.465689),
    # Captured from read-only present-position registers, 2026-11-24 11:05:01 PST.
    # Motors 0..12; calibration: xl330_new_hand_transparent.yaml.
    "home_multi": (0.015097795053919505, -0.23125204192653737, -3.1570487071569704,
                  -8.481049130201392, 0.013126211333257976, -0.266000042304442,
                  -0.19708719484235138, -0.1172621556370208, 0.017786403454401523,
                  -0.24390294527381684, -0.36576704327449505, -0.39792239006260743,
                  1.5577281536969148),
    # Transparent-hand home_cube_newhw start clipped to its recorded YAML limits.
    "kinesthetic": (-0.000242, 0.268826, -3.327321, -7.528447, 0.0, -0.370311,
                    0.019204, 0.0, -0.01, -0.030680, 0.0, 0.0, 0.198621),
    # Captured from calibrated read_pos(), 2026-11-21 14:15:51 PST.
    # Motors 0..12; calibration: xl330_new_hand_transparent.yaml.
    "home_m3": (-1.015737, -0.128475, -3.443903, -7.904272, -0.465476, -1.329049, -0.151068, 0.025398, -0.170893, -0.240835, 0.017728, 0.025456, -0.140389),
    "quest_0": (0.005, -0.027, 0.663, 0.263, 0.013, -1.217, -0.117, 0.016, -0.225, 0.109, 0.018, 0.013, 0.235),
    "home_4a": (0.009, -0.004, 0.658, 0.368, 0.012, -0.420, 0.103, 0.018, -0.067, 0.025, 0.022, 0.004, 0.094),
    "home_4b": (-0.004, -0.005, 0.628, 0.374, 0.012, -0.292, 0.050, 0.018, -0.017, -0.037, 0.021, -0.028, 0.030),
    "home_cube1": (-0.019, -0.005, 0.730, 0.238, 0.013, -0.213, 0.077, 0.018, -0.159, 0.025, 0.018, -0.070, 0.100),
    # Median first synchronized hand sample across all 155
    # data_trimorph_cube_pick_place_new_hw episodes, 2026-11-18.
    # Motors 0..12 in leader radians; calibration: xl330_new_hand_transparent.yaml.
    "home_cube_newhw": (-0.000242, 0.268826, -3.327321, -7.528447, 0.013126, -0.370311, 0.019204, 0.020796, -0.092660, -0.030680, 0.017728, 0.036194, 0.198621),
    "home_unscrew1": (-0.029, -0.137, 0.889, 0.406, 0.015, -1.039, 0.039, 0.013, -0.473, 0.007, -0.152, -0.400, 0.410),
}
# home_4c and home_4d were tested with the home_4b hand start.
HAND_START_POSITIONS_RAD["home_4c"] = HAND_START_POSITIONS_RAD["home_4d"] = HAND_START_POSITIONS_RAD["home_4b"]
DEFAULT_EXECUTOR_START = "home_4c"
KINESTHETIC_START = "kinesthetic"
DEFAULT_TEACHER_MODE_POLL_HZ = 20.0
DEFAULT_HOLD_DELETE_S = 2.0
DEFAULT_READY_SECONDS = 0.2
DEFAULT_FOOT_PEDAL_DEBOUNCE_S = 0.5
DEFAULT_HAND_CONFIG = Path("config/xl330_test_config.yaml")
DEFAULT_HAND_PORT = "/dev/serial/by-id/REPLACE_WITH_TRIMORPH_HAND"
DATA_COLLECTION_MODE = "data_collection"
RETARGET_ONLY_MODE = "retarget_only"
DEFAULT_THUMB_MODEL = Path("thumb_retarget_model.json")

PIP_SCALE = 0.6
MCP_SCALE = 0.5

FORCE_FEEDBACK_MOTOR_IDS = (0, 1, *range(4, 13))
# Map each enabled TRIMORPH thumb joint to its MIDAS contact-error source.
FORCE_FEEDBACK_SOURCE_MOTOR_IDS = {
    0: 0,
    1: 1,
}
FORCE_FEEDBACK_MAX_CURRENT_MA = 100.0
FORCE_FEEDBACK_FULL_SCALE_ERROR_RAD = 0.01
TACTILE_FORCE_FEEDBACK_CURRENT_MA = 50.0
TACTILE_FORCE_FEEDBACK_MOTOR_IDS = (
    (4, 5, 6),
    (7, 8, 9),
    (10, 11, 12),
    (0, 1),
)


@dataclass(frozen=True, kw_only=True)
class HandRuntimeConfig:
    """Hand, retargeting, and camera settings used by collection and replay."""

    dataset_root: Path
    hand_config: Path
    hand_port: str
    hand_measure_rate_hz: float
    task_view_window_name: str = TASK_VIEW_WINDOW_NAME
    task_camera_width: int = TASK_CAMERA_WIDTH
    task_camera_height: int = TASK_CAMERA_HEIGHT
    task_camera_fps: int = TASK_CAMERA_FPS
    task_camera_flip: str = TASK_CAMERA_FLIP
    task_camera_exposure_us: int = TASK_CAMERA_EXPOSURE_US
    task_camera_iso: int = TASK_CAMERA_ISO
    task_camera_white_balance_k: int = TASK_CAMERA_WHITE_BALANCE_K
    video_codec: str = VIDEO_CODEC
    active_motors: list[int] = field(
        default_factory=lambda: list(TRIMORPH_MOTOR_IDS)
    )
    follower_profile_velocity_rad_s: float = FOLLOWER_PROFILE_VELOCITY_RAD_S
    follower_profile_acceleration_rad_s2: float = (
        FOLLOWER_PROFILE_ACCELERATION_RAD_S2
    )
    follower_command_scale: float = 1.0
    follower_joint_command_scales: dict[int, float] = field(
        default_factory=lambda: {
            0: 1.0,
            1: 1.0,
            2: 1.0,
            3: 1.0,
            4: PIP_SCALE,
            5: MCP_SCALE,
            6: 1.0,
            7: PIP_SCALE,
            8: MCP_SCALE,
            9: 1.0,
            10: PIP_SCALE,
            11: MCP_SCALE,
            12: 1.0,
        }
    )
    # MIDAS zero offsets; the learned model overrides joints 2 and 3.
    follower_joint_command_offsets: dict[int, float] = field(
        default_factory=lambda: {
            0: 0.0,
            1: 0.0,
            2: 0.0,
            3: 0.0,
            4: 0.0,
            5: 0.0,
            6: 0.0,
            7: 0.0,
            8: 0.0,
            9: 0.0,
            10: 0.0,
            11: 0.0,
            12: 0.262,
        }
    )


@dataclass(frozen=True)
class HandOnlyCollectionConfig(HandRuntimeConfig):
    """Collection worker and episode-control settings."""

    warmup_time: float
    episode_time: float
    use_foot_pedal: bool = False
    hold_delete_s: float = DEFAULT_HOLD_DELETE_S
    ready_seconds: float = DEFAULT_READY_SECONDS
    foot_pedal_device: str | None = None
    foot_pedal_key_code: int | None = None
    foot_pedal_debounce_s: float = DEFAULT_FOOT_PEDAL_DEBOUNCE_S
    mode: str = DATA_COLLECTION_MODE
    show_ui: bool = False
    add_camera: bool = False
    use_piper: bool = False
    arm_mode: str = ARM_MODE_DRAG_TEACH
    # gravity-comp only: the drag-mode calibration and the launcher's session id.
    grav_comp_calib: Path | None = None
    drag_session_id: str | None = None
    kinesthetic_start: str | None = None
    start_profile: Path | None = None
    start_profile_snapshot: dict | None = None
    start_profile_sha256: str | None = None
    no_start_guide: bool = False
    define_start: bool = False
    kinesthetic_start_position_tolerance_m: float = 0.10
    kinesthetic_start_orientation_tolerance_deg: float = 45.0
    base_position_tolerance_m: float = 0.05
    base_orientation_tolerance_deg: float = 15.0
    grav_comp_disable_j6: bool = False
    grav_comp_passive_j6: bool = False
    grav_comp_passive_j5_j6: bool = False
    # Leader hand operating mode while it is read torque-off; None leaves it unchanged.
    hand_operating_mode: int | None = None
    # Routine pedal key code (needs hand_operating_mode); None: every pedal controls episodes.
    hand_routine_key_code: int | None = None
    hand_routine_file: Path = DEFAULT_HAND_ROUTINE_FILE
    hand_routine_save_hold_s: float = DEFAULT_HAND_ROUTINE_SAVE_HOLD_S
    hand_routine_motor_ids: tuple[int, ...] = DEFAULT_HAND_ROUTINE_MOTOR_IDS
    use_quest: bool = False
    use_mocap: bool = False
    mocap_topics: tuple[str, ...] = ()
    # Live 3D Quest/Vicon view with signal status; the calibration maps both to Piper axes.
    show_tracking_monitor: bool = False
    monitor_calibration: Path | None = None
    mocap_ik_calibration: Path | None = None
    mocap_ik_topic: str = '/vicon/Yori/Yori'
    mocap_ik_seed_deg: tuple[float, ...] = (0., 45., -45., 0., 30., 0.)
    mocap_ik_start: str = DEFAULT_EXECUTOR_START
    mocap_ik_start_tolerance_deg: float = 5.
    quest_host: str = DEFAULT_QUEST_HOST
    quest_port: int = DEFAULT_QUEST_PORT
    quest_jump_threshold: float = DEFAULT_QUEST_JUMP_THRESHOLD
    quest_startup_timeout_s: float = DEFAULT_QUEST_STARTUP_TIMEOUT_S
    piper_joint_level: bool = False
    show_piper_joint_monitor: bool = False
    piper_rate_hz: float = DEFAULT_PIPER_RATE_HZ
    piper_interface: str = DEFAULT_PIPER_INTERFACE
    piper_channel: str = DEFAULT_PIPER_CHANNEL
    piper_firmware: str = DEFAULT_PIPER_FIRMWARE
    piper_installation_pos: str | None = DEFAULT_PIPER_INSTALLATION_POS
    piper_payload: str | None = DEFAULT_PIPER_PAYLOAD
    # Commanded joint start pose (deg) and the flange pose measured there (m, rad).
    piper_start_joints_deg: tuple[float, ...] | None = None
    piper_start_speed_deg_s: float = 10.0
    piper_start_pose: tuple[float, ...] | None = None
    teacher_mode_poll_hz: float = DEFAULT_TEACHER_MODE_POLL_HZ
    add_tactile: bool = False
    paxini_port: str | None = None
    tactile_debug_log: Path | None = None
    force_feedback_motor_ids: tuple[int, ...] = FORCE_FEEDBACK_MOTOR_IDS
    disabled_force_feedback_motor_ids: tuple[int, ...] = ()
    force_feedback_source_motor_ids: dict[int, int] = field(
        default_factory=lambda: dict(FORCE_FEEDBACK_SOURCE_MOTOR_IDS)
    )
    force_feedback_max_current_ma: float = FORCE_FEEDBACK_MAX_CURRENT_MA
    force_feedback_rate_hz: float = DEFAULT_FORCE_FEEDBACK_RATE_HZ
    force_feedback_full_scale_error_rad: float = (
        FORCE_FEEDBACK_FULL_SCALE_ERROR_RAD
    )
    tactile_force_feedback_current_ma: float = TACTILE_FORCE_FEEDBACK_CURRENT_MA
    tactile_force_feedback_motor_ids: tuple[tuple[int, ...], ...] = (
        TACTILE_FORCE_FEEDBACK_MOTOR_IDS
    )
    follower_hand_config: Path | None = None
    follower_hand_port: str | None = None
    follower_measure_rate_hz: float = DEFAULT_FOLLOWER_MEASURE_RATE_HZ
    follower_command_rate_hz: float = 100.0
    follower_configure_hardware: bool = True
    follower_max_step_rad: float = 0.15
    follower_interpolation_alpha: float = 0.4
    thumb_retarget_model: Path | None = None


def joint_command_scales_for_motor_ids(
    scales: Mapping[int, float], motor_ids: Sequence[int]
) -> tuple[float, ...]:
    """Resolve motor-ID keyed scales in command-vector order.

    Unspecified motor IDs retain unity scaling, which keeps custom or partial
    follower configurations backward compatible.
    """

    return tuple(float(scales.get(int(motor_id), 1.0)) for motor_id in motor_ids)


def joint_command_offsets_for_motor_ids(
    offsets: Mapping[int, float], motor_ids: Sequence[int]
) -> tuple[float, ...]:
    """Resolve MIDAS-zero offsets in motor order, defaulting to zero radians."""

    return tuple(float(offsets.get(int(motor_id), 0.0)) for motor_id in motor_ids)


def validate_camera_settings(config) -> None:
    if (
        config.task_camera_width <= 0
        or config.task_camera_height <= 0
        or config.task_camera_fps <= 0
    ):
        raise ValueError("Task camera dimensions and FPS must be greater than 0")
    if config.task_camera_flip not in {
        "none",
        "horizontal",
        "vertical",
        "both",
        "180",
    }:
        raise ValueError(
            "TASK_CAMERA_FLIP must be one of: none, horizontal, vertical, both, 180"
        )
    if not 0 < config.task_camera_exposure_us <= 1_000_000 / config.task_camera_fps:
        raise ValueError(
            "TASK_CAMERA_EXPOSURE_US must be greater than 0 and fit in one frame"
        )
    if not 100 <= config.task_camera_iso <= 1600:
        raise ValueError("TASK_CAMERA_ISO must be in range 100..1600")
    if not 1000 <= config.task_camera_white_balance_k <= 12000:
        raise ValueError("TASK_CAMERA_WHITE_BALANCE_K must be in range 1000..12000")
    if len(config.video_codec) != 4:
        raise ValueError("VIDEO_CODEC must be a 4-character fourcc")
