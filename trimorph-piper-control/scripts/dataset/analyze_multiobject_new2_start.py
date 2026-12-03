"""Derive home_multiobject_new2 from first synchronized starts, without hardware.

Run: .venv/bin/python scripts/dataset/analyze_multiobject_new2_start.py
Writes statistics and per-episode samples to output/multiobject_new2_start_analysis.
"""
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data_collection.replay_actions import Limits, check_joints, jacobian, piper_model
from midas_hand_api.config import HandConfig, calibration_sha256


def main():
    dataset = ROOT / 'data_trimorph_multiobject_new2'
    out = ROOT / 'output/multiobject_new2_start_analysis'
    config_path = ROOT / 'config/xl330_test_config.yaml'
    config = HandConfig.load(config_path)
    ids = list(config.motor_ids)
    assert ids == list(range(13))
    episodes, poses, hands, joints, recorded_offsets, recorded_signs = [], [], [], [], [], []
    for path in sorted((dataset / 'syncs').glob('*.npz')):
        with np.load(path, allow_pickle=False) as sync:
            assert str(sync['pose_frame']) == 'piper_base'
            pi, hi = int(sync['pose_idx'][0]), int(sync['encoder_idx'][0])
        pose = np.load(dataset / 'absolute_action_t' / (path.stem + '.npy'), allow_pickle=False)[pi]
        hand = np.load(dataset / 'processed_encoder_t' / (path.stem + '.npy'), allow_pickle=False)[hi]
        meta = json.loads((dataset / 'raw' / ('episode_' + path.stem) / 'metadata.json').read_text())
        recorded = meta['trimorph']['hand']
        assert recorded['motor_ids'] == ids
        offsets = np.array([recorded['home_offsets'][str(j)] for j in ids])
        signs = np.array([recorded['joint_signs'][str(j)] for j in ids])
        assert np.all(np.isin(signs, [-1, 1]))
        # Recover raw positions using saved calibration, then use the current sidecar.
        converted = (hand * signs + offsets - config.home_offsets_array) * config.joint_signs_array
        with (dataset / 'processed' / ('episode_' + path.stem) / 'piper.csv').open() as stream:
            row = next(itertools.islice(csv.DictReader(stream), pi, None))
        episodes.append(path.stem)
        poses.append(pose)
        hands.append(converted)
        joints.append([float(row[f'joint_{j}']) for j in range(1, 7)])
        recorded_offsets.append(offsets)
        recorded_signs.append(signs)
    assert episodes
    # This dataset has one calibration epoch; fail if that assumption changes.
    assert len(np.unique(recorded_offsets, axis=0)) == 1, 'Review calibration epochs before averaging'
    assert len(np.unique(recorded_signs, axis=0)) == 1
    poses, hands, joints = [np.asarray(a, dtype=float) for a in (poses, hands, joints)]
    assert poses.shape == (len(episodes), 6) and hands.shape == (len(episodes), 13)
    assert joints.shape == (len(episodes), 6)
    assert all(np.isfinite(a).all() for a in (poses, hands, joints))
    position = poses[:, :3].mean(axis=0)
    rotation = Rotation.from_rotvec(poses[:, 3:]).mean()
    hand_mean = hands.mean(axis=0)
    hand_target = np.clip(hand_mean, config.joint_lower_limits_array, config.joint_upper_limits_array)
    fk, bounds = piper_model()
    limits = Limits()
    lower = bounds[:, 0] + np.radians(limits.joint_margin_deg)
    upper = bounds[:, 1] - np.radians(limits.joint_margin_deg)
    seed = joints.mean(axis=0)
    if seed[4] < 0:
        upper[4] = min(upper[4], -np.radians(limits.wrist_margin_deg))
    else:
        lower[4] = max(lower[4], np.radians(limits.wrist_margin_deg))

    def residual(q):
        pose = fk(q)
        return np.r_[pose[:3] - position,
                     .2 * (Rotation.from_euler('xyz', pose[3:]) * rotation.inv()).as_rotvec()]

    fit = least_squares(residual, np.clip(seed, lower, upper), bounds=(lower, upper),
                        max_nfev=500, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    q = np.radians(np.round(np.degrees(fit.x), 6))
    assert fit.success and np.linalg.norm(residual(q)) < 1e-6, fit.message
    check_joints(q, bounds, fk, limits, check_jacobian=True)
    sigma = float(np.linalg.svd(jacobian(fk, q), compute_uv=False)[-1])
    distance = np.linalg.norm(poses[:, :3] - position, axis=1) * 1000
    angle = np.degrees((Rotation.from_rotvec(poses[:, 3:]) * rotation.inv()).magnitude())
    report = dict(dataset=dataset.name, episodes=len(episodes), episode_ids=episodes,
                  method='Equal-weight mean first synchronized XYZ and calibrated hand positions; SO(3) mean orientation; bounded SDK MDH IK seeded from mean measured joints',
                  hardware_access=False, eef_xyz_m=position.tolist(),
                  missing_episode_ids=sorted(set(f'{i:06d}' for i in range(int(episodes[-1])+1))-set(episodes)),
                  eef_euler_xyz_deg=rotation.as_euler('xyz', degrees=True).tolist(),
                  arm_joints_deg=np.degrees(q).tolist(),
                  recorded_joint_mean_deg=np.degrees(seed).tolist(),
                  hand_mean_rad=hand_mean.tolist(), hand_target_rad=hand_target.tolist(),
                  hand_std_rad=hands.std(axis=0).tolist(),
                  clipped_motor_ids=np.flatnonzero(hand_mean != hand_target).tolist(),
                  current_hand_config=str(config_path.relative_to(ROOT)),
                  current_hand_calibration_sha256=calibration_sha256(config_path),
                  current_hand_offsets_rad=config.home_offsets_array.tolist(),
                  current_hand_signs=config.joint_signs_array.tolist(),
                  recorded_offset_sets=np.unique(recorded_offsets, axis=0).tolist(),
                  recorded_sign_sets=np.unique(recorded_signs, axis=0).tolist(),
                  ik_error_mm_deg=[float(np.linalg.norm(residual(q)[:3])*1000),
                                   float(np.degrees(np.linalg.norm(residual(q)[3:])/.2))],
                  joint_and_wrist_margins_verified=True, jacobian_min_singular_value=sigma,
                  replay_min_jacobian_sigma=limits.min_jacobian_sigma,
                  jacobian_margin_passed=sigma >= limits.min_jacobian_sigma,
                  xyz_std_mm=(poses[:, :3].std(axis=0)*1000).tolist(),
                  distance_to_mean_mm_p50_p90_max=np.percentile(distance, [50, 90, 100]).tolist(),
                  angle_to_mean_deg_p50_p90_max=np.percentile(angle, [50, 90, 100]).tolist())
    out.mkdir(parents=True, exist_ok=True)
    (out / 'statistics.json').write_text(json.dumps(report, indent=2) + '\n')
    with (out / 'episode_starts.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['episode', 'x_m', 'y_m', 'z_m', 'rx_rad', 'ry_rad', 'rz_rad',
                         *[f'hand_{j}_current_rad' for j in ids]])
        writer.writerows([episode, *pose, *hand] for episode, pose, hand in zip(episodes, poses, hands))
    print(json.dumps({k: v for k, v in report.items() if k != 'episode_ids'}, indent=2))


if __name__ == '__main__':
    main()
