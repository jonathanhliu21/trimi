"""Derive home_multiobject_new offline and audit motor 0 by calibration epoch.

Run: .venv/bin/python scripts/dataset/analyze_multiobject_new_start.py
Writes statistics, per-episode samples and a plot under output/.
"""
import csv
import itertools
import json
import os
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
    dataset = ROOT / 'data_trimorph_multiobject_new'
    out = ROOT / 'output/multiobject_new_start_analysis'
    out.mkdir(parents=True, exist_ok=True)
    config_path = ROOT / 'config/xl330_test_config.yaml'
    config = HandConfig.load(config_path)  # Includes the current homing sidecar.
    ids = list(config.motor_ids)
    assert ids == list(range(13))
    offsets, signs = config.home_offsets_array, config.joint_signs_array
    episodes, poses, hands, recorded_hands, joints, recorded_offsets = [], [], [], [], [], []
    started_utc = []
    for path in sorted((dataset / 'syncs').glob('*.npz')):
        with np.load(path, allow_pickle=False) as sync:
            assert str(sync['pose_frame']) == 'piper_base'
            pi, hi = int(sync['pose_idx'][0]), int(sync['encoder_idx'][0])
        pose = np.load(dataset / 'absolute_action_t' / (path.stem + '.npy'), allow_pickle=False)[pi]
        hand = np.load(dataset / 'processed_encoder_t' / (path.stem + '.npy'), allow_pickle=False)[hi]
        meta = json.loads((dataset / 'raw' / ('episode_' + path.stem) / 'metadata.json').read_text())
        started_utc.append(meta['started_utc'])
        recorded = meta['trimorph']['hand']
        assert recorded['motor_ids'] == ids
        old_offsets = np.array([recorded['home_offsets'][str(j)] for j in ids])
        old_signs = np.array([recorded['joint_signs'][str(j)] for j in ids])
        assert np.all(np.isin(old_signs, [-1, 1]))
        # Invert recorded read_pos, then apply current read_pos; preserve absolute turns.
        converted = (hand * old_signs + old_offsets - offsets) * signs
        with (dataset / 'processed' / ('episode_' + path.stem) / 'piper.csv').open() as stream:
            row = next(itertools.islice(csv.DictReader(stream), pi, None))
        episodes.append(path.stem)
        poses.append(pose)
        recorded_hands.append(hand)
        hands.append(converted)
        recorded_offsets.append(old_offsets)
        joints.append([float(row[f'joint_{j}']) for j in range(1, 7)])
    assert episodes
    poses, hands, joints = [np.asarray(a, dtype=float) for a in (poses, hands, joints)]
    assert poses.shape == (len(episodes), 6) and hands.shape == (len(episodes), 13)
    assert all(np.isfinite(a).all() for a in (poses, hands, joints))
    position = poses[:, :3].mean(axis=0)
    rotation = Rotation.from_rotvec(poses[:, 3:]).mean()
    recorded_hands = np.asarray(recorded_hands, dtype=float)
    recorded_offsets = np.asarray(recorded_offsets, dtype=float)
    # Motor 0 changed calibration and raw turn frame at episode 56. Earlier
    # absolute counts cannot be mapped to today's physical pose from metadata.
    # Use only the latest contiguous calibration epoch for this motor's home.
    changes = np.r_[0, np.flatnonzero(np.diff(recorded_offsets[:, 0]) != 0) + 1, len(episodes)]
    latest = int(changes[-2])
    hand_mean = hands.mean(axis=0)
    hand_mean[0] = hands[latest:, 0].mean()
    from datetime import datetime
    from scipy.stats import linregress
    segments = []
    for start, stop in zip(changes[:-1], changes[1:]):
        values = recorded_hands[start:stop, 0]
        minutes = np.array([(datetime.fromisoformat(t) - datetime.fromisoformat(started_utc[start])).total_seconds()/60
                            for t in started_utc[start:stop]])
        fit_drift = linregress(minutes, values)
        fit_after_first = linregress(minutes[1:], values[1:])
        window = min(20, len(values)//2)
        segments.append(dict(first_episode=episodes[start], last_episode=episodes[stop-1],
                             episodes=int(stop-start), recorded_offset_rad=float(recorded_offsets[start, 0]),
                             mean_rad=float(values.mean()), std_rad=float(values.std()),
                             min_rad=float(values.min()), max_rad=float(values.max()),
                             first_window_mean_rad=float(values[:window].mean()),
                             last_window_mean_rad=float(values[-window:].mean()), window_episodes=window,
                             window_change_rad=float(values[-window:].mean()-values[:window].mean()),
                             slope_rad_per_hour=float(fit_drift.slope*60), r_squared=float(fit_drift.rvalue**2),
                             slope_pvalue=float(fit_drift.pvalue),
                             excluding_first_mean_rad=float(values[1:].mean()),
                             excluding_first_slope_rad_per_hour=float(fit_after_first.slope*60),
                             excluding_first_r_squared=float(fit_after_first.rvalue**2),
                             excluding_first_slope_pvalue=float(fit_after_first.pvalue),
                             excluding_first_window_change_rad=float(values[-window:].mean()-values[1:window+1].mean())))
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
    check_joints(q, bounds, fk, limits, check_jacobian=False)
    sigma = float(np.linalg.svd(jacobian(fk, q), compute_uv=False)[-1])
    distance = np.linalg.norm(poses[:, :3] - position, axis=1) * 1000
    angle = np.degrees((Rotation.from_rotvec(poses[:, 3:]) * rotation.inv()).magnitude())
    report = dict(dataset=dataset.name, episodes=len(episodes), episode_ids=episodes,
                  method='Equal-weight mean first synchronized XYZ and motors 1..12; motor 0 latest calibration epoch; SO(3) mean orientation; bounded SDK MDH IK seeded from mean measured joints',
                  hardware_access=False, eef_xyz_m=position.tolist(),
                  started_utc_range=[started_utc[0], started_utc[-1]],
                  missing_episode_ids=sorted(set(f'{i:06d}' for i in range(int(episodes[-1])+1))-set(episodes)),
                  motor0_segments=segments,
                  motor0_home_method='Latest contiguous calibration epoch converted to current sidecar; all episodes retained, including epoch first-start outlier',
                  motor0_home_episode_count=len(episodes)-latest,
                  motor0_all_epoch_converted_mean_rad=float(hands[:, 0].mean()),
                  motor0_cross_epoch_warning='Recorded calibration and raw turn frame changed; earlier motor 0 counts are not a verified physical mapping to current homing. Do not average motor 0 across epochs.',
                  eef_euler_xyz_deg=rotation.as_euler('xyz', degrees=True).tolist(),
                  arm_joints_deg=np.degrees(q).tolist(),
                  recorded_joint_mean_deg=np.degrees(seed).tolist(),
                  recorded_hand_mean_rad=np.mean(recorded_hands, axis=0).tolist(),
                  hand_mean_rad=hand_mean.tolist(), hand_target_rad=hand_target.tolist(),
                  hand_std_rad=hands.std(axis=0).tolist(),
                  clipped_motor_ids=np.flatnonzero(hand_mean != hand_target).tolist(),
                  current_hand_config=str(config_path.relative_to(ROOT)),
                  current_hand_calibration_sha256=calibration_sha256(config_path),
                  current_hand_offsets_rad=offsets.tolist(),
                  recorded_offset_sets=np.unique(recorded_offsets, axis=0).tolist(),
                  ik_error_mm_deg=[float(np.linalg.norm(residual(q)[:3])*1000),
                                   float(np.degrees(np.linalg.norm(residual(q)[3:])/.2))],
                  joint_and_wrist_margins_verified=True, jacobian_min_singular_value=sigma,
                  replay_min_jacobian_sigma=limits.min_jacobian_sigma,
                  jacobian_margin_passed=sigma >= limits.min_jacobian_sigma,
                  xyz_std_mm=(poses[:, :3].std(axis=0)*1000).tolist(),
                  distance_to_mean_mm_p50_p90_max=np.percentile(distance, [50, 90, 100]).tolist(),
                  angle_to_mean_deg_p50_p90_max=np.percentile(angle, [50, 90, 100]).tolist())
    (out / 'statistics.json').write_text(json.dumps(report, indent=2) + '\n')
    with (out / 'episode_starts.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['episode', 'started_utc', 'motor0_recorded_rad', 'motor0_recorded_offset_rad', 'x_m', 'y_m', 'z_m', 'rx_rad', 'ry_rad', 'rz_rad',
                         *[f'hand_{j}_current_rad' for j in ids]])
        writer.writerows([episode, utc, recorded[0], old[0], *pose, *hand] for episode, utc, recorded, old, pose, hand in zip(episodes, started_utc, recorded_hands, recorded_offsets, poses, hands))
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/trimorph-multiobject_new-start-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for ax, (a, b) in zip(axes, [(0, 1), (0, 2), (1, 2)]):
        ax.scatter(poses[:, a]*1000, poses[:, b]*1000, s=12, alpha=.6, label='Episode starts')
        ax.scatter(position[a]*1000, position[b]*1000, marker='*', s=150, c='red', label='Mean')
        ax.set(xlabel=f'{"XYZ"[a]} (mm)', ylabel=f'{"XYZ"[b]} (mm)')
        ax.set_aspect('equal', adjustable='datalim')
    axes[0].legend()
    fig.suptitle(f'Multiobject new: first synchronized starts, {len(episodes)} episodes')
    fig.savefig(out / 'starts.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout='constrained')
    episode_numbers = np.array([int(e) for e in episodes])
    axes[0].plot(episode_numbers, recorded_hands[:, 0], '.-', ms=3)
    axes[0].set(ylabel='Motor 0 recorded start (rad)', title='Calibration/turn-frame discontinuity at episode 56')
    for start, stop in zip(changes[:-1], changes[1:]):
        values = recorded_hands[start:stop, 0]
        axes[1].plot(episode_numbers[start:stop], values-np.median(values), '.-', ms=3,
                     label=f'Epoch {episodes[start]}–{episodes[stop-1]}, relative to its median')
    axes[1].set(xlabel='Episode ID', ylabel='Deviation from epoch median (rad)')
    axes[1].legend()
    fig.savefig(out / 'motor0_drift.png', dpi=160)
    plt.close(fig)
    print(json.dumps({k: v for k, v in report.items() if k not in ('episode_ids', 'recorded_offset_sets')}, indent=2))


if __name__ == '__main__':
    main()
