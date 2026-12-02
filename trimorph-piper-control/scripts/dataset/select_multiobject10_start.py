"""Select a measured multiobject10 arm start near the joint-distribution center.

Offline only; writes output/multiobject10_start_analysis/representative_arm.json.
Run from the repository root with .venv/bin/python.
"""
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data_collection.replay_actions import Limits, jacobian, piper_model


def main():
    dataset = ROOT / 'data_trimorph_multiobject10'
    ids, joints, poses = [], [], []
    for path in sorted((dataset / 'syncs').glob('*.npz')):
        with np.load(path, allow_pickle=False) as sync:
            assert str(sync['pose_frame']) == 'piper_base'
            index = int(sync['pose_idx'][0])
        with (dataset / 'processed' / ('episode_' + path.stem) / 'piper.csv').open() as stream:
            row = next(itertools.islice(csv.DictReader(stream), index, None))
        ids.append(path.stem)
        joints.append([float(row[f'joint_{j}']) for j in range(1, 7)])
        poses.append(np.load(dataset / 'absolute_action_t' / (path.stem + '.npy'), allow_pickle=False)[index])
    joints = np.degrees(np.asarray(joints, dtype=float))
    poses = np.asarray(poses, dtype=float)
    assert len(ids) and np.isfinite(joints).all() and np.isfinite(poses).all()
    median = np.median(joints, axis=0)
    scale = np.maximum(np.percentile(joints, 75, axis=0) - np.percentile(joints, 25, axis=0), 1.0)
    scores = np.linalg.norm((joints - median) / scale, axis=1)
    selected = int(np.argmin(scores))
    q = np.radians(np.round(joints[selected], 3))
    fk, bounds = piper_model()
    assert np.all(q >= bounds[:, 0]) and np.all(q <= bounds[:, 1])
    rotations = Rotation.from_rotvec(poses[:, 3:])
    sigma = float(np.linalg.svd(jacobian(fk, q), compute_uv=False)[-1])
    report = dict(dataset=dataset.name, episodes=len(ids), episode=ids[selected],
                  method='Measured first synchronized arm joints closest to per-joint median; Euclidean distance scaled by IQR, floored at 1 degree',
                  hardware_access=False, arm_joints_deg=np.degrees(q).tolist(),
                  joint_start_median_deg=median.tolist(), joint_start_iqr_scale_deg=scale.tolist(),
                  selected_xyz_mm=(poses[selected, :3]*1000).tolist(),
                  distance_to_mean_xyz_mm=float(np.linalg.norm(poses[selected, :3]-poses[:, :3].mean(axis=0))*1000),
                  angle_to_mean_orientation_deg=float(np.degrees((rotations[selected]*rotations.mean().inv()).magnitude())),
                  fk_error_mm=float(np.linalg.norm(fk(q)[:3]-poses[selected, :3])*1000),
                  wrist_margin_passed=bool(abs(q[4]) >= np.radians(Limits().wrist_margin_deg)),
                  jacobian_min_singular_value=sigma,
                  jacobian_margin_passed=sigma >= Limits().min_jacobian_sigma)
    out = ROOT / 'output/multiobject10_start_analysis/representative_arm.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
