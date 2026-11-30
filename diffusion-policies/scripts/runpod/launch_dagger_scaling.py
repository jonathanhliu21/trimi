"""Three nested DAgger training subsets, common held-out set and hyperparameters."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import requests
import yaml
import launch_paired_campaign as paired

VARIANTS = {'train060': 60, 'train100': 100, 'train127': 127}
paired.VARIANTS = {v: ['camera_0', 'hand_pose_abs'] for v in VARIANTS}
paired.SOURCE_PATHS += ('tests',)
_original_report = paired.dataset_report


def dataset_report(dataset):
    report = _original_report(dataset)
    assert report['n_episodes'] == 150, report['n_episodes']
    val = paired.get_val_mask()(150, 23 / 150, seed=42)
    train = np.flatnonzero(~val)
    order = np.random.default_rng(42).permutation(train)
    report.update(validation_indices=np.flatnonzero(val).tolist(), train_all_indices=train.tolist(),
                  val_ratio=23 / 150, variants={v: {'train_indices': sorted(order[:n].tolist()),
                                                   'training_demonstrations': n} for v, n in VARIANTS.items()})
    assert len(report['validation_indices']) == 23
    assert set(report['variants']['train060']['train_indices']) < set(report['variants']['train100']['train_indices']) < set(train)
    return report


paired.dataset_report = dataset_report


def verify(args):
    credentials = paired.keys()
    local = paired.ROOT / 'data' / args.campaign
    deployment = json.loads((local / 'deployment.json').read_text())
    expected = json.loads((local / 'dataset_report.json').read_text())
    client = paired.s3(credentials, paired.DC)
    result = {'runs': {}, 'successful_launch': False, 'checked_at': time.time()}
    configs, splits, environments = {}, {}, {}
    for pod in deployment['pods']:
        variant = pod['variant']
        row = result['runs'][variant] = {'pod_id': pod['id'], 'wandb_url': pod['wandb_url'], 'checkpoint_path': pod['checkpoint_path']}
        prefix = pod['status_key'].rsplit('/', 1)[0] + '/'
        def read(name):
            return client.get_object(Bucket=paired.VOLUME_ID, Key=prefix + name)['Body'].read().decode()
        try:
            state = json.loads(read('status.json'))
            row['phase'] = state['phase']
            if state['phase'] in ('failed', 'timed_out'):
                row['error'] = state.get('error')
                continue
            row['smoke_verified'] = all(state.get(k) for k in ('backbone_verified', 'checkpoint_reload_verified', 'observations_verified', 'gpu_verified'))
            row['reload_verified'] = 'reload verified' in read('reload.log')
            row['subset_test_passed'] = '\nOK\n' in read('subset_tests.log')
            environments[variant] = hashlib.sha256(read('environment.txt').encode()).hexdigest()
            row['gpu'] = json.loads(read('gpu_verification.json').strip().splitlines()[-1])
            cfg = configs[variant] = yaml.safe_load(read('resolved_config.yaml'))
            split = splits[variant] = json.loads(read('split_verification.json'))
            row['checks'] = {
                'both_observations': set(cfg['shape_meta']['obs']) == set(split['observations']) == {'camera_0','hand_pose_abs'},
                'hand_13_joints': cfg['shape_meta']['obs']['hand_pose_abs']['shape'] == [13] and split['observations']['hand_pose_abs'][-1] == 13,
                'full_dinov3_finetune': cfg['policy']['obs_encoder']['vision_backbone']['trainable'] is True and cfg['training']['freeze_encoder'] is False,
                'split': split['episodes'] == 150 and split['train'] == expected['variants'][variant]['train_indices'] and split['validation'] == expected['validation_indices'],
                'online_config': cfg['logging']['mode'] == 'online' and cfg['logging']['project'] == paired.PROJECT,
                'epochs': cfg['training']['num_epochs'] == 500,
            }
            row['train_demonstrations'] = len(split['train'])
            row['validation_demonstrations'] = len(split['validation'])
            row['main_backbone_verified'] = 'BACKBONE_VERIFIED' in read('train.log')
            row['checkpoint_bytes'] = paired.exists(client, prefix + 'checkpoints/latest.ckpt')
            row['checkpoint_verified'] = bool(row['checkpoint_bytes'] and row['checkpoint_bytes'] > 1_000_000_000)
            row['main_checkpoint_reload_verified'] = json.loads(read('main_checkpoint_reload.json'))['verified'] is True
            watchdog = json.loads(read('watchdog_verification.json'))
            row['independent_watchdog_verified'] = bool(watchdog['independent_watchdogs']) and watchdog['runtime_limit_seconds'] == 86400
            query = ('query($name:String!){project(name:"trimi-training",entityName:"jonathanhliu21-ucla"){run(name:$name){state displayName summaryMetrics history(samples:1000)}}}')
            response = requests.post('https://api.wandb.ai/graphql', auth=('api', credentials['WANDB_API_KEY']), json={'query': query, 'variables': {'name': pod['wandb_run_id']}}, timeout=30)
            response.raise_for_status()
            run = ((response.json().get('data') or {}).get('project') or {}).get('run')
            if run:
                summary = run['summaryMetrics']
                if isinstance(summary, str): summary = json.loads(summary)
                # Live runs can stream history before W&B populates summaryMetrics.
                for item in run['history']:
                    item = json.loads(item) if isinstance(item, str) else item
                    for key in ('epoch', 'global_step', 'train_loss', 'val_loss', 'lr'):
                        if key in item:
                            summary[key] = item[key]
                row['wandb_state'] = run['state']
                row['online_metrics'] = {k:summary.get(k) for k in ('epoch','global_step','train_loss','val_loss','lr')}
                row['online_verified'] = run['state'] in ('running','finished') and bool(run['history']) and all(math.isfinite(float(summary.get(k,'nan'))) for k in ('train_loss','val_loss'))
        except Exception as error:
            row['pending'] = type(error).__name__
    allowed = paired.PER_RUN | {'tasks.dataset.train_episode_indices'}
    result['identical_hyperparameters'] = False
    if len(configs) == 3:
        base = configs['train060']
        diffs = {v:[d for d in paired.differences(base,c) if d not in allowed] for v,c in configs.items()}
        result['hyperparameter_differences'] = diffs
        result['identical_hyperparameters'] = not any(diffs.values())
        result['identical_validation'] = all(s['validation'] == expected['validation_indices'] for s in splits.values())
        result['nested_training'] = set(splits['train060']['train']) < set(splits['train100']['train']) < set(splits['train127']['train'])
    result['identical_environments'] = len(environments) == 3 and len(set(environments.values())) == 1
    result['successful_launch'] = (len(result['runs']) == 3 and result['identical_hyperparameters'] and result.get('identical_validation') and result.get('nested_training') and result['identical_environments'] and all(
        all(r.get(k) for k in ('smoke_verified','reload_verified','subset_test_passed','main_backbone_verified','checkpoint_verified','main_checkpoint_reload_verified','independent_watchdog_verified','online_verified')) and all(r.get('checks',{'pending':False}).values()) for r in result['runs'].values()))
    paired.save(local / 'verification.json',result)
    client.upload_file(str(local / 'verification.json'), paired.VOLUME_ID, f'experiments/{args.campaign}/verification.json')
    print(json.dumps(result,indent=2),flush=True)
    return 0 if result['successful_launch'] else 1


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['stage','launch','verify'])
    parser.add_argument('--campaign',required=True)
    parser.add_argument('--dataset')
    args=parser.parse_args()
    assert paired.NAME.fullmatch(args.campaign)
    if args.command == 'stage':
        args.delete_old_archive=args.delete_first_campaign_scratch=False
        paired.stage(args)
        client=paired.s3(paired.keys(),paired.DC)
        bootstrap=paired.ROOT / 'scripts/runpod/dagger_scaling_bootstrap.py'
        key=f'experiments/{args.campaign}/staging/bootstrap.py'
        client.upload_file(str(bootstrap),paired.VOLUME_ID,key)
        assert client.get_object(Bucket=paired.VOLUME_ID,Key=key)['Body'].read() == bootstrap.read_bytes()
    elif args.command == 'launch':
        paired.launch(args)
    else:
        return verify(args)


if __name__ == '__main__':
    sys.exit(main())
