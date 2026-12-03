"""Train one cropped multiobject policy; checkpoints persist, compute self-terminates."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request

CAMPAIGN = os.environ['TRIMI_CAMPAIGN']
VARIANT = os.environ['TRIMI_VARIANT']
BASE = Path('/workspace/experiments') / CAMPAIGN
RUN = BASE / 'runs' / VARIANT
LOCAL = Path('/tmp/cropped-training')
STATE = {}
LOCK = threading.Lock()


def terminate():
    """MCP mutation targets only the pod that runs this script."""
    headers = {'Authorization': 'Bearer ' + os.environ['RUNPOD_SHUTDOWN_KEY'],
               'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream'}
    def rpc(method, params):
        request = urllib.request.Request('https://mcp.runpod.io/', data=json.dumps({
            'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params}).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=45) as response:
            session = response.headers.get('Mcp-Session-Id')
            if session: headers['Mcp-Session-Id'] = session
            body = response.read().decode()
        lines = [line[6:] for line in body.splitlines() if line.startswith('data: ')]
        result = json.loads(lines[-1] if lines else body)
        if result.get('error'): raise RuntimeError('MCP request rejected')
        return result['result']
    while True:
        try:
            rpc('initialize', {'protocolVersion': '2024-11-05', 'capabilities': {},
                               'clientInfo': {'name': 'trimi-training-shutdown', 'version': '1'}})
            result = rpc('tools/call', {'name': 'delete-pod', 'arguments': {'id': os.environ['RUNPOD_POD_ID']}})
            if result.get('isError'): raise RuntimeError('Pod shutdown rejected')
            print('Pod termination accepted', flush=True)
            return
        except Exception as error:
            print('Shutdown retry:', type(error).__name__, flush=True)
            time.sleep(20)


def status(phase=None, **fields):
    with LOCK:
        if phase: STATE['phase'] = phase
        STATE.update(fields, heartbeat=time.time(), pod_id=os.environ['RUNPOD_POD_ID'], variant=VARIANT)
        RUN.mkdir(parents=True, exist_ok=True)
        temporary = RUN / 'status.json.tmp'
        with temporary.open('w') as stream:
            json.dump(STATE, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(RUN / 'status.json')


def heartbeat():
    while True:
        time.sleep(30)
        status()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def command(argv, log, timeout, cwd=None):
    with (RUN / log).open('w') as stream:
        process = subprocess.Popen(argv, cwd=cwd or LOCAL / 'code', stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            result = process.wait(timeout=timeout)
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try: process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    if result: raise RuntimeError(f'{log} exited with status {result}')


def main():
    import shutil
    if not os.path.ismount('/workspace'): raise RuntimeError('Persistent volume is not mounted')
    RUN.mkdir(parents=True, exist_ok=True)
    log = (RUN / 'bootstrap.log').open('a', buffering=1)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    started = time.time()
    disk = os.statvfs('/workspace')
    free_gib = disk.f_bavail * disk.f_frsize / 1024**3
    print(f'Checkpoint volume free space: {free_gib:.2f} GiB', flush=True)
    status('verifying', started_timestamp=started, free_checkpoint_space_gib=free_gib)
    if free_gib < 4:
        raise RuntimeError('Less than 4 GiB free for checkpoints; clear obsolete staging data')
    threading.Thread(target=heartbeat, daemon=True).start()
    watchdog = """
import os,time,runpy
cutoff=float(os.environ['TRIMI_DEADLINE_TIMESTAMP'])
while time.time()<cutoff: time.sleep(min(20,cutoff-time.time()))
m=runpy.run_path(os.environ['TRIMI_BOOTSTRAP'])
m['status']('timed_out',error='24-hour cost ceiling reached')
os.sync()
m['terminate']()
"""
    subprocess.Popen([sys.executable, '-u', '-c', watchdog], start_new_session=True,
                     stdin=subprocess.DEVNULL)
    manifest = json.loads((BASE / 'staging/manifest.json').read_text())
    for artifact in manifest['artifacts']:
        path = Path('/workspace') / artifact['key']
        if path.stat().st_size != artifact['size'] or digest(path) != artifact['sha256']:
            raise RuntimeError('Checksum mismatch: ' + artifact['key'])
    status('extracting')
    for artifact in manifest['artifacts']:
        name = Path(artifact['key']).name
        if name.startswith('dataset.part'): destination = LOCAL / 'datasets'
        elif name == 'source.tar.gz': destination = LOCAL / 'code'
        elif name == 'dinov3.tar.gz': destination = LOCAL
        else: continue
        destination.mkdir(parents=True, exist_ok=True)
        with tarfile.open(Path('/workspace') / artifact['key']) as archive:
            archive.extractall(destination, filter='data')
    # The subset has its own root, so both observations and normalization see only selected data.
    plan = json.loads((BASE / 'staging/plan.json').read_text())
    selection = plan['runs'][VARIANT]
    full = LOCAL / 'datasets' / plan['dataset']
    selected = LOCAL / 'datasets' / VARIANT
    for directory, extension in [('camera/mp4_files', '.mp4'), ('processed_encoder_t', '.npy'),
                                 ('absolute_action_t', '.npy'), ('syncs', '.npz')]:
        (selected / directory).mkdir(parents=True, exist_ok=True)
        for episode in selection['episodes']:
            os.link(full / directory / (episode + extension), selected / directory / (episode + extension))
    status('installing', staged_dataset_extracted=True, selected_episodes=selection['episodes'])
    os.environ.update(PYTHONUNBUFFERED='1', WANDB_ENTITY=plan['entity'], WANDB_INIT_TIMEOUT='120',
                      WANDB_DIR=str(RUN), WANDB_CONSOLE='off', WANDB_CACHE_DIR='/tmp/wandb-cache',
                      MPLCONFIGDIR='/tmp/matplotlib', TORCH_HOME='/tmp/torch-cache',
                      OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    environment = Path('/opt/trimi-venv')
    subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(environment)], check=True)
    python = str(environment / 'bin/python')
    # Keep the template's matching torch/torchvision/CUDA builds.
    constraints = LOCAL / 'torch-constraints.txt'
    import importlib.metadata
    constraints.write_text('\n'.join(f'{p}=={importlib.metadata.version(p)}' for p in ['torch', 'torchvision'])+'\n')
    command([python, '-m', 'pip', 'install', '--no-cache-dir', '-c', str(constraints),
             '-r', 'requirements-dinov3.txt'], 'install.log', 1800)
    # TF32 accelerates the RTX PRO 6000 while retaining float32 parameters and optimizer state.
    wrapper = LOCAL / 'code' / 'run_training.py'
    wrapper.write_text("import runpy,torch,sys\n"
                       "torch.set_num_threads(4)\n"
                       "import cv2\n"
                       "cv2.setNumThreads(1)\n"
                       "torch.set_float32_matmul_precision('high')\n"
                       "torch.backends.cudnn.allow_tf32=True\n"
                       "from pathlib import Path\n"
                       "runpy.run_path(str(Path('shortcut_policy/unet_shortcut/train_unet_image_shortcut_policy.py').resolve()),run_name='__main__')\n")
    gpu_code = "import torch,json; assert torch.cuda.is_available(); p=torch.cuda.get_device_properties(0); assert 'RTX PRO 6000 Blackwell Server Edition' in p.name and p.total_memory > 90*1024**3; print(json.dumps(dict(name=p.name,memory=p.total_memory,torch=torch.__version__,cuda=torch.version.cuda)))"
    command([python, '-c', gpu_code], 'gpu.json', 120)
    common = [python, '-u', 'run_training.py',
              '--config-name=train_unet_image_trimi_hand_cond_dinov3_shortcut_policy',
              'tasks.dataset.dataset_path=' + str(selected),
              'tasks.dataset.val_ratio=' + str(plan['val_ratio']),
              '++tasks.shape_meta.obs.hand_pose_abs={shape:[13],type:low_dim}',
              '++tasks.dataset.fast_loader=true',
              'policy.obs_encoder.vision_backbone.weights=/workspace/models/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
              'policy.obs_encoder.vision_backbone.repo=' + str(LOCAL / 'dinov3'),
              'policy.obs_encoder.vision_backbone.source=local',
              'policy.obs_encoder.vision_backbone.trainable=true', 'training.freeze_encoder=false',
              '+training.verify_backbone_gradients=true', '+training.verify_experiment=true',
              'dataloader.batch_size=256', 'training.gradient_accumulate_every=1',
              'dataloader.num_workers=8', 'dataloader.persistent_workers=true',
              '+dataloader.prefetch_factor=1', 'val_dataloader.batch_size=256',
              'val_dataloader.num_workers=4', 'val_dataloader.persistent_workers=true',
              'training.num_epochs=500', 'training.checkpoint_every=25',
              'checkpoint.topk.k=1', 'checkpoint.topk.monitor_key=val_loss',
              "checkpoint.topk.format_str='epoch_{epoch:04d}.ckpt'",
              'logging.project=trimi-training', 'logging.group=' + CAMPAIGN,
              'logging.tags=[cropped,left10percent,dinov3,unfrozen,camera_hand,' + VARIANT + ']']
    (RUN / 'run_metadata.json').write_text(json.dumps(dict(plan=selection, command=common,
        effective_batch_size=256, epochs=500, precision='float32 with TF32 matmuls',
        checkpoint_directory=str(RUN/'checkpoints'),wandb_url=selection['wandb_url']),indent=2)+'\n')
    status('smoke_test')
    command(common + ['hydra.run.dir=' + str(RUN / 'smoke'), 'training.num_epochs=1',
                      'training.max_train_steps=8', 'training.max_val_steps=1',
                      'logging.mode=disabled'], 'smoke.log', 2400)
    if 'BACKBONE_VERIFIED' not in (RUN / 'smoke.log').read_text():
        raise RuntimeError('DINOv3 gradient/update verification did not pass')
    split = json.loads((RUN/'smoke/split_verification.json').read_text())
    assert split['episodes'] == len(selection['episodes']), split
    assert len(split['train']) == selection['train_count'], split
    assert len(split['validation']) == selection['validation_count'], split
    assert split['train'] == selection['train_indices'], split
    assert split['validation'] == selection['validation_indices'], split
    assert set(split['observations']) == {'camera_0','hand_pose_abs'}, split
    assert split['observations']['hand_pose_abs'][-1] == 13
    reload_code = """
import torch,dill
from shortcut_policy.unet_shortcut.train_unet_image_shortcut_policy import TrainDiffusionUnetImageWorkspace
p=torch.load(CHECKPOINT,map_location='cpu',pickle_module=dill,weights_only=False)
p['cfg'].policy.obs_encoder.vision_backbone.pretrained=False
w=TrainDiffusionUnetImageWorkspace(p['cfg'],output_dir='/tmp/reload-check')
w.load_payload(p)
for name,value in p['state_dicts']['model'].items(): assert torch.equal(w.model.state_dict()[name].cpu(),value),name
print('Checkpoint model, EMA, and optimizer reload verified')
""".replace('CHECKPOINT',repr(str(RUN/'smoke/checkpoints/latest.ckpt')))
    command([python,'-c',reload_code], 'reload.log', 300)
    shutil.rmtree(RUN/'smoke/checkpoints')
    status('training',backbone_verified=True,checkpoint_reload_verified=True,observations_verified=True,
           train_episode_count=len(split['train']),validation_episode_count=len(split['validation']))
    remaining=max(1,int(float(os.environ['TRIMI_DEADLINE_TIMESTAMP'])-time.time()-120))
    command(common + ['hydra.run.dir='+str(RUN),'logging.mode=online',
                      'logging.name='+CAMPAIGN+'_'+VARIANT,'logging.id='+selection['wandb_id']],
            'train.log',remaining)
    checkpoint=RUN/'checkpoints/latest.ckpt'
    checksum=digest(checkpoint)
    (RUN/'checkpoint.sha256').write_text(checksum+'  checkpoints/latest.ckpt\n')
    status('completed',checkpoint=str(checkpoint),sha256=checksum)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        print('Training failed:',type(error).__name__,str(error),flush=True)
        try: status('failed',error_type=type(error).__name__,error=str(error))
        except Exception: pass
    finally:
        os.sync()
        terminate()
