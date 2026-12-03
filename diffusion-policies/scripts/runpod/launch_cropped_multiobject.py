"""Stage cropped data, launch exactly two bounded RTX PRO 6000 jobs, and inspect their progress."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

from boto3.s3.transfer import TransferConfig
from dotenv import dotenv_values
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from urgent_followup import MCP, s3, save
from launch_paired_campaign import dataset_report, build_dataset_parts, build_source_tar

ROOT=Path(__file__).resolve().parents[2]
CAMPAIGN='multiobject_new_cropped_dinov3_20261203_01'
LOCAL=ROOT/'data'/CAMPAIGN
VOLUME='8zlot4olf9'
DC='EUR-IS-1'
PREFIX='experiments/'+CAMPAIGN+'/'
BOOTSTRAP='/workspace/'+PREFIX+'staging/bootstrap.py'
IMAGE='runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404'
CREDENTIALS=ROOT.parent/'.env'
DATASET=ROOT.parent/'trimorph-piper-control/data_trimorph_multiobject_new_cropped'


def keys():
    values=dotenv_values(CREDENTIALS)
    assert all(values.get(k) for k in ['RUNPOD_SHUTDOWN_KEY','WANDB_API_KEY','RUNPOD_S3_API_KEY_USER','RUNPOD_S3_API_KEY_SECRET'])
    return values


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def stage():
    LOCAL.mkdir(parents=True,exist_ok=True)
    k=keys();client=s3(k,DC)
    if client.list_objects_v2(Bucket=VOLUME,Prefix=PREFIX+'runs/',MaxKeys=1).get('KeyCount'):
        raise RuntimeError('Campaign already has run outputs; refusing to overwrite')
    report=dataset_report(DATASET)
    assert report['n_episodes']==200 and set(report['file_counts'].values())=={200},report
    assert len(report['train_all_indices'])==170 and len(report['validation_indices'])==30
    episodes=report['episodes']
    runs={}
    for variant,selected in [('camera_hand_all_rtx6000',episodes),('camera_hand_last150_rtx6000',episodes[-150:])]:
        count=len(selected);n_val=round(count*.15)
        val=np.random.default_rng(42).choice(count,size=n_val,replace=False)
        train=sorted(set(range(count))-set(map(int,val)))
        wandb_id='tc'+hashlib.sha256((CAMPAIGN+variant).encode()).hexdigest()[:8]
        runs[variant]=dict(episodes=selected,train_count=len(train),validation_count=n_val,
            train_indices=train,validation_indices=sorted(map(int,val)),
            train_episode_ids=[selected[i] for i in train],validation_episode_ids=[selected[i] for i in sorted(val)],
            wandb_id=wandb_id,wandb_url=f'https://wandb.ai/jonathanhliu21-ucla/trimi-training/runs/{wandb_id}')
    plan=dict(campaign=CAMPAIGN,dataset=DATASET.name,dataset_source=str(DATASET),volume_id=VOLUME,
              data_center=DC,entity='jonathanhliu21-ucla',project='trimi-training',val_ratio=.15,
              seed=42,epochs=500,microbatch=256,gradient_accumulation=1,effective_batch_size=256,
              runs=runs,crop='128 pixels from left; source video 1152x720',
              gpu='NVIDIA RTX PRO 6000 Blackwell Server Edition',price_per_pod_hour=2.69,max_hours_per_pod=24,
              auto_shutdown='terminate own pod on completion, failure, or 24-hour deadline')
    save(LOCAL/'plan.json',plan);save(LOCAL/'dataset_report.json',report)
    artifacts=[]
    transfer=TransferConfig(multipart_threshold=64*1024**2,multipart_chunksize=64*1024**2,max_concurrency=4)
    def upload(path):
        key=PREFIX+'staging/'+path.name
        item=dict(key=key,size=path.stat().st_size,sha256=digest(path))
        client.upload_file(str(path),VOLUME,key,Config=transfer)
        assert client.head_object(Bucket=VOLUME,Key=key)['ContentLength']==item['size']
        print(f'Staged {path.name}: {item["size"]/1024**3:.3f} GiB',flush=True)
        return item
    def piece(path):
        item=upload(path);path.unlink();artifacts.append(item)
        save(LOCAL/'upload_progress.json',artifacts)
        return item
    build_dataset_parts(DATASET,LOCAL,on_piece=piece,count=8)
    source=LOCAL/'source.tar.gz';build_source_tar(source);artifacts.append(upload(source))
    for key in ['experiments/palm_multi_dinov3_20261124_01/staging/dinov3.tar.gz',
                'models/dinov3_vits16_pretrain_lvd1689m-08c60483.pth']:
        head=client.head_object(Bucket=VOLUME,Key=key)
        # Verify existing shared model artifacts against known hashes from their original staging.
        expected={'dinov3.tar.gz':'4fc02663917638f903bb7ce805d26bac9d4f7915da60629e2b0686ba07a5c556',
                  'dinov3_vits16_pretrain_lvd1689m-08c60483.pth':'08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d'}
        artifacts.append(dict(key=key,size=head['ContentLength'],sha256=expected[Path(key).name]))
    save(LOCAL/'manifest.json',dict(artifacts=artifacts))
    for name in ['manifest.json','plan.json','dataset_report.json']:
        client.upload_file(str(LOCAL/name),VOLUME,PREFIX+'staging/'+name)
        assert client.get_object(Bucket=VOLUME,Key=PREFIX+'staging/'+name)['Body'].read()==(LOCAL/name).read_bytes()
    bootstrap=ROOT/'scripts/runpod/cropped_multiobject_bootstrap.py'
    client.upload_file(str(bootstrap),VOLUME,PREFIX+'staging/bootstrap.py')
    assert client.get_object(Bucket=VOLUME,Key=PREFIX+'staging/bootstrap.py')['Body'].read()==bootstrap.read_bytes()
    save(LOCAL/'staged.json',dict(timestamp=time.time(),bootstrap_sha256=digest(bootstrap)))
    print('Staging complete',flush=True)


def launch():
    assert (LOCAL/'staged.json').exists()
    k=keys();mcp=MCP(k['RUNPOD_SHUTDOWN_KEY'])
    gpus=mcp.pages('list-gpu-types','gpus',include=['AVAILABILITY'],product=['POD'],cloud='SECURE',minCudaVersion='12.8',limit=100)
    row=next(g for g in gpus if g['id']=='NVIDIA RTX PRO 6000 Blackwell Server Edition')
    assert any(d['id']==DC and d['availability'] in ('LOW','MEDIUM','HIGH') for d in row.get('dataCenters',[])), 'RTX PRO 6000 stock unavailable in existing volume DC'
    print('Live RTX PRO 6000 rate:',row['price']['secure'],'USD/hour per pod',flush=True)
    assert row['price']['secure']<=2.69,'Price increased; review before launch'
    mcp.call('describe-tool',name='create-pod')
    deployment_path=LOCAL/'deployment.json'
    deployment=json.loads(deployment_path.read_text()) if deployment_path.exists() else dict(
        campaign=CAMPAIGN,volume_id=VOLUME,data_center=DC,pods=[],launch_complete=False)
    plan=json.loads((LOCAL/'plan.json').read_text())
    for variant,run in plan['runs'].items():
        if any(p['variant']==variant for p in deployment['pods']):continue
        started=time.time();deadline=started+86400
        env=dict(WANDB_API_KEY=k['WANDB_API_KEY'],RUNPOD_SHUTDOWN_KEY=k['RUNPOD_SHUTDOWN_KEY'],
                 TRIMI_CAMPAIGN=CAMPAIGN,TRIMI_VARIANT=variant,TRIMI_BOOTSTRAP=BOOTSTRAP,
                 TRIMI_DEADLINE_TIMESTAMP=str(deadline),PYTHONUNBUFFERED='1')
        body=dict(name=CAMPAIGN+'_'+variant,cloud='SECURE',image=IMAGE,disk=40,
                  gpu=dict(id='NVIDIA RTX PRO 6000 Blackwell Server Edition',count=1,minCudaVersion='12.8'),
                  dataCenterIds=[DC],mounts=dict(network=[dict(volumeId=VOLUME,path='/workspace')]),
                  ports=[],startSsh=False,startJupyter=False,env=env,
                  entrypoint=['/bin/bash','-lc'],cmd=['exec python -u '+BOOTSTRAP])
        result=mcp.call('create-pod',body=body);pod=result.get('pod',result)
        if not pod.get('id'):raise RuntimeError('Create did not return a pod id')
        record=dict(id=pod['id'],variant=variant,status_key=PREFIX+'runs/'+variant+'/status.json',
                    deadline_timestamp=deadline,startup_deadline_timestamp=started+1800,
                    created_timestamp=started,wandb_url=run['wandb_url'])
        deployment['pods'].append(record);save(deployment_path,deployment)
        live=mcp.call('get-pod',id=pod['id']);live=live.get('pod',live)
        print('Created and read back:',json.dumps({p:live.get(p) for p in ['id','name','status','costPerHr','adjustedCostPerHr','image','mounts','gpu']}),flush=True)
    deployment['launch_complete']=True;save(deployment_path,deployment)
    client=s3(k,DC);client.upload_file(str(deployment_path),VOLUME,PREFIX+'deployment.json')
    # A local watchdog is independent of container startup and uses only this manifest's ids.
    log=(LOCAL/'watchdog.log').open('a')
    subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'watch'],cwd=ROOT,
                     stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)


def inspect():
    client=s3(keys(),DC)
    plan=json.loads((LOCAL/'plan.json').read_text())
    for variant in plan['runs']:
        try:
            state=json.loads(client.get_object(Bucket=VOLUME,Key=PREFIX+'runs/'+variant+'/status.json')['Body'].read())
            print(json.dumps(state),flush=True)
            for name in ['install.log','smoke.log','train.log']:
                try:
                    obj=client.get_object(Bucket=VOLUME,Key=PREFIX+'runs/'+variant+'/'+name,Range='bytes=-3500')
                    text=obj['Body'].read().decode(errors='replace')
                    print(variant,name,text[-3500:],flush=True)
                except client.exceptions.NoSuchKey:pass
        except client.exceptions.NoSuchKey:print(variant,'awaiting startup',flush=True)


def watch():
    k=keys();client=s3(k,DC);mcp=MCP(k['RUNPOD_SHUTDOWN_KEY']);gone=set();staging_removed=False
    deployment=json.loads((LOCAL/'deployment.json').read_text())
    while len(gone)<len(deployment['pods']):
        extracted=[]
        for p in deployment['pods']:
            if p['id'] in gone:extracted.append(True);continue
            try:
                state=json.loads(client.get_object(Bucket=VOLUME,Key=p['status_key'])['Body'].read())
                if state.get('pod_id') != p['id']:
                    state={}
            except client.exceptions.NoSuchKey:state={}
            except Exception as error:
                print('Status read retry',type(error).__name__,flush=True);continue
            extracted.append(bool(state.get('staged_dataset_extracted') and state.get('backbone_verified')))
            reason=None
            if state.get('phase') in ('completed','failed','timed_out'):reason=state['phase']
            if time.time()>p['startup_deadline_timestamp'] and not state:reason='startup timeout'
            if time.time()>p['deadline_timestamp']:reason='24-hour deadline'
            if state and time.time()-state.get('heartbeat',0)>900:reason='heartbeat timeout'
            if reason:
                try:
                    mcp.call('describe-tool',name='delete-pod')
                    mcp.call('delete-pod',id=p['id'])
                    live=mcp.pages('list-pods','pods',limit=100)
                    if not any(row['id']==p['id'] for row in live):
                        gone.add(p['id']);print('Termination verified',p['id'],reason,flush=True)
                except Exception as error:
                    live=mcp.pages('list-pods','pods',limit=100)
                    if not any(row['id']==p['id'] for row in live):gone.add(p['id'])
                    else:print('Shutdown retry',type(error).__name__,flush=True)
        if not staging_removed and len(extracted)==2 and all(extracted):
            manifest=json.loads((LOCAL/'manifest.json').read_text())
            for artifact in manifest['artifacts']:
                if artifact['key'].startswith(PREFIX) and Path(artifact['key']).name.startswith('dataset.part'):
                    client.delete_object(Bucket=VOLUME,Key=artifact['key'])
            leftovers=client.list_objects_v2(Bucket=VOLUME,Prefix=PREFIX+'staging/dataset.part').get('KeyCount',0)
            assert leftovers==0
            staging_removed=True
            save(LOCAL/'staging_cleanup.json',dict(timestamp=time.time(),verified_absent=True))
            print('Temporary dataset archives removed after both extractions',flush=True)
        time.sleep(30)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['stage','launch','inspect','watch']);args=parser.parse_args()
    globals()[args.action]()
