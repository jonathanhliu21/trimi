#HOMING
python -m midas_hand_api --config ../trimorph-piper-control/config/xl330_test_config.yaml \
  --port /dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTBEO3G5-if00-port0 --home

#COLLECT_DATA
  .venv/bin/python data_collection/collect_hand_only.py --arm-mode gravity-comp   --hand-config config/xl330_test_config.yaml --hand-port $P   --dataset-root data_trimorph_multiobject_new


#REPLAY
.venv/bin/python data_collection/replay_episode.py 2 \
  --dataset-root /home/grasswonder/Jonathan/trimi/trimorph-piper-control/data_trimorph_multiobject_new2 --read-piper-raw \
  --hand-config config/xl330_test_config.yaml --hand-port $P \
  --arm-control joint --playback-speed 0.75


#DAGGER
   bash inference/executor/run_kinesthetic.sh --predictor 192.168.20.39   --rtc  --rtc-horizon 12 --rtc-max-guidance 20 --start-home  home_multiobject_new   --hand-config config/xl330_test_config.yaml   --hand-port /dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTBEO3G5-if00-port0   --dagger data_dagger_multiobject_new1

#POLICY EXECUTOR
   .venv/bin/python inference/executor/executor.py --predictor 192.168.20.39 --start-home home_multiobject_new --hand-config config/xl330_test_config.yaml --hand-port /dev/ttyUSB0 --rtc --rtc-horizon 12 --rtc-max-guidance 20 --show --j5-cross-zero --arm-control joint 



/runpod:runpod-mcp
No specific task came with the skill, so I'll check that the Runpod MCP connection works and see what's on the account.

Plugin Runpod Runpod [list-pods]
OUT
{
"pods": [
{
"actions": [
"stop",
"restart",
"terminate"
],
"args": "{"cmd":["/workspace/experiments/multiobject10_dinov3_20261130_02/staging/bootstrap.py"],"entrypoint":["python3","-u"]}",
"cloud": "SECURE",
"cmd": [
"/workspace/experiments/multiobject10_dinov3_20261130_02/staging/bootstrap.py"
],
"cost": 2.69,
"createdAt": "2026-12-01T08:32:03.202Z",
"cudaVersion": "13.2",
"dataCenterId": "EUR-IS-1",
"disk": 80,
"entrypoint": [
"python3",
"-u"
],
"env": {
"MAX_RUNTIME_SECONDS": "86400",
"RUNPOD_SHUTDOWN_KEY": "[redacted]",
"TRIMI_BOOTSTRAP": "/workspace/experiments/multiobject10_dinov3_20261130_02/staging/bootstrap.py",
"TRIMI_CAMPAIGN": "multiobject10_dinov3_20261130_02",
"TRIMI_CHECKPOINT_TOPK": "0",
"TRIMI_DATASET_NAME": "data_trimorph_multiobject10",
"TRIMI_DEADLINE_TIMESTAMP": "1796200322.789686",
"TRIMI_EXPECTED_GPU_FAMILY": "RTX PRO 6000",
"TRIMI_KEEP_SMOKE_CHECKPOINTS": "0",
"TRIMI_MAX_TRAIN_EPISODES": "null",
"TRIMI_MIN_FREE_GIB": "3.0",
"TRIMI_MIN_GPU_MEMORY_GIB": "90",
"TRIMI_OBSERVATION_MODE": "camera_hand",
"TRIMI_RUNTIME_FROM_START": "1",
"TRIMI_VARIANT": "camera_hand",
"TRIMI_WANDB_RUN_ID": "tb6d6d940",
"WANDB_API_KEY": "[redacted]"
},
"globalNetworking": {
"enabled": false
},
"gpu": {
"count": 1,
"id": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
"memory": 188,
"vcpuCount": 28
},
"id": "g3ax8ix5b8g3bq",
"image": "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
"locked": false,
"mounts": {
"network": [
{
"path": "/workspace",
"volumeId": "8zlot4olf9"
}
]
},
"name": "multiobject10_dinov3_20261130_02_camera_hand",
"ports": [],
"registry": null,
"runtime": null,
"ssh": {
"direct": null,
"proxy": {
"command": "ssh g3ax8ix5b8g3bq-64411edb@ssh.runpod.io",
"host": "ssh.runpod.io",
"port": 22,
"username": "g3ax8ix5b8g3bq-64411edb"
}
},
"startedAt": "2026-12-01T08:32:03.181Z",
"status": "RUNNING",
"tags": [],
"template": null
}
],
"pagination": {
"returned": 1,
"hasNextPage": false,
"nextCursor": null
}
}

Plugin Runpod Runpod [list-endpoints]
OUT
{
"endpoints": [],
"pagination": {
"returned": 0,
"hasNextPage": false,
"nextCursor": null
}
}

Plugin Runpod Runpod [list-network-volumes]
OUT
{
"networkVolumes": [
{
"dataCenter": "EUR-IS-1",
"id": "8zlot4olf9",
"name": "trimi-m3-dinov3-training",
"size": 50,
"tags": [],
"type": "STANDARD"
}
],
"pagination": {
"returned": 1,
"hasNextPage": false,
"nextCursor": null
}
}

Plugin Runpod Runpod [get-balance]
OUT
{
"balanceAmount": 255.2842517465,
"billingMode": "PREPAID"
}

I tested the Runpod MCP connection by reading your pods, endpoints, network volumes and balance, and it works. One training pod is running and billing:

Resource	Name	ID	Details
Pod	multiobject10_dinov3_20261130_02_camera_hand	g3ax8ix5b8g3bq	RUNNING since 2026-12-01 08:32 UTC. 1× RTX PRO 6000 Blackwell Server Edition, Secure Cloud, EUR-IS-1, $2.69/hr. It runs your bootstrap for campaign multiobject10_dinov3_20261130_02, variant camera_hand, and logs to W&B run tb6d6d940.
Network volume	trimi-m3-dinov3-training	8zlot4olf9	50 GB STANDARD in EUR-IS-1, mounted on the pod at /workspace
Serverless endpoints	—	—	None
Balance: $255.28, prepaid.
Cost of this run: the pod has MAX_RUNTIME_SECONDS=86400, so it should shut itself down after at most 24 hours. That caps it at about $64.56. At $2.69/hr, the balance would last about 95 hours of this pod alone.
SSH: ssh g3ax8ix5b8g3bq-64411edb@ssh.runpod.io
Security: the pod's environment holds RUNPOD_SHUTDOWN_KEY as plain text. Anyone who can list pods on this account can read it, so it should have the smallest permissions that still let it stop the pod.
Disk space: your notes say this volume is nearly full. I didn't check that here, because these tools can't see disk usage inside a volume. You'd need to SSH in and run df -h /workspace.
I can check on the pod again, read its logs, or stop it.

Start two Runpod training runs using diffusion-policies/shortcut_policy/config/train_unet_image_trimi_hand_cond_dinov3_shortcut_policy.yaml and the trimi_image_hand_cond task: conditioned on both camera_0 and the 13-joint hand_pose_abs. Use the dataset at /home/grasswonder/Jonathan/trimi/trimorph-piper-control/data_trimorph_multiobject_new; if no path is supplied, abort and prompt user for dataset. Fully fine-tune DINOv3 alongside the shortcut-policy U-Net, keeping identical hyperparameters and train/validation splits across both runs. Use one full RTX PRO 6000 GPU per pod and attach the existing trimi-m3-dinov3-training network volume. Read credentials from .env without exposing them, and enable online W&B logging under the trimi-training project with distinct run names. Save checkpoints, resolved configs, logs, and completion status in separate, uniquely named directories on the network volume. Verify both observation configurations, DINOv3 gradient updates, checkpoint saving/reloading, and online metrics before reporting successful launch. Automatically terminate each pod on completion or failure, with an independent watchdog and a 24-hour cutoff, while preserving the volume and checkpoints. Report both pod IDs, W&B links, checkpoint paths, and hourly cost.

One training should use all 201 episodes
Another training should use recent 150 episodes (56-201)