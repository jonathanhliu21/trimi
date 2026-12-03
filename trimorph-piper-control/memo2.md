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