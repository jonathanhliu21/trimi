python -m midas_hand_api --config ../trimorph-piper-control/config/xl330_test_config.yaml \
  --port /dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTBEO3G5-if00-port0 --home

  .venv/bin/python data_collection/collect_hand_only.py --arm-mode gravity-comp   --hand-config config/xl330_test_config.yaml --hand-port $P   --dataset-root data_trimorph_multiobject_new