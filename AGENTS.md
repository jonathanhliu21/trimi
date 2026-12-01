# Trimorph hand configuration

- The unified standard hand configuration is
  `trimorph-piper-control/config/xl330_test_config.yaml`. Use it for hand setup,
  data collection, replay, executor inference, and homing unless the user
  explicitly requests another configuration.
- Every homing run updates
  `trimorph-piper-control/config/xl330_test_config.homing.yaml`. This is the
  current calibration source, referenced by `home_offsets_file` in the standard
  configuration. Homing results belong in this sidecar; preserve the standard
  configuration's shared settings and homing sequence.
- Load the standard configuration through the hand API's sidecar-aware loader.
  Do not treat its inline fallback `home_offsets` as the latest calibration or
  hardcode offsets copied from a previous homing run.
- For historical data and executor comparisons, use each recording's saved
  calibration metadata. Do not assume the current homing offsets applied to
  earlier recordings.
