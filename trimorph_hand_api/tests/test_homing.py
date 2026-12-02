import pathlib

import numpy as np
import pytest
import yaml

from midas_hand_api import homing
from midas_hand_api.actuators import control_table as ct
from midas_hand_api.config import HandConfig
from midas_hand_api.hand import MidasHand


class RecordingClient:
    def __init__(self, config: HandConfig) -> None:
        self.cur_scale = config.current_unit_ma
        self.vel_scale = config.velocity_scale
        self.writes = []
        self.torque_commands = []

    def sync_write(self, motor_ids, values, address, size) -> None:
        self.writes.append((list(motor_ids), list(values), address, size))

    def set_torque_enabled(self, motor_ids, enabled, **kwargs) -> None:
        self.torque_commands.append((list(motor_ids), enabled, kwargs))


@pytest.mark.parametrize(
    "config",
    [
        HandConfig(),
        HandConfig.xl330_m077(
            thumb_homing_table=HandConfig().thumb_homing_table,
            finger_homing_table=HandConfig().finger_homing_table,
        ),
    ],
    ids=["xm335", "xl330"],
)
def test_finger_homing_keeps_existing_sequence(
    config: HandConfig, monkeypatch
) -> None:
    observed_steps = []

    def record_entries(hand, table, label, offsets, **kwargs):
        observed_steps.append(label)
        return offsets, []

    monkeypatch.setattr(homing, "_home_entries", record_entries)
    monkeypatch.setattr(
        homing,
        "_finish_homing",
        lambda hand, *args, **kwargs: hand.config,
    )
    monkeypatch.setattr(
        homing,
        "_set_middle_mcp_flex_for_abduction",
        lambda *args: None,
    )

    homing.home_fingers(MidasHand(config, autoconnect=False), save=False)

    assert observed_steps == [
        "index finger",
        "middle finger",
        "middle finger abduction",
        "ring finger",
    ]


def test_xl330_without_homing_table_is_a_safe_noop() -> None:
    hand = MidasHand(HandConfig.xl330_m077(), autoconnect=False)

    result = homing.home_fingers(hand, save=False)

    assert result == hand.config


def test_home_hand_filters_selected_joints_and_preserves_other_offsets(
    monkeypatch,
) -> None:
    original_offsets = tuple(float(index) for index in range(13))
    hand = MidasHand(
        HandConfig(home_offsets=original_offsets), autoconnect=False
    )
    homed_names = []

    def record_entries(hand, table, label, offsets, **kwargs):
        indices = []
        for motor_id, joint_name, _, _ in table:
            motor_idx = hand.motor_ids.index(motor_id)
            offsets[motor_idx] = 100.0 + motor_id
            indices.append(motor_idx)
            homed_names.append(joint_name)
        return offsets, indices

    monkeypatch.setattr(homing, "_home_entries", record_entries)
    monkeypatch.setattr(homing, "_move_homed_motors_to_zero", lambda *args: None)
    monkeypatch.setattr(homing.time, "sleep", lambda *_: None)

    result = homing.home_hand(
        hand,
        save=False,
        joints=[1, 4, 11],
    )

    assert homed_names == ["Thumb MCP", "Index PIP", "Ring MCP flex"]
    assert result.home_offsets[1] == 101.0
    assert result.home_offsets[4] == 104.0
    assert result.home_offsets[11] == 111.0
    assert result.home_offsets[0] == original_offsets[0]
    assert result.home_offsets[9] == original_offsets[9]


def test_home_hand_validates_all_selected_joints_before_homing(monkeypatch) -> None:
    hand = MidasHand(HandConfig(), autoconnect=False)
    home_entries_called = False

    def record_entries(*args, **kwargs):
        nonlocal home_entries_called
        home_entries_called = True

    monkeypatch.setattr(homing, "_home_entries", record_entries)

    with pytest.raises(ValueError, match="99"):
        homing.home_hand(hand, save=False, joints=[4, 99])

    assert not home_entries_called


def test_home_hand_none_keeps_full_homing_sequence(monkeypatch) -> None:
    hand = MidasHand(HandConfig(), autoconnect=False)
    homed_names = []

    def record_entries(hand, table, label, offsets, **kwargs):
        homed_names.extend(entry[1] for entry in table)
        return offsets, []

    monkeypatch.setattr(homing, "_home_entries", record_entries)
    monkeypatch.setattr(
        homing,
        "_finish_homing",
        lambda hand, *args, **kwargs: hand.config,
    )
    monkeypatch.setattr(
        homing, "_set_middle_mcp_flex_for_abduction", lambda *args: None
    )

    homing.home_hand(hand, save=False, joints=None)

    expected_names = [
        entry[1]
        for entry in hand.config.thumb_homing_table + hand.config.finger_homing_table
    ]
    assert homed_names == expected_names


def test_restore_position_mode_uses_xl330_configured_tuning() -> None:
    config = HandConfig.xl330_m077(
        motor_ids=(0,),
        position_p_gain=401,
        position_i_gain=2,
        position_d_gain=403,
        goal_current_limit=301,
    )
    hand = MidasHand(config, autoconnect=False)
    client = RecordingClient(config)
    hand.dxl_client = client

    homing._restore_position_mode(hand, 0)

    writes_by_address = {write[2]: write[1] for write in client.writes}
    assert writes_by_address[ct.ADDR_OPERATING_MODE] == [config.operating_mode]
    assert writes_by_address[ct.ADDR_POSITION_P_GAIN] == [401]
    assert writes_by_address[ct.ADDR_POSITION_I_GAIN] == [2]
    assert writes_by_address[ct.ADDR_POSITION_D_GAIN] == [403]
    assert writes_by_address[ct.ADDR_GOAL_CURRENT] == [301]


def test_homing_configuration_validates_table_size_and_direction() -> None:
    with pytest.raises(ValueError, match="4 entries or be empty"):
        HandConfig.xl330_m077(
            thumb_homing_table=((0, "thumb", 0.0, 1),)
        ).validate()

    invalid_direction = list(HandConfig().thumb_homing_table)
    invalid_direction[0] = (0, "Thumb IP", 0.0, 0)
    with pytest.raises(ValueError, match="direction"):
        HandConfig.xl330_m077(
            thumb_homing_table=tuple(invalid_direction)
        ).validate()

    duplicate_name = list(HandConfig().thumb_homing_table)
    duplicate_name[1] = (1, "Thumb IP", 0.0, -1)
    with pytest.raises(ValueError, match="unique joint names"):
        HandConfig.xl330_m077(
            thumb_homing_table=tuple(duplicate_name)
        ).validate()


@pytest.mark.parametrize("force_save", [False, True])
def test_force_save_keeps_offsets_when_zero_move_times_out(force_save, monkeypatch) -> None:
    hand = MidasHand(HandConfig.xl330_m077(), autoconnect=False)
    saved = []

    def timeout(*args, **kwargs):
        raise TimeoutError("Homed motors did not reach software zero within 12.00s")

    monkeypatch.setattr(homing, "_move_homed_motors_to_zero", timeout)
    monkeypatch.setattr(homing.time, "sleep", lambda s: None)
    monkeypatch.setattr(HandConfig, "save_merged_offsets", lambda self, indices, path=None: saved.append(list(indices)))
    offsets = [0.5] * len(hand.motor_ids)

    if not force_save:
        with pytest.raises(TimeoutError):
            homing._finish_homing(hand, offsets, [0, 1], "thumb", save=True)
        assert saved == []
    else:
        result = homing._finish_homing(hand, offsets, [0, 1], "thumb", save=True, force_save=True)
        assert saved == [[0, 1]]
        assert tuple(result.home_offsets) == tuple(offsets)


def test_stay_at_stop_motors_park_off_their_hard_stop() -> None:
    path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "trimorph-piper-control/config/xl330_test_config.yaml"
    )
    if not path.exists():
        pytest.skip("xl330_test_config.yaml not present")
    config = HandConfig.load(path)
    rest = homing.homing_rest_positions(config)
    assert set(rest) == set(config.homing_stay_at_stop)
    for motor_id, _, cad_offset, direction in config.thumb_homing_table:
        if motor_id not in rest:
            continue
        sign = config.joint_signs[config.motor_ids.index(motor_id)]
        stop = -cad_offset * sign
        # Within the back-off of the stop, on the side homing approached from.
        assert abs(rest[motor_id] - stop) == pytest.approx(homing.STAY_AT_STOP_BACKOFF_RAD)
        assert (rest[motor_id] - stop) * direction * sign < 0


def test_rest_move_targets_zero_except_stay_at_stop(monkeypatch) -> None:
    config = HandConfig.xl330_m077(
        thumb_homing_table=HandConfig().thumb_homing_table,
        homing_stay_at_stop=(1,),
    )
    hand = MidasHand(config, autoconnect=False)
    commanded = []
    monkeypatch.setattr(homing.time, "sleep", lambda *_: None)
    monkeypatch.setattr(hand, "_read_motor_pos", lambda: np.full(len(hand.motor_ids), 0.7))
    monkeypatch.setattr(hand, "set_motion_profile", lambda **kwargs: None)
    monkeypatch.setattr(hand, "set_positions", lambda target, clip: commanded.append(np.array(target)))
    monkeypatch.setattr(hand, "wait_until_reached", lambda *args, **kwargs: True)

    homing._move_homed_motors_to_zero(hand, [0, 1, 4])

    target = commanded[0]
    assert target[0] == 0.0 and target[4] == 0.0
    assert target[1] == pytest.approx(homing.homing_rest_positions(config)[1])
    assert target[2] == 0.7  # not homed: left where it is


def test_finish_homing_saves_to_given_config_path(monkeypatch, tmp_path) -> None:
    hand = MidasHand(HandConfig.xl330_m077(), autoconnect=False)
    paths = []
    monkeypatch.setattr(homing, "_move_homed_motors_to_zero", lambda *args: None)
    monkeypatch.setattr(homing.time, "sleep", lambda *_: None)
    monkeypatch.setattr(
        HandConfig, "save_merged_offsets", lambda self, indices, path=None: paths.append(path)
    )
    target = tmp_path / "hand.yaml"
    homing._finish_homing(hand, [0.5] * len(hand.motor_ids), [0], "thumb", save=True, config_path=target)
    assert paths == [target]


def test_stay_at_stop_must_name_homed_motors() -> None:
    with pytest.raises(ValueError, match="homing_stay_at_stop"):
        HandConfig.xl330_m077(homing_stay_at_stop=(3,)).validate()


def _write_split_config(tmp_path, offsets_file="hand.homing.yaml"):
    config = HandConfig.xl330_m077(
        motor_ids=(0, 1), home_offsets=(1.0, 2.0), joint_signs=(1.0, 1.0),
        joint_lower_limits=(-1.0, -1.0), joint_upper_limits=(1.0, 1.0),
    )
    path = tmp_path / "hand.yaml"
    config.save(path)
    text = path.read_text().replace("home_offsets_file: null\n", f"home_offsets_file: {offsets_file}\n")
    path.write_text(text)
    return path


def test_offsets_file_overrides_config_offsets(tmp_path) -> None:
    from midas_hand_api.config import read_config_yaml

    path = _write_split_config(tmp_path)
    (tmp_path / "hand.homing.yaml").write_text("home_offsets:\n  1: 5.0\n")

    config = HandConfig.load(path)

    assert tuple(config.home_offsets) == (1.0, 5.0)
    assert config.home_offsets_file == str((tmp_path / "hand.homing.yaml").resolve())
    assert read_config_yaml(path)["home_offsets"] == {0: 1.0, 1: 5.0}


def test_missing_offsets_file_is_an_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="home the hand"):
        HandConfig.load(_write_split_config(tmp_path))


def test_homing_writes_offsets_file_and_leaves_config_untouched(monkeypatch, tmp_path) -> None:
    path = _write_split_config(tmp_path)
    offsets_path = tmp_path / "hand.homing.yaml"
    offsets_path.write_text("home_offsets:\n  0: 1.0\n  1: 2.0\n")
    before = path.read_text()
    hand = MidasHand(HandConfig.load(path), autoconnect=False)
    hand.port = "/dev/ttyUSB9"
    monkeypatch.setattr(homing, "_move_homed_motors_to_zero", lambda *args: None)
    monkeypatch.setattr(homing.time, "sleep", lambda *_: None)

    homing._finish_homing(hand, [7.0, 8.0], [1], "thumb", save=True, config_path=path)

    assert path.read_text() == before
    assert tuple(HandConfig.load(path).home_offsets) == (1.0, 8.0)
    saved = yaml.safe_load(offsets_path.read_text())
    assert saved["homed_motor_ids"] == [1]
    assert saved["port"] == "/dev/ttyUSB9"
    assert saved["homed_at"]
    assert saved["previous_home_offsets"] == {1: 2.0}
    assert saved["rest_reached"] is True
    records = sorted((tmp_path / "homing_history" / "hand").iterdir())
    assert len(records) == 1 and yaml.safe_load(records[0].read_text()) == saved

    # A second homing in the same second keeps the first record.
    homing._finish_homing(hand, [7.0, 9.0], [1], "thumb", save=True, config_path=path)
    records = sorted((tmp_path / "homing_history" / "hand").iterdir())
    assert len(records) == 2
    assert yaml.safe_load(offsets_path.read_text())["previous_home_offsets"] == {1: 8.0}


def test_stable_port_name_for_unknown_port() -> None:
    from midas_hand_api.config import stable_port_name

    assert stable_port_name(None) is None
    assert stable_port_name("/dev/does-not-exist") is None


def test_calibration_hash_changes_on_rehome_but_not_without_offsets_file(tmp_path) -> None:
    import hashlib

    from midas_hand_api.config import calibration_sha256

    plain = tmp_path / "plain.yaml"
    HandConfig.xl330_m077().save(plain)
    assert calibration_sha256(plain) == hashlib.sha256(plain.read_bytes()).hexdigest()

    path = _write_split_config(tmp_path)
    offsets = tmp_path / "hand.homing.yaml"
    offsets.write_text("home_offsets:\n  0: 1.0\n  1: 2.0\n")
    before = calibration_sha256(path)
    offsets.write_text("home_offsets:\n  0: 1.0\n  1: 2.5\n")
    assert calibration_sha256(path) != before

