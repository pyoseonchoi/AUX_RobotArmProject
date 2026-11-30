"""Root revo2_*.py scripts against a fake bc-stark-sdk hand; never opens a serial port."""

import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

if sys.version_info < (3, 7):
    pytest.skip("revo2 scripts need asyncio.run (Python 3.7+)", allow_module_level=True)

import revo2_grip
import revo2_hand
import revo2_indicators
import revo2_monitor
import revo2_move
import revo2_status
import revo2_touch


class SdkEnum:
    """Like bc-stark-sdk 2.0.9's enums: str() is 'Type.Value', int() works, and there is no .name."""

    def __init__(self, type_name, value_name, number):
        self._text, self._number = "{}.{}".format(type_name, value_name), number

    def __str__(self):
        return self._text

    __repr__ = __str__

    def __int__(self):
        return self._number


def sdk_enum(type_name, names, start=0):
    if isinstance(names, str):
        names = {n: start + i for i, n in enumerate(names.split())}
    return SimpleNamespace(**{n: SdkEnum(type_name, n, v) for n, v in names.items()})


FingerId = sdk_enum("FingerId", "Thumb ThumbAux Index Middle Ring Pinky", start=1)  # 1..6 like the SDK.
MotorState = sdk_enum("MotorState", {"Idle": 0, "Running": 1, "Stall": 2, "Turbo": 3, "Unknown": 255})
FingerUnitMode = sdk_enum("FingerUnitMode", "Normalized Physical")
HardwareType = sdk_enum("StarkHardwareType", "Revo2Basic Revo2Touch")
LedColor = sdk_enum("LedColor", "Unchanged R G RG B RB GB RGB")
LedMode = sdk_enum("LedMode", "Unknown Shutdown Keep Blink OneShot Blink0_5Hz Blink2Hz")
WRITES = ("set_", "touch_sensor_")


class FakeHand:
    """Fingers move a fixed step per status read; an obstacle blocks a finger and loads it."""

    STEP = 100

    def __init__(self):
        self.positions = [399, 399, 0, 0, 0, 0]
        self.goals = list(self.positions)
        self.speed = [0] * 6
        self.drive_current = [0] * 6
        self.obstacles = {}          # finger index -> position it cannot pass
        # How a blocked finger reports, as in grip_20261130_215738: the firmware stops it (Idle, current ~0,
        # fingertip force under 100). "push" keeps it Running against the obstacle with a high current.
        self.block_style = "stop"
        self.contact_force = 40
        self.false_stops = {}        # finger index -> position where the firmware stops it once for no reason
        self.frozen = False          # Commands are accepted but nothing moves.
        self.unit = FingerUnitMode.Normalized
        self.touch_enabled = 0
        self.calls = []
        self.info = SimpleNamespace(hardware_type=HardwareType.Revo2Touch, sku_type=SdkEnum("SkuType", "MediumRight", 0),
                                    serial_number="SN", firmware_version="1.0.22.U")

    def __getattr__(self, name):
        if not name.startswith(WRITES):
            raise AttributeError(name)

        async def record(slave_id, *args):
            self.calls.append((name,) + args)
            self.apply(name, args)
        return record

    def writes(self, name=None):
        return [c for c in self.calls if name is None or c[0] == name]

    def apply(self, name, args):
        if name in ("set_finger_positions_and_durations", "set_finger_positions_and_speeds", "set_finger_positions"):
            self.goals, self.speed, self.drive_current = list(args[0]), [0] * 6, [0] * 6
        elif name in ("set_finger_position_with_millis", "set_finger_position_with_speed", "set_finger_position"):
            i = int(args[0]) - 1
            self.goals[i], self.speed[i], self.drive_current[i] = args[1], 0, 0
        elif name == "set_finger_speed":
            i = int(args[0]) - 1
            self.speed[i], self.drive_current[i] = args[1], 0
            self.goals[i] = self.positions[i]
        elif name == "set_finger_current":
            i = int(args[0]) - 1
            self.drive_current[i], self.speed[i] = args[1], 0
        elif name == "touch_sensor_setup":
            self.touch_enabled = args[0]

    def blocked(self, i):
        return i in self.obstacles and self.positions[i] >= self.obstacles[i]

    def step(self):
        self.states, self.currents = [MotorState.Idle] * 6, [5] * 6
        for i in range(6):
            if self.frozen:
                continue
            if self.speed[i] or self.drive_current[i]:
                delta = self.speed[i] // 10 or (20 if self.drive_current[i] > 0 else -20)
                target = min(1000, max(0, self.positions[i] + delta))
            else:
                target = self.goals[i]
            if i in self.obstacles and target > self.obstacles[i]:
                target = self.obstacles[i]
            if self.blocked(i) and (self.goals[i] > self.positions[i] or self.speed[i] > 0 or self.drive_current[i] > 0):
                if self.block_style == "push":
                    self.currents[i], self.states[i] = 650, MotorState.Running
                continue
            if i in self.false_stops and self.positions[i] < self.false_stops[i] <= target:
                # The firmware stops the finger here once with nothing in the way, until a new command.
                target = self.false_stops[i]
            move = max(-self.STEP, min(self.STEP, target - self.positions[i]))
            if move:
                self.positions[i] += move
                self.states[i], self.currents[i] = MotorState.Running, max(self.currents[i], 60)
            if self.false_stops.get(i) == self.positions[i]:
                del self.false_stops[i]
                self.goals[i] = self.positions[i]

    # Reads -------------------------------------------------------------
    async def get_device_info(self, slave_id):
        return self.info

    async def get_finger_unit_mode(self, slave_id):
        return self.unit

    async def get_motor_status(self, slave_id):
        self.step()
        return SimpleNamespace(positions=list(self.positions), speeds=[0] * 6, currents=list(self.currents),
                               states=list(self.states))

    async def get_touch_sensor_enabled(self, slave_id):
        return self.touch_enabled

    async def get_touch_sensor_status(self, slave_id):
        sensor_of = (0, None, 1, 2, 3, 4)
        force = [0] * 5
        for i, s in enumerate(sensor_of):
            if s is not None and self.blocked(i):
                force[s] = self.contact_force
        return [SimpleNamespace(normal_force1=f, normal_force2=0, normal_force3=0, tangential_force1=0,
                                tangential_force2=0, tangential_force3=0, tangential_direction1=65535,
                                tangential_direction2=0, tangential_direction3=0, self_proximity1=0,
                                self_proximity2=0, mutual_proximity=0, status=0xA600,
                                description="TouchFingerItem { status: Normal }") for f in force]

    async def get_touch_sensor_fw_versions(self, slave_id):
        return ["fw"] * 5

    async def get_touch_sensor_raw_data(self, slave_id):
        return SimpleNamespace(**{n: [1, 2] for n in revo2_hand.TOUCH_FINGERS})

    async def get_all_finger_settings(self, slave_id):
        return [SimpleNamespace(min_position=0, max_position=81, max_speed=130, max_current=1000)] * 6

    async def get_finger_protected_currents(self, slave_id):
        return [500] * 6

    async def get_thumb_aux_lock_current(self, slave_id):
        return 100

    async def get_auto_calibration_enabled(self, slave_id):
        return True

    async def get_led_enabled(self, slave_id):
        return True

    async def get_led_info(self, slave_id):
        return SimpleNamespace(description="LedInfo")

    async def get_buzzer_enabled(self, slave_id):
        return True

    async def get_vibration_enabled(self, slave_id):
        return False


def fake_sdk(hand, devices=None):
    async def auto_detect(scan_all=False, port=None, protocol=None):
        return devices if devices is not None else [SimpleNamespace(port_name="COM8", slave_id=0x7F, baudrate=None)]

    async def init_from_detected(device):
        return hand

    async def close_device_handler(client):
        hand.closed = True

    return SimpleNamespace(
        FingerId=FingerId, LedColor=LedColor, LedMode=LedMode, LogLevel=SimpleNamespace(Error="Error"),
        LedInfo=lambda color, mode: ("LedInfo", str(color), str(mode)), init_logging=lambda *a: None,
        auto_detect=auto_detect, init_from_detected=init_from_detected, close_device_handler=close_device_handler,
        get_sdk_version=lambda: "2.0.9")


class Revo2ScriptCase(unittest.TestCase):
    def setUp(self):
        self.hand = FakeHand()
        patches = [patch.object(revo2_hand, "sdk", fake_sdk(self.hand)), patch.object(revo2_hand, "POLL_S", 0.0),
                   patch.object(revo2_touch, "PREPARE_S", 0.0)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        data_dir = patch.object(revo2_hand, "DATA_DIR", Path(self.temp.name))
        data_dir.start()
        self.addCleanup(data_dir.stop)

    def run_main(self, module, *argv):
        """(exit code, stdout, stderr); exit code 0 when main returns normally."""
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                module.main(["--port", "COM8"] + list(argv))
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()


class StatusAndSettingsTests(Revo2ScriptCase):
    def test_status_shows_state_and_settings_and_reads_only(self):
        code, out, _ = self.run_main(revo2_status)
        self.assertEqual(code, 0)
        self.assertIn("COM8 / 주소 0x7F / Revo2Touch", out)
        self.assertIn("[현재 상태]", out)
        self.assertIn("보호전류", out)
        self.assertIn("엄지 보조 잠금 전류: 100", out)
        self.assertFalse(self.hand.writes())
        self.assertTrue(self.hand.closed)

    def test_brief_status_skips_the_settings(self):
        code, out, _ = self.run_main(revo2_status, "--brief")
        self.assertEqual(code, 0)
        self.assertIn("[현재 상태]", out)
        self.assertNotIn("보호전류", out)

    def test_no_hand_found_explains_what_to_check(self):
        with patch.object(revo2_hand, "sdk", fake_sdk(self.hand, devices=[])), \
                patch.object(revo2_hand, "DETECT_RETRY_S", 0.0):
            code, _, err = self.run_main(revo2_status)
        self.assertEqual(code, 1)
        self.assertIn("찾은 장치: 없음", err)

    def test_a_missed_scan_is_retried(self):
        sdk = fake_sdk(self.hand)
        found, scans = sdk.auto_detect, []

        async def flaky(**kwargs):
            scans.append(kwargs)
            return [] if len(scans) == 1 else await found(**kwargs)
        sdk.auto_detect = flaky
        with patch.object(revo2_hand, "sdk", sdk), patch.object(revo2_hand, "DETECT_RETRY_S", 0.0):
            code, out, _ = self.run_main(revo2_status)
        self.assertEqual(code, 0, out)
        self.assertEqual(len(scans), 2)



class MoveTests(Revo2ScriptCase):
    def test_six_positions_are_sent_and_arrival_is_checked(self):
        code, out, _ = self.run_main(revo2_move, "--positions", "399", "399", "300", "0", "0", "0")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.hand.writes(), [("set_finger_positions_and_durations", [399, 399, 300, 0, 0, 0],
                                               [1200] * 6)])
        self.assertEqual(self.hand.positions[2], 300)
        self.assertIn("검지: 0 → 300", out)
        self.assertIn("도착 확인", out)

    def test_single_finger_keeps_the_others(self):
        code, _, _ = self.run_main(revo2_move, "--finger", "middle", "--position", "500", "--duration-ms", "800")
        self.assertEqual(code, 0)
        self.assertEqual(self.hand.writes(), [("set_finger_position_with_millis", FingerId.Middle, 500, 800)])
        self.assertEqual(self.hand.positions, [399, 399, 0, 500, 0, 0])

    def test_already_there_sends_nothing(self):
        code, out, _ = self.run_main(revo2_move, "--positions", "399", "399", "0", "0", "0", "5")
        self.assertEqual(code, 0)
        self.assertIn("이미 목표", out)
        self.assertFalse(self.hand.writes())

    def test_timeout_stops_the_moving_fingers(self):
        self.hand.frozen = True
        code, _, err = self.run_main(revo2_move, "--finger", "index", "--position", "300", "--timeout", "0.5")
        self.assertEqual(code, 1)
        self.assertIn("도달하지 못했습니다", err)
        self.assertEqual(self.hand.writes("set_finger_speed"), [("set_finger_speed", FingerId.Index, 0)])

    def test_physical_units_are_refused_before_any_command(self):
        self.hand.unit = FingerUnitMode.Physical
        code, _, err = self.run_main(revo2_move, "--open")
        self.assertEqual(code, 1)
        self.assertIn("정규화", err)
        self.assertFalse(self.hand.writes())

    def test_position_with_speed(self):
        code, out, _ = self.run_main(revo2_move, "--finger", "index", "--position", "300", "--speed", "100")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.hand.writes(), [("set_finger_position_with_speed", FingerId.Index, 300, 100)])
        self.assertIn("이동 속도 100", out)

    def test_several_fingers_with_speed_use_one_six_axis_command(self):
        code, out, _ = self.run_main(revo2_move, "--finger", "index", "middle", "--position", "500",
                                     "--speed", "150")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.hand.writes(), [("set_finger_positions_and_speeds", [399, 399, 500, 500, 0, 0],
                                               [150] * 6)])

    def test_open_only_the_chosen_fingers(self):
        self.hand.positions[2:4] = [300, 300]
        self.hand.goals = list(self.hand.positions)
        code, out, _ = self.run_main(revo2_move, "--open", "--finger", "index")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.hand.writes(), [("set_finger_position_with_millis", FingerId.Index, 0, 1200)])
        self.assertEqual(self.hand.positions[3], 300)

    def test_bad_arguments_are_rejected(self):
        for argv in (["--positions", "0", "0", "0", "0", "0", "1001"], ["--positions", "0", "0"],
                     ["--finger", "index"], ["--open", "--duration-ms", "3000"],
                     ["--position", "300"],                                             # no --finger
                     ["--positions", "0", "0", "0", "0", "0", "0", "--finger", "index"],
                     ["--finger", "index", "--position", "300", "--speed", "100", "--duration-ms", "500"],
                     ["--finger", "index", "--position", "300", "--seconds", "1"],
                     ["--finger", "index", "--velocity", "200", "--speed", "100"],
                     ["--finger", "index", "--velocity", "0"],
                     ["--velocity", "200"],
                     ["--finger", "index", "--velocity", "200", "--seconds", "6"]):
            with self.subTest(argv=argv):
                code, _, _ = self.run_main(revo2_move, *argv)
                self.assertEqual(code, 2)
        self.assertFalse(self.hand.writes())


class DriveTests(Revo2ScriptCase):
    def test_velocity_drive_stops_at_the_end_of_travel(self):
        self.hand.positions[2] = 900
        self.hand.goals[2] = 900
        code, out, _ = self.run_main(revo2_move, "--finger", "index", "--velocity", "500", "--seconds", "3")
        self.assertEqual(code, 0, out)
        self.assertIn("굽힘 끝", out)
        self.assertEqual(self.hand.writes()[0], ("set_finger_speed", FingerId.Index, 500))
        self.assertEqual(self.hand.writes()[-1], ("set_finger_speed", FingerId.Index, 0))

    def test_current_drive_stops_when_time_is_up(self):
        code, out, _ = self.run_main(revo2_move, "--finger", "index", "middle", "--current", "-150",
                                     "--seconds", "0.2")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.hand.writes()[:2], [("set_finger_current", FingerId.Index, -150),
                                                  ("set_finger_current", FingerId.Middle, -150)])
        stops = self.hand.writes("set_finger_speed")
        self.assertIn(("set_finger_speed", FingerId.Index, 0), stops)
        self.assertIn(("set_finger_speed", FingerId.Middle, 0), stops)

    def test_drive_defaults_to_one_second(self):
        with patch.object(revo2_move, "drive") as drive:
            async def fake(hand, args):
                fake.seconds = args.seconds
            drive.side_effect = fake
            code, _, _ = self.run_main(revo2_move, "--finger", "index", "--velocity", "100")
        self.assertEqual(code, 0)
        self.assertEqual(fake.seconds, 1.0)


class GripTests(Revo2ScriptCase):
    def setUp(self):
        super().setUp()
        self.hand.touch_enabled = revo2_hand.TOUCH_ALL  # Already on: no setup write, no 1 s wait.
    def test_finger_stopped_by_the_firmware_is_a_contact_not_a_timeout(self):
        # grip_20261130_215738: fingers went Idle short of the goal with current ~0 and force < 100,
        # and the old script waited for the 8 s timeout ("실패 또는 중단").
        self.hand.obstacles = {2: 300}  # Something in front of the index finger.
        code, out, _ = self.run_main(revo2_grip, "--fingers", "index", "middle", "--close", "600", "--hold", "0",
                                     "--timeout", "2")
        self.assertEqual(code, 0, out)
        self.assertIn("검지     접촉 — 목표 600 전에 멈춤 (다시 밀어도 멈춤), 위치 300", out)
        self.assertIn(("set_finger_position_with_speed", FingerId.Index, 600, 200), self.hand.calls)
        self.assertIn("중지     접촉 없음 — 목표 600 도달", out)
        self.assertIn(("set_finger_position_with_millis", FingerId.Index, 300, revo2_grip.HOLD_MS), self.hand.calls)
        # Released back to where it started.
        self.assertEqual(self.hand.writes()[-1], ("set_finger_positions_and_durations", [399, 399, 0, 0, 0, 0],
                                                  [revo2_grip.RELEASE_MS] * 6))
        self.assertIn("펴기 완료", out)
        # Every reading and decision is in the log.
        files = list(Path(self.temp.name).glob("grip_*.csv"))
        self.assertEqual(len(files), 1)
        with files[0].open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        phases = [r["phase"] for r in rows]
        for phase in ("start", "ready", "close", "contact", "no_contact", "release", "released"):
            self.assertIn(phase, phases)
        events = [r["event"] for r in rows]
        self.assertIn("index stopped at 300, pushed again", events)
        self.assertIn("index 목표 600 전에 멈춤 (다시 밀어도 멈춤) at 300", events)

    def test_a_finger_stopped_for_no_reason_goes_on_after_the_recheck(self):
        self.hand.false_stops = {2: 300}
        code, out, _ = self.run_main(revo2_grip, "--fingers", "index", "--close", "600", "--hold", "0")
        self.assertEqual(code, 0, out)
        self.assertIn("검지     접촉 없음 — 목표 600 도달", out)

    def test_without_recheck_a_stop_is_taken_as_contact(self):
        self.hand.false_stops = {2: 300}
        code, out, _ = self.run_main(revo2_grip, "--fingers", "index", "--close", "600", "--hold", "0",
                                     "--no-recheck")
        self.assertEqual(code, 0, out)
        self.assertIn("검지     접촉 — 목표 600 전에 멈춤, 위치 300", out)

    def test_fingertip_force_detects_contact(self):
        self.hand.obstacles = {2: 300}
        self.hand.contact_force = 150
        code, out, _ = self.run_main(revo2_grip, "--fingers", "index", "--hold", "0")
        self.assertEqual(code, 0, out)
        self.assertIn("검지     접촉 — 촉각 수직힘 +150", out)

    def test_fingertip_force_below_the_threshold_is_not_a_contact(self):
        # grip logs up to 22:28: the force rose to 67 while a finger was still closing freely.
        self.hand.obstacles = {2: 300}
        self.hand.contact_force = 90
        code, out, _ = self.run_main(revo2_grip, "--fingers", "index", "--hold", "0")
        self.assertEqual(code, 0, out)
        self.assertNotIn("촉각 수직힘", out)
        self.assertIn("목표 700 전에 멈춤", out)

    def test_current_detects_contact_without_touch(self):
        self.hand.obstacles = {2: 300}
        self.hand.block_style = "push"
        code, out, _ = self.run_main(revo2_grip, "--fingers", "index", "--force", "0", "--hold", "0",
                                     "--no-release")
        self.assertEqual(code, 0, out)
        self.assertIn("접촉 — 전류 650", out)
        self.assertIn("--positions 399 399 0 0 0 0", out)
        self.assertFalse(self.hand.writes("set_finger_positions_and_durations"))

    def test_thumb_closes_after_the_fingers_by_default(self):
        self.hand.positions[0] = self.hand.goals[0] = 0
        self.hand.obstacles = {2: 300}
        code, out, _ = self.run_main(revo2_grip, "--close", "600", "--hold", "0", "--no-release")
        self.assertEqual(code, 0, out)
        self.assertIn("검지 0, 중지 0, 약지 0, 소지 0 → 엄지 굽힘 0", out)
        writes = self.hand.writes()
        self.assertEqual(writes[0], ("set_finger_positions_and_speeds", [0, 399, 600, 600, 600, 600], [200] * 6))
        thumb = writes.index(("set_finger_position_with_speed", FingerId.Thumb, 600, 200))
        # The held index finger was not sent back toward 600 when the thumb started.
        self.assertLess(writes.index(("set_finger_position_with_millis", FingerId.Index, 300, revo2_grip.HOLD_MS)),
                        thumb)
        self.assertEqual(len(writes), thumb + 1)
        self.assertEqual(self.hand.positions, [600, 399, 300, 600, 600, 600])
        self.assertIn("엄지 굽힘  접촉 없음 — 목표 600 도달", out)

    def test_thumb_can_close_with_the_fingers(self):
        self.hand.positions[0] = self.hand.goals[0] = 0
        code, out, _ = self.run_main(revo2_grip, "--close", "600", "--hold", "0", "--thumb-with-fingers")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.hand.writes()[0], ("set_finger_positions_and_speeds",
                                                 [600, 399, 600, 600, 600, 600], [200] * 6))
        self.assertFalse(self.hand.writes("set_finger_position_with_speed"))

    def test_finger_that_never_moves_is_not_called_a_contact(self):
        self.hand.frozen = True
        code, _, err = self.run_main(revo2_grip, "--fingers", "index", "--timeout", "1")
        self.assertEqual(code, 1)
        self.assertIn("검지 위치 0 (출발 위치에서 움직이지 않음)", err)
        self.assertEqual(self.hand.writes()[-1], ("set_finger_speed", FingerId.Index, 0))
        self.assertFalse(self.hand.writes("set_finger_positions_and_durations"))

    def test_squeeze_current_is_replaced_by_a_position_hold_when_not_released(self):
        self.hand.obstacles = {2: 300}
        code, out, _ = self.run_main(revo2_grip, "--fingers", "index", "--squeeze-current", "200", "--hold", "0",
                                     "--no-release")
        self.assertEqual(code, 0, out)
        self.assertIn(("set_finger_current", FingerId.Index, 200), self.hand.calls)
        self.assertEqual(self.hand.writes()[-1][0], "set_finger_position_with_millis")


class SensingAndIndicatorTests(Revo2ScriptCase):
    def test_monitor_records_a_csv(self):
        code, out, _ = self.run_main(revo2_monitor, "--seconds", "0.3", "--hz", "20")
        self.assertEqual(code, 0, out)
        files = list(Path(self.temp.name).glob("monitor_*.csv"))
        self.assertEqual(len(files), 1)
        with files[0].open(encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(rows[0][:2], ["t_s", "pos_thumb"])
        self.assertIn("normal_force1_index", rows[0])
        self.assertGreater(len(rows), 2)
        # Only the touch sensors were switched on.
        self.assertEqual(self.hand.writes(), [("touch_sensor_setup", revo2_hand.TOUCH_ALL)])

    def test_touch_calibrate_and_readout(self):
        self.hand.touch_enabled = revo2_hand.TOUCH_ALL
        code, out, _ = self.run_main(revo2_touch, "--calibrate", "--raw")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.hand.writes(), [("touch_sensor_calibrate", revo2_hand.TOUCH_ALL)])
        self.assertIn("상태 Normal (0xA600)", out)
        self.assertIn("원시값 검지", out)

    def test_touch_needs_a_capacitive_model(self):
        self.hand.info.hardware_type = HardwareType.Revo2Basic
        code, _, err = self.run_main(revo2_touch)
        self.assertEqual(code, 1)
        self.assertIn("Revo2 Touch", err)

    def test_indicators_change_only_what_was_asked(self):
        code, out, _ = self.run_main(revo2_indicators, "--led", "G", "--led-mode", "Blink2Hz", "--buzzer", "off")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.hand.writes(), [("set_led_info", ("LedInfo", "LedColor.G", "LedMode.Blink2Hz")),
                                              ("set_buzzer_enabled", False)])
        code, _, _ = self.run_main(revo2_indicators)
        self.assertEqual(len(self.hand.writes()), 2)


if __name__ == "__main__":
    unittest.main()
