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

import revo2_hand
import revo2_indicators
import revo2_monitor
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
