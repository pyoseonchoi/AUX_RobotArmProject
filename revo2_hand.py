"""Shared helpers for a Revo2 hand wired straight to a PC RS485 port (bc-stark-sdk).

The revo2_*.py scripts in the project root use this module. A hand mounted on
the Nero wrist goes through the arm's CAN bus instead; see nero_revo2_touch.py.

Checked on 2026-11-30 with a Revo2 Touch (capacitive, right hand, FW 1.0.22.U)
on COM8, slave 0x7F, 460800 bps, bc-stark-sdk 2.0.9:
- one read (motor status or touch status) takes about 16 ms;
- FingerId values are 1..6 and MotorState is Idle 0, Running 1, Stall 2, Turbo 3,
  Unknown 255;
- MotorStatusData.is_idle() returned False while all six states were Idle, and
  TouchFingerItem.is_normal() returned False for a sensor the SDK describes as
  "Normal", so neither is used here.
"""

import argparse
import asyncio
import contextlib
import csv
import datetime
import re
import time
import unicodedata
from pathlib import Path

try:
    from bc_stark_sdk import main_mod as sdk
except ImportError:  # Reported by require_sdk() so --help still works.
    sdk = None


# Order of every six-value array (positions, speeds, currents, states).
FINGERS = ("thumb", "thumb_aux", "index", "middle", "ring", "pinky")
FINGER_KO = {"thumb": "엄지 굽힘", "thumb_aux": "엄지 보조(회전)", "index": "검지", "middle": "중지",
             "ring": "약지", "pinky": "소지"}
SDK_FINGER = {"thumb": "Thumb", "thumb_aux": "ThumbAux", "index": "Index", "middle": "Middle",
              "ring": "Ring", "pinky": "Pinky"}
# Order of the five fingertip touch sensors. The thumb rotation has no sensor.
TOUCH_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TOUCH_ALL = 0x1F

POSITION_RANGE = (0, 1000)      # 0 = open, 1000 = fully flexed (normalized unit mode).
SIGNED_RANGE = (-1000, 1000)    # speed / current: + flexes (closes), - opens, 0 stops.
DURATION_RANGE = (1, 2000)      # ms, Revo2 position-with-duration commands.
TOLERANCE = 15                  # position units; the same value nero_revo2_touch.py uses.
POLL_S = 0.05
DETECT_ATTEMPTS = 3
DETECT_RETRY_S = 0.3
DATA_DIR = Path(__file__).resolve().parent / "data" / "revo2"

REVO2_MODELS = ("Revo2Basic", "Revo2Touch", "Revo2TouchPressure", "Revo2TouchForce3D",
                "Revo2TouchArrayPressure", "Revo2VisionTouch")


class HandError(RuntimeError):
    """A check failed; the message is shown to the user as is."""


def require_sdk():
    if sdk is None:
        raise HandError("손 SDK(bc-stark-sdk)를 불러올 수 없습니다. "
                        "설치: .\\.venv\\Scripts\\python.exe -m pip install bc-stark-sdk==2.0.9")
    return sdk


def finger_id(name):
    return getattr(require_sdk().FingerId, SDK_FINGER[name])


def state_name(value):
    """'Idle' for MotorState.Idle. The SDK's enums have no .name; str() gives 'MotorState.Idle'."""
    return str(value).rsplit(".", 1)[-1]


def is_state(state, name):
    return state_name(state) == name


def touch_status_text(item):
    """The SDK's own reading of the status word, e.g. 'Normal', plus the raw value."""
    match = re.search(r"status:\s*(\w+)", getattr(item, "description", "") or "")
    return "{} (0x{:04X})".format(match.group(1) if match else "?", item.status)


class Hand:
    """One connected hand. ``call`` adds the slave id to every SDK method."""

    def __init__(self, client, slave_id, info, port, baudrate=None):
        self.client, self.slave_id, self.info = client, slave_id, info
        self.port, self.baudrate = port, baudrate

    async def call(self, name, *args):
        return await getattr(self.client, name)(self.slave_id, *args)

    @property
    def model(self):
        return state_name(self.info.hardware_type)

    @property
    def has_touch(self):
        # The wrapped touch APIs read capacitive sensors only (docs/effector/revo2_pro_touch).
        return self.model == "Revo2Touch"

    async def status(self):
        status = await self.call("get_motor_status")
        if status is None or len(status.positions) != 6 or len(status.states) != 6:
            raise HandError("손의 6축 위치와 모터 상태를 읽을 수 없습니다.")
        return status

    async def touch(self):
        items = await self.call("get_touch_sensor_status")
        if items is None or len(items) != 5:
            raise HandError("촉각 센서 5개의 값을 읽을 수 없습니다.")
        return list(items)

    async def enable_touch(self):
        """Turn on all five fingertip sensors (they start disabled after power-up)."""
        if not self.has_touch:
            raise HandError("촉각 기능은 정전용량식 Revo2 Touch에서만 씁니다 (연결된 장치: {}).".format(self.model))
        enabled = await self.call("get_touch_sensor_enabled")
        if enabled is None or enabled & TOUCH_ALL != TOUCH_ALL:
            await self.call("touch_sensor_setup", TOUCH_ALL)
            await asyncio.sleep(1.0)  # Sensors need about a second to start.
            enabled = await self.call("get_touch_sensor_enabled")
        if enabled is None or enabled & TOUCH_ALL != TOUCH_ALL:
            raise HandError("촉각 센서 5개를 켜지 못했습니다 (응답 {}).".format(enabled))

    async def stop(self, fingers=FINGERS):
        """Speed 0 on every given finger. Writes can fail silently, so check on site."""
        for name in fingers:
            with contextlib.suppress(Exception):
                await self.call("set_finger_speed", finger_id(name), 0)


async def find_hand(port=None, slave_id=None):
    """Detected device for one hand over Modbus/RS485, or HandError."""
    lib = require_sdk()
    with contextlib.suppress(Exception):
        lib.init_logging(lib.LogLevel.Error, False)  # Hide the SDK's scan log lines.
    # 2026-11-30: one scan of COM8 found nothing and the next ones found the hand, so retry.
    for attempt in range(DETECT_ATTEMPTS):
        devices = await lib.auto_detect(scan_all=True, port=port, protocol="Modbus")
        matches = [d for d in devices or [] if slave_id is None or d.slave_id == slave_id]
        if matches:
            break
        await asyncio.sleep(DETECT_RETRY_S)
    if len(matches) != 1:
        found = ", ".join("{}/0x{:02X}".format(d.port_name, d.slave_id) for d in devices or []) or "없음"
        raise HandError("손을 하나로 정할 수 없습니다 (찾은 장치: {}). 손 전원과 RS485 연결을 확인하고 "
                        "--port COM8처럼 포트를, 손이 둘이면 --id 0x7f처럼 주소를 지정하세요.".format(found))
    return matches[0]


@contextlib.asynccontextmanager
async def open_hand(port=None, slave_id=None):
    lib = require_sdk()
    device = await find_hand(port, slave_id)
    client = await lib.init_from_detected(device)
    try:
        info = await client.get_device_info(device.slave_id)
        if info is None:
            raise HandError("손의 장치 정보 응답이 없습니다.")
        hand = Hand(client, device.slave_id, info, device.port_name, getattr(device, "baudrate", None))
        if hand.model not in REVO2_MODELS:
            raise HandError("Revo2 계열 손이 아닙니다 (응답 장치: {}).".format(hand.model))
        yield hand
    finally:
        with contextlib.suppress(Exception):
            await lib.close_device_handler(client)


async def check_ready(hand):
    """Before any motion: normalized units (0..1000) and no stalled finger."""
    mode = await hand.call("get_finger_unit_mode")
    if state_name(mode) != "Normalized":
        raise HandError("손이 정규화 단위(0~1000) 모드가 아닙니다 ({}). 이 스크립트들은 정규화 단위만 씁니다.".format(
            state_name(mode)))
    status = await hand.status()
    bad = ["{} {}".format(FINGER_KO[n], state_name(s)) for n, s in zip(FINGERS, status.states)
           if not (is_state(s, "Idle") or is_state(s, "Running"))]
    if bad:
        raise HandError("모터 상태 이상: {}. 손가락 주변을 확인하고 다시 시도하세요.".format(", ".join(bad)))
    return status


async def wait_until_reached(hand, goals, fingers, timeout, tolerance=TOLERANCE):
    """Wait until every finger in ``fingers`` is Idle within ``tolerance`` of its goal.

    Returns the last status. Raises HandError on Stall or timeout; the caller stops the hand.
    """
    deadline = time.monotonic() + timeout
    while True:
        status = await hand.status()
        done = True
        for name in fingers:
            i = FINGERS.index(name)
            state, position = status.states[i], status.positions[i]
            if is_state(state, "Stall"):
                raise HandError("{}이(가) 막혔습니다 (위치 {}, 목표 {}). 걸린 물체가 있는지 확인하세요.".format(
                    FINGER_KO[name], position, goals[i]))
            if not (is_state(state, "Idle") and abs(position - goals[i]) <= tolerance):
                done = False
        if done:
            return status
        if time.monotonic() > deadline:
            late = ["{} {}→{}".format(FINGER_KO[n], status.positions[FINGERS.index(n)], goals[FINGERS.index(n)])
                    for n in fingers]
            raise HandError("{:g}초 안에 목표에 도달하지 못했습니다 ({}).".format(timeout, ", ".join(late)))
        await asyncio.sleep(POLL_S)


def describe_hand(hand):
    info = hand.info
    return "{} / 주소 0x{:02X} / {} {} / SN {} / FW {}".format(
        hand.port, hand.slave_id, hand.model, state_name(getattr(info, "sku_type", "")),
        getattr(info, "serial_number", "?"), getattr(info, "firmware_version", "?"))


def _display_width(text):
    return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
               for char in text if not unicodedata.combining(char))


def format_table(headers, rows, *, numeric_columns):
    """Align headers and values by terminal cells, including double-width Hangul."""
    table = [headers] + [tuple(map(str, row)) for row in rows]
    widths = [max(map(_display_width, column)) for column in zip(*table)]
    lines = []
    for row in table:
        cells = []
        for i, value in enumerate(row):
            padding = " " * (widths[i] - _display_width(value))
            cells.append(padding + value if i in numeric_columns else value + padding)
        lines.append("  " + "  ".join(cells).rstrip())
    return "\n".join(lines)


def status_table(status):
    rows = []
    for name, p, v, c, s in zip(FINGERS, status.positions, status.speeds, status.currents, status.states):
        rows.append((FINGER_KO[name], p, v, c, state_name(s)))
    return format_table(("손가락", "위치", "속도", "전류", "상태"), rows, numeric_columns=(1, 2, 3))


def six_values(text_values, low, high, what):
    values = [int(v) for v in text_values]
    if len(values) != 6 or any(not low <= v <= high for v in values):
        raise argparse.ArgumentTypeError("{}는 6개, 각각 {}~{}이어야 합니다.".format(what, low, high))
    return values


def int_range(low, high):
    def parse(text):
        value = int(text, 0)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError("{}~{} 사이여야 합니다.".format(low, high))
        return value
    return parse


def float_range(low, high):
    def parse(text):
        value = float(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError("{:g}~{:g} 사이여야 합니다.".format(low, high))
        return value
    return parse


def add_connection_args(parser):
    parser.add_argument("--port", help="RS485 포트, 예: COM8 (생략하면 모든 포트를 검색)")
    parser.add_argument("--id", type=lambda v: int(v, 0), help="손 주소, 예: 0x7f (손이 둘일 때만)")


def new_csv(prefix, header):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "{}_{}.csv".format(prefix, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    handle = path.open("w", newline="", encoding="utf-8-sig")
    writer = csv.writer(handle)
    writer.writerow(header)
    return path, handle, writer


def run(parser, coroutine, ctrl_c_ends=False):
    """asyncio.run with the exit codes the nero_*.py scripts use (1 error, 130 Ctrl+C).

    ``ctrl_c_ends``: Ctrl+C is the normal way to finish (monitors), exit code 0.
    """
    try:
        asyncio.run(coroutine)
    except KeyboardInterrupt:
        if ctrl_c_ends:
            parser.exit(0, "Ctrl+C로 종료했습니다.\n")
        parser.exit(130, "사용자가 중단했습니다.\n")
    except (HandError, RuntimeError, OSError, ValueError) as exc:
        parser.exit(1, "{}\n".format(exc))
