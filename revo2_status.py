"""Revo2 상태·설정 조회: 연결 확인, 6축 위치·속도·전류·상태, 손가락별 한도·보호 전류, 보정·LED·부저·진동,
촉각 센서 켜짐 상태를 읽습니다. 아무것도 바꾸지 않습니다.

예)
  revo2_status.py --port COM8            # 전부
  revo2_status.py --port COM8 --brief    # 연결 정보와 6축 현재 상태만
"""

import argparse
import contextlib

from revo2_hand import (FINGER_KO, FINGERS, TOUCH_ALL, add_connection_args, describe_hand, format_table,
                        open_hand, require_sdk, run, state_name, status_table)


async def read(hand, name, *args):
    """Value or 'error' text, so one unsupported query does not hide the others."""
    try:
        value = await hand.call(name, *args)
    except Exception as exc:  # noqa: BLE001 - shown to the user as is.
        return "읽기 실패 ({})".format(exc)
    return "응답 없음" if value is None else value


def on_off(value):
    return {True: "켜짐", False: "꺼짐"}.get(value, value)


async def show_settings(hand):
    settings = await read(hand, "get_all_finger_settings")
    protected = await read(hand, "get_finger_protected_currents")
    print("\n[손가락별 모터 설정] 펌웨어가 돌려준 값 그대로, 단위는 SDK 문서에 없음")
    rows = []
    for i, name in enumerate(FINGERS):
        item = settings[i] if isinstance(settings, list) and len(settings) == 6 else None
        values = ([item.min_position, item.max_position, item.max_speed, item.max_current]
                  if item is not None else ["?"] * 4)
        values.append(protected[i] if isinstance(protected, list) and len(protected) == 6 else "?")
        rows.append((FINGER_KO[name], *values))
    print(format_table(("손가락", "최소위치", "최대위치", "최대속도", "최대전류", "보호전류"),
                       rows, numeric_columns=(1, 2, 3, 4, 5)))
    if not isinstance(settings, list):
        print("  모터 설정:", settings)
    print("\n[기타 설정]")
    print("엄지 보조 잠금 전류:", await read(hand, "get_thumb_aux_lock_current"))
    print("자동 보정:", on_off(await read(hand, "get_auto_calibration_enabled")))
    print("LED:", on_off(await read(hand, "get_led_enabled")), "/", getattr(
        await read(hand, "get_led_info"), "description", "?"))
    print("부저:", on_off(await read(hand, "get_buzzer_enabled")))
    print("진동:", on_off(await read(hand, "get_vibration_enabled")))
    if hand.has_touch:
        enabled = await read(hand, "get_touch_sensor_enabled")
        if isinstance(enabled, int):
            print("촉각 센서 켜짐: {:05b} (오른쪽 비트부터 엄지·검지·중지·약지·소지){}".format(
                enabled & TOUCH_ALL, "" if enabled & TOUCH_ALL == TOUCH_ALL else
                " — 꺼진 센서는 revo2_touch.py가 켭니다"))
        else:
            print("촉각 센서 켜짐:", enabled)


async def show(args):
    async with open_hand(args.port, args.id) as hand:
        print("손 응답 확인:", describe_hand(hand))
        if hand.baudrate is not None:
            print("통신 속도:", state_name(hand.baudrate))
        if not args.brief:
            with contextlib.suppress(Exception):
                print("SDK 버전:", require_sdk().get_sdk_version())
        print("단위 모드:", state_name(await read(hand, "get_finger_unit_mode")),
              "(Normalized이면 위치 0=펴짐, 1000=완전히 굽힘)")
        print("\n[현재 상태]")
        print(status_table(await hand.status()))
        if not args.brief:
            await show_settings(hand)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_connection_args(parser)
    parser.add_argument("--brief", action="store_true", help="연결 정보와 6축 현재 상태만")
    args = parser.parse_args(argv)
    run(parser, show(args))


if __name__ == "__main__":
    main()
