"""Revo2 LED·부저·진동: 현재 설정을 보여 주고, 옵션을 주면 바꿉니다. 손가락은 움직이지 않습니다.

부저와 진동은 "지금 울려라" 명령이 아니라 손 자체의 알림 기능을 켜고 끄는 스위치입니다.
SDK(bc-stark-sdk 2.0.9)에는 즉시 소리를 내거나 진동시키는 명령이 없습니다.
바꾼 설정이 전원을 껐다 켠 뒤에도 남는지는 확인하지 않았습니다.

예)
  revo2_indicators.py --port COM8                          # 현재 설정 보기
  revo2_indicators.py --port COM8 --led G --led-mode Blink2Hz
  revo2_indicators.py --port COM8 --led-enabled off
  revo2_indicators.py --port COM8 --buzzer off --vibration on
"""

import argparse

from revo2_hand import add_connection_args, describe_hand, open_hand, require_sdk, run

COLORS = ("R", "G", "B", "RG", "RB", "GB", "RGB")
MODES = ("Keep", "Blink", "OneShot", "Blink0_5Hz", "Blink2Hz", "Shutdown")
SWITCH = {"on": True, "off": False}


async def show_state(hand, title):
    led_info = await hand.call("get_led_info")
    print("{}: LED {} ({}), 부저 {}, 진동 {}".format(
        title, onoff(await hand.call("get_led_enabled")), getattr(led_info, "description", led_info),
        onoff(await hand.call("get_buzzer_enabled")), onoff(await hand.call("get_vibration_enabled"))))


def onoff(value):
    return {True: "켜짐", False: "꺼짐"}.get(value, "응답 없음" if value is None else value)


async def indicators(args):
    lib = require_sdk()
    async with open_hand(args.port, args.id) as hand:
        print("손:", describe_hand(hand))
        await show_state(hand, "현재")
        changed = False
        if args.led_enabled is not None:
            await hand.call("set_led_enabled", SWITCH[args.led_enabled])
            changed = True
        if args.led is not None:
            await hand.call("set_led_info", lib.LedInfo(getattr(lib.LedColor, args.led),
                                                        getattr(lib.LedMode, args.led_mode)))
            changed = True
        if args.buzzer is not None:
            await hand.call("set_buzzer_enabled", SWITCH[args.buzzer])
            changed = True
        if args.vibration is not None:
            await hand.call("set_vibration_enabled", SWITCH[args.vibration])
            changed = True
        if changed:
            await show_state(hand, "변경 후")
            print("LED 색·모드는 읽기값이 실제와 다를 수 있습니다(2026-11-30 조회 시 Unchanged/Unknown). 눈으로 확인하세요.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_connection_args(parser)
    parser.add_argument("--led", choices=COLORS, help="LED 색 (R 빨강, G 초록, B 파랑, 조합 가능)")
    parser.add_argument("--led-mode", choices=MODES, default="Keep", help="LED 모드 (기본 Keep=계속 켜짐)")
    parser.add_argument("--led-enabled", choices=SWITCH, help="LED 켜기/끄기")
    parser.add_argument("--buzzer", choices=SWITCH, help="부저 알림 켜기/끄기")
    parser.add_argument("--vibration", choices=SWITCH, help="진동 알림 켜기/끄기")
    args = parser.parse_args(argv)
    run(parser, indicators(args))


if __name__ == "__main__":
    main()
