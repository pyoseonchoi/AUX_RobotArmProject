"""Revo2 Touch 촉각 센서: 다섯 손끝 센서를 켜고 값을 읽습니다. 손가락은 움직이지 않습니다.

예)
  revo2_touch.py --port COM8            # 한 번 읽어 손가락별 전체 값 출력
  revo2_touch.py --port COM8 --watch    # Ctrl+C까지 계속 출력 (손끝을 눌러 보세요)
  revo2_touch.py --port COM8 --raw      # 센서 원시값도 출력
  revo2_touch.py --port COM8 --calibrate   # 영점 보정 (손끝에 아무것도 닿지 않게)
  revo2_touch.py --port COM8 --reset       # 센서 채널 재설정 (손끝에 아무것도 닿지 않게)
"""

import argparse
import asyncio
import time

from revo2_hand import (FINGER_KO, TOUCH_ALL, TOUCH_FINGERS, add_connection_args, describe_hand, float_range,
                        open_hand, run, touch_status_text)

PREPARE_S = 3.0  # Time to take hands off the fingertips before calibrate/reset.


def detail(item):
    return ("수직힘 {} {} {} | 접선힘 {} {} {} | 접선방향 {} {} {} | 자기근접 {} {} | 상호근접 {} | 상태 {}".format(
        item.normal_force1, item.normal_force2, item.normal_force3,
        item.tangential_force1, item.tangential_force2, item.tangential_force3,
        item.tangential_direction1, item.tangential_direction2, item.tangential_direction3,
        item.self_proximity1, item.self_proximity2, item.mutual_proximity, touch_status_text(item)))


def compact(items):
    return "  ".join("{} 힘{:>4} 근접{:>5}".format(FINGER_KO[n], t.normal_force1, t.self_proximity1)
                     for n, t in zip(TOUCH_FINGERS, items))


async def touch(args):
    async with open_hand(args.port, args.id) as hand:
        print("손:", describe_hand(hand))
        await hand.enable_touch()
        print("센서 펌웨어:", await hand.call("get_touch_sensor_fw_versions"))
        if args.calibrate or args.reset:
            name, command = ("영점 보정", "touch_sensor_calibrate") if args.calibrate else ("채널 재설정", "touch_sensor_reset")
            print("{:g}초 뒤 {}을(를) 합니다. 손끝에서 손과 물체를 떼세요. 취소는 Ctrl+C.".format(PREPARE_S, name), flush=True)
            await asyncio.sleep(PREPARE_S)
            await hand.call(command, TOUCH_ALL)
            await asyncio.sleep(1.0)
            print("{} 요청을 보냈습니다. 아래 값으로 결과를 확인하세요.".format(name))
        items = await hand.touch()
        for name, item in zip(TOUCH_FINGERS, items):
            print("{:<5} {}".format(FINGER_KO[name], detail(item)))
        if args.raw:
            raw = await hand.call("get_touch_sensor_raw_data")
            for name in TOUCH_FINGERS:
                print("원시값 {:<5} {}".format(FINGER_KO[name], getattr(raw, name)))
        if args.watch:
            print("계속 읽는 중 (Ctrl+C로 종료). 힘=수직힘1, 근접=자기근접1")
            period = 1.0 / args.hz
            start = time.monotonic()
            while True:
                tick = time.monotonic()
                print("t={:6.2f}s  {}".format(tick - start, compact(await hand.touch())), flush=True)
                await asyncio.sleep(max(0.0, period - (time.monotonic() - tick)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_connection_args(parser)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--calibrate", action="store_true", help="영점 보정 후 읽기 (손끝에 접촉 없이)")
    action.add_argument("--reset", action="store_true", help="센서 채널 재설정 후 읽기 (손끝에 접촉 없이)")
    parser.add_argument("--watch", action="store_true", help="Ctrl+C까지 계속 읽기")
    parser.add_argument("--hz", type=float_range(1, 30), default=10, help="--watch의 초당 읽기 횟수 (기본 10)")
    parser.add_argument("--raw", action="store_true", help="센서 원시값도 출력")
    args = parser.parse_args(argv)
    run(parser, touch(args), ctrl_c_ends=args.watch)


if __name__ == "__main__":
    main()
