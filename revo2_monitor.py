"""Revo2 연속 모니터링: 위치·전류·상태와 손끝 촉각값을 주기적으로 출력하고 CSV로 저장합니다.

움직임 명령은 보내지 않습니다(촉각 센서를 켜는 설정만 보냄). 손가락을 손으로 눌러 보거나,
같은 COM 포트를 두 프로그램이 동시에 열 수는 없으므로, revo2_move.py 등을 실행하는 동안에는 켜 둘 수 없습니다.

예)
  revo2_monitor.py --port COM8                 # Ctrl+C까지, 10Hz
  revo2_monitor.py --port COM8 --seconds 20 --hz 20
  revo2_monitor.py --port COM8 --no-touch      # 모터 값만
"""

import argparse
import asyncio
import time

from revo2_hand import (FINGERS, TOUCH_FINGERS, add_connection_args, describe_hand, float_range, new_csv,
                        open_hand, run, state_name)

TOUCH_FIELDS = ("normal_force1", "tangential_force1", "tangential_direction1", "self_proximity1",
                "mutual_proximity", "status")


def csv_header(with_touch):
    header = ["t_s"]
    for kind in ("pos", "speed", "current", "state"):
        header += ["{}_{}".format(kind, n) for n in FINGERS]
    if with_touch:
        header += ["{}_{}".format(f, n) for n in TOUCH_FINGERS for f in TOUCH_FIELDS]
    return header


def csv_row(elapsed, status, touch):
    row = ["{:.3f}".format(elapsed)] + list(status.positions) + list(status.speeds) + list(status.currents)
    row += [state_name(s) for s in status.states]
    for item in touch or []:
        row += [getattr(item, f) for f in TOUCH_FIELDS]
    return row


def line(elapsed, status, touch):
    text = "t={:6.2f}s 위치[{}] 전류[{}]".format(
        elapsed, " ".join("{:>4}".format(p) for p in status.positions),
        " ".join("{:>4}".format(c) for c in status.currents))
    moving = [n for n, s in zip(FINGERS, status.states) if state_name(s) != "Idle"]
    if moving:
        text += " 상태[{}]".format(", ".join("{} {}".format(n, state_name(status.states[FINGERS.index(n)]))
                                           for n in moving))
    if touch is not None:
        text += " 촉각힘[{}] 근접[{}]".format(" ".join("{:>4}".format(t.normal_force1) for t in touch),
                                          " ".join("{:>4}".format(t.self_proximity1) for t in touch))
    return text


async def monitor(args):
    async with open_hand(args.port, args.id) as hand:
        print("손:", describe_hand(hand))
        with_touch = args.touch and hand.has_touch
        if args.touch and not hand.has_touch:
            print("이 손은 정전용량 촉각 모델이 아니어서 모터 값만 기록합니다.")
        if with_touch:
            await hand.enable_touch()
        print("배열 순서 — 위치/전류: 엄지굽힘 엄지보조 검지 중지 약지 소지 | 촉각: 엄지 검지 중지 약지 소지")
        handle = None
        if args.save:
            path, handle, writer = new_csv("monitor", csv_header(with_touch))
            print("기록 파일:", path)
        period = 1.0 / args.hz
        start = time.monotonic()
        try:
            while args.seconds == 0 or time.monotonic() - start < args.seconds:
                tick = time.monotonic()
                status = await hand.status()
                touch = await hand.touch() if with_touch else None
                elapsed = tick - start
                print(line(elapsed, status, touch), flush=True)
                if handle is not None:
                    writer.writerow(csv_row(elapsed, status, touch))
                await asyncio.sleep(max(0.0, period - (time.monotonic() - tick)))
        finally:
            if handle is not None:
                handle.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_connection_args(parser)
    parser.add_argument("--hz", type=float_range(1, 30), default=10, help="초당 읽기 횟수 (1~30, 기본 10)")
    parser.add_argument("--seconds", type=float_range(0, 3600), default=0, help="기록 시간 초 (0이면 Ctrl+C까지)")
    parser.add_argument("--no-touch", dest="touch", action="store_false", help="촉각값은 읽지 않음")
    parser.add_argument("--no-save", dest="save", action="store_false", help="CSV로 저장하지 않음")
    args = parser.parse_args(argv)
    run(parser, monitor(args), ctrl_c_ends=True)


if __name__ == "__main__":
    main()
