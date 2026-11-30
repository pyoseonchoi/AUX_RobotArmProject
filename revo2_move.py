"""Revo2 손가락 구동: 기본은 목표 위치로 이동, 옵션으로 이동 속도 지정·속도 구동·전류 구동.

위치 이동 (도착을 확인하고 끝남. 0=펴짐, 1000=완전히 굽힘)
  revo2_move.py --port COM8 --positions 399 399 300 0 0 0     # 6축 전부 (엄지굽힘 엄지보조 검지 중지 약지 소지)
  revo2_move.py --port COM8 --finger index --position 300       # 고른 손가락만 (여러 개 가능)
  revo2_move.py --port COM8 --finger index middle --position 500 --speed 100   # 이동 속도 지정 (1~1000)
  revo2_move.py --port COM8 --open                              # 모두 펴기 (--finger를 주면 그 손가락만)
  이동 시간은 기본 1200ms(--duration-ms 1~2000). --speed를 주면 시간 대신 속도로 움직입니다.

속도 구동 (목표 위치 없이 그 속도로 계속, +굽힘 -펴짐)
  revo2_move.py --port COM8 --finger index --velocity 200 --seconds 1

전류 구동 (그 전류=미는 힘으로 계속, +굽힘 -펴짐)
  revo2_move.py --port COM8 --finger index middle --current 150 --seconds 1

속도·전류 구동은 --seconds(최대 5초)가 끝나거나, 끝 위치(5 이하/995 이상)·막힘(Stall)에 닿으면 멈춥니다.
어느 방식이든 실패하거나 Ctrl+C로 중단하면 움직이던 손가락에 정지(속도 0)를 보냅니다.
"""

import argparse
import asyncio
import time

from revo2_hand import (DURATION_RANGE, FINGER_KO, FINGERS, POSITION_RANGE, SIGNED_RANGE, TOLERANCE,
                        add_connection_args, check_ready, describe_hand, finger_id, float_range, int_range,
                        is_state, open_hand, run, six_values, state_name, status_table, wait_until_reached)

DEFAULT_DURATION_MS = 1200
DURATION_TIMEOUT_S = 5.0   # --duration-ms is at most 2 s.
SPEED_TIMEOUT_S = 15.0     # Slow --speed values take longer; the speed unit is not documented.
END_MARGIN = 5             # Drive: stop a finger this close to 0 or 1000 in the driven direction.
PRINT_EVERY_S = 0.1


# Position moves ---------------------------------------------------------------------------------

def plan_goals(start, args):
    """(six goals, fingers that move) from the command line and the current positions."""
    goals = list(start)
    if args.positions is not None:
        goals = list(args.positions)
    else:
        value = 0 if args.open else args.position
        for name in args.finger or FINGERS:
            goals[FINGERS.index(name)] = value
    moving = [n for n, s, g in zip(FINGERS, start, goals) if abs(s - g) > TOLERANCE]
    return goals, moving


async def send_position(hand, goals, moving, args):
    # --positions always sends all six, so fingers within TOLERANCE are corrected too.
    if args.finger and len(moving) == 1:
        name = moving[0]
        goal = goals[FINGERS.index(name)]
        if args.speed is not None:
            await hand.call("set_finger_position_with_speed", finger_id(name), goal, args.speed)
        else:
            await hand.call("set_finger_position_with_millis", finger_id(name), goal, args.duration_ms)
    elif args.speed is not None:
        await hand.call("set_finger_positions_and_speeds", goals, [args.speed] * 6)
    else:
        await hand.call("set_finger_positions_and_durations", goals, [args.duration_ms] * 6)


async def move_to_position(hand, args):
    start = (await check_ready(hand)).positions
    goals, moving = plan_goals(start, args)
    if not moving:
        print("이미 목표 위치입니다 (허용 오차 {}). 명령을 보내지 않습니다.".format(TOLERANCE))
        return
    for name in moving:
        i = FINGERS.index(name)
        print("  {}: {} → {}".format(FINGER_KO[name], start[i], goals[i]))
    print("이동 속도 {}".format(args.speed) if args.speed is not None else "이동 시간 {} ms".format(args.duration_ms))
    timeout = args.timeout or (SPEED_TIMEOUT_S if args.speed is not None else DURATION_TIMEOUT_S)
    try:
        await send_position(hand, goals, moving, args)
        status = await wait_until_reached(hand, goals, moving, timeout)
    except BaseException:
        print("이동 실패 또는 중단. 움직이던 손가락에 정지(속도 0)를 보냅니다. 현장에서 정지를 확인하세요.", flush=True)
        await hand.stop(moving)
        raise
    print("도착 확인")
    print(status_table(status))


# Speed / current drive -------------------------------------------------------------------------

def reached_end(name, status, value):
    i = FINGERS.index(name)
    position = status.positions[i]
    if is_state(status.states[i], "Stall"):
        return "막힘(Stall)"
    if value > 0 and position >= 1000 - END_MARGIN:
        return "굽힘 끝"
    if value < 0 and position <= END_MARGIN:
        return "펴짐 끝"
    return None


async def drive(hand, args):
    if args.velocity is not None:
        command, value, label = "set_finger_speed", args.velocity, "속도"
    else:
        command, value, label = "set_finger_current", args.current, "전류"
    await check_ready(hand)
    print("{} {}로 {} 구동, 최대 {:g}초".format(label, value, ", ".join(FINGER_KO[n] for n in args.finger),
                                         args.seconds))
    active, stopped = list(args.finger), {}
    try:
        for name in active:
            await hand.call(command, finger_id(name), value)
        start = time.monotonic()
        last_print = -1.0
        while active and time.monotonic() - start < args.seconds:
            status = await hand.status()
            elapsed = time.monotonic() - start
            if elapsed - last_print >= PRINT_EVERY_S:
                last_print = elapsed
                print("  t={:4.2f}s  ".format(elapsed) + "  ".join(
                    "{} 위치{:>5} 전류{:>5} {}".format(FINGER_KO[n], status.positions[i], status.currents[i],
                                                     state_name(status.states[i]))
                    for n, i in ((n, FINGERS.index(n)) for n in args.finger)), flush=True)
            for name in list(active):
                reason = reached_end(name, status, value)
                if reason:
                    await hand.stop([name])
                    active.remove(name)
                    stopped[name] = "{} ({:.2f}초)".format(reason, elapsed)
            await asyncio.sleep(0.02)
    except BaseException:
        print("실패 또는 중단. 정지(속도 0)를 보냅니다. 현장에서 정지를 확인하세요.", flush=True)
        await hand.stop(args.finger)
        raise
    await hand.stop(active)
    for name in active:
        stopped[name] = "시간 종료 ({:g}초)".format(args.seconds)
    await asyncio.sleep(0.2)
    for name in args.finger:
        print("{} 정지: {}".format(FINGER_KO[name], stopped[name]))
    print(status_table(await hand.status()))


async def move(args):
    async with open_hand(args.port, args.id) as hand:
        print("손:", describe_hand(hand))
        if args.velocity is not None or args.current is not None:
            await drive(hand, args)
        else:
            await move_to_position(hand, args)


def parse_args(parser, argv):
    args = parser.parse_args(argv)
    is_drive = args.velocity is not None or args.current is not None
    if args.positions is not None:
        try:
            args.positions = six_values(args.positions, *POSITION_RANGE, "--positions")
        except (argparse.ArgumentTypeError, ValueError) as exc:
            parser.error(str(exc))
        if args.finger:
            parser.error("--positions는 6축을 모두 지정하므로 --finger와 함께 쓰지 않습니다.")
    if (args.position is not None or is_drive) and not args.finger:
        parser.error("--position, --velocity, --current는 --finger로 손가락을 고르세요.")
    if is_drive:
        if args.speed is not None or args.duration_ms is not None:
            parser.error("--speed와 --duration-ms는 위치 이동(--positions/--position/--open)에만 씁니다.")
        if 0 in (args.velocity, args.current):
            parser.error("구동 값 0은 정지와 같습니다. 0이 아닌 값을 지정하세요.")
        if args.seconds is None:
            args.seconds = 1.0
    else:
        if args.seconds is not None:
            parser.error("--seconds는 --velocity/--current 구동에만 씁니다.")
        if args.duration_ms is None:
            args.duration_ms = DEFAULT_DURATION_MS
    if args.finger:
        args.finger = list(dict.fromkeys(args.finger))
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_connection_args(parser)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--positions", nargs=6, metavar="P",
                      help="엄지 굽힘, 엄지 보조, 검지, 중지, 약지, 소지 순서의 목표 6개 (각 0~1000)")
    what.add_argument("--position", type=int_range(*POSITION_RANGE), help="--finger로 고른 손가락의 목표 위치 0~1000")
    what.add_argument("--open", action="store_true", help="펴기(위치 0). --finger가 없으면 6축 모두")
    what.add_argument("--velocity", type=int_range(*SIGNED_RANGE),
                      help="속도 구동 -1000~1000 (+굽힘 -펴짐), --seconds 동안")
    what.add_argument("--current", type=int_range(*SIGNED_RANGE),
                      help="전류 구동 -1000~1000 (+굽힘 -펴짐), --seconds 동안")
    parser.add_argument("--finger", nargs="+", choices=FINGERS, help="움직일 손가락 (여러 개 가능)")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--duration-ms", type=int_range(*DURATION_RANGE),
                        help="위치 이동: 목표까지 걸리는 시간 ms (1~2000, 기본 {})".format(DEFAULT_DURATION_MS))
    timing.add_argument("--speed", type=int_range(1, 1000), help="위치 이동: 이동 속도 1~1000 (시간 대신)")
    parser.add_argument("--seconds", type=float_range(0.1, 5.0), help="속도·전류 구동 시간 초 (0.1~5, 기본 1)")
    parser.add_argument("--timeout", type=float_range(0.5, 60),
                        help="위치 이동 도착 확인 시간 초 (기본: 시간 지정 {:g}, 속도 지정 {:g})".format(
                            DURATION_TIMEOUT_S, SPEED_TIMEOUT_S))
    args = parse_args(parser, argv)
    run(parser, move(args))


if __name__ == "__main__":
    main()
