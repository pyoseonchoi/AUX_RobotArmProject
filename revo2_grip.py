"""Revo2 잡기 테스트: 손가락을 천천히 굽히다가 물체에 닿으면 그 손가락을 그 자리에서 멈춥니다.

기본 순서: 검지·중지·약지·소지를 먼저 굽히고, 그 손가락들이 멈춘 뒤 엄지(굽힘 축)를 굽혀 감싸 쥡니다.
엄지 보조(회전) 축은 움직이지 않으니, 필요하면 먼저 revo2_move.py로 맞춰 두세요.

접촉 판단(먼저 걸리는 것): 목표 전에 멈춤(펌웨어가 막혀서 세움), 모터 상태 Stall,
손끝 촉각 수직힘이 시작값보다 --force 이상 커짐, 모터 전류가 --current 이상.
접촉하면 그 위치를 유지하고(--squeeze-current를 주면 그 전류로 계속 쥠),
--hold초 뒤 처음 위치로 다시 폅니다(--no-release면 쥔 채로 끝냄).

예)
  revo2_grip.py --port COM8                                  # 네 손가락 → 엄지
  revo2_grip.py --port COM8 --thumb-with-fingers             # 엄지도 처음부터 같이
  revo2_grip.py --port COM8 --fingers index middle --close 600 --speed 150   # 엄지 없이
  revo2_grip.py --port COM8 --squeeze-current 200 --hold 3

물체를 손바닥 쪽에 대고 실행하세요. 실패하거나 Ctrl+C로 중단하면 손가락에 정지(속도 0)를 보내고
펴지는 않습니다(쥔 물체가 떨어지지 않게). 모든 측정값과 판단은 data/revo2/grip_*.csv에 남습니다.
"""

import argparse
import asyncio
import time

from revo2_hand import (FINGER_KO, FINGERS, POSITION_RANGE, TOLERANCE, TOUCH_FINGERS, HandError,
                        add_connection_args, check_ready, describe_hand, finger_id, float_range, int_range, is_state,
                        new_csv, open_hand, run, state_name, wait_until_reached)

SENSOR_OF = {"thumb": 0, "index": 1, "middle": 2, "ring": 3, "pinky": 4}  # thumb_aux has no sensor.
HOLD_MS = 100            # Duration of the "stay where you are" position command.
START_IGNORE_S = 0.3     # Ignore current/Idle checks right after the start: currents of -120..-280 at 0.1 s.
STOPPED_SAMPLES = 2      # Idle short of the goal this many readings in a row = blocked.
RELEASE_MS = 1000
# 2026-11-30 grip logs (grip_20261130_215700/215738): on contact the firmware stopped each finger and
# reported Idle, not Stall, with the current back near 0 within one reading. Peaks before the stop were
# 267..474 and fingertip forces only 5..91, so the current/force thresholds missed most contacts; the
# fingers then sat Idle short of the goal until the 8 s timeout. "Idle short of the goal" is now contact.
# Thresholds, from all grip logs up to 2026-11-30 22:28 (speed 200): while a finger was still closing at
# full speed its current reached 379, and one reading of 496 (middle, grip_20261130_222655) stopped it
# with nothing there; the fingertip force rose up to 67 with no contact. Defaults are now 600 and 120;
# real contacts are still caught by the firmware stop.
RECHECK_WAIT_S = 0.15    # After pushing a stopped finger again, give it this long to start moving.


def grip_phases(closing, thumb_with_fingers):
    """Fingers first, then the thumb flex wraps over them, unless asked to move together."""
    if thumb_with_fingers or "thumb" not in closing or closing == ["thumb"]:
        return [closing]
    return [[n for n in closing if n != "thumb"], ["thumb"]]


def contact_reason(name, status, touch, baseline, args, elapsed):
    i = FINGERS.index(name)
    if is_state(status.states[i], "Stall"):
        return "막힘(Stall)"
    sensor = SENSOR_OF.get(name)
    if touch is not None and sensor is not None:
        rise = touch[sensor].normal_force1 - baseline[sensor]
        if rise >= args.force:
            return "촉각 수직힘 +{}".format(rise)
    if elapsed >= START_IGNORE_S and abs(status.currents[i]) >= args.current:
        return "전류 {}".format(status.currents[i])
    return None


class GripLog:
    """Every reading and decision of one grip run, in data/revo2/grip_*.csv."""

    def __init__(self, args):
        header = (["t_s", "phase"] + ["pos_" + n for n in FINGERS] + ["current_" + n for n in FINGERS]
                  + ["state_" + n for n in FINGERS] + ["force_" + n for n in TOUCH_FINGERS] + ["event"])
        self.path, self.handle, self.writer = new_csv("grip", header)
        self.begin = time.monotonic()
        self.event("start", " ".join("{}={}".format(k, v) for k, v in sorted(vars(args).items())))

    def row(self, phase, status, touch, event=""):
        self.writer.writerow(["{:.3f}".format(time.monotonic() - self.begin), phase] + list(status.positions)
                             + list(status.currents) + [state_name(s) for s in status.states]
                             + ([t.normal_force1 for t in touch] if touch is not None else [""] * 5) + [event])

    def event(self, phase, text):
        self.writer.writerow(["{:.3f}".format(time.monotonic() - self.begin), phase] + [""] * 23 + [text])
        self.handle.flush()

    def close(self):
        self.handle.close()


async def close_until_contact(hand, args, start, goals, closing, use_touch, baseline, log, phase="close"):
    """Close ``closing`` toward ``goals``; hold each finger where it touches.

    ``goals`` holds every finger's target; a held finger's entry becomes its held position.
    A finger that stopped without moving from ``start`` is not called a contact (the command
    may not have been applied); it runs into the timeout instead.
    Returns ({finger: (result, reason, position, seconds)}, {finger: peak |current|}).
    """
    results, peak, idle = {}, {n: 0 for n in closing}, {n: 0 for n in closing}
    pushed_again = {}  # finger -> elapsed time of its re-push; its Idle readings count only after that.
    if phase == "close":
        await hand.call("set_finger_positions_and_speeds", list(goals), [args.speed] * 6)
    else:
        # Later phase: other fingers already hold, so only these fingers get a command.
        for name in closing:
            await hand.call("set_finger_position_with_speed", finger_id(name), goals[FINGERS.index(name)],
                            args.speed)
    log.event(phase, "{} to {} speed={}".format(closing, [goals[FINGERS.index(n)] for n in closing], args.speed))
    begin = time.monotonic()
    active = list(closing)
    while active:
        elapsed = time.monotonic() - begin
        status = await hand.status()
        touch = await hand.touch() if use_touch else None
        log.row(phase, status, touch)
        for name in list(active):
            i = FINGERS.index(name)
            position = status.positions[i]
            peak[name] = max(peak[name], abs(status.currents[i]))
            settled = (elapsed >= START_IGNORE_S and is_state(status.states[i], "Idle")
                       and elapsed - pushed_again.get(name, -1.0) >= RECHECK_WAIT_S)
            idle[name] = idle[name] + 1 if settled else 0
            reason = contact_reason(name, status, touch, baseline, args, elapsed)
            if reason is None and settled and abs(position - goals[i]) <= TOLERANCE:
                results[name] = ("접촉 없음", "목표 {} 도달".format(goals[i]), position, elapsed)
                log.event("no_contact", "{} reached {}".format(name, position))
                active.remove(name)
                continue
            if reason is None and idle[name] >= STOPPED_SAMPLES and abs(position - start[i]) > TOLERANCE:
                if args.recheck and name not in pushed_again:
                    # The firmware may also stop a finger that is not blocked; push once more to tell.
                    await hand.call("set_finger_position_with_speed", finger_id(name), goals[i], args.speed)
                    pushed_again[name], idle[name] = elapsed, 0
                    log.event("recheck", "{} stopped at {}, pushed again".format(name, position))
                    continue
                reason = "목표 {} 전에 멈춤{}".format(goals[i], " (다시 밀어도 멈춤)" if name in pushed_again else "")
            if reason:
                if args.squeeze_current:
                    await hand.call("set_finger_current", finger_id(name), args.squeeze_current)
                else:
                    await hand.call("set_finger_position_with_millis", finger_id(name), position, HOLD_MS)
                goals[i] = position
                results[name] = ("접촉", reason, position, elapsed)
                log.event("contact", "{} {} at {}".format(name, reason, position))
                active.remove(name)
        if active and elapsed > args.timeout:
            def late(name):
                i = FINGERS.index(name)
                still = abs(status.positions[i] - start[i]) <= TOLERANCE
                return "{} 위치 {}{}".format(FINGER_KO[name], status.positions[i],
                                             " (출발 위치에서 움직이지 않음)" if still else "")
            raise HandError("{:g}초 안에 끝나지 않았습니다: {}".format(args.timeout, ", ".join(late(n) for n in active)))
        await asyncio.sleep(0.02)
    return results, peak


async def grip(args):
    async with open_hand(args.port, args.id) as hand:
        print("손:", describe_hand(hand))
        log = GripLog(args)
        print("기록 파일:", log.path)
        try:
            await grip_with_log(hand, args, log)
        except BaseException as exc:
            log.event("error", "{}: {}".format(type(exc).__name__, exc))
            raise
        finally:
            log.close()


async def grip_with_log(hand, args, log):
    status = await check_ready(hand)
    start = list(status.positions)
    use_touch = args.force > 0 and hand.has_touch
    baseline = None
    if use_touch:
        await hand.enable_touch()
        baseline = [t.normal_force1 for t in await hand.touch()]
        print("촉각 시작값(수직힘, 엄지~소지):", baseline)
    elif args.force > 0:
        print("촉각 센서가 없는 모델이라 전류와 Stall로만 접촉을 판단합니다.")
    log.row("ready", status, None, "baseline={}".format(baseline))
    closing = [n for n in args.fingers if args.close > start[FINGERS.index(n)] + TOLERANCE]
    if not closing:
        print("고른 손가락이 이미 {} 이상 굽혀져 있습니다. 명령을 보내지 않습니다.".format(args.close))
        return
    phases = grip_phases(closing, args.thumb_with_fingers)
    print("굽히기 (속도 {}, 최대 {}): {}".format(args.speed, args.close, " → ".join(
        ", ".join("{} {}".format(FINGER_KO[n], start[FINGERS.index(n)]) for n in phase) for phase in phases)))
    print("접촉 기준: 목표 전 멈춤 / Stall / 촉각 +{} / 전류 {}".format(
        args.force if use_touch else "-", args.current), flush=True)
    goals = list(start)  # Each finger's current target; a held finger's becomes where it stopped.
    try:
        for k, phase in enumerate(phases):
            for name in phase:
                goals[FINGERS.index(name)] = args.close
            results, peak = await close_until_contact(hand, args, start, goals, phase, use_touch, baseline, log,
                                                      phase="close" if k == 0 else "thumb")
            for name in phase:
                result, reason, position, at = results[name]
                print("  {:<6} {} — {}, 위치 {}, {:.2f}초, 최대 전류 {}".format(
                    FINGER_KO[name], result, reason, position, at, peak[name]), flush=True)
        if args.hold > 0:
            print("{:g}초 유지{}".format(args.hold, " (전류 {}로 쥠)".format(args.squeeze_current)
                                      if args.squeeze_current else ""), flush=True)
            log.event("hold", "{:g} s".format(args.hold))
            end, shown = time.monotonic() + args.hold, 0.0
            while time.monotonic() < end:
                status = await hand.status()
                touch = await hand.touch() if use_touch else None
                log.row("hold", status, touch)
                if time.monotonic() >= shown:
                    shown = time.monotonic() + 0.5
                    print("  " + "  ".join("{} 위치{:>5} 전류{:>5}{}".format(
                        FINGER_KO[n], status.positions[FINGERS.index(n)], status.currents[FINGERS.index(n)],
                        "" if touch is None or n not in SENSOR_OF else " 힘{:>4}".format(
                            touch[SENSOR_OF[n]].normal_force1)) for n in closing), flush=True)
                await asyncio.sleep(0.05)
    except BaseException:
        print("실패 또는 중단. 손가락에 정지(속도 0)를 보냅니다. 펴지는 않습니다. 현장에서 확인하세요.", flush=True)
        await hand.stop(closing)
        raise
    if not args.release:
        if args.squeeze_current:
            # Do not leave a current command running after the script ends.
            status = await hand.status()
            for name in closing:
                await hand.call("set_finger_position_with_millis", finger_id(name),
                                status.positions[FINGERS.index(name)], HOLD_MS)
            print("전류로 쥐기를 끝내고 지금 위치를 유지하도록 바꿨습니다.")
        log.event("end", "kept closed")
        print("쥔 채로 끝냅니다. 처음 위치로 펴려면:\n  .\\.venv\\Scripts\\python.exe revo2_move.py --port {} "
              "--positions {}".format(hand.port, " ".join(str(p) for p in start)))
        return
    print("유지 시간 {:g}초가 끝나 처음 위치로 폅니다 (펴지 않으려면 --no-release, 더 오래 쥐려면 --hold 10).".format(
        args.hold), flush=True)
    log.event("release", "to {}".format(start))
    try:
        await hand.call("set_finger_positions_and_durations", start, [RELEASE_MS] * 6)
        await wait_until_reached(hand, start, closing, timeout=5.0)
    except BaseException:
        await hand.stop(closing)
        raise
    log.row("released", await hand.status(), None)
    print("펴기 완료")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_connection_args(parser)
    parser.add_argument("--fingers", nargs="+", choices=FINGERS,
                        default=["thumb", "index", "middle", "ring", "pinky"],
                        help="굽힐 손가락 (기본: thumb index middle ring pinky. thumb은 엄지 굽힘 축)")
    parser.add_argument("--thumb-with-fingers", action="store_true",
                        help="엄지를 네 손가락과 동시에 굽힘 (기본: 네 손가락이 멈춘 뒤 엄지)")
    parser.add_argument("--close", type=int_range(1, POSITION_RANGE[1]), default=700,
                        help="접촉이 없을 때 굽힐 최대 위치 (기본 700)")
    parser.add_argument("--speed", type=int_range(1, 1000), default=200, help="굽히는 속도 1~1000 (기본 200)")
    parser.add_argument("--force", type=int_range(0, 100000), default=120,
                        help="접촉으로 볼 촉각 수직힘 증가량 (0이면 촉각 미사용, 기본 120)")
    parser.add_argument("--current", type=int_range(1, 1000), default=600,
                        help="접촉으로 볼 전류 (기본 600, 1000이면 사실상 전류 미사용)")
    parser.add_argument("--no-recheck", dest="recheck", action="store_false",
                        help="목표 전에 멈춘 손가락을 한 번 더 밀어 확인하지 않음")
    parser.add_argument("--squeeze-current", type=int_range(0, 1000), default=0,
                        help="접촉 후 이 전류로 계속 쥠 (0이면 접촉 위치 유지, 기본 0)")
    parser.add_argument("--hold", type=float_range(0, 30), default=2.0, help="쥔 상태 유지 시간 초 (기본 2)")
    parser.add_argument("--timeout", type=float_range(1, 30), default=8.0,
                        help="굽히기 단계(네 손가락, 엄지)마다 시간 한도 초 (기본 8)")
    parser.add_argument("--no-release", dest="release", action="store_false", help="끝나도 펴지 않음")
    args = parser.parse_args(argv)
    args.fingers = list(dict.fromkeys(args.fingers))
    run(parser, grip(args))


if __name__ == "__main__":
    main()
