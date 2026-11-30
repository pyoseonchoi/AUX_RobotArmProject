"""Nero 손목에 연결된 Revo2 Touch를 조회하고 선택적으로 검지를 한 번 왕복합니다."""

import argparse
import time

from nero_read_status import connect_nero


# SDK position arrays use [thumb, thumb aux, index, middle, ring, pinky].
# FingerId.Index is a command ID, not a zero-based array index.
INDEX_SLOT = 2
STEP = 80
TOLERANCE = 15
DURATION_MS = 1200


def find_hand(hand, side):
    for candidate in ([side] if side else ["left", "right"]):
        # Pin all reads and writes to the same address, including on timeout.
        hand.set_hand_side(candidate)
        info = hand.get_device_info()
        if info is not None:
            return info
    raise RuntimeError("손의 장치 정보 응답이 없습니다. 손 전원과 AgileX 손목 변환 보드 연결을 확인하세요.")


def motor_feedback(hand):
    status = hand.get_motor_status()
    if status is None or len(status.positions) != 6 or len(status.states) != 6:
        raise RuntimeError("손의 6축 위치와 모터 상태를 읽을 수 없습니다.")
    return status


def move_index(hand, sdk):
    if hand.get_finger_unit_mode() != sdk.FingerUnitMode.Normalized:
        raise RuntimeError("정규화 위치 모드(0~1000)를 확인할 수 없어 테스트를 중단합니다.")
    status = motor_feedback(hand)
    start = status.positions[INDEX_SLOT]
    if not 0 <= start <= 1000 or any(state != sdk.MotorState.Idle for state in status.states):
        raise RuntimeError("손이 정지 상태이고 검지 위치가 0~1000일 때 실행하세요.")
    # Prefer opening. Near fully open, flex slightly instead.
    target = start - STEP if start >= STEP else start + STEP
    print(f"검지 목표 {start} → {target} → {start} (각 {DURATION_MS} ms)", flush=True)
    try:
        for goal in (target, start):
            hand.set_finger_position_with_millis(hand.FingerId.Index, goal, DURATION_MS)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                status = motor_feedback(hand)
                state = status.states[INDEX_SLOT]
                position = status.positions[INDEX_SLOT]
                if state not in (sdk.MotorState.Idle, sdk.MotorState.Running):
                    raise RuntimeError(f"검지 모터 상태 이상 ({state})")
                if state == sdk.MotorState.Idle and abs(position - goal) <= TOLERANCE:
                    print(f"검지 도달 확인 (목표 {goal}, 실측 {position})")
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError(f"검지 목표 {goal} 도달 시간 초과 (마지막 실측 {position})")
    except (Exception, KeyboardInterrupt):
        # A write can time out silently. Keep the stop on the same finger/hand.
        print("테스트 중단. 검지 속도 0을 요청합니다. 현장에서 정지를 확인하세요.", flush=True)
        hand.set_finger_speed(hand.FingerId.Index, 0)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", default="0", help="Windows USB-CAN 채널 (기본 0)")
    parser.add_argument("--side", choices=("left", "right"), help="조회할 손 (기본은 왼손부터 탐색)")
    parser.add_argument("--move", action="store_true", help="손가락 주변을 비운 뒤 검지 왕복 실행")
    args = parser.parse_args()
    try:
        import bc_stark_sdk.main_mod as sdk
    except ImportError as exc:
        parser.exit(1, f"손 SDK를 불러올 수 없습니다 ({exc}). 설치 명령: python -m pip install bc-stark-sdk\n")

    robot = None
    try:
        robot, version, _ = connect_nero(args.channel)
        print(f"Nero 응답 확인 (채널 {args.channel}, 펌웨어 {version})", flush=True)
        hand = robot.init_effector(robot.OPTIONS.EFFECTOR.REVO2_TOUCH)
        info = find_hand(hand, args.side)
        print(f"손 응답 확인 ({hand.hand_side}, 0x{hand.slave_id:02X}, {info.hardware_type}, FW {info.firmware_version})")
        if info.hardware_type not in (
            sdk.StarkHardwareType.Revo2Touch, sdk.StarkHardwareType.Revo2TouchPressure,
            sdk.StarkHardwareType.Revo2TouchForce3D, sdk.StarkHardwareType.Revo2TouchArrayPressure,
        ):
            raise RuntimeError("응답 장치가 Revo2 Touch 계열인지 확인하세요.")
        status = motor_feedback(hand)
        print("위치 (엄지 굽힘, 엄지 보조, 검지, 중지, 약지, 소지)", list(status.positions))
        if args.move:
            move_index(hand, sdk)
    except KeyboardInterrupt:
        parser.exit(130, "사용자가 테스트를 중단했습니다.\n")
    except Exception as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        if robot is not None:
            robot.disconnect()


if __name__ == "__main__":
    main()
