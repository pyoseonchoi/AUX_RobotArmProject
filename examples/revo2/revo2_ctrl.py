"""Control one directly connected Revo2 using the BrainCo Python SDK."""

import argparse
import asyncio
import logging

from bc_stark_sdk import main_mod as libstark


logger = logging.getLogger(__name__)

REVO2_MODELS = (
    libstark.StarkHardwareType.Revo2Basic,
    libstark.StarkHardwareType.Revo2Touch,
    libstark.StarkHardwareType.Revo2TouchPressure,
    libstark.StarkHardwareType.Revo2TouchForce3D,
    libstark.StarkHardwareType.Revo2TouchArrayPressure,
    libstark.StarkHardwareType.Revo2VisionTouch,
)


async def get_and_display_motor_status(client, slave_id):
    """Get and display motor status information

    Args:
        client: Modbus client instance
        slave_id: Device ID
    """
    logger.debug("get_motor_status")
    status: libstark.MotorStatusData = await client.get_motor_status(slave_id)

    # Display detailed status information
    # logger.info(f"positions: {list(status.positions)}")  # Position
    # logger.info(f"speeds: {list(status.speeds)}")        # Speed
    # logger.info(f"currents: {list(status.currents)}")    # Current
    # logger.info(f"states: {list(status.states)}")        # State
    logger.info(f"Finger status: {status.description}")


async def setup_touch_sensors(client, slave_id):
    """
    Configure and enable tactile sensors

    Args:
        client: Modbus client instance
        slave_id: Device ID
    """
    # Enable tactile sensor function (disabled by default on startup)
    bits = 0x1F  # 0x1F: Enable all tactile sensors on five fingers
    await client.touch_sensor_setup(slave_id, bits)
    await asyncio.sleep(1)  # Wait for tactile sensors to be ready

    # Verify sensor enabled status
    bits = await client.get_touch_sensor_enabled(slave_id)
    logger.info(f"Touch Sensor Enabled: {(bits & 0x1F):05b}")

    if bits & 0x1F != 0x1F:
        raise RuntimeError("Expected all five capacitive sensors to be enabled.")

    # Get tactile sensor firmware version (can only be obtained after enabling)
    touch_fw_versions = await client.get_touch_sensor_fw_versions(slave_id)
    logger.info(f"Touch Fw Versions: {touch_fw_versions}")


async def read_touch(client, slave_id):
    await setup_touch_sensors(client, slave_id)
    samples = await client.get_touch_sensor_status(slave_id)
    if len(samples) != 5:
        raise RuntimeError(f"Expected five touch readings, received {len(samples)}")
    for finger, sample in zip(("thumb", "index", "middle", "ring", "pinky"), samples):
        print(f"{finger}: {sample.description}")


async def run(args):
    devices = await libstark.auto_detect(scan_all=True, port=args.port, protocol="Modbus")
    matches = [device for device in devices if args.id is None or device.slave_id == args.id]
    if len(matches) != 1:
        found = ", ".join(f"{d.port_name}/0x{d.slave_id:02x}" for d in devices)
        raise RuntimeError(f"Select one hand with --port and --id. Detected: {found or 'none'}")

    device = matches[0]
    client = await libstark.init_from_detected(device)
    try:
        slave_id = device.slave_id
        info = await client.get_device_info(slave_id)
        print(f"{device.port_name}/0x{slave_id:02x}: {info.description}")
        if info.hardware_type not in REVO2_MODELS:
            raise RuntimeError("This example requires a Revo2 hand.")
        if args.positions is not None:
            if await client.get_finger_unit_mode(slave_id) != libstark.FingerUnitMode.Normalized:
                raise RuntimeError("Position commands require normalized units (0..1000).")
            await client.set_finger_positions_and_durations(slave_id, args.positions, [1200] * 6)
            await asyncio.sleep(1.2)
        if args.touch:
            if info.hardware_type != libstark.StarkHardwareType.Revo2Touch:
                raise RuntimeError("--touch requires the capacitive Revo2 Touch model.")
            await read_touch(client, slave_id)
        await get_and_display_motor_status(client, slave_id)
    finally:
        await libstark.close_device_handler(client)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="RS485 serial port, e.g. COM5")
    parser.add_argument("--id", type=lambda value: int(value, 0), help="slave ID, e.g. 0x7f")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--touch", action="store_true", help="enable and read the capacitive sensors")
    action.add_argument("--positions", nargs=6, type=int, metavar="POS",
                        help="send six normalized positions (0..1000) over 1200 ms")
    args = parser.parse_args()
    if args.positions and any(p < 0 or p > 1000 for p in args.positions):
        parser.error("each position must be in 0..1000")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        asyncio.run(run(args))
    except (RuntimeError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
