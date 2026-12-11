"""Revo2 trigger example: python -m ... <interface> <left|right>.

Install decoupled_wbc in this environment. Enter 0 to arm, then a trigger
value in [0,1]. Ctrl-D stops publishing without issuing an extra motion.
"""
import argparse
import threading
import time
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from decoupled_wbc.control.envs.g1.utils.command_sender import HandCommandSender
from decoupled_wbc.control.envs.g1.utils.state_processor import HandStateProcessor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("interface")
    parser.add_argument("side", choices=("left", "right"))
    args = parser.parse_args()
    ChannelFactoryInitialize(0, args.interface)
    state = HandStateProcessor(args.side == "left")
    sender = HandCommandSender(args.side == "left")
    stop = threading.Event()
    value = None

    def send():
        while not stop.is_set():
            sender.send_command(value, state._prepare_low_state() is not None)
            stop.wait(.01)

    worker = threading.Thread(target=send)
    worker.start()
    try:
        while True:
            try:
                value = [float(input("trigger [0..1]: "))]
            except ValueError:
                value = None
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        stop.set()
        worker.join()


if __name__ == "__main__":
    main()
