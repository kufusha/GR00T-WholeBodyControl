import os
import time

import xrobotoolkit_sdk as xrt
from revo2_trigger import Revo2Trigger


def main():
    os.environ.pop("REVO2_COMMAND_FIFO", None)
    trigger = Revo2Trigger()

    xrt.init()
    try:
        print("Press Ctrl+C to exit.", flush=True)
        while True:
            trigger.update(xrt.get_right_trigger())
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        xrt.close()


if __name__ == "__main__":
    main()
