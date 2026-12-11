import math
import os
import time


class Revo2Trigger:
    START = 0.06
    RELEASE = 0.03
    THUMB_WAIT = 0.7
    SEND_INTERVAL = 0.05

    def __init__(self):
        self.path = os.environ.get("REVO2_COMMAND_FIFO")
        self.pipe = None
        self.armed = False
        self.thumb_started = None
        self.last_level = None
        self.last_sent = 0.0

    def send(self, command):
        if self.path is None:
            print(f"[Revo2 入力確認] {command}", flush=True)
            return True

        try:
            if self.pipe is None:
                self.pipe = os.open(self.path, os.O_WRONLY | os.O_NONBLOCK)
            os.write(self.pipe, (command + "\n").encode("ascii"))
            return True
        except OSError as error:
            if self.pipe is not None:
                os.close(self.pipe)
                self.pipe = None
            print(f"[Revo2 送信失敗] {error}", flush=True)
            self.armed = False
            self.thumb_started = None
            self.last_level = None
            return False

    def update(self, value):
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            return

        now = time.monotonic()

        if not self.armed:
            self.armed = value <= self.RELEASE
            return

        if self.thumb_started is None:
            if value >= self.START and self.send("p"):
                self.thumb_started = now
                self.last_level = 0
            return

        if value <= self.RELEASE:
            self.send("o")
            self.thumb_started = None
            self.last_level = None
            return

        if now - self.thumb_started < self.THUMB_WAIT:
            return
        if now - self.last_sent < self.SEND_INTERVAL:
            return

        ratio = max(0.0, (value - self.START) / (1.0 - self.START))
        level = round(ratio * 100) * 10

        if level != self.last_level and self.send(f"r {level}"):
            self.last_level = level
            self.last_sent = now
