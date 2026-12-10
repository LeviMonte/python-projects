#!/usr/bin/env python3
import sys
import signal
from time import sleep
from gpiozero import OutputDevice

PUMP_PIN = 17
ACTIVE_HIGH = True
DEFAULT_SECONDS = 1.0
MAX_SECONDS = 5.0

pump = OutputDevice(PUMP_PIN, active_high=ACTIVE_HIGH, initial_value=False)


def shutoff(*_):
    pump.off()
    print("pump OFF (signal)")
    sys.exit(0)


signal.signal(signal.SIGINT, shutoff)
signal.signal(signal.SIGTERM, shutoff)


def spray(seconds):
    seconds = max(0.0, min(seconds, MAX_SECONDS))
    print(f"pump ON for {seconds}s")
    pump.on()
    sleep(seconds)
    pump.off()
    print("pump OFF")


if __name__ == "__main__":
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SECONDS
    spray(duration)
