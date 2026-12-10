#!/usr/bin/env python3
import sys
import signal
from time import sleep
from gpiozero import OutputDevice

PUMP_PIN = 17
ACTIVE_HIGH = True
HARD_CEILING = 60.0

pump = OutputDevice(PUMP_PIN, active_high=ACTIVE_HIGH, initial_value=False)


def shutoff(*_):
    pump.off()
    print("\npump OFF (stopped)")
    sys.exit(0)


signal.signal(signal.SIGINT, shutoff)
signal.signal(signal.SIGTERM, shutoff)


def continuous(seconds):
    seconds = min(seconds, HARD_CEILING)
    print(f"pump ON for {seconds:.0f}s straight -- watch the outlet, Ctrl-C to stop early")
    pump.on()
    for elapsed in range(int(seconds)):
        sleep(1)
        print(f"  ...{elapsed + 1}s")
    pump.off()
    print("pump OFF (done)")


def pulse(cycles=5, on_time=5, off_time=2):
    print(f"pulsing: {cycles}x ({on_time}s on / {off_time}s off) -- watch the outlet")
    for i in range(cycles):
        print(f"  cycle {i + 1}/{cycles}: ON")
        pump.on()
        sleep(on_time)
        pump.off()
        print(f"  cycle {i + 1}/{cycles}: off, pausing {off_time}s")
        sleep(off_time)
    print("done")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--pulse" in args:
        pulse()
    else:
        duration = float(args[0]) if args else 30.0
        continuous(duration)
