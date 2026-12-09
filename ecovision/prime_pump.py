#!/usr/bin/env python3
"""
prime_pump.py -- one-off priming run for the EcoVision pump.

pump_control.py caps runtime at 5s on purpose (that's the safety ceiling for
actual spray triggering later). Priming a dry line needs longer than that,
so this is a separate, deliberately-run-by-hand diagnostic script -- not
meant to be wired into the detection/spray pipeline.

Usage:
    python3 prime_pump.py            # continuous pull, 30s
    python3 prime_pump.py 45         # continuous pull, custom duration
    python3 prime_pump.py --pulse    # 5x (5s on / 2s off) instead of one
                                      # continuous pull -- try this if a
                                      # straight pull doesn't clear it.
                                      # Cycling on/off sometimes dislodges a
                                      # trapped air pocket that steady
                                      # suction can't.

Ctrl-C stops the pump immediately at any point.

NOTE: this only fixes an air lock / dry-seal priming problem. If the tube is
actually pinched flat at the IN port bend, no amount of run time fixes that
-- check for a physical kink first, this isn't a substitute for that.
"""

import sys
import signal
from time import sleep
from gpiozero import OutputDevice

PUMP_PIN = 17
ACTIVE_HIGH = True    # match whatever you landed on in pump_control.py
HARD_CEILING = 60.0   # even a deliberate priming run shouldn't go unbounded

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
