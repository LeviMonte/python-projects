#!/usr/bin/env python3
"""
pump_control.py -- EcoVision pump trigger.

Turns the 12V diaphragm pump on for a fixed duration via the GPIO relay,
then shuts off automatically. Hard timeout + signal handling so a crash,
Ctrl-C, or a bug elsewhere can never leave the pump running unattended.

Wiring: Pi GPIO17 (physical pin 11) -> relay IN. Relay COM/NO + pump + PD
trigger wiring is documented in HANDOFF.md under "PUMP WIRING".

Usage:
    python3 pump_control.py        # run pump for DEFAULT_SECONDS
    python3 pump_control.py 2      # run pump for 2 seconds
"""

import sys
import signal
from time import sleep
from gpiozero import OutputDevice

PUMP_PIN = 17
ACTIVE_HIGH = True   # flip to False if the relay turns out to be active-LOW
                      # (energizes when GPIO goes LOW instead of HIGH) --
                      # you'll see this in the dry bench test below.
DEFAULT_SECONDS = 1.0
MAX_SECONDS = 5.0     # hard ceiling -- refuses to run the pump longer than
                      # this no matter what's asked. Raise once spray-cal
                      # tells you the real durations you need.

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
