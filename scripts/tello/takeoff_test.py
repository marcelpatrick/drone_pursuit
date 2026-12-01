# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\tello\takeoff_test.py
# ── NEW file — the whole content. Environment: env_drone. 🔌 The drone FLIES: guards on, clear space.
# Takes off, hovers 5 s, lands. Type x + ENTER at any moment to test the emergency stop (motors cut).
import threading, time
from djitellopy import Tello

drone = Tello()
drone.connect()
if drone.get_battery() < 30:
    raise SystemExit("charge before flying")

landed = False


def watch_for_stop():
    if input(">>> x + ENTER = cut motors <<<\n").strip().lower() == "x" and not landed:
        drone.emergency()


threading.Thread(target=watch_for_stop, daemon=True).start()
drone.takeoff()
time.sleep(5)
drone.land()
landed = True
print("landed")
