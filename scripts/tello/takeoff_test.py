# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\tello\takeoff_test.py
# ── NEW file — the whole content. Environment: env_drone. 🔌 The drone FLIES: guards on, clear space.
# Takes off, hovers 5 s, lands. Type x + ENTER at any moment to test the emergency stop (motors cut).
import threading, time
from djitellopy import Tello

drone = Tello()
drone.connect()
if drone.get_battery() < 30:
    raise SystemExit("charge before flying")

cut = False                            # becomes True if you cut the motors


def watch_for_stop():
    global cut
    if input(">>> x + ENTER = cut motors <<<\n").strip().lower() == "x":
        cut = True
        drone.emergency()


threading.Thread(target=watch_for_stop, daemon=True).start()
drone.takeoff()
for _ in range(50):                    # hover 5 s, checking every 0.1 s for an emergency stop
    if cut:
        break
    time.sleep(0.1)
if cut:
    print("motors cut — no landing needed")
else:
    drone.land()
    print("landed")