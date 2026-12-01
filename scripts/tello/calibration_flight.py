# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\tello\calibration_flight.py
# ── NEW file — the whole content, nothing to insert into.
# ── Environment: env_drone · 🔌 Tello FLYING, propeller guards on, clear space of at least 4 m x 4 m
# ── Writes: C:\projects\drone_pursuit\drone_pursuit\data\tello\calibration_flight_<stamp>.csv
#            (drift_test_<stamp>.csv with --drift_only)
#
# Takes off and flies a fixed sequence of small, slow moves, logging the drone's telemetry
# 20 times a second. Nothing here is decided by a policy: every command is written below.
# analyse_calibration.py (next step) turns the log into the numbers fly_real.py needs.
#
#   hover 8 s → forward → left → up → turn right → forward again → land
#
# While it flies:  ENTER = land now   ·   x + ENTER = cut the motors (the drone drops)

import argparse, csv, datetime, threading, time
from pathlib import Path
from djitellopy import Tello

OUT = Path(__file__).resolve().parents[2] / "data" / "tello"
HZ = 20

parser = argparse.ArgumentParser()
parser.add_argument("--stick", type=int, default=30, help="stick value for the straight moves (out of 100)")
parser.add_argument("--move_s", type=float, default=1.5, help="seconds each straight move lasts")
parser.add_argument("--yaw_stick", type=int, default=50, help="stick value for the turn (out of 100)")
parser.add_argument("--yaw_s", type=float, default=2.0, help="seconds the turn lasts")
parser.add_argument("--drift_only", action="store_true",
                    help="take off, hover 10 s with no command, land: measure the drift with a tape measure")
args = parser.parse_args()
S, T = args.stick, args.move_s

# (name, (left/right, forward/back, up/down, yaw), seconds)   Tello order and signs: + = right, forward, up, turn right
PHASES = [
    ("settle",   (0, 0, 0, 0), 3.0),
    ("hover",    (0, 0, 0, 0), 8.0),                 # drift: no command, how far does it wander?
    ("forward",  (0, S, 0, 0), T),                   # speed per stick unit, response time, sign of vgx
    ("stop_f",   (0, 0, 0, 0), 3.0),
    ("left",     (-S, 0, 0, 0), T),                  # sign of vgy
    ("stop_l",   (0, 0, 0, 0), 3.0),
    ("up",       (0, 0, S, 0), 1.0),                 # sign and UNIT of the speeds (checked against the height sensor)
    ("stop_u",   (0, 0, 0, 0), 3.0),
    ("yaw",      (0, 0, 0, args.yaw_stick), args.yaw_s),   # turn rate per stick unit
    ("stop_y",   (0, 0, 0, 0), 2.0),
    ("forward2", (0, S, 0, 0), T),                   # after the turn: are speeds measured along the drone or along the room?
    ("stop_f2",  (0, 0, 0, 0), 3.0),
]
if args.drift_only:
    PHASES = [("settle", (0, 0, 0, 0), 2.0), ("hover", (0, 0, 0, 0), 10.0)]

drone = Tello()
drone.connect()
bat = drone.get_battery()
print(f"battery: {bat} %")
if bat < 50:
    raise SystemExit("charge to at least 50 % — a weak battery changes how the drone responds")

print("\nBefore you start:")
print("  • propeller guards on, nobody within 3 m, floor flat and textured (rug or tape marks), room well lit")
print("  • drone in the middle of a clear 4 m x 4 m space, nose pointing along the long side")
print(f"  • it hovers, moves forward, moves to its left, rises, turns right on the spot and moves forward again;")
print(f"    each straight move lasts {T} s at {S} % stick. If it nears a wall, press ENTER: it lands.")
if input("\nType GO and press ENTER to take off: ").strip().upper() != "GO":
    raise SystemExit("cancelled")

running, cut = True, False


def watch_for_stop():
    global running, cut
    choice = input(">>> ENTER = land now   |   x + ENTER = cut motors <<<\n")
    cut = choice.strip().lower() == "x"
    running = False
    if cut:
        drone.emergency()


OUT.mkdir(parents=True, exist_ok=True)
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
path = OUT / f"{'drift_test' if args.drift_only else 'calibration_flight'}_{stamp}.csv"
log = open(path, "w", newline="")
writer = csv.writer(log)
writer.writerow(["t", "phase", "lr", "fb", "ud", "yaw_cmd", "vgx", "vgy", "vgz",
                 "roll", "pitch", "yaw", "tof", "h", "bat", "new_packet"])

threading.Thread(target=watch_for_stop, daemon=True).start()
drone.takeoff()
t0, last_state = time.time(), None
try:
    for name, sticks, seconds in PHASES:
        print(f"  phase: {name}")
        t_phase = time.time()
        while running and time.time() - t_phase < seconds:
            tick = time.time()
            drone.send_rc_control(*sticks)
            st = drone.get_current_state()
            writer.writerow([f"{tick - t0:.3f}", name, *sticks,
                             st.get("vgx"), st.get("vgy"), st.get("vgz"),
                             st.get("roll"), st.get("pitch"), st.get("yaw"),
                             st.get("tof"), st.get("h"), st.get("bat"), int(st is not last_state)])
            last_state = st
            time.sleep(max(0.0, 1 / HZ - (time.time() - tick)))
        if not running:
            break
finally:
    if not cut:
        drone.send_rc_control(0, 0, 0, 0)
        drone.land()
    log.close()
    print(f"\nlog saved → {path}")
