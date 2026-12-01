# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\tello\check_attitude.py
# ── NEW file — the whole content, nothing to insert into.
# ── Environment: env_drone · Tello powered on, sitting on a table, propellers can stay on (nothing spins)
# ── Writes: C:\projects\drone_pursuit\drone_pursuit\data\tello\calibration.json  (keys: pitch_sign, roll_sign, yaw_right_sign)
#
# You tilt and turn the drone by hand, four times. The script reads the drone's own angle
# readings each time and works out which way each one counts, so fly_real.py (7.2) can turn
# them into the "which way is down" numbers the policy was trained on (3.1 Part C).

import json, time
from pathlib import Path
import numpy as np
from djitellopy import Tello

CALIB = Path(__file__).resolve().parents[2] / "data" / "tello" / "calibration.json"


def read_angles(drone, seconds=1.0):
    """Average roll, pitch, yaw over one second, so a shaky hand does not matter."""
    rows = []
    t_end = time.time() + seconds
    while time.time() < t_end:
        rows.append([drone.get_roll(), drone.get_pitch(), drone.get_yaw()])
        time.sleep(0.05)
    return np.mean(np.array(rows, dtype=float), axis=0)


def wrap180(deg):
    return (deg + 180.0) % 360.0 - 180.0


drone = Tello()
drone.connect()
print(f"battery: {drone.get_battery()} %\n")

input("1/4  Put the drone FLAT on the table, nose pointing away from you. ENTER when still ...")
level = read_angles(drone)
print(f"     roll {level[0]:+.0f}   pitch {level[1]:+.0f}   yaw {level[2]:+.0f}  (degrees)\n")

input("2/4  Lift the BACK so the NOSE points DOWN about 20-30 degrees. Hold it. ENTER ...")
nose_down = read_angles(drone)
d_pitch = nose_down[1] - level[1]
print(f"     pitch changed by {d_pitch:+.0f} degrees\n")

input("3/4  Put it flat, then lift the LEFT side so the RIGHT side points DOWN 20-30 degrees. Hold. ENTER ...")
right_down = read_angles(drone)
d_roll = right_down[0] - level[0]
print(f"     roll changed by {d_roll:+.0f} degrees\n")

input("4/4  Put it flat again, then TURN it on the table to ITS RIGHT (clockwise seen from above) by about 90 degrees. ENTER ...")
turned = read_angles(drone)
d_yaw = wrap180(turned[2] - level[2])
print(f"     yaw changed by {d_yaw:+.0f} degrees\n")

problems = [name for name, d in (("pitch", d_pitch), ("roll", d_roll), ("yaw", d_yaw)) if abs(d) < 8]
if problems:
    raise SystemExit(f"Too small a change in: {', '.join(problems)}. Repeat with bigger, steadier movements.")

result = {
    "pitch_sign": int(np.sign(d_pitch)),       # +1: pitch reading grows when the nose goes DOWN
    "roll_sign": int(np.sign(d_roll)),         # +1: roll reading grows when the RIGHT side goes DOWN
    "yaw_right_sign": int(np.sign(d_yaw)),     # +1: yaw reading grows when the drone turns to its RIGHT
}
CALIB.parent.mkdir(parents=True, exist_ok=True)
calib = json.loads(CALIB.read_text()) if CALIB.exists() else {}
calib.update(result)
CALIB.write_text(json.dumps(calib, indent=2))
print("saved:", result, "→", CALIB)
