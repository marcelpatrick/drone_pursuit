# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\tello\analyse_calibration.py
# ── NEW file — the whole content, nothing to insert into.
# ── Environment: env_drone (no drone needed — it only reads the log)
# ── Reads : data\tello\calibration_flight_<stamp>.csv (newest, or --csv) and data\tello\calibration.json
# ── Writes: data\tello\calibration.json  (adds the keys listed at the bottom of this file)
#
# Turns the calibration flight's log into:
#   1. conversions fly_real.py needs: speed unit, which way each speed reading counts, whether the
#      speeds are measured along the drone or along the room, and how much stick gives how much speed
#   2. the drone's real behaviour, compared with what the policy was trained on (quadcopter_env.py):
#      top speed, top turn rate, response time (vel_gain) and drift

import argparse, csv, json, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # C:\projects\drone_pursuit\drone_pursuit
DATA = ROOT / "data" / "tello"
CALIB = DATA / "calibration.json"

# ── copies of the values the policy was TRAINED with — keep in step with quadcopter_env.py ──
TRAINED = {
    "max_speed": 2.0,          # max_speed, m/s at full action (3.1 Part A)
    "max_yaw_rate": 1.5,       # max_yaw_rate, rad/s at full action (3.1 Part A)
    "vel_gain": 3.0,           # vel_gain (3.1 Part A); the 3.3 battery randomisation spreads it ×0.85–1.15
    "drift": 0.075,            # largest drift per axis, m/s: (rand − 0.5) × 0.15 in _reset_idx (3.3 Step 0)
}

parser = argparse.ArgumentParser()
parser.add_argument("--csv", type=str, default=None)
parser.add_argument("--tape_drift", type=float, default=0.0,
                    help="m/s from the drift test with a tape measure (1.4 Step 7): distance ÷ 10 s")
args = parser.parse_args()
path = Path(args.csv) if args.csv else max(DATA.glob("calibration_flight_*.csv"))
calib = json.loads(CALIB.read_text()) if CALIB.exists() else {}
if "yaw_right_sign" not in calib:
    raise SystemExit("calibration.json has no attitude signs yet: run check_attitude.py first (1.4 Step 3).")
print(f"reading {path.name}\n")

with open(path, newline="") as f:
    rows = list(csv.DictReader(f))
phase = np.array([r["phase"] for r in rows])
col = {k: np.array([float(r[k]) for r in rows]) for k in
       ("t", "lr", "fb", "ud", "yaw_cmd", "vgx", "vgy", "vgz", "yaw", "tof", "h", "new_packet")}
t = col["t"]
dt = np.diff(t, append=t[-1] + 0.05)


def rows_of(name, fresh_only=False):
    mask = phase == name
    if fresh_only:
        mask &= col["new_packet"] > 0
    if not mask.any():
        raise SystemExit(f"phase '{name}' missing from the log — the flight was stopped early. Fly it again.")
    return mask


def fit_step(tt, v):
    """Fit v = v_end · (1 − e^(−(t − t0)/tau)) after a delay t0. Returns v_end, tau, t0.
    tau = the response time: how long the drone takes to reach 63 % of the commanded speed."""
    tt = tt - tt[0]
    best = None
    for t0 in np.arange(0.0, 0.52, 0.02):
        for tau in np.arange(0.05, 1.51, 0.01):
            basis = np.where(tt > t0, 1 - np.exp(-(tt - t0) / tau), 0.0)
            denom = basis @ basis
            if denom == 0:
                continue
            v_end = (basis @ v) / denom
            sse = np.sum((v - v_end * basis) ** 2)
            if best is None or sse < best[0]:
                best = (sse, v_end, tau, t0)
    return best[1], best[2], best[3]


def wrap(rad):
    return (rad + math.pi) % (2 * math.pi) - math.pi


def snap_unit(u):
    for candidate in (0.1, 0.01):                       # dm/s or cm/s
        if 0.65 * candidate <= u <= 1.35 * candidate:
            return candidate, True
    return u, False


# ── 1. speed UNIT and the sign of the vertical speed, checked against the height sensor ──────
rise = (phase == "up") | (phase == "stop_u")
before = col["tof"][rows_of("stop_l")][-20:]          # last second before the climb
after = col["tof"][rows_of("stop_u")][-10:]           # last half-second after it
dh_m = (np.median(after) - np.median(before)) / 100.0  # tof is in centimetres
integral = float(np.sum(col["vgz"][rise] * dt[rise]))  # raw speed × seconds
if abs(dh_m) < 0.1 or abs(integral) < 1e-6:
    raise SystemExit(f"climb too small to measure (height change {dh_m:.2f} m). Fly again with --stick 40.")
factor = dh_m / integral
unit, snapped = snap_unit(abs(factor))
z_sign = int(np.sign(factor))
print(f"climb: height sensor {dh_m:+.2f} m, speed readings add up to {integral:+.1f} raw units·s")
print(f"→ 1 raw speed unit = {abs(factor):.4f} m/s  →  using {unit} "
      f"({'decimetres' if unit == 0.1 else 'centimetres' if unit == 0.01 else 'UNUSUAL'} per second)")
if not snapped:
    print("  ⚠ neither 0.1 nor 0.01: check the floor under the climb was flat, then fly again.")

# ── 2. forward: sign, speed per stick unit, response time ───────────────────────────────────
m = rows_of("forward", fresh_only=True)
S = float(col["fb"][m][0])
v_end, tau, t0 = fit_step(t[m], col["vgx"][m])
x_sign = int(np.sign(v_end))
k_fwd = abs(v_end) * unit / S                          # m/s forward per stick unit
print(f"\nforward at stick {S:.0f}: {abs(v_end) * unit:.2f} m/s, response time {tau:.2f} s "
      f"(after {t0:.2f} s of delay)")

# ── 3. left: sign of the sideways speed ─────────────────────────────────────────────────────
m = rows_of("left", fresh_only=True)
lr = float(col["lr"][m][0])                            # negative: Tello's + is RIGHT
v_end_l, tau_l, _ = fit_step(t[m], col["vgy"][m])
y_sign = int(np.sign(v_end_l))                         # raw × y_sign → positive = LEFT (the simulator's +y)
k_lat = abs(v_end_l) * unit / lr                       # m/s to the LEFT per stick unit (negative)
print(f"left at stick {lr:.0f}: {abs(v_end_l) * unit:.2f} m/s, response time {tau_l:.2f} s")

# ── 4. up: speed per stick unit ─────────────────────────────────────────────────────────────
m = rows_of("up", fresh_only=True)
ud = float(col["ud"][m][0])
v_end_u, _, _ = fit_step(t[m], col["vgz"][m])
if int(np.sign(v_end_u)) != z_sign:
    print("  ⚠ vertical speed sign disagrees with the height sensor — fly again.")
k_up = abs(v_end_u) * unit / ud
print(f"up at stick {ud:.0f}: {abs(v_end_u) * unit:.2f} m/s")

# ── 5. turning: rate per stick unit, using the yaw direction found by check_attitude.py ─────
yaw_ccw = -calib["yaw_right_sign"] * np.unwrap(np.radians(col["yaw"]))   # + = turning LEFT, as in the simulator
m = rows_of("yaw")
n = int(m.sum())
tail = np.where(m)[0][int(n * 0.4):]                   # skip the first 40 %: the turn is still speeding up
rate_ccw = np.polyfit(t[tail], yaw_ccw[tail], 1)[0]    # rad/s, + = left
yaw_stick = float(col["yaw_cmd"][m][0])
k_yaw = rate_ccw / yaw_stick                           # rad/s to the LEFT per stick unit (negative if + turns right)
print(f"turn at stick {yaw_stick:.0f}: {abs(math.degrees(rate_ccw)):.0f} deg/s to the "
      f"{'RIGHT' if rate_ccw < 0 else 'LEFT'}")

# ── 6. are speeds measured along the drone, or along the room it took off in? ───────────────
heading_change = wrap(float(np.median(yaw_ccw[rows_of("forward2")]) - np.median(yaw_ccw[rows_of("hover")])))
m = np.where(rows_of("forward2", fresh_only=True))[0]
m = m[len(m) // 2:]                                    # second half: the drone is at speed
vx = np.mean(x_sign * col["vgx"][m]) * unit
vy = np.mean(y_sign * col["vgy"][m]) * unit
direction = math.atan2(vy, vx)                         # 0 = straight along the drone's nose
err_body = abs(wrap(direction - 0.0))
err_room = abs(wrap(direction - heading_change))
if abs(heading_change) < math.radians(40):
    vel_frame = "body"
    print(f"\n⚠ the turn was only {math.degrees(heading_change):+.0f} deg — too small to tell. "
          f"Fly again with --yaw_s 3. Assuming speeds follow the drone for now.")
else:
    vel_frame = "body" if err_body <= err_room else "takeoff"
    print(f"\nafter turning {math.degrees(heading_change):+.0f} deg and flying forward, the speed readings point "
          f"{math.degrees(direction):+.0f} deg → speeds are measured "
          f"{'along the DRONE (body)' if vel_frame == 'body' else 'along the ROOM it took off in (takeoff)'}")

start_yaw = float(np.median(col["yaw"][rows_of("hover")]))
if vel_frame == "takeoff" and abs(start_yaw) > 10:
    print(f"  ⚠ the yaw reading was already {start_yaw:+.0f} deg before the moves. Power the drone on where it "
          f"takes off, facing the way it will fly, and do not turn it before takeoff — then fly again.")

# ── 7. drift: average speed while hovering with no command ──────────────────────────────────
m = np.where(rows_of("hover", fresh_only=True))[0]
m = m[t[m] > t[m][0] + 1.0]
drift_x = np.mean(x_sign * col["vgx"][m]) * unit
drift_y = np.mean(y_sign * col["vgy"][m]) * unit
drift = max(abs(drift_x), abs(drift_y), args.tape_drift)
print(f"drift while hovering, from telemetry: {drift_x:+.3f} m/s forward, {drift_y:+.3f} m/s left "
      f"(coarse: readings are whole speed units)")
print(f"drift from the tape measure: {args.tape_drift:.3f} m/s" if args.tape_drift
      else "  ⚠ no --tape_drift given: telemetry alone misses slow drift. Do the tape test (1.4 Step 7).")

# ── 8. compare with what the policy was trained on ──────────────────────────────────────────
top_speed = k_fwd * 100
top_yaw = abs(k_yaw) * 100
vel_gain = 1.0 / tau
lo, hi = TRAINED["vel_gain"] * 0.85, TRAINED["vel_gain"] * 1.15
print("\n──────────────────────── compared with training ────────────────────────")
print(f"top speed (full stick, estimated) {top_speed:5.2f} m/s   trained max_speed {TRAINED['max_speed']}  → "
      + ("OK, fly_real.py scales the sticks" if top_speed >= TRAINED["max_speed"]
         else f"TOO SLOW for full actions: fine with fly_real's speed cap; to chase at full speed retrain with max_speed = {0.9 * top_speed:.1f}"))
print(f"top turn rate                     {top_yaw:5.2f} rad/s trained max_yaw_rate {TRAINED['max_yaw_rate']} → "
      + ("OK, fly_real.py scales the sticks" if top_yaw >= TRAINED["max_yaw_rate"]
         else f"TOO SLOW: retrain with max_yaw_rate = {0.9 * top_yaw:.1f}"))
print(f"response (vel_gain = 1/tau)       {vel_gain:5.2f}       trained covers {lo:.2f}–{hi:.2f} → "
      + ("OK" if lo <= vel_gain <= hi else f"OUTSIDE: retrain with vel_gain = {vel_gain:.1f}"))
print(f"drift                             {drift:5.3f} m/s   trained covers up to {TRAINED['drift']} → "
      + ("OK" if drift <= TRAINED["drift"] else
         f"OUTSIDE: widen the drift multiplier to {2.4 * drift:.2f} and retrain"))

calib.update({
    "unit_ms": unit, "x_sign": x_sign, "y_sign": y_sign, "z_sign": z_sign,
    "k_fwd": round(k_fwd, 5), "k_lat": round(k_lat, 5), "k_up": round(k_up, 5), "k_yaw": round(k_yaw, 5),
    "vel_frame": vel_frame, "tau_s": round(tau, 2), "vel_gain": round(vel_gain, 2),
    "drift_ms": round(drift, 3), "top_speed_ms": round(top_speed, 2), "top_yaw_rate": round(top_yaw, 2),
})
CALIB.write_text(json.dumps(calib, indent=2))
print(f"\nsaved → {CALIB}")
