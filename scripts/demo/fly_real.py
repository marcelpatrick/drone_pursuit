# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\demo\fly_real.py
# ── NEW file — the whole content, nothing to insert into.
# ── Imports: vision_bridge.py, in this SAME folder (scripts\demo\)
# ── Loads  : models\drone_detector.onnx (5.2), models\policy.onnx (7.1),
# ──          data\tello\calibration.json (1.4)
# ── Writes : flights\flight_<stamp>.csv / .mp4
# ── NOTE   : this script NEVER imports Isaac Lab.
#
#   python fly_real.py --bench          propellers OFF: no takeoff, check every part (7.2 Step 3)
#   python fly_real.py --hover_only     7.3 Stage 1: flies, but sends zero commands
#   python fly_real.py                  7.3 Stages 2–6: the policy flies
#
# While it runs:  ENTER = land normally   ·   x + ENTER = cut the motors (the drone drops)

"""Fly the Tello with the policy trained in simulation."""
import argparse, csv, datetime, json, math, threading, time
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort
from djitellopy import Tello
from vision_bridge import DroneDetector, CameraReadingBridge

ROOT = Path(__file__).resolve().parents[2]            # C:\projects\drone_pursuit\drone_pursuit
CAL = json.loads((ROOT / "data" / "tello" / "calibration.json").read_text())

# ── copies of the values the policy was TRAINED with (quadcopter_env.py) — keep in step ──────
CONTROL_HZ = 20            # 100 ÷ decimation (3.1 Part B)
MAX_SPEED = 2.0            # max_speed, m/s at action = ±1 (3.1 Part A)
MAX_YAW_RATE = 1.5         # max_yaw_rate, rad/s at action = ±1 (3.1 Part A)
TRAIN_FOCAL_MM = 12.0      # cam_focal_mm (3.1 Part E)
CAPTURE_TTC_S = 0.24       # capture_ttc_s (3.3 Step 4)
# ── real-flight only ─────────────────────────────────────────────────────────────────────────
TARGET_SPAN_M = 0.13       # ◄── your target's width, 1.4 Step 8
STOP_DISTANCE_M = 0.6      # land when the target looks this close, whatever time-to-contact says
DT = 1.0 / CONTROL_HZ
W, H = 640, 480            # the detector's frame size (5.2 Step 4)

parser = argparse.ArgumentParser()
parser.add_argument("--bench", action="store_true", help="no takeoff or landing (propellers removed)")
parser.add_argument("--hover_only", action="store_true", help="fly, but send zero commands (Stage 1)")
parser.add_argument("--speed_cap", type=float, default=0.5, help="m/s: highest speed sent, any axis")
parser.add_argument("--yaw_cap", type=float, default=0.8, help="rad/s: highest turn rate sent")
parser.add_argument("--max_flight_s", type=float, default=60.0, help="land after this many seconds")
parser.add_argument("--ceiling_cm", type=float, default=200.0, help="no climbing above this height")
parser.add_argument("--lost_land_s", type=float, default=15.0, help="land if the target is unseen this long")
parser.add_argument("--conf", type=float, default=0.4, help="detector confidence threshold (6.1)")
args = parser.parse_args()

# ── 1. the two networks and the 6.1 converter ────────────────────────────────────────────────
detector = DroneDetector(str(ROOT / "models" / "drone_detector.onnx"), conf_thresh=args.conf)
bridge = CameraReadingBridge(W, H)
policy = ort.InferenceSession(str(ROOT / "models" / "policy.onnx"), providers=["CPUExecutionProvider"])
FOCAL_SCALE = TRAIN_FOCAL_MM / CAL.get("cam_focal_mm", TRAIN_FOCAL_MM)
# share of the picture width the target fills at STOP_DISTANCE_M, on the Tello's own lens
STOP_SIZE = (W * CAL.get("cam_focal_mm", TRAIN_FOCAL_MM) / 20.955) * TARGET_SPAN_M / STOP_DISTANCE_M / W


def to_training_camera(readings):
    """Re-express the Tello camera's readings as the training camera would have reported them.
    Subtracts the camera tilt (1.4 Step 6), then rescales by the focal-length ratio: with a pinhole
    lens, positions and sizes in the picture all grow in proportion to the focal length."""
    r = readings.copy()
    r[1] -= CAL.get("by_offset", 0.0)
    r[:6] *= FOCAL_SCALE
    if r[6] > 0.5 and (abs(r[0]) >= 1.0 or abs(r[1]) >= 1.0):
        r[6] = 0.0                                   # outside the training camera's view: report "not seen"
        r[0], r[1] = np.clip(r[0], -1, 1), np.clip(r[1], -1, 1)
    return r


def yaw_left(state):
    """Heading in radians, + = turned LEFT, as in the simulator."""
    return -CAL["yaw_right_sign"] * math.radians(state["yaw"])


def own_motion(state, heading0):
    """The drone's speed (m/s) and which way 'down' is, in the simulator's axes:
    x forward, y LEFT, z UP — the first six of the 17 observations (3.1 Part G)."""
    u = CAL["unit_ms"]
    v = np.array([CAL["x_sign"] * state["vgx"], CAL["y_sign"] * state["vgy"], CAL["z_sign"] * state["vgz"]]) * u
    if CAL["vel_frame"] == "takeoff":                # speeds come along the room: turn them into the drone's axes
        d = yaw_left(state) - heading0
        v[0], v[1] = math.cos(d) * v[0] + math.sin(d) * v[1], -math.sin(d) * v[0] + math.cos(d) * v[1]
    nose_down = CAL["pitch_sign"] * math.radians(state["pitch"])
    right_down = CAL["roll_sign"] * math.radians(state["roll"])
    gravity = [math.sin(nose_down), -math.sin(right_down) * math.cos(nose_down),
               -math.cos(right_down) * math.cos(nose_down)]
    return np.array([*v, *gravity], dtype=np.float32)


def to_sticks(action):
    """Policy action (−1…1) → wanted speed and turn rate → Tello stick values (−100…100).
    The k_* numbers from 1.4 say how much speed one stick unit gives, including its sign."""
    v = np.clip(action[:3] * MAX_SPEED, -args.speed_cap, args.speed_cap)        # m/s: forward, left, up
    w = float(np.clip(action[3] * MAX_YAW_RATE, -args.yaw_cap, args.yaw_cap))   # rad/s, + = left
    raw = [v[1] / CAL["k_lat"], v[0] / CAL["k_fwd"], v[2] / CAL["k_up"], w / CAL["k_yaw"]]
    saturated = any(abs(x) > 100 for x in raw)
    return [int(np.clip(round(x), -100, 100)) for x in raw], saturated       # Tello order: lr, fb, ud, yaw


# ── 2. connect, start the video, prepare the recording ───────────────────────────────────────
drone = Tello()
drone.connect()
battery = drone.get_battery()
print(f"battery: {battery}%")
if battery < 40 and not args.bench:
    raise SystemExit("charge before flying (40 % minimum)")
drone.streamon()
reader = drone.get_frame_read()
t_wait = time.time()
while reader.frame.shape[0] != 720:                  # before the first decoded frame djitellopy shows a blank 300×400
    if time.time() - t_wait > 10:
        raise SystemExit("no video after 10 s: restart the drone and try again")
    time.sleep(0.1)

(ROOT / "flights").mkdir(exist_ok=True)
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
log = open(ROOT / "flights" / f"flight_{stamp}.csv", "w", newline="")
writer = csv.writer(log)
writer.writerow(["t", "loop_ms", "bx", "by", "asz", "dbx", "dby", "dasz", "visible", "ttc",
                 "vx", "vy", "vz", "gx", "gy", "gz", "act0", "act1", "act2", "act3",
                 "stick_lr", "stick_fb", "stick_ud", "stick_yaw", "saturated",
                 "raw_vgx", "raw_vgy", "raw_vgz", "roll", "pitch", "yaw", "tof", "bat"])
fh, fw = reader.frame.shape[:2]
video = cv2.VideoWriter(str(ROOT / "flights" / f"flight_{stamp}.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"), CONTROL_HZ, (fw, fh))

# ── 3. emergency stop: the drone already HAS one (drone.emergency()); this is a keyboard trigger ─
running, cut, reason = True, False, "operator pressed ENTER"


def watch_for_stop():
    global running, cut
    choice = input(">>> ENTER = land normally   |   'x' + ENTER = cut motors <<<\n")
    cut = choice.strip().lower() == "x"
    running = False
    if cut:
        drone.emergency()


threading.Thread(target=watch_for_stop, daemon=True).start()

if not args.bench:
    drone.takeoff()
    time.sleep(2)
heading0 = yaw_left(drone.get_current_state())
if CAL["vel_frame"] == "takeoff" and abs(math.degrees(heading0)) > 10:
    print("⚠ yaw reading is not near 0: the drone was turned after power-on. Speeds may be rotated — "
          "power it on where it takes off, facing the way it will fly.")
prev_action = np.zeros(4, dtype=np.float32)
t0, lost_since = time.time(), None
overruns = saturations = seen = steps = 0
bench_note = None

# ── 4. the loop: see → readings → own motion → decide → act → record ─────────────────────────
try:
    while running:
        loop_start = time.time()
        frame = reader.frame                          # djitellopy 2.5: RGB, 720 × 960
        rgb = cv2.resize(frame, (W, H))               # the detector was exported for 640 × 480 RGB
        box = detector.detect(rgb)
        readings = to_training_camera(bridge.update(box))
        state = drone.get_current_state()             # one telemetry packet: all values from the same moment
        self_state = own_motion(state, heading0)

        obs = np.concatenate([self_state, readings, prev_action])[None].astype(np.float32)   # 3.1 Part G order
        # DECIDE. ◄── THIS LINE IS THE TRAINED POLICY RUNNING (policy.onnx from 7.1)
        action = np.clip(policy.run(None, {"obs": obs})[0][0], -1.0, 1.0)
        if args.hover_only:
            action[:] = 0.0
        prev_action = action.copy()
        sticks, saturated = to_sticks(action)

        # safety rules — each one ends the flight the way an episode ended in training (3.2 Step 3)
        now = time.time()
        ttc = bridge.time_to_contact(DT)
        visible = readings[6] > 0.5
        seen += visible
        lost_since = None if visible else (lost_since or now)
        end = None
        if bridge.captured_ttc(CAPTURE_TTC_S, DT):
            end = "CAPTURE: time-to-contact below the 3.3 threshold"
        elif visible and bridge.asz > STOP_SIZE:
            end = f"CAPTURE: target closer than about {STOP_DISTANCE_M} m"
        elif lost_since and now - lost_since > args.lost_land_s:
            end = f"target not seen for {args.lost_land_s:.0f} s"
        elif now - t0 > args.max_flight_s:
            end = "flight time limit"
        elif state["bat"] < 20:
            end = "battery below 20 %"
        if end and args.bench:
            if end != bench_note:                      # print each reason once, not every step
                print(f"   (bench: in flight this would land now — {end})")
            bench_note = end
        elif end:
            reason, running = end, False
        if state["tof"] > args.ceiling_cm:
            sticks[2] = min(sticks[2], -20)            # above the ceiling: never climb, sink gently
        if not running:
            sticks = [0, 0, 0, 0]

        drone.send_rc_control(*sticks)
        video.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))   # video files expect BGR
        loop_ms = (time.time() - loop_start) * 1000
        writer.writerow([f"{now - t0:.3f}", f"{loop_ms:.1f}", *[f"{x:.4f}" for x in readings[:6]], int(visible),
                         f"{ttc:.2f}", *[f"{x:.3f}" for x in self_state], *[f"{x:.3f}" for x in action],
                         *sticks, int(saturated), state["vgx"], state["vgy"], state["vgz"],
                         state["roll"], state["pitch"], state["yaw"], state["tof"], state["bat"]])
        steps += 1
        saturations += saturated
        if args.bench and steps % 10 == 0:            # twice a second, for the bench checks in 7.2 Step 3
            print(f"seen {int(visible)} bx {readings[0]:+.2f} by {readings[1]:+.2f} asz {readings[2]:.3f} "
                  f"ttc {ttc:5.1f} | g {self_state[3]:+.2f} {self_state[4]:+.2f} | "
                  f"act {action[0]:+.2f} {action[1]:+.2f} {action[2]:+.2f} {action[3]:+.2f} | "
                  f"sticks lr {sticks[0]:+4d} fb {sticks[1]:+4d} ud {sticks[2]:+4d} yaw {sticks[3]:+4d}")
        if loop_ms / 1000 < DT:
            time.sleep(DT - loop_ms / 1000)
        else:
            overruns += 1
finally:
    if not cut:
        drone.send_rc_control(0, 0, 0, 0)
        if not args.bench:
            drone.land()
    drone.streamoff()
    log.close()
    video.release()
    print(f"\nended: {reason}")
    print(f"steps {steps} | target seen in {100 * seen / max(steps, 1):.0f}% | "
          f"loop overruns {overruns} | sticks saturated {saturations}")
    print(f"flight recorded → flights\\flight_{stamp}.csv / .mp4")
