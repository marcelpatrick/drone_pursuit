# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\tello\measure_loop.py
# ── NEW file — the whole content, nothing to insert into.
# ── Environment: env_drone · Tello powered on, NOT flying (neutral commands do not spin the motors)
# ── Reads : models\drone_detector.onnx if it exists, otherwise the stand-in models\yolov8n.onnx (1.3 Step 3)
# ── Writes: C:\projects\drone_pursuit\drone_pursuit\data\tello\calibration.json
#    keys: video_fps, telemetry_hz, loop_ms_p95, control_hz
#
# Runs, for 20 seconds and as fast as it can, everything the flight loop of 7.2 will do on
# every step: take the newest frame, run a detector on it, read the drone's telemetry, send a
# (neutral) stick command. The slowest steps decide the highest decision rate this laptop and
# this drone can hold, which becomes the policy's decision rate (3.1 Part B).

import json, time
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort
from djitellopy import Tello

ROOT = Path(__file__).resolve().parents[2]          # C:\projects\drone_pursuit\drone_pursuit
CALIB = ROOT / "data" / "tello" / "calibration.json"
SECONDS = 20
CANDIDATE_HZ = (25, 20, 10)                         # rates that divide the 100 Hz physics step evenly

model = ROOT / "models" / "drone_detector.onnx"
if not model.exists():
    model = ROOT / "models" / "yolov8n.onnx"        # same network size: a fair stand-in for timing
sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
in_h, in_w = int(inp.shape[2]), int(inp.shape[3])
print(f"timing with {model.name} (input {in_h} x {in_w})")

drone = Tello()
drone.connect()
drone.streamon()
reader = drone.get_frame_read()
time.sleep(3)                                       # let the video decoder start

last_frame, last_state = None, None
new_frames = new_packets = 0
loop_ms = []
t_start = time.time()
while time.time() - t_start < SECONDS:
    t0 = time.time()
    frame = reader.frame
    if frame is not last_frame:                     # a new array object = a newly decoded frame
        new_frames += 1
        last_frame = frame
    state = drone.get_current_state()
    if state is not last_state:                     # a new dict object = a new telemetry packet
        new_packets += 1
        last_state = state
    x = cv2.resize(frame, (in_w, in_h)).astype(np.float32) / 255.0
    sess.run(None, {inp.name: np.transpose(x, (2, 0, 1))[None]})
    _ = (drone.get_speed_x(), drone.get_speed_y(), drone.get_speed_z(), drone.get_roll(), drone.get_pitch())
    drone.send_rc_control(0, 0, 0, 0)
    loop_ms.append((time.time() - t0) * 1000)
drone.streamoff()

elapsed = time.time() - t_start
p50, p95 = np.percentile(loop_ms, 50), np.percentile(loop_ms, 95)
video_fps, telemetry_hz = new_frames / elapsed, new_packets / elapsed
# keep 20 % spare time in every step, so a slow frame does not make the loop overrun
control_hz = next((hz for hz in CANDIDATE_HZ if p95 * 1.2 <= 1000 / hz), None)

print(f"\nnew video frames per second : {video_fps:.1f}")
print(f"telemetry packets per second: {telemetry_hz:.1f}")
print(f"one loop takes              : {p50:.1f} ms typical, {p95:.1f} ms slow (95th percentile)")
if control_hz is None:
    raise SystemExit("The loop is too slow even for 10 decisions per second: close other programs, "
                     "plug the laptop in, and run again.")
print(f"→ highest safe decision rate: {control_hz} Hz  →  decimation = {100 // control_hz}")

CALIB.parent.mkdir(parents=True, exist_ok=True)
calib = json.loads(CALIB.read_text()) if CALIB.exists() else {}
calib.update({"video_fps": round(video_fps, 1), "telemetry_hz": round(telemetry_hz, 1),
              "loop_ms_p95": round(p95, 1), "control_hz": control_hz})
CALIB.write_text(json.dumps(calib, indent=2))
print("saved →", CALIB)
