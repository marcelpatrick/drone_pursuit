# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\demo\record_target.py
# ── NEW file — the whole content, nothing to insert into.
# ── Environment: env_drone · Tello powered on and STANDING STILL (not flying); target drone switched off
# ── Imports: vision_bridge.py, in this SAME folder (scripts\demo\)
# ── Loads  : models\drone_detector.onnx (5.2), data\tello\calibration.json (1.4, for the size check)
# ── Writes: data\real\tello_frames\<session>\frame_XXXXX.png   (raw pictures, for the fine-tune in 7.4)
#           data\real\tello_frames\sessions.csv                 (one row of results per session)
#
# One session = the target held at one distance from the Tello's camera, moved slowly around
# the picture and turned, for --seconds. The live window shows the detector's box. At the end
# the script prints how often the detector found the target, and how big the box was compared
# with the size the 1.4 measurements predict.
#
#   python record_target.py --distance 2.0 --span 0.13

import argparse, csv, datetime, json, time
from pathlib import Path
import cv2, numpy as np
from djitellopy import Tello
from vision_bridge import DroneDetector

ROOT = Path(__file__).resolve().parents[2]            # C:\projects\drone_pursuit\drone_pursuit
OUT = ROOT / "data" / "real" / "tello_frames"
W, H = 640, 480

parser = argparse.ArgumentParser()
parser.add_argument("--distance", type=float, required=True, help="camera to target, metres (tape mark)")
parser.add_argument("--span", type=float, default=None, help="target width tip to tip, metres (1.4 Step 8)")
parser.add_argument("--seconds", type=float, default=30.0)
parser.add_argument("--save_every", type=int, default=5, help="save one picture every N steps")
parser.add_argument("--place", type=str, default="indoor", help="label for this session, e.g. indoor / outdoor")
parser.add_argument("--conf", type=float, default=0.4)
args = parser.parse_args()

detector = DroneDetector(str(ROOT / "models" / "drone_detector.onnx"), conf_thresh=args.conf)
calib_path = ROOT / "data" / "tello" / "calibration.json"
calib = json.loads(calib_path.read_text()) if calib_path.exists() else {}

session = f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{args.place}_{args.distance:.1f}m"
folder = OUT / session
folder.mkdir(parents=True, exist_ok=True)

drone = Tello()
drone.connect()
drone.streamon()
reader = drone.get_frame_read()
while reader.frame.shape[0] != 720:
    time.sleep(0.1)

steps = found = saved = 0
widths = []
t_end = time.time() + args.seconds
while time.time() < t_end:
    rgb = cv2.resize(reader.frame, (W, H))              # RGB, exactly what fly_real.py feeds the detector
    box = detector.detect(rgb)
    view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if box is not None:
        found += 1
        x, y, w, h = box
        widths.append(w / W)
        cv2.rectangle(view, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), (0, 255, 0), 2)
    if steps % args.save_every == 0:
        cv2.imwrite(str(folder / f"frame_{steps:05d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        saved += 1
    steps += 1
    cv2.putText(view, f"{args.distance:.1f} m | found {found}/{steps} | {t_end - time.time():.0f} s left",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("detector through the Tello camera", view)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
drone.streamoff()
cv2.destroyAllWindows()

rate = found / max(steps, 1)
print(f"\n{args.distance:.1f} m ({args.place}): target found in {found} of {steps} pictures = {100 * rate:.0f}%")
print(f"saved {saved} pictures → {folder}")
expected = None
if args.span and "cam_focal_mm" in calib:
    f_px = W * calib["cam_focal_mm"] / 20.955
    expected = f_px * args.span / args.distance / W                     # share of the picture width
    print(f"box width: {np.median(widths) if widths else 0:.3f} of the picture (median); "
          f"predicted from 1.4: {expected:.3f}")

new_file = not (OUT / "sessions.csv").exists()
with open(OUT / "sessions.csv", "a", newline="") as f:
    w = csv.writer(f)
    if new_file:
        w.writerow(["session", "place", "distance_m", "pictures", "found", "rate", "median_width", "predicted_width"])
    w.writerow([session, args.place, args.distance, steps, found, f"{rate:.3f}",
                f"{np.median(widths):.4f}" if widths else "", f"{expected:.4f}" if expected else ""])
