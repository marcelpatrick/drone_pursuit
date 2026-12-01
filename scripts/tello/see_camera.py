# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\tello\see_camera.py
# ── NEW file — the whole content, nothing to insert into.
# ── Environment: env_drone · Tello powered on, NOT flying
# ── Writes (wall test only): C:\projects\drone_pursuit\drone_pursuit\data\tello\calibration.json
#    keys: cam_focal_mm, by_offset
#
# Shows the Tello's live video, resized to 640 x 480 exactly as the detector will see it, with a
# cross at the image centre. Used three times in 1.4:
#   Step 4  colour check and frame size
#   Step 5  video delay (stopwatch)
#   Step 6  wall test: click three tape marks → lens focal length and camera tilt
# Keys: q = quit · r = clear clicks · s = save the wall-test result

import argparse, json, time
from pathlib import Path
import cv2, numpy as np
from djitellopy import Tello

CALIB = Path(__file__).resolve().parents[2] / "data" / "tello" / "calibration.json"
W, H = 640, 480              # every frame is resized to this, as in training (3.1 Part E)
APERTURE_MM = 20.955         # the simulated camera's sensor width (cam_aperture_mm in 3.1 Part E)

parser = argparse.ArgumentParser()
parser.add_argument("--wall_distance", type=float, default=1.00, help="lens to wall, metres")
parser.add_argument("--mark_offset", type=float, default=0.40,
                    help="distance of the LEFT and RIGHT marks from the CENTRE mark, metres")
args = parser.parse_args()

clicks = []                  # (x, y) in the 640 x 480 picture


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 3:
        clicks.append((x, y))
        print(f"click {len(clicks)}: x={x} y={y}")


def wall_result():
    """Centre mark, then left mark, then right mark → focal length and tilt offset."""
    (xc, yc), (xl, _), (xr, _) = clicks
    f_px = abs(xr - xl) * args.wall_distance / (2 * args.mark_offset)   # pixels, in the 640-wide picture
    focal_mm = f_px * APERTURE_MM / W                                    # same units as cam_focal_mm
    by_offset = (yc - H / 2) / (H / 2)      # where a target at lens height appears: 0 = centre, − = above
    bx_centre = (xc - W / 2) / (W / 2)      # only to check the drone faces the wall squarely
    hfov = 2 * np.degrees(np.arctan(W / 2 / f_px))
    return focal_mm, by_offset, bx_centre, hfov


drone = Tello()
drone.connect()
drone.streamon()
reader = drone.get_frame_read()             # background thread, keeps only the NEWEST frame

cv2.namedWindow("tello")
cv2.setMouseCallback("tello", on_click)
last, new_frames, t_count = None, 0, time.time()
shape_printed = False

while True:
    frame = reader.frame                    # djitellopy 2.5: colour order RGB, 720 x 960 once streaming
    if frame is not last:
        new_frames += 1
        last = frame
    if frame.shape[0] == 720 and not shape_printed:
        print(f"frame shape from the drone: {frame.shape}  (expected (720, 960, 3) = 4:3)")
        shape_printed = True

    view = cv2.cvtColor(cv2.resize(frame, (W, H)), cv2.COLOR_RGB2BGR)   # OpenCV windows expect BGR
    cv2.line(view, (W // 2 - 15, H // 2), (W // 2 + 15, H // 2), (0, 255, 255), 1)
    cv2.line(view, (W // 2, H // 2 - 15), (W // 2, H // 2 + 15), (0, 255, 255), 1)
    for i, (x, y) in enumerate(clicks):
        cv2.circle(view, (x, y), 4, (0, 0, 255), -1)
        cv2.putText(view, "CLR"[i], (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    if len(clicks) == 3:
        focal_mm, by_off, bx_c, hfov = wall_result()
        cv2.putText(view, f"focal {focal_mm:.1f} mm | horizontal view {hfov:.0f} deg | tilt offset {by_off:+.3f}",
                    (10, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imshow("tello", view)

    if time.time() - t_count >= 5:
        print(f"new video frames per second: {new_frames / (time.time() - t_count):.1f}")
        new_frames, t_count = 0, time.time()

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("r"):
        clicks.clear()
    if key == ord("s") and len(clicks) == 3:
        focal_mm, by_off, bx_c, hfov = wall_result()
        if abs(bx_c) > 0.05:
            print(f"centre mark is {bx_c:+.2f} off the vertical centre line: turn the drone to face the wall squarely and redo")
            continue
        CALIB.parent.mkdir(parents=True, exist_ok=True)
        calib = json.loads(CALIB.read_text()) if CALIB.exists() else {}
        calib.update({"cam_focal_mm": round(focal_mm, 2), "by_offset": round(by_off, 3)})
        CALIB.write_text(json.dumps(calib, indent=2))
        print(f"saved cam_focal_mm={focal_mm:.2f} (horizontal view {hfov:.0f} deg), by_offset={by_off:+.3f} → {CALIB}")

drone.streamoff()
cv2.destroyAllWindows()
