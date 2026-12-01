# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\extract_frames.py
# ── NEW file — the whole content, nothing to insert into.
# ── Environment: env_drone or drone_vision (needs only OpenCV)
# ── Reads : flights\flight_<stamp>.mp4 (7.3)
# ── Writes: data\real\flight_frames\<flight>_XXXXX.png, resized to 640 x 480
#
# Saves every --every-th picture of each flight video, so 7.4 can label them. Consecutive
# pictures at 20 per second are almost identical, so keeping all of them adds labelling work
# without adding anything new for the detector to learn.

import argparse
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[2]            # C:\projects\drone_pursuit\drone_pursuit
parser = argparse.ArgumentParser()
parser.add_argument("--every", type=int, default=10)
args = parser.parse_args()

out = ROOT / "data" / "real" / "flight_frames"
out.mkdir(parents=True, exist_ok=True)
for video in sorted((ROOT / "flights").glob("flight_*.mp4")):
    cap = cv2.VideoCapture(str(video))
    i = kept = 0
    while True:
        ok, frame = cap.read()                         # BGR, which is what imwrite expects
        if not ok:
            break
        if i % args.every == 0:
            cv2.imwrite(str(out / f"{video.stem}_{i:05d}.png"), cv2.resize(frame, (640, 480)))
            kept += 1
        i += 1
    cap.release()
    print(f"{video.name}: {kept} of {i} pictures → {out}")
