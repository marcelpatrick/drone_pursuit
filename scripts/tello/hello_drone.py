# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\tello\hello_drone.py
# ── NEW file — the whole content. Environment: env_drone. Nothing spins.
from djitellopy import Tello

drone = Tello()
drone.connect()                      # sends "command": puts the drone in SDK mode
print(f"battery : {drone.get_battery()} %")
print(f"yaw now : {drone.get_yaw()} deg (power the drone on facing the way it will fly: this should be near 0)")
