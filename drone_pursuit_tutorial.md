# 🛩️ Drone Pursuit: A Sim-to-Real Follow-Along Tutorial

# Intro

```
py -3.11 -c "import onnxruntime as ort, numpy as np, time; s=ort.InferenceSession('drone_detector.onnx', providers=['CPUExecutionProvider']); i=s.get_inputs()[0]; x=np.random.rand(1,3,480,640).astype(np.float32); [s.run(None,{i.name:x}) for _ in range(5)]; t=time.time(); [s.run(None,{i.name:x}) for _ in range(50)]; print(round((time.time()-t)/50*1000), 'ms per picture')"
```

<details>
<summary> Expand intro </summary>

### Teaching one drone to see, find, and chase another — in Isaac Sim + Isaac Lab, on Windows

**The goal: a sim-to-real test.** You train a policy entirely in NVIDIA Isaac Sim and Isaac Lab, then fly it on a real DJI Tello that chases a real drone using a real camera. The simulation is the means; the flight is the point.

**Who this is for:** anyone who has completed the standard Isaac Lab introductory material — a first robot tutorial, a cartpole or Ant RL task, a Replicator synthetic-data pipeline, and an external project created with the template wizard. **No drone, hardware or telemetry experience is assumed.** Chapter 1.4 starts at plugging the drone in.

**Naming convention:** this is a *counter-drone defence* scenario. The **defender** is the drone we train — it carries the camera and intercepts. The **attacker** is the intruder, the target being chased.

**What you will have at the end:** a real Tello that takes off, finds another drone through its own camera, and closes on it — driven by a neural network that has never seen a real aircraft. Plus the two files that make it work: an object detector built entirely from synthetic images you generated, and a control policy trained against a simulated target.

**Hardware: about C$250.** A used Tello (~C$115), a cheap toy quadcopter as the target (C$50–70), spare propellers, batteries, and bright tape. Your laptop runs both models; nothing runs on the drone.

**Total time:** ~28 hours across 19 subchapters, each ≤1.5 hours of hands-on work. Training runs happen in the background. Every subchapter ends with a ✅ **Checkpoint** — a concrete test that tells you it worked before you move on.

**One training run, not two.** Chapter 1.4 measures the Tello *before* Chapter 3 designs the policy, so the policy is built around your actual drone from the start. This is the main reason the chapters are ordered as they are.

---

## How this tutorial is organised: seven blocks

The project is seven self-contained pieces of work. Each block below produces one finished artifact, and the last block combines them. The block titles say what you do; the chapters inside them say how.

| Block | What you do in it | Chapters | Drone in hand? | What comes out |
|--|---|---|---|---|
| **A** | Install and isolate the software, then measure the real drone | 0–1 | 🔌 **YES — in 1.4 only** | Two working conda environments, three hardware measurements |
| **B** | Build the two-drone chase scene in Isaac Sim | 2 | 💻 No | A rendering arena with a defender and a moving attacker |
| **C** | Train the reinforcement learning policy that flies the chase | 3 | 💻 No — but needs the 1.4 numbers | `best_agent.pt` — a checkpoint that intercepts |
| **D** | Generate labelled synthetic images of a drone | 4 | 💻 No | ~2500 images with YOLO-format labels |
| **E** | Train the object detection model | 5 | 💻 No | `drone_detector.onnx` |
| **F** | Connect detector to policy and run the whole loop in simulation | 6 | 💻 No | A chase driven entirely by rendered camera frames |
| **G** | Put both models on the real drone and fly | 7 | 🔌 **YES — every subchapter** | `policy.onnx` plus recorded real flights |

**The two hardware markers used throughout this tutorial:**

| Marker | Meaning |
|---|---|
| 🔌 **DRONE HARDWARE REQUIRED** | You cannot complete this part without the Tello (and, from 7.3, the target drone) physically in front of you |
| 💻 **NO HARDWARE — simulation only** | Runs entirely on your laptop; the drone can stay in its box |

Blocks C and D/E are independent of each other — if a training run is cooking overnight, start Block D in a second terminal. Block F is the first point that needs both.

</details>

---

# ██ BLOCK A — Install the Software Stack and Measure the Real Drone ██

> 🔌 **DRONE HARDWARE REQUIRED — in subchapter 1.4 only.** Chapters 0, 1.0, 1.1, 1.2 and 1.3 are 💻 simulation and setup only.

<details>
<summary>Expand Block A</summary>

**What this block produces:** two conda environments that provably work together, a pinned Isaac Lab commit you can return to, and three measurements taken from the Tello (control rate, video delay, available telemetry) that Chapter 3 builds the policy around. Nothing here trains anything or flies a chase — it removes the two failure classes that would otherwise surface later as unexplainable bugs: package conflicts, and a policy designed for a drone that behaves differently.

---

# Chapter 0 — The Big Picture (read this first, ~30 min)
<details>
     
<summary> expand </summary>

## 0.1 What are we actually building?

Three problems, stacked like layers:

```
┌──────────────────────────────────────────────────────────────┐
│  PROBLEM 3: INTEGRATION                                      │
│  "Chase what you SEE, not what the simulator TELLS you"      │
│  (bounding box → estimated position → policy input)          │
├──────────────────────────────────────────────────────────────┤
│  PROBLEM 2: PERCEPTION                                       │
│  "Find the other drone in a camera image"                    │
│  (synthetic data → object detection model)                   │
├──────────────────────────────────────────────────────────────┤
│  PROBLEM 1: CONTROL                                          │
│  "Fly toward a moving target without crashing"               │
│  (RL policy trained with PPO, as in the standard Isaac Lab tasks)        │
└──────────────────────────────────────────────────────────────┘
```

## 0.2 The one architectural decision that makes this project feasible

Here is the most important idea in this whole tutorial, so let's put it up front.

The "obvious" way to build this is to feed camera pixels directly into the RL policy — the drone learns to fly *from images*. **We are NOT doing that.** Training RL from pixels means rendering a camera for every one of your thousands of parallel environments on every step. It's 10–100× slower to train, much harder to debug (is the bug in flying or in seeing?), and needs a CNN policy you'd have to tune.

Instead, we use a pattern the robotics world calls **privileged training** (also called "teacher-student" or "state-based training with vision-based deployment"). The refinement that makes it work cleanly is this: **the policy's senses are defined in the camera's own language, but during training we produce those numbers with arithmetic instead of rendering.**

```
TRAINING TIME (Chapters 2–3)              DEMO TIME (Chapter 6)
─────────────────────────────             ─────────────────────────────
Simulator knows both drones'              Camera renders a real frame
exact positions (privileged)                        │
     │                                    YOLO detector returns a
     │  we PROJECT that truth                bounding box
     │  through the camera equations              │
     ▼                                            ▼
┌───────────────────────────┐         ┌───────────────────────────┐
│ 7 camera-native numbers:  │         │ THE SAME 7 NUMBERS,       │
│ where the attacker sits   │ ◄─ identical ─► measured from the   │
│ in frame, how big it      │  definition │ actual bounding box   │
│ looks, and how fast both  │         │                           │
│ of those are changing     │         │                           │
└───────────────────────────┘         └───────────────────────────┘
     │                                            │
     ▼                                            ▼
┌──────────┐                                ┌──────────┐
│ RL POLICY │  ◄────── same policy ────────► │ RL POLICY │ (unchanged!)
└──────────┘                                └──────────┘
     │                                            │
  thrust + body moments                     thrust + body moments
```

**Why this works:** the part of the policy's input that concerns the attacker is seven numbers describing what the camera reports (the rest is the defender's own motion and its last command). During training the simulator knows both positions, so we calculate what the camera would have reported — no frames are rendered, and training runs as fast as the plain hover task. At demo time the camera renders a frame and the detector supplies the same seven numbers. They are defined identically in both cases, so the policy responds the same way. This also lets you build and test the flight half and the vision half separately, following the standard synthetic-data pattern: **generate data in sim, train a model outside sim, bring the model back.**


## 0.3 The technology stack — what solves what, and why

| Problem | Technology | Why this choice (vs. alternatives) |
|---|---|---|
| **Flying a drone (in simulation)** | `CRAZYFLIE_CFG` asset from Isaac Lab's built-in `Isaac-Quadcopter-Direct-v0` task, with its force actions replaced by stick commands in 3.1 | Isaac Lab ships a working quadcopter hover task. We *modify* a proven task instead of building flight from scratch. **The Crazyflie is a stand-in, not the drone you will fly** — see §0.5. |
| **Flying a drone (in reality)** | A consumer WiFi camera drone such as a DJI Tello, commanded from your laptop over its Python SDK | Isaac Lab has no Tello model and does not need one. Chapter 3.1 replaces the simulated force model with the normalised stick commands a Tello accepts, after which the simulated airframe is a generic hovering body rather than a Crazyflie. |
| **The moving attacker** | A second Crazyflie, **kinematically scripted** (we set its position each step along a waypoint path) | An RL-vs-RL adversarial setup is a research project. A scripted intruder gives us a *predictable, tunable* difficulty level — exactly what the Multi-UAV pursuit-evasion literature does in its early curriculum stages. |
| **Closing the distance** | **PPO** via **skrl**, using Isaac Lab's standard `train.py`, with a **dense distance + closing-speed reward** | PPO/skrl is what the template wizard wires up for you. Dense rewards ("getting closer = points every step") train fast; sparse rewards ("points only on capture") often never take off. |
| **Synthetic data** | Isaac Sim **Replicator** (`omni.replicator.core`) with **semantic tags** + `bounding_box_2d_tight` annotator + **domain randomization** | The standard Replicator synthetic-data ingredients — semantic tags, annotators, randomisation — applied to a drone, and driven from a plain Python capture loop (Chapter 4.1 explains why Replicator's own writer and orchestrator are not used). |
| **Object detection** | **YOLOv8-nano** (Ultralytics), trained in a **separate conda env** | vs. TAO Toolkit (which you know): TAO needs Docker/WSL and heavier setup on Windows. Ultralytics is `pip install ultralytics` + one training command, runs natively on Windows, and YOLOv8n is small enough to run in real time. |
| **Getting the detector INTO Isaac Lab** | Export YOLO → **ONNX**, run with **onnxruntime** inside the Isaac Lab env | See §0.7. An ONNX file contains the trained weights and network structure with no Python dependencies, so it runs under onnxruntime alone. Installing Ultralytics into the Isaac Lab env would pull its own torch and could replace the one Isaac Lab needs. |
| **Turning a bounding box into policy input** | **Bearing + angular size** — the box's offset from the image centre and its share of the frame, plus how fast both are changing (§0.4) | Requires no knowledge of the attacker's real dimensions, so it works against any drone model. Also collapses Chapter 6's bridge from camera geometry to a handful of divisions. |
| **Onboard camera** | Isaac Lab **`TiledCameraCfg`** attached to the defender's body, run with `--enable_cameras` | Isaac Lab's vectorised camera API. Only one environment needs it at demo time, so rendering cost stays low. |

### Name etymology corner (quick hits you'll meet later)
- **YOLO** = *You Only Look Once*. Older detectors scanned an image region-by-region (many "looks"). YOLO's insight: one single neural network pass over the whole image predicts all boxes at once. The name is literally the algorithm.
- **ONNX** = *Open Neural Network eXchange*. A neutral file format for trained networks — like exporting a USD file: any tool that speaks the format can open it, regardless of what tool created it.
- **PPO** = *Proximal Policy Optimization*. "Proximal" (Latin *proximus*, "nearest") because each update is clipped to stay *near* the previous policy — small careful steps instead of wild jumps.
- **Replicator** — it *replicates* reality: generates many synthetic variations of a scene to stand in for real-world photos.
  

## 0.4 How the defender senses the attacker (the key design choice)

This section explains **what** the sensing scheme is, **what it's used for**, and **why** it was chosen over the alternatives. Everything in Chapters 3 and 6 follows from it.

### What the camera can and cannot tell you

The camera produces one rectangle per frame around the attacker. From it you can read where the rectangle sits in the image and how large it is — and nothing else. Distance in metres is *not* in there. A small drone nearby and a large drone far away produce an identical rectangle; a single camera at a single instant cannot separate them. Any scheme that claims to output metres has quietly assumed something extra.

### What we feed the policy

Seven numbers, all read straight off the rectangle, and nothing else about the attacker:

| # | Reading | What it means | What the defender does with it |
|---|---|---|---|
| 1 | Horizontal offset | How far left or right of centre the attacker appears | Steer to bring it toward the centre |
| 2 | Vertical offset | How far above or below centre it appears | Climb or descend to level with it |
| 3 | Share of view | How much of the frame width the attacker occupies | Small means far, large means near |
| 4–6 | Rate of change of each of the above | Whether it is drifting toward centre, and whether it is growing or shrinking | Tells the defender whether its current turn and throttle are working |
| 7 | Spotted flag | Whether the detector found anything at all this frame | Switch to a "lost sight of it" behaviour |

Number 7 matters more than it looks. When the detector comes up empty, the flag drops to zero and readings 1–3 are held at their previous values. Without the flag, the policy would receive stale numbers with no indication they were stale, and would have no way to learn that losing sight calls for different behaviour.

Numbers 4–6 are what separate chasing from intercepting. If reading 3 holds steady while reading 1 sweeps quickly, the defender is flying alongside the attacker at matched speed and never closing — a situation it must recognise and break out of.

The defender's own state — its velocity and which way gravity pulls — continues to come from the simulator, and that is legitimate: a real drone reads this from its onboard sensors. Only knowledge *about the attacker* has to come through the camera. (A cheap drone reports fewer of these than a simulator can provide; Chapter 7.4 removes whatever yours cannot supply.)

**Two more numbers join these seven before the policy sees them**, and both exist for hardware reasons explained in Chapter 3.1: the seven readings arrive *delayed*, because a real camera frame reaches your laptop a fraction of a second after it was taken, and the policy is also told what it commanded on the previous step, so it can account for decisions already in flight.

### Why this was chosen

**Because recovering metres from a picture requires the attacker's true width.** The conversion divides by that width, so facing a drone of a different size scales every distance estimate wrong by the same factor, with no error message. Readings 1–3 make no claim about metres, so there is nothing to get wrong.

**Because training and deployment use the same numbers.** The common failure in projects like this is a policy that reaches an 80% capture rate in Chapter 3 and then fails in Chapter 6, because it was trained on positions in metres and deployed on estimates derived from a rectangle. Here both phases compute the identical seven quantities, so the only difference is the detector's few-pixel error.

**Because it makes Chapter 6 simpler, not harder.** The conversion from bounding box to policy input is a few divisions. There is no camera geometry to get wrong, no focal length to derive, no unit test to write against ground truth.

**Because direction is what a camera can actually measure.** Guidance systems have used direction and rate of change of direction for decades for this reason. Distance in metres is not required to close on a target.

### What it costs

The policy is tied to the lens it trained with: a wider field of view makes the same rectangle correspond to a different distance, so changing it means retraining. And you can no longer print "estimated distance: 2.8 m" and compare it against the simulator — you watch the raw readings and judge the system by whether it captures. Both are acceptable in exchange for not needing the attacker's dimensions.

### Why the reward may still use true distance

**Observations must be obtainable from a camera. Rewards need not be.**

During training the reward function still uses the true distance between the drones. That is allowed because the reward is only ever read by the training algorithm, which uses it to adjust the network's weights; once training finishes, the reward function is never called again. The policy is therefore *scored* using information it never *receives*. This lets us keep a smooth, easy-to-tune reward while the policy still learns to act on camera readings alone.

## 0.5 What the real drone dictates

Everything in Chapters 2 and 3 is shaped by what a Tello can actually do. This section lists those constraints once, so later decisions look inevitable rather than arbitrary.

**The arrangement:** the Tello films, reports numbers about itself, and obeys commands. Your laptop runs the detector and the policy and sends commands back over WiFi. Nothing runs on the drone.

That is still a genuine sim-to-real transfer. What makes a transfer genuine is that the observations and actions match between simulation and reality — not where the arithmetic happens. Moving the computation onto the aircraft would cost hundreds of dollars and demonstrate nothing extra.

| What the Tello dictates | Consequence | Where it is handled |
|---|---|---|
| It accepts **stick commands**, not forces | The policy's four outputs become forward/back, left/right, up/down and turn | 3.1 Part A |
| It accepts commands at roughly **20–30 Hz** | The simulation must decide at the same rate, or every command means a different amount of movement | 1.4 measures it, 3.1 Part B sets it |
| Its video arrives **99–219 ms late** | The policy must be trained on stale readings, or it oscillates on hardware | 1.4 measures it, 3.1 Part D |
| It reports speeds and tilt but **no rotation rates** | Those cannot be observations, because nothing could supply them at flight time | 3.1 Part C leaves them out |
| Its camera sees **~83° across a 4:3 frame** | The simulated camera must match, or every bearing means a different angle | 3.1 Part E |
| It is a **cheap drone** — it drifts, its thrust sags with the battery | Those properties get randomised during training rather than guessed | 3.3 Step 0 |

### The one thing that is not a Tello

The simulation flies Isaac Lab's **Crazyflie** model, because that is the quadcopter Isaac Lab ships and there is no Tello asset. This matters less than it sounds:

- **The airframe does not transfer, and does not need to.** Once 3.1 replaces forces with stick commands, the simulated body is a generic hovering object responding to velocity commands — which is exactly what a Tello is from your code's point of view.
- **The attacker's appearance does matter.** A detector trained only on Crazyflie renders will not reliably find your toy quadcopter. Chapter 7.4 fixes this by retraining on footage of the real target.

What actually transfers is the policy's decision-making, and that only ever saw camera readings and its own motion — never an airframe.

## 0.6 The chapter map

```
Ch.1  FOUNDATIONS        Isolate the environment, verify the install, create
      (5 x 1.5h)         the project, build the vision env — then SET UP AND
                         MEASURE THE TELLO before any policy is designed
        |
Ch.2  THE ARENA          Two drones in one scene: defender (physics) and
      (2 x 1.5h)         attacker (scripted evasive path)
        |
Ch.3  THE POLICY         Stick commands, 17 camera-native observations at your
      (3 x 1.5h)         measured rate and delay, pursuit reward, PPO training
        |
Ch.4  SYNTHETIC DATA     Camera + semantic tags + randomisation
      (3 x 1.5h)         -> thousands of labelled drone images
        |
Ch.5  OBJECT DETECTION   Convert to YOLO format, train YOLOv8n, export to ONNX
      (2 x 1.5h)
        |
Ch.6  INTEGRATION        Reading converter, camera-only capture, simulated
      (3 x 1.5h)         demo — the dress rehearsal
        |
Ch.7  THE REAL TEST      Export the policy, build the flight script, fly in
      (4 x 1.5h)         stages, improve from recorded flights
```

**Chapters 3 and 4/5 are independent.** If a training run is cooking overnight, start Chapter 4 in parallel. The only hard dependency is Chapter 6, which needs both.

**Why the Tello comes first.** Chapter 1.4 measures three things — control rate, video delay, available telemetry — and Chapter 3 builds the policy around them. Measuring afterwards would mean training, discovering a mismatch, and training again.

## 0.7 Keeping the two environments from breaking each other

The single biggest source of pain in this kind of project is Python package conflicts. Our defense is **strict environment separation**:

```
   env_isaaclab  ──clone (1.0)──►  env_drone            drone_vision
   (untouched,                     (this project)       (built clean)
    other projects)                      │                    │
                                         ▼                    ▼
                              ┌────────────────────┐  ┌────────────────────┐
                              │ Python 3.11        │  │ Python 3.11        │
                              │ isaacsim 5.1       │  │ ultralytics        │
                              │ isaaclab (editable)│  │ its own torch      │
                              │ torch 2.7.0+cu128  │  │  (version doesn't  │
                              │ skrl, tensorboard  │  │   matter here)     │
                              │ drone_pursuit (-e) │  │                    │
                              │ + onnxruntime      │  │ OUT: best.onnx     │
                              └────────▲───────────┘  └─────────┬──────────┘
                                       │                        │
                                       └── the .onnx FILE ──────┘
                                           crosses over.
                                           Packages never do.
```

**Rule 1:** never `pip install ultralytics` (or anything torch-touching) into `env_drone`.
**Rule 2:** the only thing we add to `env_drone` is `onnxruntime` — pure inference, no torch dependency.
**Rule 3:** before every chapter that introduces a tool, we run a ≤5-minute smoke test (marked 🧪) to prove compatibility *before* investing hours.
**Rule 4:** `drone_vision` is built from scratch, never cloned — a copy of Isaac Lab's stack would be partially upgraded by Ultralytics, which is the confusing middle state we are trying to avoid.
**Rule 5:** `env_isaaclab` is left alone entirely. It stays available for your other Isaac Lab work, and it is what you re-clone from if `env_drone` ever becomes unusable.

## 0.8 Prerequisites checklist

You need, before Chapter 1:

- **Windows 10/11**, NVIDIA RTX GPU (8 GB+ VRAM recommended — cameras and YOLO both want VRAM), recent NVIDIA driver
- **Isaac Sim 5.1** installed via pip. Isaac Sim 5.x requires **Python 3.11**
- **Isaac Lab 2.3.x** installed from source into a conda environment. The code here targets the 2.3 API (`isaaclab.*` module names, not the older `omni.isaac.lab.*`)
- **conda** (Miniconda or Anaconda), and familiarity with creating and activating environments
- ~30 GB free disk (datasets + checkpoints + YOLO runs)
- Optional but recommended: **VS Code** with the Python extension pointed at each env

This tutorial uses one helper script, **`check_setup.py`**, which verifies your environment automatically. It reads `requirements-lock.txt` and `isaaclab_commit.txt` from `C:\projects\drone_pursuit` — the outer folder — which is its default. If you keep those two files elsewhere, set `DRONE_PURSUIT_DIR` to that location. Place it in your Isaac Lab repository root. It checks package versions, GPU and CUDA availability, every Isaac Lab API the tutorial calls, drift against your locked package list, and — with `--quick` — runs a short real training job to confirm the learning loop works. From subchapter 1.4 onward, `--hardware` also checks the drone packages and confirms the three Tello measurements are recorded. Project files live in `C:\projects\drone_pursuit`; adjust that path throughout if you prefer another location.

Two conventions used throughout:

**Every path is written in full, from `C:` onward.** Two roots appear repeatedly, and if yours differ, substitute them consistently:

| Root | Meaning |
|---|---|
| `C:\Users\[YOUR_USER]\IsaacLab` | your Isaac Lab repository |
| `C:\projects\drone_pursuit\drone_pursuit` | your project root, created by the wizard in 1.2 |
| `C:\projects\drone_pursuit` | the outer folder holding only `constraints.txt`, `requirements-lock.txt` and `isaaclab_commit.txt` |

**Every step begins with the conda environment it runs in**, marked like this:

> **Environment:** `env_drone`

Some steps only edit files and need no environment; those say so. Commands use `isaaclab.bat`, the Windows equivalent of the `./isaaclab.sh` seen in Linux-oriented documentation.

---
</details>



## Values to fetch from the Real Drone
<details><summary>Expand:</summary>
     
Some parameters throughout this project need to be replaced by the values of the real drone:

| Parameter | What it is | Source | How to measure | First mentioned |
|---|---|---|---|---|
| `decimation = 5` | The Tello's command rate. Since `sim.dt = 1/100`, decimation = 100 ÷ measured Hz, so 20 Hz gives 5. | **Measure** the control rate, then compute | Run `measure_rate.py` (1.4 Step 6): it sends 500 neutral commands and divides by the elapsed seconds. Round down to a divisor of 100 (20 or 25). This counts commands *sent*; the drone may act on fewer. | Block A · Ch 1 · 1.4 Step 7 (code: Block C · 3.1 Part B) |
| `obs_delay_min = 2`<br>`obs_delay_max = 6` | Video lag converted to control steps (seconds × Hz): 99–219 ms at 20 Hz gives 2–5. | **Measure** the video delay, then compute | Point the camera at a millisecond stopwatch on screen with the video window beside it, and screenshot both. The gap between the two times is the delay. Take 10 screenshots and use min × Hz and max × Hz, rounded. | Block C · Ch 3 · 3.1 Part D |
| `observation_space = 17` | The count is set by the telemetry the Tello reports: speeds and tilt angles, no rotation rates. | **Official** (Tello SDK state list) | — | Block C · Ch 3 · 3.1 Part C |
| `max_speed = 2.0` | Speed the simulated drone reaches at full stick. | **Measure** (the 8 m/s spec doesn't say what full SDK stick produces) | Tape two floor marks 3 m apart. Start 1 m before the first mark and send full forward stick, `send_rc_control(0, 100, 0, 0)`. Time the gap between the marks: speed = 3 ÷ seconds. Repeat 3 times and average. | Block C · Ch 3 · 3.1 Part A |
| `vel_gain = 3.0` | How fast the stand-in stabiliser reaches the commanded speed. | **Measure** | From a hover, send full forward stick and log `get_speed_x()` every step. Find how long speed takes to reach 63% of its top value; call that τ. Then vel_gain = 1 ÷ τ. For example, τ = 0.5 s gives 2.0. | Block C · Ch 3 · 3.1 Part A |
| `max_yaw_rate = 1.5` | Turn rate at full yaw stick. | **Measure** | Hover, send full yaw stick, `send_rc_control(0, 0, 0, 100)`, and stopwatch one full 360° turn. Then max_yaw_rate = 6.28 ÷ seconds. For example, 4.2 s gives 1.5. | Block C · Ch 3 · 3.1 Part A |
| `cam_width = 640`<br>`cam_height = 480` | Any size with the Tello's 4:3 shape. Must match the converter and the real-frame resize. | **Your choice**; the 4:3 shape needs a quick check (the spec only says 720p) | Run `see_camera.py` and print `reader.frame.shape`. Expect `(720, 960, 3)`, which is 4:3. If it prints `(720, 1280, 3)` (16:9), change to 640×360. | Block C · Ch 3 · 3.1 Part E |
| `cam_focal_mm = 12.0` | Calculated from the Tello's field of view. | **Official** (82.6°), **but verify**: the spec doesn't say whether that's horizontal or corner to corner | Place the Tello 1.00 m from a wall, facing it straight on. In the live video, mark where the left and right frame edges hit the wall and measure the width W. Then focal = 20.955 × 1.00 ÷ W. For example, W = 1.75 m gives 12.0. | Block C · Ch 3 · 3.1 Part E |
| `attacker_span_m = 0.13` | Widest width of the real **target** drone, including propellers and guards. | **Measure** | Lay the target drone flat with propellers and guards on. Measure its widest point, tip to tip, with a ruler and convert to metres (e.g., 13 cm = 0.13). Even if the target is a Tello, measure it, since the spec dimensions may not include guards. | Block C · Ch 3 · 3.1 Part E |
| `self._drift[env_ids] = (torch.rand(n, 3, device=self.device) - 0.5) * 0.15` | Range of random drift. | **Measure** | Take off over the floor you'll chase on and send zero commands for 10 s. Measure how far the drone moved from a floor mark, then speed = distance ÷ 10. Widen 0.15 if this exceeds what the simulation produces. | Block C · Ch 3 · 3.3 Step 0 |
| `capture_ang_size = 0.19` | Frame share at capture. Depends on `cam_focal_mm` and `attacker_span_m`. | **Measured in simulation** (3.3 Step 4), can be checked on hardware | Hold the target 0.35 m (`capture_radius`) in front of the Tello's camera. Run the detector and converter and read `asz`. Repeat face-on and edge-on; the value should fall inside the spread you logged in 3.3. | Block C · Ch 3 · 3.3 Step 4 |
| `cam.GetFocalLengthAttr().Set(12.0)` | Copy of `cam_focal_mm` for the synthetic images. | **Copy** of `cam_focal_mm` | — | Block D · Ch 4 · 4.1 Step 2 |
| `spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, ...)`<br>`width=640, height=480` | The camera that renders frames; copies the focal length and size. | **Copy** of `cam_focal_mm`, `cam_width`, `cam_height` | — | Block E · Ch 5 · 5.2 Step 1 |
| `CONTROL_HZ = 20` | Must equal 100 ÷ `decimation`. | **Copy** of the measured control rate | — | Block G · Ch 7 · 7.2 Step 2 |
| `drone.get_speed_x() / 100.0` (also y, z) | Converts the Tello's speed readings to m/s. | **Verify**: the tutorial assumes cm/s, and the unit is not confirmed in Ryze's SDK guide | During the `max_speed` test, log `get_speed_x()` at the moment the drone crosses between the marks. If the tape gives 1.0 m/s and the reading is about 100, keep ÷100. If it's about 10, use ÷10. | Block G · Ch 7 · 7.2 Step 2 |

</details>

# Chapter 1 — Create Virtual Environments and Perform Compatibility Tests Among Libraries

## 1.0 Isolate the project before installing anything (≤1.5h)

<details> 

<summary>Expand: </summary>

> **What / Why / How it contributes:** This chapter installs the necessary libraries and makes sure that they are compatible among themselves, inside the same environments. It also sets up three protections first: a private copy of the conda environment, a pinned Isaac Lab commit, and a frozen package list. So that if something breaks, we can easily restore the initial state. 

### Why the order in this subchapter matters

You are about to copy your environment. **Copying a broken environment copies the breakage**, so the first thing to do is confirm the original is healthy — not the last.

```
   Step 1  verify env_isaaclab is healthy   ← check BEFORE copying
              │
   Step 2  pin Isaac Lab's git state        ← the code the copy will point at
              │
   Step 3  clone  env_isaaclab → env_drone  ← the copy itself
              │
   Step 4  verify the clone is healthy      ← check AFTER copying
              │
   Step 5  freeze the package list          ← record what "working" looks like
```

### Step 1 — Confirm the source environment is healthy

> **Environment:** `env_isaaclab` — your existing Isaac Lab environment. `env_drone` does not exist yet.

Runs `check_setup.py` against your existing Isaac Lab environment to prove it is healthy before you copy it. Copying a broken environment copies the breakage, and every later chapter runs inside that copy.

*Run from:* `C:\Users\[YOUR_USER]\IsaacLab`
```bat
conda activate env_isaaclab
cd C:\Users\[YOUR_USER]\IsaacLab
isaaclab.bat -p C:\Users\[YOUR_USER]\IsaacLab\check_setup.py --headless --skip-training
```

Replace `env_isaaclab` with whatever your working Isaac Lab environment is called.

You want **0 failures**. Several warnings are expected at this point: `drone_vision` and `onnxruntime` belong to later subchapters, and the conda-env warning is expected because `env_drone` does not exist yet.

If anything fails, fix it before continuing.

### Step 2 — Pin Isaac Lab's git state

> **Environment:** any. These are git commands and do not depend on the active conda environment.

Creates a private git branch from Isaac Lab's current commit and records the commit ID (a SHA, the unique fingerprint of a snapshot). Your project calls Isaac Lab's source directly, so this stops a future `git pull` from changing function signatures underneath your Chapter 2 code.

Your Isaac Lab is an editable install from a source checkout, which means your code calls whatever is in that folder *right now*. A `git pull` on `main` can change function signatures without pip recording anything — the package version would not move, but your Chapter 2 code would break.

```bat
cd C:\Users\[YOUR_USER]\IsaacLab
git switch -c drone-pursuit-base
## -> Used git switch -c drone-pursuit-base_aug26 as a previous branch with the same name had already been created.
git rev-parse HEAD
```

The first command creates a branch from your current commit and switches to it. `main` can now move freely without affecting you. Copy the SHA that `git rev-parse` prints into your project notes:

*Run from:* `any folder`
```bat
mkdir C:\projects\drone_pursuit
git rev-parse HEAD > C:\projects\drone_pursuit\isaaclab_commit.txt
```

That file is what lets you return to this exact state months later, and it is what the checker compares against.

### Step 3 — Clone the environment

> **Environment:** start from `base` (run `conda deactivate` first), because you cannot clone an environment while it is active. You end this step inside `env_drone`.

Copies `env_isaaclab` into a new `env_drone`, then removes any other projects that came along. From here every command in this tutorial runs in `env_drone`, so nothing you install for this project can disturb your other Isaac Lab work.

*Run from:* `any folder`
```bat
conda deactivate
conda create -n env_drone --clone env_isaaclab
```

This takes a few minutes and produces an exact copy of a stack you have just verified. Nothing is downloaded or re-resolved, so no version can shift.

**Why clone rather than build fresh.** A from-scratch install would resolve current versions of everything, including some that are known to break this stack, and Isaac Sim's wheels take up to an hour to download. Cloning preserves the exact torch and CUDA pairing that the checker confirmed works on your GPU.

**Then remove any other projects that came along.** A shared Isaac Lab environment often has other external projects installed into it, and those register their own task names into the same registry as yours. List what is there and uninstall anything unrelated to this project:
- in this case, I removed `isaac_lab_tutorial` `isaaclab_arena`

*Run from:* `any folder`
```bat
conda activate env_drone
pip list | findstr isaac
pip uninstall -y isaac_lab_tutorial isaaclab_arena
## pip uninstall -y <any-other-external-project-names>
```

Leave the Isaac Lab extensions themselves (`isaaclab`, `isaaclab_tasks`, `isaaclab_assets`, `isaaclab_rl`, `isaaclab_mimic`) — those are the framework.

**From here on, every command in this tutorial runs in `env_drone`** unless it explicitly says `drone_vision`.

### Step 4 — Confirm the clone is healthy

> **Environment:** `env_drone`

Runs the checker inside the new copy, this time with `--quick` so it also trains briefly. It confirms the clone works and that the git pin from Step 2 is visible to the checker.

*Run from:* `C:\Users\[YOUR_USER]\IsaacLab`
```bat
conda activate env_drone
cd C:\Users\[YOUR_USER]\IsaacLab
isaaclab.bat -p C:\Users\[YOUR_USER]\IsaacLab\check_setup.py --headless --quick
```

`--quick` adds a short real training run, so this also confirms that the quadcopter task trains and saves a checkpoint. Two rows should differ from Step 1: the conda env now reads `env_drone`, and the Isaac Lab git check shows the `drone-pursuit-base` branch with a matching commit.

Expect this to take three to four minutes. The script prints a progress counter so you can tell it is still working.

### Step 5 — Record the working state and lock setuptools and NumPy

> **Environment:** `env_drone`

Freezes the current package list and sets upper bounds on two packages, setuptools and NumPy. The frozen list is what the checker compares against when something breaks later. The bounds stop a future install from silently upgrading either package, because both upgrades break this stack without any warning at install time.

One command does both jobs:

```bat
cd C:\projects\drone_pursuit && pip freeze > C:\projects\drone_pursuit\requirements-lock.txt && (echo setuptools^<81& echo numpy^<2) > C:\projects\drone_pursuit\constraints.txt && pip config --site set install.constraint C:\projects\drone_pursuit\constraints.txt
```

Three things happen:

**`requirements-lock.txt`** captures every package version at the moment everything works. Not for reinstalling from — for **comparing against**. When something breaks in Chapter 5, the checker diffs the current state against this file and tells you which packages moved.

**`constraints.txt`** holds two rules that pip applies to every future install in `env_drone`:

| Rule | What breaks without it |
|---|---|
| `setuptools<81` | setuptools 81 and later removed `pkg_resources`, which tensorboard's dependencies still import |
| `numpy<2` | Isaac Sim 5.1's compiled code was built for NumPy 1.x and misreads NumPy 2's number types; Replicator then fails with `Unable to write from unknown dtype` (Chapter 4.1, Troubleshooting 1). Newer OpenCV releases require NumPy 2, so without this rule 1.4's OpenCV install would upgrade NumPy silently. |

With the rules in place, a package that demands a newer version fails to install with a visible error, instead of quietly breaking the environment.

The `^` before each `<` tells Windows' command prompt to treat `<` as text rather than as a command symbol. The `&` joins the two `echo` commands, so both lines land in the file. Check the file:

*Run from:* `any folder`
```bat
type C:\projects\drone_pursuit\constraints.txt
```

It should contain exactly two lines, `setuptools<81` and `numpy<2`.

Confirm it took, and confirm the scope:

*Run from:* `any folder`
```bat
pip config --site list
```

You should see `install.constraint=...`. Now check that it did not leak wider:

*Run from:* `any folder`
```bat
conda activate env_isaaclab
pip config --site list
conda activate env_drone
```

The middle command should print nothing. That is the proof the setting lives in `env_drone` alone.

If setuptools ever slips past the bound anyway, you will see `ModuleNotFoundError: No module named 'pkg_resources'`, and the repair is `pip install "setuptools<81"`. The checker tests this in Section 1.

If NumPy ever reaches 2.x anyway, Replicator fails with `TypeError: Unable to write from unknown dtype, kind=i, size=0`; Chapter 4.1, *Troubleshooting 1*, has the full repair.

> ✅ **Checkpoint 1.0**
> 1. `check_setup.py --skip-training` reported 0 failures in your original environment
> 2. `git branch --show-current` in the Isaac Lab folder shows `drone-pursuit-base`
> 3. `isaaclab_commit.txt` exists and contains a SHA
> 4. `conda env list` shows `env_drone`, and the checker passes inside it
> 5. `requirements-lock.txt` and `constraints.txt` exist, and `pip config list` shows the constraint

---
</details>

## 1.1 Understand the flight code you will build on (≤1.5h)

<details> 
<summary>Expand: </summary>
> **What / Why / How it contributes:** Isaac Lab ships a working quadcopter task. Rather than building drone flight from scratch, this project copies that task and changes what it chases. This subchapter confirms the task flies on your machine, then walks through its source file — because in Chapter 1.2 that file becomes your project, and in Chapter 2 you will edit almost every method in it.

### Step 1 — Watch the built-in task fly

> **Environment:** `env_drone`

Plays back the checkpoint the checker trained in 1.0, so you see Isaac Lab's quadcopter actually fly. This is your known-good reference: if your own copy misbehaves in Chapter 2, you can run this one to tell whether the problem is your code or your setup.

Subchapter 1.0 already trained this task and verified a checkpoint was saved. Load that checkpoint and watch it:

*Run from:* `C:\Users\[YOUR_USER]\IsaacLab`
```bat
conda activate env_drone
cd C:\Users\[YOUR_USER]\IsaacLab
isaaclab.bat -p C:\Users\[YOUR_USER]\IsaacLab\scripts\reinforcement_learning\skrl\play.py --task Isaac-Quadcopter-Direct-v0 --num_envs 32
```

A viewport opens with 32 Crazyflies flying toward small goal markers. They will be unstable — the checker trains only briefly — but they should move toward their goals rather than tumbling immediately.

**If you want a longer run first**, train for more iterations before playing:

*Run from:* `C:\Users\[YOUR_USER]\IsaacLab`
```bat
isaaclab.bat -p C:\Users\[YOUR_USER]\IsaacLab\scripts\reinforcement_learning\skrl\train.py --task Isaac-Quadcopter-Direct-v0 --num_envs 2048 --headless --max_iterations 1000
```

Reduce `--num_envs` if you hit an out-of-memory error, and note the largest value that works — Chapter 3 reuses it.

### Note — two folders called `scripts`, and both are correct

From Chapter 1.2 onward you will use two similarly named paths. They are different folders:

| Path | Belongs to | Used in |
|---|---|---|
| `C:\Users\[YOUR_USER]\IsaacLab\scripts\reinforcement_learning\skrl\train.py` | The Isaac Lab repository | Chapter 1.1 only |
| `scripts\skrl\train.py`, run from your project root | Your project | Chapter 1.2 onward |

If a command reports that a file does not exist, check which of the two folders you are in before anything else. This is the most common cause of that error in this tutorial.

### Step 2 — Read the source file

> **Environment:** none needed — you are reading a file, not running anything.

Walks through `quadcopter_env.py`, the file you copy into your project in 1.2 and edit throughout Chapters 2 and 3. Reading it now means those edits are modifications to something you understand rather than instructions you follow blindly.

Open:

```
C:\Users\[YOUR_USER]\IsaacLab\source\isaaclab_tasks\isaaclab_tasks\direct\quadcopter\quadcopter_env.py
```

This is the Direct workflow you have seen in the cartpole tutorial: a config class holding all the tunable values, and an environment class implementing `_setup_scene`, `_pre_physics_step`, `_apply_action`, `_get_observations`, `_get_rewards`, `_get_dones` and `_reset_idx`.

| What you see in the file | What it is, why it is there, and what would break without it |
|---|---|
| `class QuadcopterEnvCfg(DirectRLEnvCfg)` | **A settings sheet.** Every adjustable number for this task lives here as a plain named value: how long an attempt lasts, how many drones train at once, how strong the rotors are, how behaviour is scored. Nothing here does anything — it only records choices. **Why separate from the code below:** you can change how the task behaves without touching how it works, and Isaac Lab can make variants by copying this sheet and overriding one value. **Without it:** all these numbers would be scattered as raw figures through the code, so tuning would mean hunting through methods, and every variant would be a copy of the whole file. |
| `CRAZYFLIE_CFG` (imported from `isaaclab_assets`) | **A ready-made recipe for putting a Crazyflie into the world.** Isaac Sim stores 3D models as USD files — a file format describing shapes, joints and materials. That file alone is not enough to simulate: something must also state the drone's mass, how stiff its joints are, how carefully the physics engine should solve it, and where it starts. This recipe bundles the file's web address together with all those physical settings, so any task can say "give me a Crazyflie" in one line. **Without it:** every task using a Crazyflie would hand-write forty lines of loading and physics settings, and those copies would drift apart as people tweaked them. |
| `robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")` | **Taking that recipe and choosing where the drone will live in the scene.** An *articulation* is the word for a robot made of connected moving parts (from Latin *articulus*, a joint) — as opposed to a single solid object. `.replace(...)` makes a copy of the recipe with one detail changed, leaving the original untouched for other tasks. The changed detail is the drone's address in the scene, and `env_.*` is a pattern meaning "every environment" — so this single line places one drone into all four thousand copies. **Without the pattern:** you would need one line per environment. |
| `def _setup_scene(self)` | **Builds the world once, before the simulation starts.** It creates the drone from the recipe, adds a floor and a light, and then duplicates the whole arrangement thousands of times. The duplication line is what makes parallel training possible: you describe one arena and receive four thousand. It also registers the drone with the scene, which is what keeps the drone's position and speed readings refreshed every step. **Without registering it:** the drone would appear on screen but its readings would never update — a silent failure where nothing errors and nothing behaves sensibly. |
| `def _pre_physics_step(self, actions)` | **Translates the neural network's output into physical push.** The network emits four numbers between −1 and +1 that mean nothing on their own. This method decides what they mean: the first becomes an upward push measured in newtons, the other three become twisting forces. It also rescales the first number so that −1 means "rotors off" rather than "pull downward", because a real rotor can stop but cannot suck a drone into the floor. **Without it:** the network's raw numbers would reach the physics engine as forces — unscaled to the drone's weight, unclamped when the untrained network emits extremes, and capable of negative thrust the policy would happily learn to exploit. |
| `def _apply_action(self)` | **Hands those forces to the physics engine, repeatedly.** It runs on every physics tick, which happens more often than the network decides — so one decision gets applied several times. **The surprising part:** the force is applied to the drone's central body, not to its four rotors. The rotors spin visually but no airflow or blade behaviour is calculated; the simulation jumps straight to the *result* of rotor physics, which is one net push and three net twists. **Without the repetition:** forces in this physics engine do not persist between ticks, so the drone would receive a single nudge and then coast. |
| `def _get_observations(self)` | **Assembles everything the network is allowed to know.** Twelve numbers: how fast the drone is moving, how fast it is rotating, which direction is down, and where the goal sits relative to the drone. That last part is the important one — the goal is expressed from the drone's own point of view ("two metres ahead and slightly to my left") rather than as a fixed location in the world. **Why that matters:** the first description is learnable once and works anywhere in the arena; the second would have to be memorised location by location, and a drone that learned to hover at one spot would be useless elsewhere. **Without this method:** the network would receive nothing and could only act on noise. |
| `self._desired_pos_w = torch.zeros(...)` in `__init__` |This line creates that table that represents the position of the defender drone target in space coordinates (left–right, forward–back, up–down) - first as a static object, later it will be dynamic position of the attacker drone. One row per drone, one column per coordinate. For now, we will just fill it with zeros to allocate memory space. |
| `def _get_rewards(self)` | **Scores how good the last moment was, one number per drone.** It rewards being near the goal and mildly penalises moving fast or spinning. **Why the penalties exist:** with only a closeness reward, the quickest way to score is to hurl yourself at the goal and overshoot repeatedly; the penalties buy stability, so the drone learns to arrive and stay. **Who reads this:** only the training algorithm, which uses it to adjust the network's weights.|
| `def _get_dones(self)` | It is the method that decides which episodes have terminated (drone failed) or truncated (ran out of time) **Without this method:** attempts would never end, and crashed drones would lie on the floor generating useless experience forever. |
| `def _reset_idx(self, env_ids)` | **Restarts the attempts that just ended — and only those.** `env_ids` is a list of which drones finished. Out of four thousand, perhaps thirty crashed this step while the rest are mid-flight, so every line inside indexes by that list. It reports statistics for the finished attempts, picks a fresh random goal for each, and returns those drones to their starting position and zero speed. **Why the goal is random rather than fixed:** a fixed goal would let the policy memorise one flight path instead of learning to fly wherever the target is. **Without the index list:** writing the whole table would teleport four thousand healthy drones back to the start mid-flight. |
 
---
 
## The order things run in
 
```
ONCE, AT STARTUP
   _setup_scene()      build the world, duplicate it thousands of times
   __init__()          reserve memory for everything reused later
 
THEN, REPEATEDLY — one environment step = one network decision
   _pre_physics_step(actions)     four numbers  ->  push and twist
        |
   _apply_action()  -> physics tick   ┐  repeated `decimation` times,
   _apply_action()  -> physics tick   ┘  because forces do not persist
        |
   _get_observations()   what the network senses next
   _get_rewards()        how well it just did      (training only)
   _get_dones()          which attempts ended
        |
   _reset_idx(finished)  restart only those, with new random goals
```
 
## The five lines that become the pursuit project
 
1. `robot: ArticulationCfg = CRAZYFLIE_CFG.replace(...)` — a second line like this adds the attacker drone.
2. `self.scene.articulations["robot"] = self._robot` in `_setup_scene` — the attacker gets registered the same way.
3. `self._desired_pos_w = torch.zeros(...)` — the stored goal is replaced by reading the attacker's live position.
4. The goal term inside `_get_observations` — replaced by camera-style readings: where the target appears in view and how large it looks.
5. The distance term inside `_get_rewards` — "be near the goal" becomes "close on a moving target and capture it".
Everything else — the timing, the duplication, the reset mechanics, the force conversion — carries over essentially unchanged.

Two things in this file matter more than the rest.

**Drones are driven by external forces, not joint efforts.** In cartpole, effort is applied to a joint and PhysX moves the cart. Here there is no joint to push: the policy's four numbers become a force pushing the body upward and three torques rotating it. This is the main structural difference from joint-driven tasks, and it carries unchanged into your project.

**Observations are expressed in the drone's own frame.** The goal position is converted with `subtract_frame_transforms` so the policy receives "the target is 2 m ahead and slightly left of my nose" rather than "the target is at world coordinates (14.2, −3.7, 1.5)". The first is learnable anywhere in the arena; the second would have to be memorised per location. This is also why the camera in Chapter 6 fits so cleanly: a camera naturally sees the world in the body frame of the drone carrying it.

**`_desired_pos_w` is the line this whole project turns on.** In Chapter 2 that fixed hover goal becomes a second drone that moves. Everything else — the rewards, the observations, the camera — follows from that single substitution.

> ✅ **Checkpoint 1.1**
> 1. `play.py` shows drones flying toward goal markers
> 2. You can point to the line where the goal position enters the observation (look for `desired_pos_b`)
> 3. You can explain why the drone receives thrust and moments rather than joint efforts

---
</details>

## 1.2 Create the external project: `drone_pursuit` (≤1.5h)

<details>
     <summary>Expand</summary>

> **What / Why / How it contributes:** We scaffold a clean external project with the template wizard, then copy Isaac Lab's quadcopter task folder into it and point the project at that task instead of the wizard's cartpole. Working in an external project means our code survives Isaac Lab updates, lives in its own git repository, and leaves the Isaac Lab source untouched. By the end, your own copy of the hover task trains under your own task name: the stage on which the pursuit is built.

### Step 1 — Run the template wizard

> **Environment:** `env_drone`

Runs Isaac Lab's project generator, which creates an external project folder with working scripts, packaging and RL wiring. External means your code lives outside the Isaac Lab repository, so Isaac Lab updates cannot break it and your work has its own git history.

```bat
cd C:\Users\[YOUR_USER]\IsaacLab
isaaclab.bat --new
```

Wizard answers (arrow keys + space + enter):
- **Type of project:** `External`
- **Project path:** somewhere outside the Isaac Lab repo, e.g. `C:\projects\drone_pursuit`
- **Project name:** `drone_pursuit`
- **Workflow:** `Direct | single-agent`  ← we drive the attacker by script, so from RL's point of view there is only ONE agent (the defender). True multi-agent (IPPO/MAPPO) is a Chapter 6 "next steps" topic.
- **RL library:** `skrl`   → algorithm `PPO`

### Step 2 — Install the external project

> **Environment:** `env_drone`
Installs your project as an editable Python package, which is what makes its task discoverable by `train.py`. The `fc` comparison afterwards catches any package pip silently upgraded — the most common way a working environment breaks.

Install, with `env_drone` active:

*Run from:* `any folder`
```bat
conda activate env_drone
cd C:\projects\drone_pursuit\drone_pursuit
python -m pip install -e C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit
```

(`-e` means editable: source edits take effect without reinstalling.)

Confirm nothing shifted underneath you:
- Pip resolves dependencies while installing, and it can upgrade or replace packages you didn't ask about - and cause versioning mismatches that can break things in this project, downstream. This test compares the environment before and after, so you find out immediately if pip changed anything important, inadvertently.
- So it's good to run this test every time something new is installed to the project. 

```bat
cd C:\projects\drone_pursuit\drone_pursuit
pip freeze > C:\projects\drone_pursuit\drone_pursuit\requirements-after-install.txt
fc C:\projects\drone_pursuit\requirements-lock.txt C:\projects\drone_pursuit\drone_pursuit\requirements-after-install.txt
```

`fc` is Windows' file-compare. You expect to see `drone_pursuit` added plus a few small packages. If **torch, numpy, setuptools, or protobuf** appears in that diff, stop** — something re-resolved it, and everything downstream depends on the CUDA build you verified in 1.0.

### Step 3 — Understand the folder layout, and create the folders the tutorial needs

> **Environment:** any. These are folder commands.

Explains the two-level folder structure the wizard creates and which of the two every path in this tutorial refers to. Mixing them up is the most common source of "file not found" from here to Chapter 7.

The wizard nests the project inside a folder of the same name, so you now have two levels. They hold different things, and mixing them up is the most common source of "file not found" later:

```
C:\projects\drone_pursuit\                 ← the OUTER folder, created in 1.0
│   constraints.txt                          setup records only. Nothing is run
│   requirements-lock.txt                    from here after Chapter 1.0.
│   isaaclab_commit.txt
│
└── drone_pursuit\                          ← the PROJECT ROOT. Run every
    │                                          command from here from now on.
    ├── scripts\                             your scripts
    │   ├── skrl\                            train.py, play.py (wizard-made)
    │   ├── sdg\                             Chapter 4 — data generation
    │   └── demo\                            Chapters 6 and 7
    ├── source\drone_pursuit\                the task code you will edit
    │     └── ...\tasks\direct\quadcopter\    ← after Step 5, this is the task
    ├── models\                              the two ONNX files — the transfer
    ├── data\                                images, labels, real footage
    ├── flights\                             Chapter 7 flight recordings
    ├── logs\                                training runs (auto-created in the folder train.py is run from)
    └── runs\                                YOLO runs (auto-created)
```

**Whenever this tutorial writes a path starting `C:\projects\drone_pursuit\`, it means the project root** — the inner folder — except for `constraints.txt` and `isaaclab_commit.txt`, which stay in the outer one.

Some of those folders do not exist yet. **Each is created in the subchapter that first needs it**, so nothing is made before you know what it is for. Watch for a short `mkdir` line at the start of those subchapters.

Two kinds of folder never need creating: `data\yolo\` is made by Chapter 4.3's conversion script, and `logs\` and `runs\` are made by the training tools when they first write to them.

Always run train.py and play.py from the project root. They create logs\ inside whichever folder you run them from. Running them from scripts\skrl\ or source\drone_pursuit\ scatters checkpoints across several logs\ folders. TensorBoard then shows only some of your runs, and it becomes easy to resume or export the wrong checkpoint.

**Why the manual ones matter.** Windows will not invent a folder for you, and Python's `open()` fails if the parent folder is missing. The `flights\` folder in Chapter 7 is the sharpest case: the flight script opens its log immediately after takeoff, so a missing folder crashes it with a drone already in the air.

### Step 4 — Verify the template task runs

> **Environment:** `env_drone`

Trains the wizard's placeholder cartpole for 20 iterations. Nothing here concerns drones — it proves the plumbing works (registration, environment creation, skrl) before Step 5 swaps the task, so any later failure is the swap and not the scaffolding.

The wizard generates a cartpole placeholder task registered as `Template-Drone-Pursuit-Direct-v0` (check the exact name in `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\drone_pursuit\__init__.py`):

*Run from:* `C:\projects\drone_pursuit\drone_pursuit`
```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\list_envs.py
python C:\projects\drone_pursuit\drone_pursuit\scripts\skrl\train.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 64 --headless --max_iterations 20
```

If the placeholder cartpole trains for 20 iterations (or 640 timesteps), your project plumbing (registration → gym.make → env → skrl) is sound. 
Verify, after the progress bar reaches 100%, it should say `640/640`

### Step 5 — Copy the quadcopter task into your project

> **Environment:** none needed — you are copying a folder and editing two lines.

The wizard gave you a working *project* wrapped around the wrong *task*. Everything outside the task folder is already correct: the package installs, the scripts run, the registration works, skrl connects. What sits inside is a cartpole — a cart on a rail balancing a pole — and this project needs a drone. You replace it by copying Isaac Lab's whole quadcopter folder in and re-pointing one import.

```
   WHAT THE WIZARD BUILT              WHAT YOU WANT
   ┌────────────────────────┐         ┌────────────────────────┐
   │ project plumbing  ✅   │         │ project plumbing  ✅   │  ← unchanged
   │  ┌──────────────────┐  │   ==>   │  ┌──────────────────┐  │
   │  │ cartpole task    │  │         │  │ quadcopter task  │  │  ← replaced
   │  └──────────────────┘  │         │  └──────────────────┘  │
   └────────────────────────┘         └────────────────────────┘
```

#### 5a — Copy the folder

Copy this folder:

```
C:\Users\[YOUR_USER]\IsaacLab\source\isaaclab_tasks\isaaclab_tasks\direct\quadcopter
```

Into this folder:

```
C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\
```

Delete folder `drone_pursuit` in:
```
C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct
```
(The project creator wizard creates by default a folder with the cartpole task and names it after your project. Delete it to avoid confusion with the folder for the quadcopter task we will create.)

Result:

```
tasks\direct\
    quadcopter\           ← what you just copied
        __init__.py
        quadcopter_env.py
        agents\skrl_ppo_cfg.yaml
```

The `agents\` folder comes along, so the drone's training settings arrive with it — there is no separate settings file to copy.

#### 5b — Point the project at the new task

Open:

```
C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\__init__.py
```

Swap which task gets imported:

```python
# from . import drone_pursuit   # <<< COMMENT OUT (or delete) the wizard's cartpole
from . import quadcopter        # <<< ADD THIS LINE
```

Registration happens as a side effect of importing, so this line decides which task names exist. The cartpole folder stays on disk, harmless.

#### 5c — Rename the task

Open:

```
C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\__init__.py
```

Change the `id` only:

```python
gym.register(
    id="Template-Drone-Pursuit-Direct-v0",   # <<< was "Isaac-Quadcopter-Direct-v0"
    entry_point=f"{__name__}.quadcopter_env:QuadcopterEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.quadcopter_env:QuadcopterEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)
```

**Why rename:** `Isaac-Quadcopter-Direct-v0` is already registered by Isaac Lab. Two tasks with the same name collide and the run fails. The `Template-` prefix also makes `list_envs.py` show your tasks separately from NVIDIA's hundreds.

**Leave the class names alone.** The entry-point strings read as *file : class* and already match — renaming would mean editing these strings too, for no benefit.

#### 5d — Verify

*Run from:* `any folder`
```bat
conda activate env_drone
python C:\projects\drone_pursuit\drone_pursuit\scripts\list_envs.py
```

`Template-Drone-Pursuit-Direct-v0` should appear. If it does not, check the import line in 5b.

⚠️ If an error names something you commented out, delete the `__pycache__` folders under `tasks\direct\` and retry.

#### The file you will edit from here on

Everything from Chapter 2 onward edits this one file:

```
C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py
```

It holds both classes — `QuadcopterEnvCfg` (the settings) and `QuadcopterEnv` (the task).

### Step 6 — Train your copy of the hover task

> **Environment:** `env_drone`

Runs your copied task end to end, to prove the swap in Step 5 worked before Chapter 2 starts editing code. `list_envs.py` only proved the task registers; this proves the environment builds, the drone flies, and a checkpoint saves and reloads.

- train.py: proves the environment builds and learns — but runs `--headless`, so you see nothing fly. It also writes a checkpoint.

*Run from:* `C:\projects\drone_pursuit\drone_pursuit`
```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\skrl\train.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 2048 --headless --max_iterations 20
```
- play.py: runs a new simulation where drones act using what they learned during training. They no longer learn here. It is a net new simulation, not a recording of the training.

*Run from:* `C:\projects\drone_pursuit\drone_pursuit`
```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\skrl\play.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 32
```

Same wobbly hover as 1.1 — but now it is *your* copy, in *your* repository, under *your* task name. From here on you edit these files freely; Isaac Lab's originals stay untouched.

Note the log folder has changed. Step 4's run filed itself under `cartpole_direct`, because that name came from the wizard's settings file. Now that the quadcopter's own `agents\skrl_ppo_cfg.yaml` is in use, runs are filed under the quadcopter's experiment name instead.

> ✅ **Checkpoint 1.2**
> 1. `list_envs.py` shows your task name
> 2. Your copy of the quadcopter task trains and plays
> 3. `git init` + first commit done; Chapter 2 edits `quadcopter_env.py` heavily

- Commit first checkpoint:
```bat
cd C:\projects\drone_pursuit\drone_pursuit
git init
git add .
git commit -m "quadcopter task copied and registered - baseline before Chapter 2"
```
- Also commit to GitHub if you have an account:

*Run from:* `any folder`
```bat
git remote add origin https://github.com/[YOUR_GITHUB_USER]/drone_pursuit.git
git add -A
git commit -m "short description of what changed"
git push -u origin main
```

---
</details>

## 1.3 Build the vision env and test every tool boundary (≤1.5h)

> **What / Why / How it contributes:** We create the second conda env (`drone_vision`) that will train YOLOv8 in Chapter 5, and — critically — we run ALL the cross-tool compatibility tests NOW, before investing hours in data generation. We prove: (1) Ultralytics trains on your GPU, (2) a YOLO model exports to ONNX, (3) that ONNX file runs inside `env_drone` via onnxruntime. If the full round trip works with a toy model today, it will work with your real model in Chapter 6.

<details>
     <summary>Expand</summary>

### Step 1 — Create the vision env

> **Environment:** start from `base`, because you cannot create an environment from inside another. You end this step inside `drone_vision`.

Creates `drone_vision`, the second conda environment, and installs Ultralytics (the library that trains YOLO). It exists so that YOLO's torch never meets Isaac Lab's, and it is where you train the detector in Chapter 5.

**Create this one from scratch — do not clone `env_drone`.** The entire purpose of this environment is that its torch is unrelated to Isaac Lab's, so starting from a copy of Isaac Lab's stack would defeat it and invite a confusing partial upgrade.

*Run from:* `any folder`
```bat
conda create -n drone_vision python=3.11 -y
conda activate drone_vision
pip install ultralytics
```

Ultralytics pulls in its own torch. Its version is irrelevant here, because this env never runs Isaac Lab.

### Step 2 — 🧪 Smoke test #2: GPU training round-trip (5 min of compute)

> **Environment:** `drone_vision`

Trains YOLOv8n on `coco8` (a bundled 8-image dataset Ultralytics downloads on first use) for 3 epochs. It proves the install works end to end and, more importantly, that training actually reaches your GPU — a failure you would otherwise only notice in Chapter 5, as hours instead of minutes.

*Run from:* `C:\projects\drone_pursuit\drone_pursuit`
```bat
yolo detect train data=coco8.yaml model=yolov8n.pt epochs=3 imgsz=640
```

Watch the console: it should name your CUDA device, something like `Ultralytics 8.4.138  Python-3.11.16 torch-2.11.0+cu128 CUDA:0 ([YOUR GPU], 16376MiB)`, and the `GPU_mem` column must be non-zero. Three epochs on 8 images takes ~1–2 minutes.

Afterwards you can delete the toy leftovers — they are not yours:

*Run from:* `any folder`
```bat
rmdir /s /q C:\projects\drone_pursuit\drone_pursuit\datasets
rmdir /s /q C:\projects\drone_pursuit\drone_pursuit\runs\detect\train
```

### Step 3 — 🧪 Smoke test #3: export to ONNX

> **Environment:** `drone_vision`

Tests that a trained model in `drone_vision` can be converted to ONNX (a file format that stores trained neural networks). We will later save the detector we train in `drone_vision` into an `.onnx` file to transfer it to `env_drone`, to be used by the Isaac Lab simulation in Chapter 6.

*Run from:* `C:\projects\drone_pursuit\drone_pursuit`
```bat
yolo export model=yolov8n.pt format=onnx imgsz=640
```

In the output, look for `ONNX: export success  13.4s, saved as 'yolov8n.onnx'`. This writes the file in the current folder.

Create the models folder and copy it there — this is where both exported models will live:

*Run from:* `any folder`
```bat
mkdir C:\projects\drone_pursuit\drone_pursuit\models
copy yolov8n.onnx C:\projects\drone_pursuit\drone_pursuit\models\yolov8n.onnx
```

### Step 4 — 🧪 Smoke test #4: run the ONNX file inside the Isaac Lab env

> **Environment:** `env_drone` — this is the crossing point: the file made in `drone_vision` is opened in `env_drone`.

This test opens the ONNX file from the *other* environment and runs one frame of random numbers through it. It is required because:

You have two separate Python installations on your machine — `drone_vision` and `env_drone`. Each has its own copy of every library.

They're separate because they need conflicting versions. `env_drone` runs Isaac Lab, which requires torch 2.7. `drone_vision` runs Ultralytics, which installed torch 2.11. If both lived in one environment, pip would install a single torch, and whichever version it picked would break the other tool.

That creates a problem. Chapter 5 trains the detector in `drone_vision`. Chapter 6 needs that detector running *inside the Isaac Lab simulation*, in `env_drone` — it looks at each rendered camera frame and finds the attacker. So the detector has to get from one environment to the other, and you can't just install Ultralytics on the other side.

ONNX is the answer. It's a file format that stores the trained model with nothing framework-specific attached. `onnxruntime` opens it, and `onnxruntime` needs no torch — which is why adding it to `env_drone` is safe.

**This test confirms that path works**, using a throwaway pre-trained model rather than your own. It loads the file `drone_vision` created, feeds it one frame of random numbers, and checks something sensible comes back.


Create a Notepad file with a script to run this test:

Create the file and open it in Notepad:

```bat
cd C:\projects\drone_pursuit\drone_pursuit
notepad test_onnx.py
```

Notepad offers to create it — click **Yes**. Paste this in, save (Ctrl+S) and close:

```python
import numpy as np, onnxruntime as ort

sess = ort.InferenceSession(
    r"C:\projects\drone_pursuit\drone_pursuit\models\yolov8n.onnx",
    providers=["CPUExecutionProvider"],
)
inp = sess.get_inputs()[0]
print("input:", inp.name, inp.shape)

dummy = np.random.rand(1, 3, 640, 640).astype(np.float32)
out = sess.run(None, {inp.name: dummy})
print("output:", out[0].shape)
print("ONNX round-trip works inside env_drone")
```

Run it:

*Run from:* `any folder`
```bat
conda activate env_drone
pip install onnxruntime
python test_onnx.py
```

Expect:

```
input: images [1, 3, 640, 640]
output: (1, 84, 8400)
ONNX round-trip works inside env_drone
```

Basically, what this whole script does it: it takes a dummy input `images [1, 3, 640, 640]` in the expected shape, passes it through the model and verifies that the model produces an output `output: (1, 84, 8400)`  in the expected shape
- **`(1, 3, 640, 640)`** = (batch, channels, height, width). YOLO wants RGB, values 0–1, channels-first. Isaac Lab's camera gives (batch, H, W, channels) uint8, so a small conversion is needed — written in Chapter 6.1. (This smoke test uses the stock square model; your own detector is exported at 480×640 in Chapter 5.2, to match the drone's 4:3 camera.)
- **`(1, 84, 8400)`** = for each of 8400 candidate boxes: 4 box coordinates + 80 class scores. Our custom model will have **1 class**, so its output will be `(1, 5, 6300)`.

Also verify torch survived: `python -c "import torch; print(torch.cuda.is_available())"` must still print `True`. (`onnxruntime` has no torch dependency, so it will — this check is your habit-forming version-conflict audit.)

### Step 5 — 🧪 Smoke test #5: cameras inside Isaac Lab

> **Environment:** `env_drone`

Runs a built-in camera-based task to confirm Isaac Lab can render on your GPU. Chapters 4, 5.2 and 6 all depend on rendering, so a driver or VRAM problem is worth finding in five iterations rather than mid-way through generating 2500 frames.

Run the built-in camera-based cartpole to confirm the rendering pipeline works on your GPU (this is the `--enable_cameras` machinery from the Isaac Lab camera docs):

```bat
cd C:\Users\[YOUR_USER]\IsaacLab
isaaclab.bat -p C:\Users\[YOUR_USER]\IsaacLab\scripts\reinforcement_learning\skrl\train.py --task Isaac-Cartpole-RGB-Camera-Direct-v0 --num_envs 64 --headless --enable_cameras --max_iterations 5
```

We only need 5 iterations — success = it runs without a rendering/VRAM error. If OOM: drop `--num_envs` (camera envs are VRAM-hungry; the docs benchmark ~512 cameras on an RTX 4090 — scale expectations to your card).

> ✅ **Checkpoint 1.3** — every boundary tested:
> 1. `drone_vision` env trains YOLO on GPU
> 2. `yolov8n.onnx` exists and runs under onnxruntime in `env_drone`
> 3. torch+CUDA still healthy in `env_drone` after installing onnxruntime
> 4. Camera-based training runs with `--enable_cameras`
>
> **Every tool now provably talks to every other tool it needs to.** Nothing in Chapters 2–6 introduces a new compatibility risk.

---
</details>

## 1.4 Set up the Tello and measure it (≤1.5h) - DRONE HARDWARE NEEDED

> **What / Why / How it contributes:** You measure the real drone **before** designing the policy, not after. Three numbers come out of this subchapter — how late its video arrives, how fast it accepts commands, and which telemetry it can report — and all three go straight into Chapter 3. Measuring first means you train once. Measuring afterwards would mean training, discovering a mismatch, and training again.

<details>
     <summary>Expand</summary>

### Step 1 — Install the SDK and create the hardware folders

> **Environment:** `env_drone`

Installs `djitellopy`, the Python library that speaks the Tello's command protocol, and creates two folders: `scripts\tello\` for the hardware scripts of this subchapter, and `data\tello\` for the measurements they save. Every later step of 1.4, and the flight script in Chapter 7, uses both.

*Run from:* `any folder`
```bat
conda activate env_drone
pip install -c C:\projects\drone_pursuit\constraints.txt djitellopy==2.5.0 "opencv-python<4.12"
python -c "import numpy, cv2, djitellopy; print(numpy.__version__, cv2.__version__)"
mkdir C:\projects\drone_pursuit\drone_pursuit\scripts\tello
mkdir C:\projects\drone_pursuit\drone_pursuit\data\tello
```

The check must print a NumPy version starting with `1.` and an OpenCV version of 4.11 or older, for example `1.26.4 4.11.0`. "Requirement already satisfied" lines are fine.

**Why OpenCV is pinned below 4.12.** OpenCV 4.12 and later require NumPy 2, and Isaac Sim 5.1 only works with NumPy 1.x. If the check prints a NumPy 2.x version, follow Chapter 4.1, *Troubleshooting 1*.

**Why `djitellopy` is pinned to 2.5.0.** Version 2.5 decodes the video with a different library than earlier versions and, as a side effect, delivers pictures in **RGB** colour order, while OpenCV windows and video files expect **BGR**. Every script in this tutorial is written for 2.5; another version could silently swap red and blue in what the detector sees.

**If you have never used a hardware SDK:** it is an ordinary Python library. `drone.takeoff()` sends the text `takeoff` to the drone over Wi-Fi and waits for `ok`. Three kinds of call are all you need:

| Kind | Examples | Purpose |
|---|---|---|
| **Ask** | `get_battery()`, `get_speed_x()`, `get_roll()` | Read numbers the drone reports about itself (its **telemetry**) |
| **Command** | `takeoff()`, `land()`, `send_rc_control(lr, fb, ud, yaw)`, `emergency()` | Tell it to act. `send_rc_control` sends four stick values from −100 to 100: left/right, forward/back, up/down, turn |
| **Stream** | `streamon()`, `get_frame_read()` | Start and read the video |

### Step 2 — Prepare Windows: firewall, two drone ports, and safe network habits

> **Environment:** an **administrator** Command Prompt (Start → type `cmd` → right-click **Command Prompt** → **Run as administrator**), plus `env_drone` for one check.

To fly, your laptop joins a Wi-Fi network created by the drone, and the drone sends two things back: telemetry (battery, speeds, tilt) and video. Windows Firewall blocks both by default. This step opens exactly what the drone needs, only for this project's Python and only from the drone, and keeps everything else closed. It is done once, before the laptop first connects.

**1 — Check the firewall is on.** Start → **Windows Security** → **Firewall & network protection**. Domain, Private and Public network must each say **"Firewall is on"**.

**2 — Find the path of `env_drone`'s Python.** In Anaconda Prompt:

```bat
conda activate env_drone
python -c "import sys; print(sys.executable)"
```

It prints a path such as `C:\Users\[YOUR_USER]\miniconda3\envs\env_drone\python.exe`. Use it in the next commands.

**3 — Open the two drone ports.** In the administrator Command Prompt, with your own path after `program=`:

```bat
netsh advfirewall firewall add rule name="Tello telemetry" dir=in action=allow protocol=UDP localport=8890 remoteip=192.168.10.1 program="C:\Users\[YOUR_USER]\miniconda3\envs\env_drone\python.exe"
netsh advfirewall firewall add rule name="Tello video" dir=in action=allow protocol=UDP localport=11111 remoteip=192.168.10.1 program="C:\Users\[YOUR_USER]\miniconda3\envs\env_drone\python.exe"
```

Each prints `Ok.` What the parts mean:

| Part | Meaning |
|---|---|
| `dir=in action=allow` | Let incoming data through |
| `protocol=UDP localport=8890` / `11111` | Only the two "doors" the Tello sends to: 8890 telemetry, 11111 video |
| `remoteip=192.168.10.1` | Only from the drone's fixed address on its own network |
| `program="...env_drone\python.exe"` | Only for this project's Python, not for any other program |

Without these rules, takeoff still works (commands go *out* from the laptop), but nothing comes back: no battery reading, no video, and the policy would have no inputs.

**4 — Switch the rules on only for drone sessions.** The rules start switched on. In an administrator Command Prompt:

```bat
:: after every drone session
netsh advfirewall firewall set rule name="Tello telemetry" new enable=no
netsh advfirewall firewall set rule name="Tello video" new enable=no

:: before every drone session
netsh advfirewall firewall set rule name="Tello telemetry" new enable=yes
netsh advfirewall firewall set rule name="Tello video" new enable=yes
```

Lines starting with `::` are comments. Each command prints `Updated 1 rule(s). Ok.`

**5 — If Windows asks whether to allow Python on networks, click Cancel.** The pop-up appears when a program first listens for incoming data. With the rules from point 3 it should not appear. If you click **Allow**, Python is opened on every port of every Public network, wider than needed. If the pop-up appeared **before** you created the rules and you clicked Cancel, Windows created a rule that *blocks* Python, and block rules override allow rules: the symptom is `Did not receive a state packet from the Tello`. To remove it: Windows key + R → `wf.msc` → **Inbound Rules** → sort by **Name** → for each `python` / `python.exe` entry with a **red circle**, check **Properties → Programs and Services** shows your `env_drone` path, then right-click → **Delete**.

**6 — Network habits for every session.**

| Habit | Why |
|---|---|
| **One network at a time.** Joining the drone's Wi-Fi disconnects your laptop from any other Wi-Fi. Also unplug any network cable, don't plug your phone in by USB for internet (USB tethering), and keep Windows' Mobile Hotspot off | The laptop is then never on the drone's network and another network at once, so nothing on the drone's network can reach your home network through it |
| **No internet needed while flying.** Indoors or outdoors (for example on your phone's 5G), do installs and downloads before or after a session, never while connected to the drone | The drone's network has no internet, and the laptop should not do anything sensitive while on it |
| **Charge the drone from a wall charger**, not the laptop's USB port | No cable connects the drone to the laptop |
| **Keep the drone switched off when not in use** | It drains its battery and warms up while switched on, even on the table |

**What risk remains:** someone would have to get onto the drone's password-protected network (or tamper with the drone itself) *and* exploit a flaw in the library that decodes the video, while a drone script is running. That is a targeted attack, implausible against a toy drone; keeping Windows and your Python packages up to date shrinks it further.

> **Flying outdoors.** Indoors in a private space is the least regulated situation. Outdoors in Canada, drone operation falls under Transport Canada rules, and deliberately flying one aircraft toward another is not routine. The Tello weighs about 80 g, in the lightest category, but rules still apply (for example, where you may fly). Check current requirements before flying outdoors at all.

### Step 3 — Connect the laptop to the drone and put a password on its network

> **Environment:** `env_drone` (Anaconda Prompt) — 🔌 drone switched on, on a table. Firewall rules switched on (Step 2, point 4).

The Tello broadcasts its own Wi-Fi network, named `TELLO-` plus six characters, with **no password**: anyone nearby could join it and send flight commands. This step connects your laptop, confirms the two can talk, then sets a password. A first script, `hello_drone.py`, reads the battery and the drone's heading.

**1 — Create the first script.**

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\tello\hello_drone.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\tello\hello_drone.py
# ── NEW file — the whole content. Environment: env_drone. Nothing spins.
from djitellopy import Tello

drone = Tello()
drone.connect()                      # sends "command": puts the drone in SDK mode
print(f"battery : {drone.get_battery()} %")
print(f"yaw now : {drone.get_yaw()} deg (power the drone on facing the way it will fly: this should be near 0)")
```

**2 — Switch the drone on where it will take off, facing the way it will fly.** One short press of the power button; wait about 10 s until the light blinks. The drone counts its heading (yaw) from the direction it faces at power-on, and later measurements need that starting direction to be the takeoff direction. Make this a habit for every session.

**3 — Join its network and mark it Public.**
- Wi-Fi icon (bottom right) → **TELLO-XXXXXX** → untick **"Connect automatically"** → **Connect**. Windows shows **"No internet, open"**: expected, the drone's network has no internet and no password yet.
- Windows key + I → **Network & internet** → **Wi-Fi** → **TELLO-XXXXXX properties** → **Network profile type: Public network**. Public turns off file and printer sharing on this network.
- Windows Security → Firewall & network protection should now show **"Public network (active)"** with the firewall on.

**4 — Prove the link.**

*Run from:* `C:\projects\drone_pursuit\drone_pursuit\scripts\tello`
```bat
conda activate env_drone
cd C:\projects\drone_pursuit\drone_pursuit\scripts\tello
python hello_drone.py
```

Expected output:

```
[INFO] tello.py - 462 - Response command: 'ok'
battery : 61 %
yaw now : 0 deg (power the drone on facing the way it will fly: this should be near 0)
```

A battery percentage means telemetry reaches your laptop through the firewall rules. `Did not receive a state packet from the Tello` means it does not: see Step 2, point 5.

**5 — Set the password.** Keep the network's name as it is and choose a password of **8 or more letters and numbers, no spaces or symbols**. Write it on paper. Replace both values below with yours:

```bat
python -c "from djitellopy import Tello; d=Tello(); d.connect(); d.send_control_command('wifi TELLO-XXXXXX YourPassword123')"
```

Expected last line: `Response wifi TELLO-XXXXXX YourPassword123: 'OK,drone will reboot in 3s'`. A timeout or error right after it is harmless: the drone restarts its network before it can reply. (A line like `'utf-8' codec can't decode byte 0xcc` is the drone's garbled first reply; djitellopy retries on its own.)

**6 — Reconnect with the password.** Windows remembers the network as open, so it must forget it first:
- Wait 30 s. Wi-Fi icon → right-click **TELLO-XXXXXX** → **Forget**.
- Click it again — it now shows a **lock** — untick **"Connect automatically"** → **Connect** → enter the password.
- Set it to **Public** again, as in point 3: forgetting the network erased that setting.
- Run `python hello_drone.py` again: the battery must print.

**If the password is lost or refused:** with the drone on, hold its power button for 5 seconds. This resets the network to its factory name with no password; then repeat points 3–6.

**7 — End the session.** Switch the drone off, reconnect to your normal network, and switch the firewall rules off (Step 2, point 4).

### Step 4 — First flight, emergency stop, and which way the drone counts its angles

> **Environment:** `env_drone` (Anaconda Prompt) — 🔌 **drone flies** for A and B, guards on; on a table for C. Firewall rules switched on (Step 2, point 4).

Before any policy flies the drone, this step answers three questions. **Can the laptop fly it?** A short takeoff, hover and landing proves commands reach the drone and the propellers are mounted correctly. **Can you always stop it?** You practise the emergency stop once, safely over a blanket. **Does the drone count tilt and turning the same way as the simulator?** The policy learned "nose down", "right side down" and "turn right" in Isaac Lab's directions (3.1 Part C); the Tello may count them with opposite signs. Recording them now lets the flight script in Chapter 7 translate, so the policy never steers the wrong way.

**Prepare the room.** An empty space of at least 2 × 2 m, nobody else in it, no pets; a rug or a grid of tape strips on the floor in good light (the drone holds its position by filming the floor); a folded blanket in the middle. Charge the battery fully. Place the drone on the blanket, camera end (front) pointing away from you, and switch it on there (Step 3, point 2).

**Start the session:** switch the firewall rules on (Step 2, point 4), join `TELLO-XXXXXX`, then in Anaconda Prompt:

```bat
conda activate env_drone
cd C:\projects\drone_pursuit\drone_pursuit\scripts\tello
```

**A — First flight.**

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\tello\takeoff_test.py`

```python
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
```

```bat
python takeoff_test.py
```

The drone rises to about 1 m, hovers five seconds and lands. Type nothing. Expected output ends with:

```
[INFO] tello.py - 462 - Response takeoff: 'ok'
[INFO] tello.py - 462 - Response land: 'ok'
landed
```

If it tips over or spins as it takes off, a propeller sits on the wrong arm: switch it off and compare each propeller with the diagram in the paper manual.

**B — Emergency stop.** Put the drone back on the blanket, facing the same way, and run `python takeoff_test.py` again. While it hovers, click inside the Anaconda Prompt window, type `x` and press Enter. The motors stop at once and the drone drops onto the blanket; the script prints `motors cut — no landing needed`. This is the drone's own built-in stop (`drone.emergency()`); the script only gives it a keyboard key. Use it only when a flight is about to hit someone or something: for anything else, landing is gentler. There is also a passive safety net: if the drone receives no command for 15 seconds, it lands by itself, so a crashed script does not leave it flying.

**C — Which way the angles count.** You tilt and turn the drone by hand; the script reads the drone's own angle readings each time and saves which way each one counts.

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\tello\check_attitude.py`

```python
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
```

Put the drone on a table, motors off, and run:

```bat
python check_attitude.py
```

Follow its four prompts, holding the drone still before each Enter. Example output (yours may differ in sign):

```
1/4  Put the drone FLAT on the table, nose pointing away from you. ENTER when still ...
     roll +0   pitch +0   yaw -8  (degrees)
2/4  Lift the BACK so the NOSE points DOWN about 20-30 degrees. Hold it. ENTER ...
     pitch changed by -17 degrees
3/4  Put it flat, then lift the LEFT side so the RIGHT side points DOWN 20-30 degrees. Hold. ENTER ...
     roll changed by +27 degrees
4/4  Put it flat again, then TURN it on the table to ITS RIGHT (clockwise seen from above) by about 90 degrees. ENTER ...
     yaw changed by +89 degrees
saved: {'pitch_sign': -1, 'roll_sign': 1, 'yaw_right_sign': 1} → C:\projects\drone_pursuit\drone_pursuit\data\tello\calibration.json
```

Here `pitch_sign: -1` means this Tello's pitch reading goes **down** when the nose goes down. `calibration.json` is a new file the 1.4 scripts keep adding measurements to; the flight script in Chapter 7 reads it. "Too small a change" means a tilt under 8°: repeat with bigger, steadier movements.

**What this confirms about the drone's telemetry:** it reports its tilt angles (roll, pitch) and heading (yaw), but **not how fast it is rotating**. That is why the policy's 17 inputs (3.1 Part C) include tilt but leave rotation rates out: nothing could supply them in flight.

**End the session:** switch the drone off, reconnect to your normal network, and switch the firewall rules off (Step 2, point 4).

> ✅ **Checkpoint 1.4 Step 4**
> 1. The drone took off, hovered and landed under program control
> 2. The emergency stop (`x` + Enter) cut the motors
> 3. `data\tello\calibration.json` contains `pitch_sign`, `roll_sign` and `yaw_right_sign`

### Step 5 — See through the drone's camera and measure how late the video is

> **Environment:** `env_drone` (Anaconda Prompt) — 🔌 drone switched on, **not flying**. Firewall rules switched on (Step 2, point 4).

Step 4 showed that the laptop can fly the drone. This step shows what the drone sees. A picture reaches the laptop a fraction of a second after the camera took it, so whoever steers by it always sees the past. This lateness is called **latency** (from Latin *latere*, "to lie hidden"). You measure it by filming a running stopwatch: the screen then shows the real time and, in the video, a slightly older time. The policy trains with this delay built in (3.1 Part D), because a policy trained on instant pictures reacts to where the target *was* and overshoots.

> ⚠️ **The Tello switches itself off if it sits still for a few minutes.** It has no fan and cools itself with the air from its propellers, so it overheats on a table. Its Wi-Fi disappears with it, which looks like a lost connection. Have everything ready before you switch it on, point a small fan at it or hold it in the air, and let it cool down if it switches off.

**A — Look through the camera.**

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\tello\see_camera.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\tello\see_camera.py
# ── NEW file — the whole content, nothing to insert into.
# ── Environment: env_drone · Tello powered on, NOT flying
# ── Writes (wall test only): C:\projects\drone_pursuit\drone_pursuit\data\tello\calibration.json
#    keys: cam_focal_mm, by_offset
#
# Shows the Tello's live video, resized to 640 x 480 exactly as the detector will see it, with a
# cross at the image centre. Used twice in 1.4:
#   Step 5  colour check, frame size and video delay (stopwatch)
#   Step 7  wall test: click three tape marks → lens focal length and camera tilt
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
```

*Run from:* `C:\projects\drone_pursuit\drone_pursuit\scripts\tello`
```bat
conda activate env_drone
cd C:\projects\drone_pursuit\drone_pursuit\scripts\tello
python see_camera.py
```

A live video window opens, with a small yellow cross in the middle. The camera is at the drone's **rounded end**. Check three things:

| Check | Expected | Why it matters |
|---|---|---|
| Hold something red in front of the camera | It looks red | If it looks blue, red and blue are swapped and the detector sees colours it never trained on: reinstall `djitellopy` 2.5.0 (Step 1) |
| `frame shape from the drone` | `(720, 960, 3)` | Same 4:3 shape as the training pictures (3.1 Part E) |
| `new video frames per second` | About 30 | Far fewer means a weak Wi-Fi link: move closer to the drone |

The script always shows the **newest** picture and drops older ones. Reading every picture in order would build a queue, and the video would fall further and further behind.

**B — Measure the delay.**

**The setup:** both windows are open side by side on your laptop, *and* the drone's camera points at that same laptop screen.

```
   LAPTOP SCREEN
   ┌──────────────┬──────────────┐
   │  Stopwatch   │ Drone video  │
   │  12.48       │  12.31       │  ← the video shows the stopwatch, slightly late
   └──────────────┴──────────────┘
                  ▲
                  │ about 30 cm
            drone's camera
```

1. Open the Windows **Clock** app → **Stopwatch** and start it. It works offline, which matters because the drone's network has no internet.
2. Run `python see_camera.py`. On the laptop screen, place the video window **beside** the stopwatch window, so you can see both at once.
3. Point the drone's camera **at the laptop screen**, aiming at the stopwatch window from about 30 cm, until its digits are readable in the video window. The video also shows itself, repeated smaller and smaller: that is normal.
4. Press **Windows key + Print Screen** ten times, a few seconds apart. The pictures are saved in `Pictures\Screenshots`.
5. Click the video window, press `q`, and switch the drone off.
6. For each screenshot: delay = real stopwatch − stopwatch in the video.

If two digits are smeared together, the camera caught the stopwatch changing. Use the later digit, or skip that screenshot.

**Our results (12 screenshots):**

| | Delay |
|---|---|
| Shortest | about 0.15 s |
| Average | about 0.17 s |
| Longest | about 0.20 s |

Write down your shortest and longest delay; Step 9 uses both. A delay close to one second means pictures are queuing, not that your drone is slow.

**End the session:** switch the drone off, reconnect to your normal network, and switch the firewall rules off (Step 2, point 4).

> ✅ **Checkpoint 1.4 Step 5**
> 1. The live video opens and red looks red
> 2. The frame shape is `(720, 960, 3)`, at about 30 pictures per second
> 3. You wrote down your shortest and longest video delay

### Step 6 — MEASUREMENT 3: how fast can you command it?

> **Environment:** `env_drone`

Counts how many stick commands per second the drone accepts. Chapter 3.1 sets the simulation's decision rate to match, because the same command held for longer moves the drone further than the policy expects.

```python
# measure_rate.py — propellers may stay on; neutral commands do not spin them
import time
from djitellopy import Tello

drone = Tello()
drone.connect()
N = 500
start = time.time()
for _ in range(N):
    drone.send_rc_control(0, 0, 0, 0)
print(f"{N / (time.time() - start):.1f} commands per second")
```

Expect roughly 20–30 for a Tello. **This becomes your control rate**, and Chapter 3 will train at it.

### Step 7 — Write the three numbers down

> **Environment:** none needed — you are writing a text file.

Records the control rate, video delay and available telemetry in `project_notes.txt`. Chapter 3.1 reads all three into the policy's configuration, so this file is the handoff between the hardware half and the simulation half.

Put them in `project_notes.txt`. Chapter 3.1 uses all three:

```
control rate        : 20 Hz            → decimation = 5 in the cfg
video delay         : 175 ms mean, 99–219 ms range
                      → 2–5 control steps at 20 Hz
telemetry available : speeds (cm/s), attitude angles. NO angular rates.
camera              : 960x720, ~83 deg horizontal field of view
```

**Converting delay into steps:** `delay_steps = delay_seconds × control_rate`. At 20 Hz, 175 ms is 3.5 steps; the 99–219 ms range spans roughly 2 to 5 steps.

### Step 8 — Confirm the checker agrees

> **Environment:** `env_drone`

Runs the checker with `--hardware`, which verifies the drone packages are installed and the three measurements are actually recorded. If any is missing, Chapter 3.1 has nothing to build the policy around.

```bat
cd C:\Users\[YOUR_USER]\IsaacLab
isaaclab.bat -p C:\Users\[YOUR_USER]\IsaacLab\check_setup.py --headless --skip-training --hardware
```

Section 11 of the report should now show `djitellopy` and `opencv-python` installed, and all three measurements present in `project_notes.txt`. Those three rows are what Chapter 3 depends on — if any is missing, Chapter 3.1 has nothing to build the policy around.

> ✅ **Checkpoint 1.4**
> 1. Drone's WiFi has a password you set; Windows profile is Public; single adapter
> 2. Took off and landed under program control; `emergency()` tested
> 3. Three measurements recorded in `project_notes.txt`
> 4. `check_setup.py --hardware` shows Section 11 fully green
> 5. You know which telemetry the drone cannot provide, and why that matters for Chapter 3


---
</details>

---

</details>

---

# ██ BLOCK B — Build the Two-Drone Chase Scene in Isaac Sim ██

> 💻 **NO HARDWARE — simulation only.** The drone can stay in its box for the whole of this block.

<details>
<summary>Expand Block B</summary>

**What this block produces:** an Isaac Lab environment containing two aircraft per arena — a defender flown by physics forces, and an attacker whose position you write directly along a circular path — cloned across every parallel environment and confirmed by eye in the viewport. No reward function, no observations about the attacker, and no training happens here. The only artifact is a scene that renders correctly, which is what Block C then attaches a reward and a policy to.

**Why this comes before the policy.** A reward function that reads `self._attacker.data.root_pos_w` cannot be debugged until an attacker exists and moves predictably. Building the scene first means that when Chapter 3's training misbehaves, the scene is already known-good and only the reward or the observations are in question.

**Every file edited in this block is the same one:**

```
C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py
```

---

# Chapter 2 — Add a Second Drone to the Isaac Lab Task and Give It a Flight Path

> 💻 **NO HARDWARE — simulation only.**

<details>
<summary>Expand Chapter 2</summary>

> Edits the template files in Isaaclab's custom drone task to include an attacker drone and makes it move in a randomized way. Then, we render the scene on IsaacSim — just the simulation, no Reinforcement Learning runs or rewards calculation yet.

## 2.1 Spawn the Attacker Drone in Every Parallel Environment (≤1.5h)

<details>
<summary>Expand 2.1</summary>

> **What this subchapter does:** your task file currently spawns one Crazyflie, the defender, and gives it a fixed hover goal. A pursuit needs a second aircraft. This subchapter adds an attacker to the config class, creates and registers it in `_setup_scene`, holds it in place by writing its pose every step, and resets it alongside the defender. At the end you render 16 environments and confirm both drones appear in each. Chapter 2.2 replaces the fixed pose with motion, and Chapter 3 reads the attacker's position to compute observations and reward.

### How two robots coexist in one Direct-workflow environment

You already know the pattern for one robot: an `ArticulationCfg` in the env cfg, instantiated in `_setup_scene`, registered in `self.scene.articulations`. Two robots is the same pattern twice, with two different prim paths under each env namespace:

```
/World/envs/env_0/
   ├── Robot     ← defender (physics + external forces from policy)
   └── Attacker  ← attacker (we write its pose every step)
/World/envs/env_1/
   ├── Robot
   └── Attacker
   ...
```

`clone_environments` replicates everything under `env_.*`, so the attacker is copied into all 2048 environments by the same mechanism that already copies the defender and the goal markers. You write the attacker once.

### Step 1 — Add the attacker's spawn recipe and the pursuit constants to the config class

<details>
<summary>Expand Step 1</summary>

> **Environment:** none needed — you are editing files.

The config class currently describes one drone. This step adds a second `ArticulationCfg` that reuses `CRAZYFLIE_CFG` — the same spawn recipe as the defender, since a Crazyflie is the only quadcopter asset Isaac Lab ships — changing only the prim path and the starting position. It also adds three plain numbers the pursuit needs: how close counts as a capture, how far the defender may stray, and how fast the attacker flies. Chapters 3.1 and 3.2 read all three.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: the imports at the very top of the file ────────────────────────

from isaaclab.assets import Articulation, ArticulationCfg     # ← ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg         #   may already be
from isaaclab.utils import configclass                        #   imported; if so,
from isaaclab_assets import CRAZYFLIE_CFG                     #   leave as-is
# ... the rest of the existing imports, unchanged ...


# ── SECTION: the config class, roughly 30 lines down ────────────────────────

@configclass
class QuadcopterEnvCfg(DirectRLEnvCfg):
    # --- EXISTING CODE (leave everything above and below untouched) ---
    episode_length_s = 10.0
    decimation = 2
    action_space = 4
    observation_space = 12
    # ... sim cfg, scene cfg, reward scales, etc. ...

    # defender — EXISTING LINE, unchanged
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # ▼▼▼ INSERT HERE! — add these lines directly BELOW the `robot:` line ▼▼▼

    # attacker — same drone asset, different prim path, spawned 4 m away at 1.5 m
    attacker: ArticulationCfg = CRAZYFLIE_CFG.replace(
        prim_path="/World/envs/env_.*/Attacker",
        init_state=ArticulationCfg.InitialStateCfg(pos=(4.0, 0.0, 1.5)),
    )

    # pursuit geometry knobs (plain attributes, like the reward scales you know)
    capture_radius = 0.35        # meters — "caught" if closer than this
    arena_radius = 8.0           # meters — episode fails if defender strays this far
    attacker_speed = 0.6         # m/s along its path (tuned in Ch. 3.3)

    # ▲▲▲ END OF INSERT — the existing reward-scale lines continue below ▲▲▲

    lin_vel_reward_scale = -0.05          # ← EXISTING, unchanged
    ang_vel_reward_scale = -0.01          # ← EXISTING, unchanged
```

**Why 0.35 m for the capture radius.** A Crazyflie is about 9 cm rotor to rotor, so 0.35 m means the two airframes roughly overlap. Requiring actual mesh contact would make the capture bonus in 3.2 fire so rarely during early training that the policy would never learn what earns it.

**Also raise `env_spacing`.** In the same config class, find the scene cfg line and change one number:

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: inside QuadcopterEnvCfg, the scene line ────────────────────────

    # BEFORE:
    # scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=2.5, ...)

    # AFTER — env_spacing must be at least 2 * arena_radius:
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=16.0,
                                                     replicate_physics=True)
```

With smaller spacing, a neighbouring environment's drones sit inside this environment's arena volume, and the camera you attach in 5.2 would photograph them.

</details>

### Step 2 — Create and register the attacker in `_setup_scene`

<details>
<summary>Expand Step 2</summary>

> **Environment:** none needed — you are editing files.

`_setup_scene` builds the world once before simulation starts. The config from Step 1 is only a description; this step turns it into a live object and adds it to `self.scene.articulations`. Registration is what makes the scene refresh the attacker's position and velocity buffers each step — without it the drone renders but `root_pos_w` never changes, and Chapter 3's reward would read a frozen number with no error.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method _setup_scene ───────────────────────

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)                    # ← EXISTING

        # ▼▼▼ INSERT HERE! — one line, directly below the defender ▼▼▼
        self._attacker = Articulation(self.cfg.attacker)
        # ▲▲▲ END OF INSERT ▲▲▲

        self.scene.articulations["robot"] = self._robot               # ← EXISTING

        # ▼▼▼ INSERT HERE! — one line, directly below the defender's registration ▼▼▼
        self.scene.articulations["attacker"] = self._attacker
        # ▲▲▲ END OF INSERT ▲▲▲

        # --- EXISTING CODE BELOW, unchanged: ground plane, clone_environments, lights ---
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        # ... lights ...
```

⚠️ Both inserted lines must appear **before** `clone_environments`, because cloning copies whatever exists under `env_.*` at the moment it runs.

</details>

### Step 3 — Hold the attacker in place by writing its pose every step

<details>
<summary>Expand Step 3</summary>

> **Environment:** none needed — you are editing files.

The attacker is a physics body with nothing driving it, so PhysX will drop it to the floor. Until 2.2 gives it a path, this step pins it at its spawn point by overwriting its root pose and zeroing its velocity on every step. It is temporary scaffolding, but it lets you confirm spawning and cloning work before motion adds a second thing that could be wrong.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method _apply_action ──────────────────────

    def _apply_action(self):
        # EXISTING LINE — the defender's thrust and moments, unchanged
        self._robot.set_external_force_and_torque(
            self._thrust, self._moment, body_ids=self._body_id
        )

        # ▼▼▼ INSERT HERE! — everything below, at the END of the method ▼▼▼
        # attacker: hold pose. TEMPORARY — replaced by _move_attacker() in 2.2
        hold = self._attacker.data.default_root_state.clone()
        hold[:, :3] += self.scene.env_origins            # local spawn pos → world coords
        self._attacker.write_root_pose_to_sim(hold[:, :7])
        self._attacker.write_root_velocity_to_sim(torch.zeros_like(hold[:, 7:]))
        # ▲▲▲ END OF INSERT — nothing else in this method ▲▲▲
```

**Flag — this is different from the control you know.** The defender is *dynamic*: you apply forces and PhysX integrates them into motion. The attacker is *kinematic* (from Greek *kinema*, "motion" — describing motion without the forces producing it): you write its pose directly, and PhysX never computes gravity or collision response for it. The trade-off is that a kinematic attacker is not pushed around on contact. That costs nothing here, because "capture" in 3.2 is a distance comparison, not a collision event.

</details>

### Step 4 — Return the attacker to its spawn point on every reset

<details>
<summary>Expand Step 4</summary>

> **Environment:** none needed — you are editing files.

`_reset_idx` restarts only the environments whose episode just ended. The defender is already reset there; the attacker needs the same treatment or it will begin the new episode at whatever pose the last one left it in, which makes the starting distance differ unpredictably between episodes.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method _reset_idx ─────────────────────────

    def _reset_idx(self, env_ids):
        # --- EXISTING CODE, unchanged: logging, super()._reset_idx, goal resampling ---
        # ... existing defender reset, which ends with lines like these: ---
        default_root_state = self._robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)

        # ▼▼▼ INSERT HERE! — mirror the four lines above, for the attacker ▼▼▼
        a_state = self._attacker.data.default_root_state[env_ids].clone()
        a_state[:, :3] += self.scene.env_origins[env_ids]
        self._attacker.write_root_pose_to_sim(a_state[:, :7], env_ids)
        self._attacker.write_root_velocity_to_sim(a_state[:, 7:], env_ids)
        # ▲▲▲ END OF INSERT ▲▲▲
```

Every line indexes by `env_ids`. Writing the whole table instead would teleport the environments still mid-flight back to their start.

</details>

### Step 5 — Render 16 environments and confirm both drones appear

<details>
<summary>Expand Step 5</summary>

> **Environment:** `env_drone`

Nothing has been trained, so there is nothing to play back. The quickest way to see the scene is to run training for a few iterations *without* `--headless`, which opens the viewport while an untrained policy emits random actions. What you are checking is that the attacker exists in every cloned environment and that the defender's force pipeline still works.

*Run from:* `C:\projects\drone_pursuit\drone_pursuit` — *the script lives in:* `C:\projects\drone_pursuit\drone_pursuit\scripts\skrl\`
```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\skrl\train.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 16
```

You should see 16 arenas, each with a jittering defender (random policy) and an attacker hovering frozen at (4, 0, 1.5).

</details>

> ✅ **Checkpoint 2.1**
> 1. No spawn errors across 16 envs
> 2. Attacker visibly present and motionless at its spawn point in every env
> 3. Defender still jitters under the (untrained) policy — proving you didn't break its force pipeline

</details>

---

## 2.2 Move the Attacker Along a Randomised Circular Path (≤1.5h)

<details>
<summary>Expand 2.2</summary>

> **What this subchapter does:** a frozen attacker turns the pursuit into the hover task with a different goal position — the policy would learn to fly to one point. This subchapter replaces the held pose from 2.1 with a parametric path (a horizontal circle plus a vertical bob), and randomises each environment's starting angle and direction of travel so no two chases are identical. The path's speed, `attacker_speed`, becomes the difficulty dial that Chapter 3.3's curriculum turns from 0.3 to 1.0 m/s.

### Why a scripted path rather than a second RL agent

Three ways to drive an attacker, in order of cost:

1. **Parametric path** (sin/cos loop) — deterministic, tunable by one number, needs no training. ← **what we use**
2. Reactive script (flee from the defender) — a harder target, but early in training a random defender and a fleeing attacker can lock into loops that produce no useful experience.
3. RL attacker (adversarial / MARL) — a research-scale problem. Chen, Yu et al. (Tsinghua, arXiv:2409.15866) do this with MAPPO plus a generated curriculum.

The rule the whole tutorial follows is **change one hard thing at a time**. The hard thing in Chapter 3 is the pursuit reward, so the attacker stays simple until that works.

### Step 1 — Understand the path the attacker will fly

<details>
<summary>Expand Step 1</summary>

> **Environment:** none needed — this step is explanation only, nothing is edited.

The path is a point travelling around a horizontal circle of radius 3 m while rising and falling by 0.4 m. Two lines of arithmetic produce it, and one constant — `attacker_speed` — controls how hard the chase is.

```
      TOP VIEW                        SIDE VIEW
   .──────────.                    z
  /            \                 1.9 ┈╭─╮┈┈┈┈╭─╮┈    ← bobbing ±0.4 m
 │      ●──────│──→ x           1.5 ─┤  ╰────╯  ├─
  \     center /                 1.1 ┈┈┈┈┈┈┈┈┈┈┈┈
   '──────────'
   R = 3 m circle                horizontal loop + vertical wave
```

`sin` and `cos` here are just the x and y coordinates of a point walking around a circle — that is the whole of the maths involved. This is pseudocode for understanding, not code to paste:

```
theta = phase + direction * (attacker_speed / R) * t     # angle grows over time
x = R * cos(theta);  y = R * sin(theta)                  # the circle
z = 1.5 + 0.4 * sin(0.7 * t + phase)                     # the bob
```

`attacker_speed / R` converts metres per second along the path into radians per second, so raising `attacker_speed` from 0.3 to 0.6 in Chapter 3.3 genuinely doubles the target's ground speed rather than changing an abstract rate.

</details>

### Step 2 — Write the trajectory method and randomise it per environment

<details>
<summary>Expand Step 2</summary>

> **Environment:** none needed — you are editing files.

Here we are not simulating the attacker drone movement with physics. We are simply telling where to place the attacker on every tick/second. We are "teletransporting" it to a defined position every second. This part defines the attacker drone position every second (trajectory).
Since we are programming the attacker drone to move on a circle, the way we define its position on a circle is by: at each point we calculate the angle "theta" on a circle. Given theta, we calculate sin(theta), cos(theta) which give us the y and x coordinates. Given the angle, where is the attacker sitting on a circle? 
This step replaces the "hold pose" block from 2.1 with a new method, `_move_attacker`, which computes a new position each physics tick and writes it to the simulator. It also allocates three per-environment buffers — starting angle, direction of travel, and an episode clock — and re-randomises the first two on every reset. Without that randomisation, every environment presents the identical chase and the policy can memorise one manoeuvre sequence instead of learning to intercept a moving target.

<details><summary>Glossary:</summary>
     
**The five moving parts**

- Radius (_atk_radius = 3.0) — the length of the clock hand, in metres. It sets how big the circle is. Nothing about it changes during flight.

- theta — the angle the hand is currently pointing at, measured from a fixed "zero" direction. This is the one number that says where on the circle the attacker is right now. Everything else in the calculation exists only to produce theta. It is measured in radians rather than degrees.
  
- Radian: how much of the circle has the point raced/swept? 1 radian = a lengh equals to 1 radius folded onto the circle's outer circumference. 

- phase — where the hand was pointing at the very start of the episode, before it began moving. It's the starting angle. Each environment draws a random one (torch.rand(n) * 2 * math.pi, i.e. anywhere from 0 to a full lap), so environment 7's attacker begins at the far side of its circle while environment 12's begins near its defender. Without it, all 2048 attackers would start at the identical spot.

- direction — either +1 or −1. It decides whether the hand sweeps counter-clockwise or clockwise. Multiplying by −1 makes the angle shrink over time instead of grow, which runs the circle backwards.

- t (_atk_t): time: — a stopwatch, in seconds, counting from the moment this episode started. It's the only thing that changes on its own; the attacker moves because t keeps growing.

- w — angular speed/velocity: how many radians the hand sweeps per second. It is attacker_speed / radius, and the division is there because a bigger circle means the same angular sweep covers more ground. Walking around a running track and around a dinner plate at 1 m/s are wildly different angular rates.

- physics_dt — the length of one physics tick, 1/100 second. Isaac Sim advances the world in these small jumps, and this method is called on each one. Adding physics_dt to t every call is how the stopwatch keeps time.

- cos(theta) and sin(theta) — the pair that turns an angle into a position. Given an angle, cos gives the horizontal distance from the centre (x) and sin gives the vertical distance, both for a circle (y) of radius 1. Multiply each by 3 and you have a point on a 3-metre circle. 

</details>

Three separate edits to the same file follow. Make them in order.

**Edit 0 of 3 — import math

```py
from __future__ import annotations

import gymnasium as gym
import math              # < Add this
import torch
```

**Edit 1 of 3 — allocate the buffers in `__init__`:**

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method __init__ ───────────────────────────
# ── (at the top of the file, add `import math` if it is not already there)  ──

    def __init__(self, cfg: QuadcopterEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # --- EXISTING CODE, unchanged: action/thrust/moment buffers, logging dict ---
        self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._desired_pos_w = torch.zeros(self.num_envs, 3, device=self.device)

        # ▼▼▼ INSERT HERE! — attacker trajectory state, one row per environment ▼▼▼
        self._atk_phase = torch.zeros(self.num_envs, device=self.device)   # start angle
        self._atk_dir = torch.ones(self.num_envs, device=self.device)      # +1 or -1 (CW/CCW)
        self._atk_t = torch.zeros(self.num_envs, device=self.device)       # per-env clock
        self._atk_radius = 3.0                                             # metres
        # ▲▲▲ END OF INSERT ▲▲▲

        # --- EXISTING CODE BELOW, unchanged: self._body_id, self._robot_mass, etc. ---
```

**Edit 2 of 3 — add the new method and call it from `_apply_action`:**

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method _apply_action ──────────────────────

    def _apply_action(self):
        self._robot.set_external_force_and_torque(          # ← EXISTING, unchanged
            self._thrust, self._moment, body_ids=self._body_id
        )

        # ▼▼▼ DELETE the four "hold pose" lines you added in 2.1 Step 3: ▼▼▼
        #   hold = self._attacker.data.default_root_state.clone()
        #   hold[:, :3] += self.scene.env_origins
        #   self._attacker.write_root_pose_to_sim(hold[:, :7])
        #   self._attacker.write_root_velocity_to_sim(torch.zeros_like(hold[:, 7:]))
        # ▲▲▲ and REPLACE them with this single call: ▲▲▲
        self._move_attacker()


    # ▼▼▼ INSERT HERE! — a brand-new method, directly BELOW _apply_action ▼▼▼
    def _move_attacker(self):
        """Kinematic attacker: circle + vertical bob, written to sim each physics tick."""

        # Advance the stopwatch by one physics tick (1/100 s). This is the only
        # line that makes anything move — everything below just reads the clock.
        self._atk_t += self.physics_dt

        # Convert "metres per second along the path" into "radians of angle per
        # second". Dividing by the radius is what makes attacker_speed mean m/s:
        # on a bigger circle the same angle covers more ground, so it needs less angle.
        # w = angular velocity = radians per second
        w = self.cfg.attacker_speed / self._atk_radius            # m/s → rad/s

        # Where the clock hand points RIGHT NOW = where it started (phase)
        # + how far it has swept since (w × t), run forwards or backwards (direction).
        # One number per environment, because phase and direction differ per env.
        # theta = angle on a circle = phase (starting angle) + direction (-1 or 1) * radians per second * time
        theta = self._atk_phase + self._atk_dir * w * self._atk_t

        # An empty table: one row per environment, three columns (x, y, z).
        # Filled in over the next three lines.
        pos = torch.zeros(self.num_envs, 3, device=self.device)

        # Turn the angle into a position. cos gives the offset along x for a
        # circle of radius 1; multiplying by 3 stretches it to a 3-metre circle.
        pos[:, 0] = self._atk_radius * torch.cos(theta)

        # Same for the y offset, using sin. Together, cos and sin place the point
        # exactly on the circle, whatever angle theta happens to be.
        pos[:, 1] = self._atk_radius * torch.sin(theta)

        # Altitude. This sin is NOT a circle coordinate — it is being used as a
        # wave over time: hover at 1.5 m, rise and fall 0.4 m either side.
        # 0.7 sets how fast it bobs (radians per second); adding phase means each
        # environment's bob is out of step with the others, like the circle is.
        pos[:, 2] = 1.5 + 0.4 * torch.sin(0.7 * self._atk_t + self._atk_phase)

        # Everything above was measured from the environment's own centre. Adding
        # env_origins shifts each row to where that arena actually sits in the world.
        pos += self.scene.env_origins                             # local → world

        # Read the attacker's current pose (position + which way it is facing),
        # so we can change only the part we care about.
        pose = self._attacker.data.root_pose_w.clone()

        # Overwrite the position columns with the new point. Columns 3 onward hold
        # the facing direction and are left untouched — the attacker slides around
        # the circle without turning.
        pose[:, :3] = pos                                         # keep orientation as-is

        # Hand the new pose to the physics engine. This is a teleport, not a push:
        # PhysX places the body exactly here rather than working out how it got there.
        self._attacker.write_root_pose_to_sim(pose)

        # On the very first tick there is no previous position to compare against,
        # so seed it with the current one. This makes the first velocity come out
        # as zero instead of a meaningless huge jump.
        if not hasattr(self, "_atk_prev_pos"):
            self._atk_prev_pos = pos.clone()

        # Speed = distance moved ÷ time taken. Because the attacker is teleported
        # rather than pushed, PhysX has no velocity for it — so we work it out
        # ourselves from where it was one tick ago.
        self._atk_vel = (pos - self._atk_prev_pos) / self.physics_dt

        # Remember today's position so the next tick can do the same subtraction.
        self._atk_prev_pos = pos.clone()
    # ▲▲▲ END OF INSERT ▲▲▲


    def _get_observations(self) -> dict:      # ← EXISTING method, continues below
        ...
```

**Edit 3 of 3 — re-randomise the chase on reset:**

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method _reset_idx ─────────────────────────

    def _reset_idx(self, env_ids):
        # --- EXISTING CODE, unchanged, including the attacker reset from 2.1 Step 4 ---
        self._attacker.write_root_velocity_to_sim(a_state[:, 7:], env_ids)

        # ▼▼▼ INSERT HERE! — directly below the attacker pose reset ▼▼▼
        n = len(env_ids)
        self._atk_phase[env_ids] = torch.rand(n, device=self.device) * 2 * math.pi
        self._atk_dir[env_ids] = torch.where(
            torch.rand(n, device=self.device) > 0.5, 1.0, -1.0
        )
        self._atk_t[env_ids] = 0.0
        # ▲▲▲ END OF INSERT ▲▲▲
```

Every quantity here is a batched torch tensor covering all environments at once — no Python loop over envs. Every reward and observation function you write in Chapter 3 follows the same rule, because a per-env loop at 2048 environments would dominate step time.

This is domain randomisation applied to behaviour rather than appearance — the same reasoning that made you randomise lighting and textures in the pallet-jack SDG pipeline, moved from what the scene looks like to what the target does.

</details>

#### Step 2.2 — Paint the defender blue for differentiation

Both drones come from the same recipe (CRAZYFLIE_CFG), so they look identical. Isaac Lab lets you attach a visual material — paint, essentially — to a spawn recipe without touching the USD file.

inside file `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

In ``QuadcopterEnvCfg``, replace the existing robot: line with:


### Step 3 — Render the scene and confirm the attacker's orbit

<details>
<summary>Expand Step 3</summary>

> **Environment:** `env_drone`

Run 16 environments without `--headless` again. Motion has to be smooth here because Chapter 3.1 computes the attacker's apparent size and bearing from this position each step, and a stuttering path would produce jumpy readings that the policy learns to distrust.

*Run from:* `C:\projects\drone_pursuit\drone_pursuit` — *the script lives in:* `C:\projects\drone_pursuit\drone_pursuit\scripts\skrl\`
```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\skrl\train.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 16
```

You should see attackers sweeping circles at different starting angles and in both directions, while the defenders jitter under the random policy.

</details>

> ✅ **Checkpoint 2.2**
> 1. Attackers orbit smoothly — if the motion stutters, confirm `_move_attacker` is called from `_apply_action` (physics rate) and not from `_get_observations` (env-step rate)
> 2. Different envs show different phases and directions
> 3. After episodes time out, the trajectories re-randomise
> 4. Commit to git: "attacker added and moving — scene complete"
> 5. You run the simulation: the defender (blue) is wobbling erratically - still no training or policy, the attacker (gray) is gliding smoothly with its rotors still - that's because we are manually moving it around, it is know being flown by a physics simulation. 

</details>

</details>

</details>

---

# 🏁 MILESTONE 1 — The Attacker Drone Joins the Scene and Flies a Random Path

<details>
<summary>Expand Milestone 1 — what was achieved and how to demo it</summary>

**What was achieved**

Started from Isaac Lab's built-in Crazyflie hover task and added a second drone, the attacker, to every parallel arena. The attacker is not flown by physics: the code writes its position directly on every physics tick, moving it around a 3 m circle while bobbing up and down. Each new episode gives it a random starting point and direction. The simulation shows a grid of arenas, each with a blue defender and a grey attacker gliding smoothly with still rotors. In this demo the defender's controls are held at zero, so it just hovers.

**Scripts behind it**

| File | Role |
|---|---|
| `source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py` | Spawns the attacker (`_setup_scene`), moves it (`_move_attacker`), re-randomises its path (`_reset_idx`) |
| `source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\__init__.py` | Registers the task `Template-Drone-Pursuit-Direct-v0` |
| `scripts\zero_agent.py` | Isaac Lab's standard script that sends all-zero commands every step |

**Run the demo**

> **Environment:** `env_drone` · **Run from:** `C:\projects\drone_pursuit\drone_pursuit`

```bat
conda activate env_drone
cd C:\projects\drone_pursuit\drone_pursuit
python scripts\zero_agent.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 4
```

**What the audience sees:** 4 arenas. In each, the blue defender hovers almost still, and the grey attacker circles it, rising and falling, rotors not spinning. Every 10 s the episode restarts and each attacker starts from a new point, some clockwise, some anticlockwise. The drones are about 10 cm wide: in the **Stage** panel, click `/World/envs/env_0/Attacker`, then hover over the viewport and press **F** to zoom in on it. Close the window to stop.

</details>

</details>

---
# ██ BLOCK C — Train the Reinforcement Learning Policy That Flies the Chase ██

<details>
<summary>Expand Block C</summary>

 💻 **NO HARDWARE — simulation only.** The drone stays in its box. This block needs the three measurements from 🔌 subchapter 1.4 in `project_notes.txt`. **If you do not have the drone yet**, create the file with the estimates below, marked as estimates, and replace them after 1.4. Every number in 3.1 is built from this file, and the 3.1 checker reads it.

**What this block produces:** `best_agent.pt`, a skrl checkpoint holding a neural network that takes 17 numbers describing the defender's own motion and what its camera reports, and emits 4 stick commands that close on the attacker. It also produces one measured constant, `capture_ang_size`, which Block F needs to declare a capture without a simulator.

**What it does not use:** rendered images. Every observation in this block is computed arithmetically from ground-truth positions, using the same equations a camera would obey. That is what keeps training as fast as the plain hover task while producing a policy that runs unchanged on real camera data in Blocks F and G.

**Every file edited in this block is the same one:**

```
C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py
```

---

# Chapter 3 — Define the Policy's Inputs and Outputs, Write the Reward, and Train with PPO

> 💻 **NO HARDWARE — simulation only**, but every number in 3.1 comes from the 🔌 1.4 measurements.

<details>
<summary>Expand Chapter 3</summary>

## 3.1 Define the Four Commands the Policy Sends and the Seventeen Numbers It Receives (≤1.5h)

<details>
<summary>Expand 3.1</summary>

> **What this subchapter does:** a policy is defined by two interfaces — what it emits and what it is given. This subchapter sets both, using the three measurements you took from the Tello in 1.4. The four outputs become normalised stick commands instead of forces; the seventeen inputs contain only quantities a Tello can actually supply, arrive delayed by the video latency you measured, and describe the attacker purely in camera terms. Getting these right now is what lets the checkpoint you train in 3.3 fly the real drone in Chapter 7 without a second training run.

> **Environment for Parts A to G:** none needed — they are all edits to `quadcopter_env.py`. You run nothing until the sanity check at the end of 3.1.

These are the parameters in this chapter that need to be swapped by the real measurements from the Tello drone hardware: 
- `decimation = 5` (3.1 Part B), from the control rate. Calculate it as 100 ÷ your measured Hz, rounded to a whole number.
- `obs_delay_min = 2` and obs_delay_max = 6 (3.1 Part D), from the video delay. Calculate each as delay in seconds × your control rate in Hz.
- `observation_space = 17` (3.1 Part C). Change it only if the telemetry differs, which is unlikely.

**No drone yet? Create a placeholder notes file first.** Save this as `C:\projects\drone_pursuit\drone_pursuit\project_notes.txt`:

Do this so the 3.1 checker can refer to a project_notes.txt file and pass - even if this file still contains dummies.

```
ESTIMATES - replace with real Tello measurements from 1.4
control rate        : 20 Hz            → decimation = 5 in the cfg
video delay         : 175 ms mean, 99–219 ms range
                      → 2–5 control steps at 20 Hz
telemetry available : speeds (cm/s), attitude angles. NO angular rates.
camera              : 960x720, ~83 deg horizontal field of view
```

The 3.1 checker will pass with a `[??]` warning that these are the tutorial's example numbers. That warning is intended: it stays until you replace them with measurements.

### Part A — Replace force outputs with the four stick commands a Tello accepts

<details>
<summary>Expand Part A</summary>

Isaac Lab's hover task outputs one thrust and three torques. **A Tello does not accept forces.** It accepts four normalised channels and runs its own stabiliser underneath:

```
   channel 0   forward / backward
   channel 1   left / right
   channel 2   up / down
   channel 3   turn (yaw rate)
```

That built-in stabiliser is a large amount of balancing work the policy no longer has to learn — and a large amount of behaviour the simulation must now imitate, because the policy will be trained against whatever the simulation does.

4 edits to the same file.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

**Edit 1 — measure how hard the drone is to turn, in `__init__`:**

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method __init__ ───────────────────────────

        self._robot_weight = (self._robot_mass * self._gravity_magnitude).item()   # ← EXISTING

        # ▼▼▼ INSERT HERE! — resistance to turning (yaw inertia), scales the yaw twist ▼▼▼
        inertias = self._robot.root_physx_view.get_inertias()
        self._robot_izz = inertias[0, self._body_id[0], 8].item()
        self._robot_ixx = inertias[0, self._body_id[0], 0].item()     # ◄──  resistance to rolling (tipping sideways)
        self._robot_iyy = inertias[0, self._body_id[0], 4].item()     # ◄──  resistance to pitching (nose up/down)
        print(f"[3.1] defender yaw inertia = {self._robot_izz:.2e} kg*m^2")
        # ▲▲▲ END OF INSERT ▲▲▲
```

Expect the print to show roughly `3e-05`. Mass tells you how hard the drone is to *push*; inertia tells you how hard it is to *turn*.

**Edit 2 of 3 — replace the force outputs with stick commands, in `_pre_physics_step`:**

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method _pre_physics_step ──────────────────

    def _pre_physics_step(self, actions: torch.Tensor):

        # ▼▼▼ DELETE the hover task's force conversion — these three lines: ▼▼▼
        #   self._actions = actions.clone().clamp(-1.0, 1.0)
        #   self._thrust[:, 0, 2] = self.cfg.thrust_to_weight * self._robot_weight * (self._actions[:, 0] + 1.0) / 2.0
        #   self._moment[:, 0, :] = self.cfg.moment_scale * self._actions[:, 1:]
        # ▲▲▲ and REPLACE the whole method body with the code below ▲▲▲

        # ▼▼▼ INSERT HERE! ▼▼▼
        self._actions = actions.clone().clamp(-1.0, 1.0)

        desired_vel_b = self._actions[:, :3] * self.cfg.max_speed        # m/s
        desired_yaw_rate = self._actions[:, 3] * self.cfg.max_yaw_rate   # rad/s

        # stands in for the Tello's own stabiliser
        vel_error = desired_vel_b - self._robot.data.root_lin_vel_b
        force_b = self.cfg.vel_gain * vel_error * self._robot_mass
        # cancel gravity along the drone's own axes, so "up" stays up even when tilted
        force_b -= self._robot_weight * self._robot.data.projected_gravity_b

        # set_external_force_and_torque reads forces in the drone's OWN frame — no rotation needed
        self._thrust[:, 0, :] = force_b
        yaw_error = desired_yaw_rate - self._robot.data.root_ang_vel_b[:, 2]
        self._moment[:, 0, 2] = self.cfg.yaw_gain * yaw_error * self._robot_izz
        # ▲▲▲ END OF INSERT ▲▲▲
```

**Edit 3 of 3 — the four constants it reads, in the config class:**

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnvCfg, next to the 2.1 pursuit knobs ──────────

    capture_radius = 0.35        # ← EXISTING, from 2.1
    arena_radius = 8.0           # ← EXISTING, from 2.1
    attacker_speed = 0.6         # ← EXISTING, from 2.1

    # ▼▼▼ INSERT HERE! — the stick-command model ▼▼▼
    max_speed = 2.0          # m/s — conservative; a Tello can do more
    max_yaw_rate = 1.5       # rad/s
    vel_gain = 3.0           # how hard the stand-in stabiliser corrects speed
    yaw_gain = 10.0          # <<< CHANGED TO 10.0. BEFORE = 0.05. Fixes ~10% of the turning error per physics tick             
    att_gain = 100.0         # ◄──   how hard it pulls back to level (per unit of tilt)
    att_damp = 20.0          # ◄──   how hard it brakes a tipping rotation
    # ▲▲▲ END OF INSERT ▲▲▲
```

**Edit 4: - Tello's autopilot**

```py
    # Hands those forces to the physics engine, repeatedly. ...                              # ← EXISTING (anchor)
    def _apply_action(self):                                                                  # ← EXISTING (anchor)
        # ▼▼▼ NEW — stand-in for the Tello's level-holding autopilot, every physics tick ▼▼▼
        g_b = self._robot.data.projected_gravity_b      # (0, 0, -1) when perfectly level
        w_b = self._robot.data.root_ang_vel_b           # how fast it is rotating, own axes
        # roll (tipping sideways) shows up in g_b[:, 1]; pitch (nose up/down) in g_b[:, 0]
        self._moment[:, 0, 0] = ( self.cfg.att_gain * g_b[:, 1] - self.cfg.att_damp * w_b[:, 0]) * self._robot_ixx
        self._moment[:, 0, 1] = (-self.cfg.att_gain * g_b[:, 0] - self.cfg.att_damp * w_b[:, 1]) * self._robot_iyy
        # ▲▲▲ END OF NEW ▲▲▲
        self._robot.set_external_force_and_torque(self._thrust, self._moment, body_ids=self._body_id)   # ← EXISTING
        self._move_attacker()                                                                             # ← EXISTING
```

The real Tello's autopilot also keeps the drone level before any command arrives. Edits 1–3 only imitate its speed and turning control, so without this edit nothing corrects roll or pitch and the drone tumbles. It runs in _apply_action so it corrects on every physics tick (100 Hz), like a real stabiliser

**Why the yaw twist is multiplied by inertia.** A fixed twist that suits a heavy drone is far too strong for a 30-gram Crazyflie. Each physics tick it over-corrects the turning speed about 20 times past the target. Within 20 ticks the spin speed is effectively infinite and every reading becomes `NaN`, which is exactly what the 3.1 checker catches at step 4. Multiplying by inertia works the same way the speed line multiplies by mass: `yaw_gain` then means "fix about 10% of the turning error per tick", which settles smoothly on any airframe.

**Why the force is not rotated.** Isaac Lab applies external forces in the drone's own frame by default. Rotating the force into world directions first turns it twice, so once the drone has turned, "forward" pushes sideways and drones drift out of their allowed height band. The gravity term uses `projected_gravity_b` (which way "down" is, seen from the drone) so it keeps cancelling gravity when the drone tilts.

**Why approximate rather than model the real stabiliser.** The Tello's control law is undocumented, so no amount of effort reproduces it exactly. What must match is the *interface* — four normalised numbers in, roughly velocity-like behaviour out. Section 3.3's randomisation of mass, thrust and drift covers the remaining gap, and 7.4 narrows `vel_gain` using real flight logs.

</details>

</details>

</details>

</details>
---

# 🏁 MILESTONE 2 — The Defender Is Flown With the Same Four Stick Commands as a Real Tello

<details>
<summary>Expand Milestone 2 — what was achieved and how to demo it</summary>

**What was achieved**

Isaac Lab's drone is normally pushed with raw motor forces, which a real Tello does not accept. The defender's controls were replaced with the four stick commands a Tello takes: forward/back, left/right, up/down and turn. A small stand-in autopilot in the environment turns each command into forces and keeps the drone level, like the Tello's own. Nothing is trained yet: this demo sends random stick commands 20 times per second. The defender darts in random directions but stays upright and within speed limits.

**Scripts behind it**

| File | Role |
|---|---|
| `source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py` | `_pre_physics_step`: turns the 4 stick commands into a desired speed and turn rate · `_apply_action`: the stand-in autopilot that keeps the drone level · `QuadcopterEnvCfg`: `max_speed`, `max_yaw_rate`, `decimation` (20 commands per second) |
| `scripts\random_agent.py` | Isaac Lab's standard script that sends random commands between −1 and 1 every step |

**Run the demo**

> **Environment:** `env_drone` · **Run from:** `C:\projects\drone_pursuit\drone_pursuit`

```bat
conda activate env_drone
cd C:\projects\drone_pursuit\drone_pursuit
python scripts\random_agent.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 4
```

**What the audience sees:** before the window opens, the terminal prints the two interfaces: `Gym action space: Box(-inf, inf, (4, 4), float32)` (4 arenas × the four sticks) and `Gym observation space: Box(-inf, inf, (4, 17), float32)` (4 arenas × the 17 numbers the future policy will receive). In the viewport, each blue defender jerks in a new direction many times per second but never tips over or spins out of control, because the autopilot holds it level. The attacker keeps circling. Close the window to stop.

</details>

---

<details>
<summary>Expand Continuation Block C - Chapter 3</summary>

### Part B — Set the control rate to the value you measured in 1.4

<details>
<summary>Expand Part B</summary>

From 1.4, Step 6. If you measured 20 commands per second:

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnvCfg, the first few lines of the class ───────

    episode_length_s = 10.0

    # BEFORE:  decimation = 2      ← the hover task's value, gives 50 Hz control
    # AFTER:   sim.dt = 1/100, so decimation 5 gives 20 Hz — YOUR measured rate
    decimation = 5               # ◄── CHANGE THIS ONE NUMBER
```

**This cannot be skipped.** At 20 Hz each command persists two and a half times longer than at 50 Hz, so identical policy output produces much larger movement. A policy trained at 50 Hz and flown at 20 Hz overshoots consistently.

</details>

### Part C — List the seventeen numbers the policy receives

<details>
<summary>Expand Part C</summary>

Here are all 17 inputs the model takes: 

Every entry below is something a Tello can supply in flight, or something computed from the camera. That constraint is what makes the same seventeen assemblable in Chapter 7.2 from real hardware, with the policy unchanged.

They are of 4 types: 
> 3 – own speed: how fast the drone moves forward, sideways, up.
> 3 – own tilt: which way "down" is, so it knows how it's leaning.
> 7 – camera view of the attacker: left/right position, up/down position, size (a proxy for distance), how each of those three changed since last step, and a seen/not-seen flag.
> 4 – its last commands: the stick inputs it just sent - its own previous four outputs are fed back in as inputs. That's so it remembers what it just did and avoids jerky, contradictory moves.

```
obs (17 numbers per env):
 [0:3]   defender linear velocity (body frame)   ← Tello: get_speed_x/y/z, cm/s → m/s
 [3:6]   gravity direction        (body frame)   ← Tello: computed from roll and pitch
 [6]     bearing_x     how far left/right of centre the attacker appears, −1 … +1  ─┐
 [7]     bearing_y     how far above/below centre,                        −1 … +1   │
 [8]     ang_size      share of the frame width it fills,                   0 … 1   ├ DELAYED
 [9]     d_bearing_x   change in bearing_x since last step                          │
 [10]    d_bearing_y   change in bearing_y since last step                          │
 [11]    d_ang_size    change in ang_size   ← the "am I closing?" signal             │
 [12]    visible       1.0 if the detector found it this frame, else 0.0            ─┘
 [13:17] previous action — the four commands issued last step
```

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnvCfg, near decimation ────────────────────────

    action_space = 4             # ← EXISTING, unchanged

    # BEFORE:  observation_space = 12     ← the hover task's twelve
    observation_space = 17       # ◄── CHANGE THIS ONE NUMBER
```

**Three things are absent, each for a reason from 1.4:**

**No angular rates.** A Tello reports attitude angles but not how fast they are changing. Training on a number the drone cannot supply would produce a policy that fails on hardware in a way you could not diagnose. The policy can fly without them: rotating the drone sweeps the attacker across the frame, so `d_bearing_x` already reveals rotation.

**No positions in metres, anywhere.** Recovering metres from a photograph requires knowing the attacker's true width. Bearings and frame-share make no such claim, so a target drone of different size changes nothing.

**No instantaneous readings.** They arrive late, on purpose — see Part D.

</details>

### Part D — Delay the camera readings and feed the previous command back

<details>
<summary>Expand Part D</summary>

**The delay.** A Tello's video reaches your laptop 99–219 ms after it was captured. At 20 Hz control that is 2 to 5 decisions of staleness. A policy trained on instant readings has no reason to account for this, and on hardware it oscillates: it steers toward where the target was, finds it has moved, over-corrects, repeats. Training with the delay present teaches the policy to **lead** the target rather than track it.

Three edits to the same file.

**Edit 1 of 3 — the two constants, from your own measurement:**
Manually ads a delay to the input reading on the simulation so it mimics the expected behavior when running on hardware

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnvCfg, below the Part A stick-command block ───

    # ▼▼▼ INSERT HERE! — from project_notes.txt, converted to control steps ▼▼▼
    yaw_gain = 10.0              # ← ADJUST !!!: from 0.05 to 10.0: EXISTING, from Part A

    obs_delay_min = 2
    obs_delay_max = 6
    # ▲▲▲ END OF INSERT ▲▲▲
```

**Edit 2 of 3 — the history buffer and the per-env delay, in `__init__`:**
To hand the policy a reading from 5 steps ago, the code has to keep the past readings. Edit 2 creates that storage (buffer) when the environment starts, in __init__:

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method __init__ ───────────────────────────

        self._atk_radius = 3.0                    # ← EXISTING, from 2.2 Step 2

        # ▼▼▼ INSERT HERE! — delayed-reading machinery ▼▼▼
        # one row per env, one column per past step, 7 readings each
        self._reading_history = torch.zeros(
            self.num_envs, self.cfg.obs_delay_max + 1, 7, device=self.device
        )
        # each env draws its own lag, so the policy meets the whole range
        self._delay_steps = torch.randint(
            self.cfg.obs_delay_min, self.cfg.obs_delay_max + 1,
            (self.num_envs,), device=self.device
        )
        # last-seen readings, held while the attacker is out of view
        self._prev_bx = torch.zeros(self.num_envs, device=self.device)
        self._prev_by = torch.zeros(self.num_envs, device=self.device)
        self._prev_asz = torch.zeros(self.num_envs, device=self.device)
        self._prev_actions = torch.zeros(self.num_envs, 4, device=self.device)
        self._captured = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # ▲▲▲ END OF INSERT ▲▲▲
```

**Edit 3 of 3 — the method that pushes fresh readings in and takes delayed ones out:**

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv — a new method, place it directly ──────────
# ──          ABOVE _get_observations                                ────────

    # ▼▼▼ INSERT HERE! ▼▼▼
    def _delayed_readings(self, fresh):          # fresh: (num_envs, 7)
        """Shift the history one step, store the newest, return each env's delayed row."""
        self._reading_history = torch.roll(self._reading_history, shifts=1, dims=1)
        self._reading_history[:, 0] = fresh
        idx = self._delay_steps.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, 7)
        return self._reading_history.gather(1, idx).squeeze(1)
    # ▲▲▲ END OF INSERT ▲▲▲
```

And in `_reset_idx`, alongside the 2.2 randomisation, clear the history and draw a new lag, picks a new random delay (2, 3, 4 or 5 steps) for that environment:

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method _reset_idx ─────────────────────────

        self._atk_t[env_ids] = 0.0               # ← EXISTING, from 2.2 Step 2

        # ▼▼▼ INSERT HERE! ▼▼▼
        self._reading_history[env_ids] = 0.0
        self._delay_steps[env_ids] = torch.randint(
            self.cfg.obs_delay_min, self.cfg.obs_delay_max + 1,
            (len(env_ids),), device=self.device
        )
        self._prev_bx[env_ids] = 0.0
        self._prev_by[env_ids] = 0.0
        self._prev_asz[env_ids] = 0.0
        self._prev_actions[env_ids] = 0.0
        # ▲▲▲ END OF INSERT ▲▲▲
```

**Why the delay is randomised rather than fixed.** A constant lag can be cancelled exactly, and a policy trained on one would be tuned to a number it never sees twice — the measured spread on a Tello is roughly ±37 ms within a single flight. Drawing a fresh delay per episode from 2 to 5 steps produces tolerance across the range instead.

**The previous action.** With delayed readings, commands issued in the last few steps have not yet appeared in anything the policy can see. Feeding back what it just commanded lets it account for those instead of issuing them again. Four numbers, standard practice for delayed control.

</details>

### Part E — Match the simulated camera to the Tello's lens

<details>
<summary>Expand Part E</summary>

**Why match the simulated camera to the Tello's lens?**
- In this project, the way the defender drone learns if it is moving towards the attacker is by calculating how close the attacker is to the center of the camera's field of view and whether its image is increasing (taking more of the image). We call this `bearing`. If `bearing_x = 0; bearing_y = 0`, then the attacker is on the center, right in front of the defender. 
- Different types of lenses produce different bearing values for the same object positions in the real world. On a wider lens, I need to turn a lot to move objects on the screen. On a narrow lens, just a little move shifts the image a lot. 
- So if you train on a wide lens, the defender will learn abrupt moves and, if transferred to reality on a drone with a narrow lens, it will overcorrect and miss the attacker.
- That's why it is important that the training matches the type of lens used in the physical drone.

Change these parameters to the real ones from the hardware you are using; otherwise, training won't match reality. **This is the most likely silent failure in the whole project.** Chapter 6.1 Step 2 exists specifically to catch it, by comparing these numbers against ones measured from a rendered frame.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnvCfg, below the Part D delay constants ───────

    obs_delay_max = 6            # ← EXISTING, from Part D

    # ▼▼▼ INSERT HERE! — camera model. MUST match the TiledCameraCfg you add ▼▼▼
    # in 5.2 AND the real drone's lens.
    cam_width = 640
    cam_height = 480                  # 4:3, matching the Tello's 960x720
    cam_focal_mm = 12.0               # <<< ASSUMED VALUES: VERIFY AND REPLACE WITH REAL HARDWARE MEASUREMENTS!!!
    cam_aperture_mm = 20.955          # PinholeCameraCfg default horizontal aperture
    attacker_span_m = 0.13            # <<< ASSUMED VALUES: VERIFY AND REPLACE WITH REAL HARDWARE MEASUREMENTS!!!
    # ▲▲▲ END OF INSERT ▲▲▲
```

</details>

### Part F — Compute the seven readings from ground truth during training

<details>
<summary>Expand Part F</summary>

Why Part F exists: on the real drone, the defender learns about the attacker only through its camera: it draws a rectangle around it and only knows where the attacker's image is positioned on its camera frame (close to the center, more to the right, etc.) and how large (how close) it looks. The simulator knows each drone's exact coordinates (e.g., attacker 4 m ahead, 1 m left); a policy trained on those would fail in real flight. So _camera_readings() converts exact coordinates into rectangle positions on an image frame and whether the drone was spotted at all. It even copies the detector's blind spot: nothing is reported when the attacker is behind, off-screen, or under ~8 px wide.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: the imports at the top of the file ─────────────────────────────

# ▼▼▼ INSERT HERE! (if not already imported) ▼▼▼
from isaaclab.utils.math import subtract_frame_transforms, quat_apply
# ▲▲▲ END OF INSERT ▲▲▲


# ── SECTION: class QuadcopterEnv — a new method, place it directly BELOW ────
# ──          _delayed_readings and ABOVE _get_observations             ─────

    # ▼▼▼ INSERT HERE! ▼▼▼
    def _camera_readings(self):
        """Project ground truth through the camera model → what the detector would report."""
        rel_b, _ = subtract_frame_transforms(
            self._robot.data.root_pos_w, self._robot.data.root_quat_w,
            self._attacker.data.root_pos_w,
        )
        fwd = rel_b[:, 0]
        safe_fwd = fwd.clamp(min=0.05)

        f_px = self.cfg.cam_width * self.cfg.cam_focal_mm / self.cfg.cam_aperture_mm
        half_w = self.cfg.cam_width / 2.0
        half_h = self.cfg.cam_height / 2.0

        bearing_x = -(rel_b[:, 1] / safe_fwd) * (f_px / half_w)
        bearing_y = -(rel_b[:, 2] / safe_fwd) * (f_px / half_h)
        ang_size = (f_px * self.cfg.attacker_span_m / self._dist.clamp(min=0.05)) / self.cfg.cam_width

        # the detector's blind spot: a box under ~8 px wide usually returns nothing
        visible = (fwd > 0.05) & (bearing_x.abs() < 1.0) & (bearing_y.abs() < 1.0) & (ang_size > 0.012)
        return bearing_x, bearing_y, ang_size, visible.float()
    # ▲▲▲ END OF INSERT ▲▲▲
```

Simulating that blind spot means the policy meets the "too small to detect" case thousands of times in training and learns a response, instead of meeting it for the first time on a real flight.

</details>

### Part G — Assemble the observation vector in the order the policy will always see

<details>
<summary>Expand Part G</summary>

Earlier parts built each part of the code that provides model inputs separately. This step packs them into the one list of 17 inputs the policy reads every step. The policy never sees names, only positions: it learns that slot 6 means "left/right bearing," so the order is its vocabulary. Two extras make the list honest: When the attacker drops out of view, the last sighting is kept instead of zeros, which would falsely read as "dead centre." The three change-since-last-step values tell the policy which way the attacker is drifting. Chapter 7.2 rebuilds these seventeen from the real Tello in this exact order, so if you reorder here, reorder there.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method _get_observations ──────────────────

    def _get_observations(self) -> dict:

        # ▼▼▼ DELETE the hover task's whole body — it looked like this: ▼▼▼
        #   desired_pos_b, _ = subtract_frame_transforms(
        #       self._robot.data.root_pos_w, self._robot.data.root_quat_w, self._desired_pos_w
        #   )
        #   obs = torch.cat([self._robot.data.root_lin_vel_b,
        #                    self._robot.data.root_ang_vel_b,
        #                    self._robot.data.projected_gravity_b,
        #                    desired_pos_b], dim=-1)
        #   return {"policy": obs}
        # ▲▲▲ and REPLACE it with everything below ▲▲▲

        # ▼▼▼ INSERT HERE! ▼▼▼
        # cache the true distance — the reward (3.2) and _get_dones both read it
        self._dist = torch.linalg.norm(
            self._attacker.data.root_pos_w - self._robot.data.root_pos_w, dim=1
        )

        bx, by, asz, vis = self._camera_readings()

        # hold the previous reading wherever the attacker is not currently visible
        bx  = torch.where(vis > 0.5, bx,  self._prev_bx)
        by  = torch.where(vis > 0.5, by,  self._prev_by)
        asz = torch.where(vis > 0.5, asz, self._prev_asz)

        d_bx, d_by, d_asz = bx - self._prev_bx, by - self._prev_by, asz - self._prev_asz
        self._prev_bx, self._prev_by, self._prev_asz = bx.clone(), by.clone(), asz.clone()

        fresh = torch.stack([bx, by, asz, d_bx, d_by, d_asz, vis], dim=-1)
        delayed = self._delayed_readings(fresh)

        obs = torch.cat([
            self._robot.data.root_lin_vel_b,          # 3   slots 0:3
            self._robot.data.projected_gravity_b,     # 3   slots 3:6
            delayed,                                  # 7   slots 6:13  ← camera
            self._actions,                            # 4   slots 13:17
        ], dim=-1)
        return {"policy": obs}
        # ▲▲▲ END OF INSERT ▲▲▲
```

`_prev_bx / _prev_by / _prev_asz` were allocated in Part D's Edit 2 and zeroed on reset in its final block. Without that zeroing, a fresh episode inherits the previous episode's last sighting and its first `d_ang_size` is a large meaningless jump.

</details>

### Sanity check before moving on

<details>
<summary>Expand the sanity check</summary>

> **Environment:** `env_drone`

**Automatic version (recommended).** `check_3_1.py` runs 64 drones for 300 steps, records every camera reading before and after the delay buffer, and checks all four checkpoint items, naming the tutorial Part to fix for any failure. 

Copy `check_3_1.py`
Save it as `C:\projects\drone_pursuit\drone_pursuit\scripts\checker_code\check_3_1.py`, then run:


<details><summay>Expand check_3_1.py</summay>
     
```py
"""
check_3_1.py  -  automatic Checkpoint 3.1 for drone_pursuit_tutorial.md
=======================================================================

WHAT IT DOES, IN ONE PICTURE
    project_notes.txt ──┐
                        ├──►  compare numbers  ──►  item 4 (+ decimation for item 1)
    your env cfg ───────┘
    your env  ──► run 64 drones for 300 steps, secretly recording every
                  camera reading before and after the delay buffer
              ──► item 1: no crash, 17 numbers every step, in the right slots
              ──► item 2: readings make sense, delayed values lag by the drawn delay
              ──► item 3: `visible` drops to 0, held values freeze, resets clear them

    Half the drones hover (zero commands) so the circling attacker sweeps across
    their camera; the other half fly randomly so distances vary.

WHERE IT LIVES
    C:\\projects\\drone_pursuit\\drone_pursuit\\scripts\\checks\\check_3_1.py

RUN (environment: env_drone, from any folder)
    python C:\\projects\\drone_pursuit\\drone_pursuit\\scripts\\checks\\check_3_1.py

OPTIONAL FLAGS
    --notes <path>     project_notes.txt, if not in the default places
    --num_envs 64      more drones = more chances to see every situation
    --steps 300        20 Hz x 300 = 15 s, enough for every env to reset once
    --show             open the viewer instead of running headless

NOTE: run this BEFORE adding 3.3's Gaussian reading noise. Noise makes held
values wiggle on purpose, so item 3 would report a false failure.
"""

import argparse
import math
import os
import re
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Automatic Checkpoint 3.1")
parser.add_argument("--task", default="Template-Drone-Pursuit-Direct-v0")
parser.add_argument("--notes", default=None, help="path to project_notes.txt")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--show", action="store_true", help="open the viewer")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = not args.show
app = AppLauncher(args).app

import torch                                                     # noqa: E402
import gymnasium as gym                                          # noqa: E402
from isaaclab.utils.math import subtract_frame_transforms        # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry          # noqa: E402
import drone_pursuit.tasks  # noqa: F401,E402  (registers your task)

# ─────────────────────────────────────────────────────────────────────────────
# Result bookkeeping
# ─────────────────────────────────────────────────────────────────────────────
TITLES = {
    1: "Env steps with no shape errors at observation_space = 17 and decimation matching your measured rate",
    2: "Printed readings behave sensibly, and delayed values visibly lag",
    3: "`visible` drops to 0 when the attacker leaves the frame, with held values staying frozen",
    4: "Your cfg contains the three numbers from project_notes.txt, not the defaults",
}
RESULTS = {k: [] for k in TITLES}


def ok(i, msg):
    RESULTS[i].append(("PASS", msg, None))


def fail(i, msg, fix):
    RESULTS[i].append(("FAIL", msg, fix))


def warn(i, msg, fix=None):
    RESULTS[i].append(("WARN", msg, fix))


def print_report():
    icon = {"PASS": "  [ok]  ", "FAIL": "  [XX]  ", "WARN": "  [??]  "}
    print("\n" + "=" * 78)
    print(" CHECKPOINT 3.1 - AUTOMATIC REPORT")
    print("=" * 78)
    any_fail = False
    for i, title in TITLES.items():
        items = RESULTS[i]
        if any(s == "FAIL" for s, _, _ in items):
            verdict, any_fail = "FAIL", True
        elif not items or any(s == "WARN" for s, _, _ in items):
            verdict = "NOT FULLY CONFIRMED"
        else:
            verdict = "PASS"
        print(f"\n{i}. {title}\n   -> {verdict}")
        if not items:
            print("        (not run - an earlier failure stopped it)")
        for status, msg, fix in items:
            print(f"{icon[status]}{msg}")
            if fix:
                print(f"          Fix: {fix}")
    print("\n" + "=" * 78)
    print(" RESULT:", "FIX THE [XX] LINES ABOVE" if any_fail else "Checkpoint 3.1 passed")
    print("=" * 78 + "\n")
    return any_fail


# ─────────────────────────────────────────────────────────────────────────────
# Reading project_notes.txt
# ─────────────────────────────────────────────────────────────────────────────
def find_notes(path):
    cands = [path] if path else []
    base = os.environ.get("DRONE_PURSUIT_DIR")
    if base:
        cands += [os.path.join(base, "project_notes.txt"),
                  os.path.join(base, "drone_pursuit", "project_notes.txt")]
    cands += [r"C:\projects\drone_pursuit\drone_pursuit\project_notes.txt",
              r"C:\projects\drone_pursuit\project_notes.txt"]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def parse_notes(p):
    txt = open(p, encoding="utf-8", errors="ignore").read()
    out = {}
    m = re.search(r"control\s*rate\s*:\s*([\d.]+)\s*Hz", txt, re.I)
    out["hz"] = float(m.group(1)) if m else None
    m = re.search(r"video\s*delay\s*:\s*([\d.]+)\s*ms", txt, re.I)
    out["delay_mean_ms"] = float(m.group(1)) if m else None
    m = re.search(r"([\d.]+)\s*(?:\u2013|\u2014|-|to)\s*([\d.]+)\s*ms\s*range", txt, re.I)
    out["delay_lo_ms"], out["delay_hi_ms"] = (float(m.group(1)), float(m.group(2))) if m else (None, None)
    m = re.search(r"telemetry\s*available\s*:([^\n]*)", txt, re.I)
    out["telemetry"] = m.group(1).strip() if m else None
    m = re.search(r"camera\s*:\s*(\d+)\s*x\s*(\d+)", txt, re.I)
    out["res"] = (int(m.group(1)), int(m.group(2))) if m else None
    m = re.search(r"camera\s*:[^\n]*?([\d.]+)\s*deg", txt, re.I)
    out["fov_deg"] = float(m.group(1)) if m else None
    return out


def obs_dim(space):
    if isinstance(space, int):
        return space
    try:
        return gym.spaces.flatdim(space)
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# ITEM 4 (and the decimation half of item 1): cfg vs project_notes.txt
# ─────────────────────────────────────────────────────────────────────────────
env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args.num_envs
phys_hz = 1.0 / env_cfg.sim.dt
dec = env_cfg.decimation
step_dt = env_cfg.sim.dt * dec

odim = obs_dim(env_cfg.observation_space)
if odim == 17:
    ok(1, "cfg observation_space = 17")
else:
    fail(1, f"cfg observation_space = {odim}, expected 17",
         "3.1 Part C: set observation_space = 17 in QuadcopterEnvCfg")

notes_path = find_notes(args.notes)
notes = parse_notes(notes_path) if notes_path else None
if notes is None:
    fail(4, "project_notes.txt not found",
         "pass --notes <path>, or create it as in 1.4 Step 7")
    fail(1, "cannot compare decimation - no measured rate available",
         "see item 4")
else:
    ok(4, f"read {notes_path}")
    hz = notes["hz"]

    # --- number 1: control rate -> decimation ---------------------------------
    if hz is None:
        fail(4, "no 'control rate : NN Hz' line in project_notes.txt",
             "add it exactly as in 1.4 Step 7")
        fail(1, "cannot compare decimation - control rate missing from notes", "see item 4")
    else:
        exp_dec = max(1, round(phys_hz / hz))
        ctrl = phys_hz / dec
        if dec == exp_dec:
            msg = f"decimation = {dec} -> {ctrl:.1f} Hz control, matches your measured {hz:g} Hz"
            ok(1, msg)
            ok(4, "control rate: " + msg)
        else:
            msg = f"decimation = {dec} gives {ctrl:.1f} Hz, but you measured {hz:g} Hz"
            fix = f"3.1 Part B: set decimation = {exp_dec}  (physics {phys_hz:.0f} Hz / {hz:g} Hz)"
            fail(1, msg, fix)
            fail(4, "control rate: " + msg, fix)

    # --- number 2: video delay -> obs_delay_min / obs_delay_max ---------------
    dmin = getattr(env_cfg, "obs_delay_min", None)
    dmax = getattr(env_cfg, "obs_delay_max", None)
    if dmin is None or dmax is None:
        fail(4, "cfg has no obs_delay_min / obs_delay_max",
             "3.1 Part D Edit 1: add both to QuadcopterEnvCfg")
    elif hz is not None and notes["delay_lo_ms"] is not None:
        lo_s = notes["delay_lo_ms"] / 1000 * hz
        hi_s = notes["delay_hi_ms"] / 1000 * hz
        ok_min = {math.floor(lo_s), round(lo_s)}
        ok_max = {round(hi_s), math.ceil(hi_s)}
        rng = f"{notes['delay_lo_ms']:g}-{notes['delay_hi_ms']:g} ms at {hz:g} Hz = {lo_s:.2f}-{hi_s:.2f} steps"
        if dmin in ok_min and dmax in ok_max and dmin <= dmax:
            ok(4, f"video delay: obs_delay_min = {dmin}, obs_delay_max = {dmax}  ({rng})")
        else:
            fail(4, f"video delay: cfg has obs_delay_min = {dmin}, obs_delay_max = {dmax}, but {rng}",
                 f"3.1 Part D Edit 1: obs_delay_min = {round(lo_s)}, obs_delay_max = {math.ceil(hi_s)}")
    elif hz is not None and notes["delay_mean_ms"] is not None:
        mean_s = notes["delay_mean_ms"] / 1000 * hz
        if dmin <= mean_s <= dmax:
            warn(4, f"video delay: only a mean ({notes['delay_mean_ms']:g} ms = {mean_s:.1f} steps) in notes; "
                    f"it sits inside your {dmin}-{dmax} range, but the range itself cannot be checked",
                 "add the measured range to project_notes.txt, e.g. '99-219 ms range'")
        else:
            fail(4, f"video delay: mean {mean_s:.1f} steps lies outside obs_delay_min..max = {dmin}..{dmax}",
                 "3.1 Part D Edit 1: recompute both from project_notes.txt")
    else:
        fail(4, "no 'video delay' line in project_notes.txt", "add it as in 1.4 Step 7")

    # --- number 3: telemetry -> the 17 inputs ----------------------------------
    if notes["telemetry"]:
        if odim == 17:
            ok(4, f"telemetry recorded ('{notes['telemetry'][:45]}...') and cfg uses the 17-input layout")
        else:
            fail(4, "telemetry recorded, but the cfg is not using the 17-input layout",
                 "3.1 Part C: observation_space = 17")
    else:
        fail(4, "no 'telemetry available' line in project_notes.txt", "add it as in 1.4 Step 7")

    # --- bonus: camera lens matches the notes ----------------------------------
    need = ["cam_width", "cam_height", "cam_focal_mm", "cam_aperture_mm", "attacker_span_m"]
    missing = [n for n in need if getattr(env_cfg, n, None) is None]
    if missing:
        fail(4, f"cfg is missing camera values: {', '.join(missing)}",
             "3.1 Part E: add the camera-model block to QuadcopterEnvCfg")
    else:
        fov = math.degrees(2 * math.atan(env_cfg.cam_aperture_mm / (2 * env_cfg.cam_focal_mm)))
        if notes["fov_deg"] is not None:
            if abs(fov - notes["fov_deg"]) <= 3:
                ok(4, f"camera: cfg lens gives {fov:.0f} deg, notes say {notes['fov_deg']:g} deg")
            else:
                good = env_cfg.cam_aperture_mm / (2 * math.tan(math.radians(notes["fov_deg"] / 2)))
                fail(4, f"camera: cfg lens gives {fov:.0f} deg, notes say {notes['fov_deg']:g} deg",
                     f"3.1 Part E: cam_focal_mm = {good:.1f}")
        if notes["res"]:
            a_n = notes["res"][0] / notes["res"][1]
            a_c = env_cfg.cam_width / env_cfg.cam_height
            if abs(a_n - a_c) > 0.02:
                fail(4, f"camera: cfg frame shape {env_cfg.cam_width}x{env_cfg.cam_height} does not match "
                        f"the drone's {notes['res'][0]}x{notes['res'][1]}",
                     "3.1 Part E: keep cam_width / cam_height the same ratio as the real camera")

    # --- "not the defaults printed here" ---------------------------------------
    if hz == 20 and notes["delay_lo_ms"] == 99 and notes["delay_hi_ms"] == 219:
        warn(4, "your notes contain the tutorial's EXAMPLE numbers exactly (20 Hz, 99-219 ms)",
             "if you copied them rather than measured, redo 1.4 Steps 5-6 with your Tello")

# ─────────────────────────────────────────────────────────────────────────────
# Build the env and install a "spy" on the delay buffer
# ─────────────────────────────────────────────────────────────────────────────
env = None
LOG = []
try:
    env = gym.make(args.task, cfg=env_cfg, render_mode=None)
except Exception:
    fail(1, "the environment could not be created:\n" + traceback.format_exc(limit=3),
         "read the last line of the error above; it names the file and line")

raw = env.unwrapped if env is not None else None
if raw is not None:
    REQUIRED = {
        "_camera_readings": "3.1 Part F", "_delayed_readings": "3.1 Part D Edit 3",
        "_reading_history": "3.1 Part D Edit 2", "_delay_steps": "3.1 Part D Edit 2",
        "_prev_bx": "3.1 Part D Edit 2", "_prev_by": "3.1 Part D Edit 2",
        "_prev_asz": "3.1 Part D Edit 2", "_attacker": "Chapter 2.1",
    }
    for name, part in REQUIRED.items():
        if not hasattr(raw, name):
            fail(1, f"env has no `{name}`", f"{part} adds it")
    if any(st == "FAIL" and msg.startswith("env has no") for st, msg, _ in RESULTS[1]):
        raw = None

if raw is not None:
    N, dev = raw.num_envs, raw.device
    exp_hist = (N, raw.cfg.obs_delay_max + 1, 7)
    if tuple(raw._reading_history.shape) != exp_hist:
        fail(2, f"_reading_history has shape {tuple(raw._reading_history.shape)}, expected {exp_hist}",
             "3.1 Part D Edit 2: torch.zeros(num_envs, obs_delay_max + 1, 7)")

    original = raw._delayed_readings

    def spy(fresh):
        out = original(fresh)
        rel_b, _ = subtract_frame_transforms(
            raw._robot.data.root_pos_w, raw._robot.data.root_quat_w, raw._attacker.data.root_pos_w)
        LOG.append({
            "fresh": fresh.detach().float().cpu().clone(),
            "out": out.detach().float().cpu().clone(),
            "delay": raw._delay_steps.detach().cpu().clone(),
            "reset": (raw.episode_length_buf == 0).detach().cpu().clone(),
            "dist": raw._dist.detach().float().cpu().clone(),
            "rel": rel_b.detach().float().cpu().clone(),
        })
        return out

    raw._delayed_readings = spy   # _get_observations now calls the spy

    # ─────────────────────────────────────────────────────────────────────────
    # ITEM 1: step the env, check every observation
    # ─────────────────────────────────────────────────────────────────────────
    shape_err = None

    def check_obs(obs, when):
        global shape_err
        if shape_err:
            return
        if not isinstance(obs, dict) or "policy" not in obs:
            shape_err = f"{when}: observations are not a dict with a 'policy' entry"
            fail(1, shape_err, "3.1 Part G must end with: return {\"policy\": obs}")
            return
        p = obs["policy"]
        if tuple(p.shape) != (N, 17):
            shape_err = f"{when}: observation shape is {tuple(p.shape)}, expected ({N}, 17)"
            fail(1, shape_err, "3.1 Part G: torch.cat must join 3 + 3 + 7 + 4 = 17 numbers; count your pieces")
            return
        if not torch.isfinite(p).all():
            bad = (~torch.isfinite(p)).any(0).nonzero().flatten().tolist()
            shape_err = f"{when}: NaN/inf in observation slots {bad}"
            fail(1, shape_err, "slots 6-12 = camera (Part F divides by distance); 13-16 = commands (Part A)")

    try:
        act_dim = gym.spaces.flatdim(raw.single_action_space)
        if act_dim != 4:
            fail(1, f"action space has {act_dim} numbers, expected 4", "3.1 Part A / action_space = 4")
        torch.manual_seed(0)
        obs, _ = env.reset()
        check_obs(obs, "after reset")
        half = N // 2
        for t in range(args.steps):
            a = torch.zeros(N, act_dim, device=dev)                  # first half hovers
            a[half:] = torch.rand(N - half, act_dim, device=dev) * 2 - 1   # second half wanders
            obs, _, _, _, _ = env.step(a)
            check_obs(obs, f"step {t}")
            if shape_err:
                break
        if not shape_err:
            ok(1, f"{args.steps} steps x {N} envs ran with no errors; every observation was ({N}, 17)")
    except Exception:
        shape_err = "crash"
        fail(1, "the env crashed while stepping:\n" + traceback.format_exc(limit=4),
             "the last line of the error names the file and line to fix")

    # slot order: are the 17 numbers where Chapter 7.2 expects them?
    if not shape_err and LOG:
        p = obs["policy"].float().cpu()
        noisy = getattr(raw.cfg, "observation_noise_model", None) is not None
        slots = [
            ("own speed", 0, 3, raw._robot.data.root_lin_vel_b),
            ("own tilt", 3, 6, raw._robot.data.projected_gravity_b),
            ("camera (delayed)", 6, 13, LOG[-1]["out"]),
            ("last commands", 13, 17, raw._actions),
        ]
        wrong = [f"{nm} (slots {a}-{b - 1})" for nm, a, b, ref in slots
                 if (p[:, a:b] - ref.float().cpu()).abs().max() > 1e-4]
        if not wrong:
            ok(1, "slot order correct: speed 0-2, tilt 3-5, camera 6-12, commands 13-16")
        elif noisy:
            warn(1, "observation noise is on, so slot order could not be compared exactly")
        else:
            fail(1, "these pieces are not in their slots: " + ", ".join(wrong),
                 "3.1 Part G: torch.cat order must be lin_vel_b, projected_gravity_b, delayed, self._actions")

    if not LOG:
        fail(2, "_get_observations never called _delayed_readings",
             "3.1 Part G: `delayed = self._delayed_readings(fresh)` and put `delayed` in torch.cat")

# ─────────────────────────────────────────────────────────────────────────────
# ITEMS 2 and 3: analyse the recording
# ─────────────────────────────────────────────────────────────────────────────
if raw is not None and len(LOG) > 5:
    try:
        Fr = torch.stack([r["fresh"] for r in LOG])      # (T, N, 7) before delay
        Out = torch.stack([r["out"] for r in LOG])       # (T, N, 7) after delay
        Dl = torch.stack([r["delay"] for r in LOG])      # (T, N)
        Rs = torch.stack([r["reset"] for r in LOG])      # (T, N) just reset?
        Ds = torch.stack([r["dist"] for r in LOG])       # (T, N)
        Rel = torch.stack([r["rel"] for r in LOG])       # (T, N, 3)
        T, N = Fr.shape[:2]
        bx, by, asz, vis = Fr[..., 0], Fr[..., 1], Fr[..., 2], Fr[..., 6]
        V = vis > 0.5
        env_idx = torch.arange(N)

        # --- a small printout of env 0, like the manual sanity check ----------
        print("\n env 0, first 15 steps  (fresh = camera now, delayed = what the policy sees)")
        print("  step   dist   bx_fresh  bx_delayed  visible  delay")
        for t in range(min(15, T)):
            print(f"  {t:4d}  {Ds[t, 0]:5.2f}   {bx[t, 0]:+7.3f}    {Out[t, 0, 0]:+7.3f}     "
                  f"{int(vis[t, 0])}       {int(Dl[t, 0])}")

        # ── ITEM 2a: delay buffer ───────────────────────────────────────────
        lo_c, hi_c = raw.cfg.obs_delay_min, raw.cfg.obs_delay_max
        if Dl.min() < lo_c or Dl.max() > hi_c:
            fail(2, f"drawn delays span {int(Dl.min())}-{int(Dl.max())}, outside {lo_c}-{hi_c}",
                 "3.1 Part D: torch.randint(obs_delay_min, obs_delay_max + 1, ...)")
        distinct = sorted(set(Dl.flatten().tolist()))
        if len(distinct) == 1 and hi_c > lo_c and N >= 8:
            warn(2, f"every env drew the same delay ({distinct[0]})",
                 "3.1 Part D: the delay should be drawn per env, in __init__ and _reset_idx")

        def lag_mismatch(shift):
            bad, example = 0, None
            c = torch.full((N,), -1, dtype=torch.long)
            for t in range(T):
                c = torch.where(Rs[t], torch.zeros_like(c), c + 1)
                d = Dl[t].long() + shift
                have = (d >= 0) & (d <= c)
                src = (t - d).clamp(min=0)
                exp = torch.where(have.unsqueeze(-1), Fr[src, env_idx], torch.zeros(N, 7))
                b = (Out[t] - exp).abs().amax(-1) > 1e-5
                bad += int(b.sum())
                if example is None and b.any():
                    e = int(b.nonzero()[0])
                    example = (t, e, int(Dl[t, e]), exp[e, 0].item(), Out[t, e, 0].item())
            return bad, example

        bad0, ex = lag_mismatch(0)
        total = T * N
        if bad0 == 0:
            ms = Dl.float().mean().item() * step_dt * 1000
            ok(2, f"delayed values lag fresh ones by exactly the drawn delay "
                  f"({lo_c}-{hi_c} steps, average {ms:.0f} ms) in all {total} checks")
        else:
            no_delay = int(((Out - Fr).abs().amax(-1) > 1e-5).sum())
            bad_m, _ = lag_mismatch(-1)
            bad_p, _ = lag_mismatch(+1)
            t, e, d, exp_v, got_v = ex
            detail = (f"{bad0}/{total} delayed readings are wrong "
                      f"(e.g. step {t}, env {e}, delay {d}: expected bx {exp_v:+.3f}, got {got_v:+.3f})")
            if no_delay == 0:
                fix = "the buffer returns the fresh reading unchanged - check Part D Edit 3 uses gather with _delay_steps"
            elif bad_m == 0:
                fix = "off by one step (too short) - Part D Edit 3: roll FIRST, then write slot 0, then gather"
            elif bad_p == 0:
                fix = "off by one step (too long) - Part D Edit 3: history must be obs_delay_max + 1 wide"
            else:
                fix = "Part D: check _reset_idx clears _reading_history[env_ids] and redraws _delay_steps"
            fail(2, detail, fix)

        # ── ITEM 2b: readings behave sensibly ───────────────────────────────
        nv = int(V.sum())
        if nv < 20:
            fail(2, f"the attacker was visible in only {nv} of {total} readings",
                 "3.1 Part F: check the visible condition and the minus signs in bearing_x / bearing_y")
        else:
            bad_rng = int(((bx[V].abs() > 1 + 1e-4) | (by[V].abs() > 1 + 1e-4) | (asz[V] <= 0)).sum())
            if bad_rng:
                fail(2, f"{bad_rng} visible readings have |bearing| > 1 or size <= 0",
                     "3.1 Part F: visible must require |bearing_x| < 1, |bearing_y| < 1, ang_size > 0.012")
            else:
                ok(2, f"all {nv} visible readings are inside the frame (bearings between -1 and +1)")

            # ang_size rises as distance falls
            d_v = Ds[V].clamp(min=0.05)
            if d_v.std() < 0.05:
                warn(2, "distance barely changed during the run; ang_size vs distance not tested",
                     "rerun with --steps 600")
            else:
                corr = torch.corrcoef(torch.stack([asz[V].log(), d_v.log()]))[0, 1].item()
                k = raw.cfg.cam_focal_mm / raw.cfg.cam_aperture_mm * raw.cfg.attacker_span_m
                ratio = (asz[V] * d_v / k).median().item()
                if corr > -0.9:
                    fail(2, f"ang_size does not rise as distance falls (correlation {corr:+.2f}, should be near -1)",
                         "3.1 Part F: ang_size must DIVIDE by self._dist, and Part G must set _dist before _camera_readings")
                elif abs(ratio - 1) > 0.05:
                    warn(2, f"ang_size rises as distance falls, but is {ratio:.2f}x the lens formula",
                         "3.1 Part E/F: check cam_focal_mm, cam_aperture_mm, attacker_span_m")
                else:
                    ok(2, f"ang_size rises as distance falls (correlation {corr:+.2f})")

            # bearing_x flips sign as the attacker crosses the frame
            pos, neg = int((bx[V] > 0.1).sum()), int((bx[V] < -0.1).sum())
            if pos and neg:
                ok(2, f"bearing_x takes both signs ({pos} right-of-centre, {neg} left-of-centre readings)")
            else:
                warn(2, "bearing_x never flipped sign in this run", "rerun with --steps 600 or --num_envs 128")

            # left/right and up/down not swapped
            for name, col, axis in (("bearing_x", bx, 1), ("bearing_y", by, 2)):
                side = Rel[V][:, axis]
                fwd = Rel[V][:, 0].clamp(min=0.05)
                m = (side / fwd).abs() > 0.05
                if m.sum() < 10:
                    continue
                agree = (torch.sign(col[V][m]) == -torch.sign(side[m])).float().mean().item()
                if agree > 0.95:
                    ok(2, f"{name} points the right way ({agree:.0%} of readings)")
                elif agree < 0.05:
                    fail(2, f"{name} is mirrored: the attacker's side and the reading's sign always disagree",
                         f"3.1 Part F: {name} = -(rel_b[:, {axis}] / safe_fwd) * ...  (keep the leading minus)")
                else:
                    fail(2, f"{name} sign matches the attacker's side only {agree:.0%} of the time",
                         "3.1 Part F: check which rel_b column each bearing uses (1 = left/right, 2 = up/down)")

        # ── ITEM 3: visible drops, held values freeze, resets clear ─────────
        if not bool(((vis == 0) | (vis == 1)).all()):
            fail(3, "`visible` contains values other than 0 and 1",
                 "3.1 Part F: return visible.float() from a True/False condition")

        not_reset = ~Rs[1:]
        drops = int((V[:-1] & ~V[1:] & not_reset).sum())
        if drops:
            ok(3, f"`visible` dropped from 1 to 0 {drops} times as the attacker left the frame")
        else:
            warn(3, "the attacker never left the frame during this run, so the drop could not be seen",
                 "rerun with --steps 600 or --num_envs 128")

        hidden = (~V[1:]) & not_reset
        if hidden.sum() == 0:
            warn(3, "no hidden steps to test held values on", "rerun with more --steps")
        else:
            moved = (Fr[1:, :, 0:3] - Fr[:-1, :, 0:3]).abs().amax(-1)[hidden]
            rates = Fr[1:, :, 3:6].abs().amax(-1)[hidden]
            if moved.max() > 1e-5:
                fail(3, f"held values moved while hidden in {int((moved > 1e-5).sum())} readings",
                     "3.1 Part G: the three torch.where(vis > 0.5, new, self._prev_*) lines must run BEFORE _prev_* is updated")
            elif rates.max() > 1e-5:
                fail(3, "values froze, but the three rate-of-change numbers were not 0 while hidden",
                     "3.1 Part G: compute d_bx, d_by, d_asz AFTER the torch.where hold lines")
            else:
                ok(3, f"held values stayed frozen (and their changes read 0) across {int(hidden.sum())} hidden readings")

        # resets must clear the held values (Part D's _reset_idx block)
        mid = Rs.clone()
        mid[0] = False
        if mid.sum() == 0:
            warn(3, "no env reset mid-run, so reset clearing was not tested", "rerun with more --steps")
        else:
            hid_r = mid & ~V
            vis_r = mid & V
            bad_h = int((Fr[..., 0:3].abs().amax(-1)[hid_r] > 1e-5).sum())
            bad_v = int(((Fr[..., 3:6] - Fr[..., 0:3]).abs().amax(-1)[vis_r] > 1e-5).sum())
            if bad_h or bad_v:
                fail(3, f"{bad_h + bad_v} fresh episodes started with the previous episode's last sighting",
                     "3.1 Part D, _reset_idx: zero self._prev_bx / _prev_by / _prev_asz for env_ids")
            else:
                ok(3, f"all {int(mid.sum())} mid-run resets started from a clean slate")

    except Exception:
        fail(2, "the checker itself crashed while analysing:\n" + traceback.format_exc(limit=3),
             "paste this message back into the chat")

failed = print_report()
if env is not None:
    env.close()
app.close()
sys.exit(1 if failed else 0)
```
</details>

```bat
conda activate env_drone
python C:\projects\drone_pursuit\drone_pursuit\scripts\checker_code\check_3_1.py
```

Expected result: `RESULT: Checkpoint 3.1 passed`, with one `[??]` under item 4 while `project_notes.txt` still holds estimates. Run it before adding 3.3's reading noise, which makes held values wiggle on purpose.

</details>

> ✅ **Checkpoint 3.1** — run `check_3_1.py`. The last line must read `RESULT: Checkpoint 3.1 passed`.
>
> 1. **The env runs cleanly:** the console prints `defender yaw inertia` around `3e-05` (not `0.00e+00`). The report shows `observation_space = 17`, `decimation = 5 -> 20.0 Hz control` matching your notes, all 300 steps × 64 envs with no errors or `NaN`, and slot order `speed 0-2, tilt 3-5, camera 6-12, commands 13-16`.
> 2. **Readings behave sensibly:** delayed values match the drawn delay (2–5 steps, about 180 ms on average) in every check. Visible bearings stay between −1 and +1. `ang_size` rises as distance falls (correlation near −1.00). `bearing_x` takes both signs, and both bearings point the right way in 100% of readings.
> 3. **Losing sight works:** `visible` drops from 1 to 0 hundreds of times, held values stay frozen with their changes reading 0, and every mid-run reset starts from a clean slate. Roughly 100–150 resets is normal. Several hundred means drones are leaving the 0.1–2.0 m height band; recheck Part A.
> 4. **Cfg matches `project_notes.txt`:** decimation, `obs_delay_min/max` (2 and 5), telemetry and camera lens (82 vs 83 deg) all show `[ok]`. One `[??]` is expected while the notes still hold the tutorial's example numbers, and it disappears once you enter your own Tello measurements from 1.4.
> 5. Running train.py without --headless must show the blue drones staying upright and level, not flipping.
> In the env 0 table printed above the report, a step-0 sighting at 4.12 m followed by `visible 0` is normal. The attacker starts at its spawn point, then moves onto its circle, often outside the camera's view.

---

## 3.2 Write the Reward Function and the Episode-Ending Conditions (≤1.5h)

<details>
<summary>Expand 3.2</summary>

> **What this subchapter does**: Rewrites two methods in `quadcopter_env.py`. `_get_rewards` decides how many points the defender earns on every step:

- points for flying toward the attacker (closing speed)
- points for being near it (proximity)
- a one-off 200-point bonus for getting within 0.35 m of it (capture)
- a small deduction for changing its commands abruptly (action rate)

`_get_dones` decides which events end an episode: capture, hitting the floor, drifting beyond the arena radius, or running out of time. PPO (the training algorithm) adjusts the policy to collect as many points as possible, so these two methods define what "good pursuit" means for the training run in Chapter 3.3. The code is short, but a badly chosen weight or a missing end condition produces no error. The 3.3 training run completes normally, and only then do you see that the drone learned something unintended, such as circling the attacker at 1 m without ever capturing it. That is why each step below explains the reasoning behind every number before you type it.

### Why the reward may use the true distance when the observations may not

Training simulation uses true distance while, in real life, the defender drone will only use the attackers position in the camera frame as input. it works because simulation training learns to map which control commands produce which physical position change, which in turn produce an image movement on the defender's camera. so in real life, it knows which control movements to do to get the attacker drone closer to the center of its camera.

```
 OBSERVATIONS ──► must be obtainable from a camera at deployment  (strict)
 REWARDS      ──► may use anything the simulator knows            (free)
```

Keeping the true metric is what lets the learning signal stay smooth while the policy still learns to act on camera readings alone.

### Step 1 — Add the reward dials to the config class

<details>
<summary>Expand Step 1</summary>

> **Environment:** none needed — you are editing files.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnvCfg, where the hover reward scales live ─────

    # --- EXISTING: keep these two, they fight jitter ---
    lin_vel_reward_scale = -0.05
    ang_vel_reward_scale = -0.01

    # --- EXISTING: the hover task's distance reward is now unused ---
    # distance_to_goal_reward_scale = 15.0     ← comment out or delete

    # ▼▼▼ INSERT HERE! — the pursuit reward dials ▼▼▼
    closing_reward_scale = 2.0      # per m/s of speed TOWARD the target
    proximity_reward_scale = 1.5    # smooth "warmth" signal as distance shrinks
    capture_bonus = 200.0           # paid once, at capture
    crash_penalty = -50.0           # hit the floor / left the arena
    action_rate_penalty = -0.02     # sim-to-real: penalise jerky command changes
    # ▲▲▲ END OF INSERT ▲▲▲
```

</details>

### Step 2 — Rewrite `_get_rewards` with three payments and two penalties

<details>
<summary>Expand Step 2</summary>

> **Environment:** none needed — you are editing files.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

- Rewards: three payments (closing speed, proximity, capture bonus), two ongoing penalties (abrupt command changes, spinning), and a one-off crash penalty

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method __init__ ───────────────────────


   self._prev_actions = torch.zeros(self.num_envs, 4, device=self.device)     # ← EXISTING (anchor)
   # ▲▲▲ END OF INSERT ▲▲▲                                                      # ← EXISTING (anchor)

   # Logging                                                                    # ← EXISTING (anchor)
   self._episode_sums = {
       key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
       for key in [
           "closing", "proximity", "capture", "crash", "action_rate", "ang_vel",   # ◄── CHANGED: was "lin_vel", "ang_vel", "distance_to_goal"
       ]
   }


```


```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method _get_rewards ───────────────────────

    def _get_rewards(self) -> torch.Tensor:

        # ▼▼▼ DELETE : this was the reward structure of the first hover task - to hover over a fixed point. We are replacing this with the new pursuit task ▼▼▼
        # distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
        # distance_to_goal_mapped = 1 - torch.tanh(distance_to_goal / 0.8)
        # rewards = {
        #     "lin_vel": lin_vel * self.cfg.lin_vel_reward_scale * self.step_dt,
        #     "ang_vel": ang_vel * self.cfg.ang_vel_reward_scale * self.step_dt,
        #     "distance_to_goal": distance_to_goal_mapped * self.cfg.distance_to_goal_reward_scale * self.step_dt,
        # }
        # reward = torch.sum(torch.stack(list(rewards.values())), dim=0)

        # ▼▼▼ NEW! - Pursuit task reward structure ▼▼▼
        # ── BLOCK A: direction from defender to attacker ─────────────────────
        # The closing-speed term needs to know which way "toward the attacker" is.
        # Dividing the offset vector by its length turns it into a pure direction
        # (length 1). clamp() stops a division by zero if the drones ever coincide.
        # self._dist is refreshed at the top of _get_dones, which Isaac Lab runs
        # just before this method on every step (see the note below the code).
        to_target = self._attacker.data.root_pos_w - self._robot.data.root_pos_w
        dir_to_target = to_target / self._dist.unsqueeze(1).clamp(min=1e-6)

        # ── BLOCK B: the three PAYMENTS — what the defender is rewarded for ──
        # 1) CLOSING SPEED: the part of the defender's velocity that points at
        #    the attacker. +1.0 = approaching at 1 m/s, negative = moving away.
        #    Paid every step, so even an untrained policy learns which way is better.
        closing = (self._robot.data.root_lin_vel_w * dir_to_target).sum(dim=1)

        # 2) PROXIMITY: 1 - tanh(dist/4) — a smooth 0..1 value that rises as you approach.
        proximity = 1.0 - torch.tanh(self._dist / 4.0)

        # 3) CAPTURE: the one-off bonus
        captured = self._dist < self.cfg.capture_radius

        # ── BLOCK C: the three PENALTIES — what the defender is charged for ──
        # 4) SMOOTHNESS: how much the 4 commands changed since the last step.
        #    Large swings cost nothing in sim but make the real Tello shake.
        action_rate = torch.sum(torch.square(self._actions - self._prev_actions), dim=1)

        # 5) STABILITY: penalise spinning/wobbling (same formula as the hover task)
        ang_vel = torch.sum(torch.square(self._robot.data.root_ang_vel_b), dim=1)

        # 6) CRASH: same two conditions _get_dones uses for failure
        crashed = (self._robot.data.root_pos_w[:, 2] < 0.1) | (self._dist > self.cfg.arena_radius)

        # ── BLOCK D: weight each term and store it under a name ──────────────
        # Each raw value above is multiplied by its dial from QuadcopterEnvCfg
        # (Step 1). step_dt keeps totals comparable if the control rate changes.
        # Names matter: they must match the keys of self._episode_sums in
        # __init__, and each becomes a TensorBoard curve Episode_Reward/<name>.
        rewards = {
            "closing":     self.cfg.closing_reward_scale   * closing          * self.step_dt,
            "proximity":   self.cfg.proximity_reward_scale * proximity        * self.step_dt,
            "capture":     self.cfg.capture_bonus          * captured.float() * self.step_dt,
            "action_rate": self.cfg.action_rate_penalty    * action_rate      * self.step_dt,
            "ang_vel":     self.cfg.ang_vel_reward_scale   * ang_vel          * self.step_dt,
            "crash":       self.cfg.crash_penalty          * crashed.float()  * self.step_dt,
        }
        # the single number PPO sees: the sum of all six terms, one value per env
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)

        # ── BLOCK E: remember this step's commands ───────────────────────────
        # Next step's smoothness penalty compares against these.
        # Must come AFTER action_rate was computed above.
        self._prev_actions = self._actions.clone()

        # ── BLOCK F: logging (kept from the hover task) ──────────────────────
        # Adds each term to a running total per env. _reset_idx writes the totals
        # to TensorBoard when an episode ends, which lets you see WHICH term is
        # driving the reward — e.g. proximity high + capture 0 = orbiting exploit.
        for key, value in rewards.items():
            self._episode_sums[key] += value
        return reward
        # ▲▲▲ END OF INSERT ▲▲▲
```

(Scaling by `step_dt`, as the built-in tasks do, keeps reward magnitudes comparable if you later change the control frequency.)

**Why three payments instead of only the capture bonus.** With the bonus alone, an untrained policy would have to stumble within 0.35 m of a moving attacker before receiving anything but zero. Across thousands of episodes that may never happen, and PPO cannot improve a policy whose returns are identical everywhere — that is a sparse reward. `closing` and `proximity` pay on every step, so even a bad policy gets told which direction was better. The bonus then supplies the push from "nearby" to "in contact".

**Why tanh for proximity?** 1 − tanh(d/4) stays between 0 and 1 and slopes at every distance the defender flies, most steeply near the attacker. An unbounded 1/d fails in two ways. First, it pays 0.5 at 2 m but 20 at 5 cm, so the few steps where a defender overshoots very close would dominate each PPO update and make the critic's predictions unreliable. Second, it pays most just outside the 0.35 m capture radius. Capturing ends the episode and stops that income, so with this project's numbers, staying at 0.36 m for the rest of the episode is worth about 18 points, against 10 for capturing, and the policy learns to hover there without capturing. It also helps that with Tahn the reward is always 0-1 because: a) it puts a known ceiling (1) on how much proximity can ever pay - 1/d has no ceiling, b) ensures that no sub-optimal position has a very large reward, c) ceiling = 1 ensures that no action has a reward greater than the capture bonus (10) - which is the most important behavior we want to reinforce. 
<img width="1124" height="789" alt="image" src="https://github.com/user-attachments/assets/940c595f-aff5-4d5e-813d-2a6c269230e0" />


**Why penalise the action rate.** In simulation, changing the command from +1 to −1 between steps costs nothing — the force model responds instantly. On a Tello, motors have inertia and the WiFi link drops packets, so a command stream that swings wildly produces a drone that shakes instead of flying. Published sim-to-real work identifies command smoothness as one of the decisive factors in whether a policy transfers. Keep the weight small: raise it too far and the defender becomes sluggish and stops manoeuvring.

**The reward-hacking pattern to watch for**, the same failure mode you saw in Ant: the policy learns to orbit the attacker at about 1 m. Proximity pays well there, closing averages zero over a lap, and capture never happens. If you see it, raise `closing_reward_scale` or shrink the `4.0` inside the tanh to steepen the near-field gradient.

</details>

### Step 3 — Define when an episode ends

<details>
<summary>Expand Step 3</summary>

> **Environment:** none needed — you are editing files.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

An episode ends when the agent (drone) either dies or the episode times out. Here we are also adding the success case `captured` as a condition to end the episode. 

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method _get_dones ─────────────────────────

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:

        # ▼▼▼ DELETE the hover task's body — it looked like this: ▼▼▼
        #   time_out = self.episode_length_buf >= self.max_episode_length - 1
        #   died = torch.logical_or(self._robot.data.root_pos_w[:, 2] < 0.1,
        #                           self._robot.data.root_pos_w[:, 2] > 2.0)
        #   return died, time_out
        # ▲▲▲ and REPLACE it with the code below ▲▲▲

        # ▼▼▼ NEW! adding capture (success to the ending conditions (as terminated)) ▼▼▼
        # measure the distance AFTER this step's physics — _get_rewards reads it next    
        self._dist = torch.linalg.norm(                                                  
            self._attacker.data.root_pos_w - self._robot.data.root_pos_w, dim=1          
        )                                                                       
        captured = self._dist < self.cfg.capture_radius                       # success
        self._captured = captured 
        crashed = self._robot.data.root_pos_w[:, 2] < 0.1                     # floor
        escaped = self._dist > self.cfg.arena_radius                          # lost it: attacker got away

        # 1st return value: any outcome that ends the attempt, win or loss
        terminated = crashed | escaped | captured        # all three END the episode now
        # 2nd return value: ran out of time
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out
        # ▲▲▲ END OF INSERT ▲▲▲
```

Ending the episode on capture matters: if it continued, the defender would sit just inside the 0.35 m radius and collect the 200-point bonus again on every step — a reward exploit you would only notice after a confusing training run in which reward climbed steeply and capture rate did not.

</details>

### Step 4 — Log captures separately from crashes

<details>
<summary>Expand Step 4</summary>

> **Environment:** none needed — you are editing files.

The hover task counted every early ending as `died`, because crashing was the only way an episode could end early. Step 3 made capture end episodes early too, so without this edit every success would show up in TensorBoard as a crash. This step uses `self._captured`, set in Step 3, to split endings into `captured` and `died`, and adds `capture_rate`: the share of ending episodes that ended in a capture. 3.3 Step 2 reads these charts to decide whether training worked.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method _reset_idx — the logging block ─────

        if env_ids is None or len(env_ids) == self.num_envs:      # ← EXISTING (anchor)
            env_ids = self._robot._ALL_INDICES                    # ← EXISTING (anchor)

        # ▼▼▼ DELETE the hover task's final-distance lines: ▼▼▼
        #   final_distance_to_goal = torch.linalg.norm(
        #       self._desired_pos_w[env_ids] - self._robot.data.root_pos_w[env_ids], dim=1
        #   ).mean()
        # ▲▲▲

        extras = dict()                                           # ← EXISTING, unchanged from here...
        for key in self._episode_sums.keys():
            ...
        self.extras["log"].update(extras)
        extras = dict()                                           # ...to here

        # ▼▼▼ DELETE the hover task's three lines: ▼▼▼
        #   extras["Episode_Termination/died"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        #   extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        #   extras["Metrics/final_distance_to_goal"] = final_distance_to_goal.item()
        # ▼▼▼ and REPLACE them with: ▼▼▼
        cap = self._captured[env_ids]      # True where the ending episode was a capture (set in Step 3)
        extras["Episode_Termination/captured"] = torch.count_nonzero(self.reset_terminated[env_ids] & cap).item()
        extras["Episode_Termination/died"]     = torch.count_nonzero(self.reset_terminated[env_ids] & ~cap).item()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        extras["Metrics/capture_rate"]         = cap.float().mean().item()
        # ▲▲▲ END OF INSERT ▲▲▲

        self.extras["log"].update(extras)                         # ← EXISTING, keep it LAST
```

`died` now counts both hitting the floor and leaving the arena, since both are early endings that are not captures.

</details>

### Checkpoint 3.2

<details><summary>Expand:</summary>

> run the three tests below in order. Tests 1 and 2 prove the code runs; Test 3 proves you understand why the reward is built the way it is, which you need in 3.3 to diagnose a bad training run.

**Test 1 — Check the file for typing errors (10 seconds)**

> **Environment:** `env_drone`

Isaac Sim takes about a minute to start, and a missing bracket or wrong indentation only shows up after that minute. `py_compile` reads the file without starting Isaac Sim and stops at the first typing error.

```bat
conda activate env_drone
python -m py_compile C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py
```

- **Pass:** nothing is printed.
- **Fail:** `SyntaxError` or `IndentationError` with a line number → fix that line and run again.

This test checks spelling and structure only. It cannot catch a name that doesn't exist, such as a reward key missing from `_episode_sums` — Test 2 does that.

**Test 2 — Run every method 3.2 changed, through at least one full episode (~3 min)**

> **Environment:** `env_drone`

A short training run with 16 environments. `--max_iterations 10` × 24 steps per iteration = 240 steps, longer than one 200-step episode (10 s at 20 Hz), so every environment passes through `_get_dones`, `_get_rewards` and `_reset_idx` at least once. Run it from the project folder, because `train.py` writes its logs to `logs\skrl\` inside whatever folder you start it from.

**1: run the test:
```bat
cd C:\projects\drone_pursuit\drone_pursuit
python scripts\skrl\train.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 16 --headless --max_iterations 10
```

**2: once Terminal 1 finishes, open another Anaconda terminal and run TensorBoard:
```bat
conda activate env_drone
cd C:\projects\drone_pursuit\drone_pursuit
tensorboard --logdir logs\skrl
```
(open http://localhost:6006, newest run)
In the browser: in the left panel under Runs, untick everything except quadcopter_direct/[last run date]_ppo_torch.

- **Pass:** 
1. The run finishes without a `Traceback`, The progress bar reached 240/240
2. TensorBoard  lists:

**Info**:
  - six reward curves: `Episode_Reward/closing`, `proximity`, `capture`, `crash`, `action_rate`, `ang_vel`
  - three ending counts: `Episode_Termination/captured`, `died`, `time_out`
  - `Metrics/capture_rate`
- **Fail → what to fix:**

| Message or symptom | Cause |
|---|---|
| `KeyError: 'closing'` | `_episode_sums` in `__init__` still has the hover task's key names |
| `AttributeError: ... '_captured'` | `self._captured = torch.zeros(...)` missing from `__init__` |
| `NameError: name 'env_ids' is not defined` | a `[env_ids] = 0.0` line was placed in `__init__` instead of `_reset_idx` |
| curves named `lin_vel` or `distance_to_goal` appear | the `_episode_sums` edit was not saved |
| no `Episode_Termination/captured` or `Metrics/capture_rate` curve | 3.2 Step 4 was not applied |

If TensorBoard shows no curves at all, wait a minute and refresh; if still empty, rerun with `--max_iterations 20`.

**Test 3 — Explain why the reward pays for closing speed (5 min thinking; optional 30–60 min experiment)**

The defender spawns at the centre of its arena, at 0.5 m altitude. The attacker circles that centre at a 3 m radius, around 1.5 m altitude. Answer this before opening the answer:

*If `closing_reward_scale` were 0, so proximity was the only reward for approaching, what would an untrained defender most likely learn — and why does the closing term prevent it?*

<details>
<summary>Answer</summary>

**It learns to hover at its spawn point.** From the centre of the circle, the attacker is always about 3.2 m away (3 m sideways, 1 m higher) wherever it is on the circle. Hovering there earns proximity of 1 − tanh(3.2 / 4) = 0.34, which is 1.5 × 0.34 × 0.05 = **0.026 points per step**, about 5 points per episode — with no tilting (so almost no `ang_vel` or `action_rate` penalty) and no risk of the −2.5 crash penalty.

**Moving toward the attacker barely pays without the closing term.** Getting 1 m closer raises proximity to 1 − tanh(2.2 / 4) = 0.50, only **+0.012 points per step** more. And the attacker keeps circling, so a position closer to it now is often farther from it 2–3 seconds later, while every move costs tilting, command changes and floor risk. During early training, the defender's random movements rarely show PPO a net gain, so PPO keeps the safe hover.

**The closing term pays for the right direction immediately.** Flying at 1 m/s toward the attacker earns 2.0 × 1 × 0.05 = **+0.10 points on that same step** — about four times the entire hover income — whether or not the distance has changed much yet. PPO can then tell which command was right on the step it was issued. This is the same failure 3.3 Step 1 warns about when the attacker is too fast to catch.

</details>

**Optional — confirm it by experiment (~30–60 min of compute).** Only needed if you want to see the failure instead of reasoning about it.

1. In `QuadcopterEnvCfg`, change `closing_reward_scale = 2.0` to `closing_reward_scale = 0.0  # TEMPORARY — Checkpoint 3.2 experiment`.
2. Train (from `C:\projects\drone_pursuit\drone_pursuit`):
```bat
   python scripts\skrl\train.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 2048 --headless --max_iterations 300
```
> Running train.py without --headless must show the blue drones staying upright and level, not flipping.
> 
3. Watch the result, replacing `<run-folder>` with the newest folder in `logs\skrl\quadcopter_direct\`:
```bat
   python scripts\skrl\play.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 16 --checkpoint logs\skrl\quadcopter_direct\<run-folder>\checkpoints\best_agent.pt
```
   **Expected:** in most of the 16 arenas the blue defender stays near its spawn point while the attacker circles it, and in TensorBoard `Episode_Reward/capture` stays near 0. If the defenders chase anyway, proximity alone was enough in your setup; the closing term then mainly makes learning faster, which you can compare against the capture curve of your 3.3 run.
4. **Restore** `closing_reward_scale = 2.0`, and rename the experiment's run folder by adding `_closing0` to its name, so you don't later confuse it with a real 3.3 run.

</details>

</details>
---

## 3.2B Randomise the Attacker's Size So the Policy Does Not Assume It (≤1h)

<details>
<summary>Expand 3.2B</summary>

> **What this subchapter does:** Until now, `_camera_readings()` (3.1 Part F) computed the attacker's frame share (`ang_size`) from one fixed width, `attacker_span_m = 0.13`. A policy trained that way learns "this frame share means this distance", which is only true for a 0.13 m target. The real attacker's width is often unknown, and drones range from about 8 cm to 35 cm tip to tip. This subchapter gives the simulated attacker a different width every episode, anywhere in that range, so the policy cannot rely on one size. The reward still uses the true distance (3.2), so the policy is paid for actually getting close. The only way to do that across all sizes is to judge closeness from how fast the attacker grows in the frame (`d_ang_size` relative to `ang_size`), which does not depend on size. The 3.3 training run then learns that behaviour.

### Why the width matters, in numbers

With the 3.1 Part E camera, a target's frame share at a given distance is proportional to its width. A 0.13 m-wide attacker fills 0.21 of the frame at 0.35 m. A 0.35 m-wide attacker fills the same 0.21 at about 0.95 m, and an 8 cm one only at about 0.22 m. A policy trained on 0.13 m alone would slow down too early against the large drone and arrive too fast against the small one.

What does **not** change: the bearings (readings 1–2) and the visibility rule (a box under ~8 pixels is not detected) are unaffected by width, and so is the reward.

### Step 1 — Add the width range to the config class

> **Environment:** none needed — you are editing files.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnvCfg, the 3.1 Part E camera model ────────────

    attacker_span_m = 0.13            # ← EXISTING, from 3.1 Part E. From now on only the TYPICAL
                                      #   width: check_3_1.py reads it; training uses the range below

    # ▼▼▼ INSERT HERE! ▼▼▼
    attacker_span_range = (0.08, 0.35)   # metres, tip to tip incl. guards: smallest and largest target expected
    # ▲▲▲ END OF INSERT ▲▲▲
```

If you do know your target's width, you can narrow the range around it (for example `(0.11, 0.15)` for a 13 cm target), which trains faster.

### Step 2 — Create storage for each environment's width, in `__init__`

```python
# ── SECTION: class QuadcopterEnv, method __init__ ───────────────────────────

        self._captured = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)   # ← EXISTING, from 3.1 Part D

        # ▼▼▼ INSERT HERE! ▼▼▼
        self._span = torch.full((self.num_envs,), self.cfg.attacker_span_m, device=self.device)   # attacker width per env
        # ▲▲▲ END OF INSERT ▲▲▲
```

### Step 3 — Draw a new width at every episode start, in `_reset_idx`

```python
# ── SECTION: class QuadcopterEnv, method _reset_idx ─────────────────────────

        self._prev_actions[env_ids] = 0.0        # ← EXISTING, from 3.1 Part D

        # ▼▼▼ INSERT HERE! (n = len(env_ids) is already defined above, in the 2.2 block) ▼▼▼
        self._span[env_ids] = torch.empty(n, device=self.device).uniform_(*self.cfg.attacker_span_range)
        # ▲▲▲ END OF INSERT ▲▲▲
```

The width stays fixed for the whole episode, as a real attacker's would.

### Step 4 — Use each environment's width in the camera readings

```python
# ── SECTION: class QuadcopterEnv, method _camera_readings ───────────────────

        # BEFORE:
        # ang_size = (f_px * self.cfg.attacker_span_m / self._dist.clamp(min=0.05)) / self.cfg.cam_width
        # AFTER:
        ang_size = (f_px * self._span / self._dist.clamp(min=0.05)) / self.cfg.cam_width
```

### What this changes later in the tutorial

- **3.3 training** takes longer to reach the 80% capture-rate target, because judging distance from growth is harder than reading it from size.
- **3.3 Step 4** records the frame share *and* the time-to-contact (distance ÷ closing speed) at every capture. With random widths, the frame share at capture spreads widely, so a single `capture_ang_size` is only valid if you know your target's width.
- **Chapter 6.1's `captured()`** can use either rule: a frame-share threshold (only with a known width), or a time-to-contact threshold, which the camera can estimate as `ang_size ÷ (d_ang_size × 20)` without knowing the width. Time-to-contact is a time, not a distance: a 0.35 s threshold fires at 0.35 m when closing at 1 m/s, and at 0.70 m when closing at 2 m/s.
- **"Values to fetch from the Real Drone"**: the `attacker_span_m` row becomes optional. Measure it if you can, and narrow `attacker_span_range` around it.
- **`check_3_1.py`** assumes one fixed width. Run it before this subchapter, as 3.1 already requires. Run afterwards, its item 2 `ang_size` checks report a warning or failure by design.

> ✅ **Checkpoint 3.2B**
> 1. `python -m py_compile ...\quadcopter_env.py` prints nothing.
> 2. A 10-iteration run with 16 environments (the 3.2 Test 2 command) finishes without a `Traceback`.
> 3. That run's `logs\skrl\quadcopter_direct\<run-folder>\params\env.yaml` contains `attacker_span_range` with your two values.

</details>

---

## 3.3 Randomise the Drone's Physics, Train with PPO, and Read the Curves (≤1.5h hands-on + background compute)

<details>
<summary>Expand 3.3</summary>

> **What this subchapter does:** launches the real training run and manages it. First it randomises the physical properties of the simulated drone that you cannot measure on a C$115 aircraft, then it trains against a slow attacker and raises the speed in stages, then it checks three TensorBoard charts that show whether the defender actually captures. It ends by measuring `capture_ang_size` — the share of frame the attacker fills at capture — which Chapter 6.2 needs because it has no simulator to ask for distance. Deliverable: a checkpoint that reliably intercepts, and one calibrated constant.

### Step 0 — Randomise thrust, drift and camera-reading noise
 
<details>
<summary>Expand Step 0</summary>
     
> **Environment:** none needed — you are editing files.
 
In simulation, the defender reacts to every stick command with the exact strength set in 3.1 Part A, it hovers perfectly still when told to, and its seven camera readings (3.1 Part F) are perfectly smooth. A real Tello differs in three ways. As its battery drains, its motors push less, so the same command changes its speed more slowly. Its imperfect trim (the factory correction meant to make it hover in place) makes it slide slowly sideways even when commanded to hover. And the detector's rectangle (Chapter 6.1) shifts by a few pixels between frames even when the attacker holds still. You can't know the exact values on flight day, so this step gives every episode a slightly different drone condition (battery level, trim - parameter in the built-in flight controls that offsets stabilization imperfections), and every reading a small random error. The policy learns to fly all of them, which is what lets the checkpoint-trained here fly the real Tello in Chapter 7.
 
Edits 1–3 handle thrust and drift. Edit 1 creates one thrust value and one drift direction per environment, Edit 2 draws new values every time an episode starts, and Edit 3 makes the stand-in stabiliser from 3.1 Part A use them. Edits 4–5 handle reading noise. Edit 4 adds the noise size to the config, and Edit 5 adds the noise to the three readings in `_get_observations`.
 
The noise is added **only to readings of a visible attacker, and before the delay buffer**, so `check_3_1.py` still passes. When the attacker is out of view, the hold lines in 3.1 Part G replace the noisy value with the last sighting, so held values stay frozen and their changes still read 0 (checker item 3). Adding the noise before the delay buffer means the policy receives exactly what the buffer returns (checker item 1). The noisy bearings are clipped to −1…+1 and the width kept above 0 (checker item 2).
 
Expect capture rate to climb more slowly than it would without randomisation, because the task is now as hard as the real drone makes it. The 80% targets in Step 3 and Checkpoint 3.3 still apply.
 
*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`
 
**Edit 1 of 5 — create storage for each environment's values, in `__init__`:**
 
```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnv, method __init__ ───────────────────────────
 
        self._prev_actions = torch.zeros(self.num_envs, 4, device=self.device)  # ← EXISTING, from 3.1 D
 
        # ▼▼▼ INSERT HERE! ▼▼▼
        self._thrust_scale = torch.ones(self.num_envs, device=self.device)
        self._drift = torch.zeros(self.num_envs, 3, device=self.device)
        # ▲▲▲ END OF INSERT ▲▲▲
```
 
**Edit 2 of 5 — draw new battery and trim values at every episode start, in `_reset_idx`:**
 
```python
# ── SECTION: class QuadcopterEnv, method _reset_idx ─────────────────────────
 
        self._prev_asz[env_ids] = 0.0            # ← EXISTING, from 3.1 Part D
 
        # ▼▼▼ INSERT HERE! (n = len(env_ids) is already defined above, in the 2.2 block) ▼▼▼
        # battery state: 0.85 (drained) to 1.15 (strong)
        self._thrust_scale[env_ids] = 0.85 + torch.rand(n, device=self.device) * 0.3
        # trim error: up to 0.075 m/s along each axis
        self._drift[env_ids] = (torch.rand(n, 3, device=self.device) - 0.5) * 0.15
        # ▲▲▲ END OF INSERT ▲▲▲
```
 
**Edit 3 of 5 — apply them to the stand-in stabiliser, in `_pre_physics_step`:**
 
```python
# ── SECTION: class QuadcopterEnv, method _pre_physics_step ──────────────────
 
        # ▼▼▼ REPLACE these two lines from 3.1 Part A ▼▼▼
        #   vel_error = desired_vel_b - self._robot.data.root_lin_vel_b
        #   force_b = self.cfg.vel_gain * vel_error * self._robot_mass
        # ▼▼▼ WITH ▼▼▼
        # drift: the drone settles at the commanded speed PLUS its trim error
        vel_error = (desired_vel_b + self._drift) - self._robot.data.root_lin_vel_b
        # thrust: a drained battery corrects speed errors more weakly
        # (.unsqueeze(-1) lets each env's single value scale all 3 force directions)
        force_b = self.cfg.vel_gain * vel_error * self._robot_mass * self._thrust_scale.unsqueeze(-1)
        # ▲▲▲ END OF REPLACE ▲▲▲
```
 
**Edit 4 of 5 — the noise size, in the config class:**
 
```python
# ── SECTION: class QuadcopterEnvCfg, below the 3.1 Part E camera model ──────
 
    attacker_span_m = 0.13            # ← EXISTING, from 3.1 Part E
 
    # ▼▼▼ INSERT HERE! ▼▼▼
    reading_noise_px = 2.0            # detector jitter, in pixels (typical size of the error)
    # ▲▲▲ END OF INSERT ▲▲▲
```
 
**Edit 5 of 5 — add the jitter to the readings, in `_get_observations`:**
 
```python
# ── SECTION: class QuadcopterEnv, method _get_observations ──────────────────
 
        bx, by, asz, vis = self._camera_readings()        # ← EXISTING, from 3.1 Part G
 
        # ▼▼▼ INSERT HERE! — MUST stay above the three torch.where hold lines ▼▼▼
        px = self.cfg.reading_noise_px
        bx  = (bx  + torch.randn_like(bx)  * px / (self.cfg.cam_width / 2)).clamp(-1.0, 1.0)
        by  = (by  + torch.randn_like(by)  * px / (self.cfg.cam_height / 2)).clamp(-1.0, 1.0)
        asz = (asz + torch.randn_like(asz) * px / self.cfg.cam_width).clamp(min=1e-3)
        # ▲▲▲ END OF INSERT ▲▲▲
 
        # hold the previous reading wherever the attacker is not currently visible   # ← EXISTING
        bx  = torch.where(vis > 0.5, bx,  self._prev_bx)                              # ← EXISTING
```
 
</details>
 

### Step 1 — Start training against a slow attacker

<details>
<summary>Expand Step 1</summary>

> **Environment:** `env_drone`

Set `attacker_speed = 0.3` before launching. At the full 0.6 m/s an untrained policy almost never comes within 0.35 m of the attacker, so the capture bonus is never collected and PPO converges on whatever the proximity term alone pays for — usually stationary hovering. Starting slow gets captures happening early, which is what makes the bonus informative.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnvCfg, the 2.1 pursuit knobs ──────────────────

    # BEFORE: attacker_speed = 0.6
    attacker_speed = 0.3       # ◄── CHANGE for the first curriculum stage
```

*Run from:* `C:\projects\drone_pursuit\drone_pursuit` — *the script lives in:* `C:\projects\drone_pursuit\drone_pursuit\scripts\skrl\`
```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\skrl\train.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 2048 --headless --max_iterations 1500
tensorboard --logdir C:\projects\drone_pursuit\drone_pursuit\logs\skrl
```

Expect roughly 30–90 min depending on GPU. Block D is fully independent of this run — open a second terminal and start Chapter 4 while it trains.

</details>

### Step 2 — Check in TensorBoard that the defender learned to catch the attacker

<details>
<summary>Expand Step 2</summary>

> **Environment:** none needed — you are reading TensorBoard.

What this stage is testing is simple: after adding noise and randomness to the simulation and training against the slow attacker (0.3 m/s), does the defender actually catch it, without crashing?

TensorBoard's main curve, total reward, can't answer that. The defender earns reward on every step it is near the attacker or flying toward it, so the curve can rise while it never makes a capture. The charts below come from the logging added in 3.2 Step 4. Read them near the end of the Step 1 run:

| # | Chart name in TensorBoard | What it shows | Pass if… | Example run |
|---|---|---|---|---|
| 1 | **Info / Metrics/capture_rate** | Share of ending episodes that were captures (0–1) | ends at **0.8 or higher** | 0.98 |
| 2 | **Info / Episode_Termination/captured** vs **Info / Episode_Termination/died** | How many episodes ended in a capture vs a crash or leaving the arena, at each logging point | `died` is **under 1/10** of `captured` | 31 vs 0.25 |
| 3 | **Episode / Total timesteps (mean)** — the middle of the three "Total timesteps" cards | Average episode length, in decisions (20 per second; 200 = the 10 s limit) | **falls** after its early peak: captures happen sooner | 155 → 67 |

If all three pass, the defender catches the attacker despite the randomised physics and noisy camera readings. Move on to Step 3.

If capture rate stays below 0.8, keep training or recheck the 3.2 reward before raising the attacker's speed.

</details>

### Step 3 — Raise the attacker's speed and resume from the checkpoint

<details>
<summary>Expand Step 3</summary>

> **Environment:** `env_drone`

Once capture rate passes about 80% at `attacker_speed = 0.3`, stop the run, set `attacker_speed = 0.6` in the cfg, and resume from the saved checkpoint rather than restarting. Restarting would discard a policy that already knows how to intercept and re-learn it against a harder target, which takes longer and often fails.

Run this from `C:\projects\drone_pursuit\drone_pursuit, after setting attacker_speed = 0.6`:
Replace the path to where your latest train checkpoint was stored: `   python scripts\skrl\train.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 2048 --headless --max_iterations 1500 --checkpoint <full path from step 1>`

in this case:
```bat
python scripts\skrl\train.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 2048 --headless --max_iterations 170 --checkpoint C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\2026-09-26_14-33-37_ppo_torch\checkpoints\best_agent.pt
```

**Check that the resumed run worked.** Check the same three charts as Step 2, now for the new run, plus two things that confirm the resume itself worked.

**1. In the terminal, at the start of the run: the checkpoint loaded.** Look for a line like:

```
[INFO] Loading model checkpoint from: C:\...\2026-09-26_14-33-37_ppo_torch\checkpoints\best_agent.pt
```

If it isn't there, the run started from an untrained policy.

**2. In the new run's settings file: the speed really is 0.6.** Open:

```
C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\<new run folder>\params\env.yaml
```

The new run folder is the one dated today. Search the file for `attacker_speed`; it must read `0.6`. This proves which speed the run actually trained at.

**3. In TensorBoard: the three charts.** Start it from the project root:

```bat
cd C:\projects\drone_pursuit\drone_pursuit
tensorboard --logdir logs\skrl
```

Tick only the new run (you can also tick the run you resumed from, to compare), then check:

| Chart | What to expect after resuming | Pass (Checkpoint 3.3 item 1) |
|---|---|---|
| **Info / Metrics/capture_rate** | Starts well above 0 but below the previous run's final value, because the attacker is now twice as fast, then climbs. If it starts near 0 like a fresh run, the checkpoint did not load (see check 1). | ends at **0.8 or higher** |
| **Info / Episode_Termination/died** vs **captured** | May rise briefly as the defender pushes harder, then falls | `died` under 1/10 of `captured` |
| **Episode / Total timesteps (mean)** | Likely jumps up at first, since chases take longer, then falls again | falling toward the end |

If all pass, this stage is done. You can either raise `attacker_speed` again toward 1.0, resuming from this new run's `best_agent.pt`, or move on to Step 4.

-> **LEARNINGS**: 
I first ran this training with `--max_iterations = 1500`. 
It presented the following curve: 
<img width="2617" height="724" alt="image" src="https://github.com/user-attachments/assets/2e3502bb-66ad-45c9-8087-efa09d1eebab" />

This pattern is called policy collapse: PPO had a good policy, kept updating it, and one series of updates made it worse. The smaller dip around step 7k is the same thing on a smaller scale. It is not caused by the speed change or by your code. Long runs past the point where the task is solved give PPO more chances for this to happen

Then, I reduced to `--max_iterations = 400` to stop training where results were still favorable and it worked
<img width="2612" height="706" alt="image" src="https://github.com/user-attachments/assets/1734c0c0-32f3-4035-afe8-a163b32c1e05" />


If all tests pass, Checkpoint 3.3 item 1 is met. Record this path in project_notes.txt, since Chapters 6 and 7 need it:
```
best training run at 3.3 - Step 3:
C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\[your folder for the best run]\checkpoints\best_agent.pt

# in this case
C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\2026-09-30_13-27-20_ppo_torch\checkpoints\best_agent.pt
```

</details>

### Step 4 — Measure the frame share and time-to-contact at capture (5 minutes, saves an hour in Chapter 6)

<details>
<summary>Expand Step 4</summary>

> **Environment:** none needed for the edits; `env_drone` to run `play.py`.

In simulation, a capture is declared when the true distance between the drones drops below `capture_radius` (0.35 m). A real camera cannot measure distance, so Chapter 6.2 and Chapter 7 must declare a capture from the picture alone. This step measures the two camera-readable quantities that could stand in for "distance below 0.35 m":

- **Frame share at capture** (`ang_size`, reading 3 of the seven): how much of the frame width the attacker fills. It is proportional to the attacker's width, so it only works as a capture rule when you know that width.
- **Time-to-contact at capture:** distance ÷ closing speed, i.e. how many seconds until the drones meet at the current speed. The camera can estimate it as `ang_size ÷ (d_ang_size × 20)` without knowing the attacker's width, but it depends on how fast the defender is closing.

Right now is the only point in the project where the **true distance and the camera readings exist at the same moment**, which is why this measurement happens here rather than in Chapter 6. The results are stored as fixed numbers in the config, because Chapter 6 reads them from there and Chapter 7's flight script, which runs without Isaac Lab, needs them written down.

This step assumes 3.2B is done, so every episode's attacker has a random width.

Four edits to the same file, then one run.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

**Edit 1 of 4 — a switch that turns the measurement on, in the config class:**

The switch keeps this logging from running, and slowing down, future training runs.

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnvCfg, below reading_noise_px ─────────────────

    reading_noise_px = 2.0            # ← EXISTING, from 3.3 Step 0

    # ▼▼▼ INSERT HERE! ▼▼▼
    log_capture_size = True           # 3.3 Step 4: print readings at capture. Set False when done.
    # ▲▲▲ END OF INSERT ▲▲▲
```

**Edit 2 of 4 — storage for the measurements, in `__init__`:**

```python
# ── SECTION: class QuadcopterEnv, method __init__ ───────────────────────────

        self._drift = torch.zeros(self.num_envs, 3, device=self.device)     # ← EXISTING, from 3.3 Step 0

        # ▼▼▼ INSERT HERE! ▼▼▼
        self._capture_log = []            # (ang_size, visible, time-to-contact) at each capture, for 3.3 Step 4
        # ▲▲▲ END OF INSERT ▲▲▲
```

**Edit 3 of 4 — record the readings at each capture, in `_get_dones`:**

At every capture, this block asks `_camera_readings()` (3.1 Part F) what the camera would report at that exact moment, and computes the true time-to-contact from the distance and the closing speed. `_camera_readings()` uses `self._dist`, which `_get_dones` has just measured, so both values match the capture moment. After 200 captures it prints a summary and starts a new batch.

```python
# ── SECTION: class QuadcopterEnv, method _get_dones ─────────────────────────

        captured = self._dist < self.cfg.capture_radius                       # ← EXISTING
        self._captured = captured                                             # ← EXISTING

        # ▼▼▼ INSERT HERE! ▼▼▼
        if self.cfg.log_capture_size and captured.any():
            _, _, asz, vis = self._camera_readings()
            # time-to-contact = distance ÷ closing speed (what the camera's growth rate estimates)
            dir_to = (self._attacker.data.root_pos_w - self._robot.data.root_pos_w) / self._dist.unsqueeze(1).clamp(min=1e-6)
            closing = ((self._robot.data.root_lin_vel_w - self._atk_vel) * dir_to).sum(dim=1)
            ttc = self._dist / closing.clamp(min=1e-3)
            self._capture_log += torch.stack([asz[captured], vis[captured], ttc[captured]], dim=1).tolist()
            if len(self._capture_log) >= 200:
                t = torch.tensor(self._capture_log)
                seen = t[t[:, 1] > 0.5]
                if len(seen) > 0:
                    qs = torch.tensor([0.1, 0.5, 0.9])
                    a, c = torch.quantile(seen[:, 0], qs), torch.quantile(seen[:, 2], qs)
                    print(f"[3.3 Step 4] {len(t)} captures | in view: {len(seen) / len(t):.0%} | "
                          f"ang_size p10 {a[0]:.3f} median {a[1]:.3f} p90 {a[2]:.3f} | "
                          f"time-to-contact p10 {c[0]:.2f}s median {c[1]:.2f}s p90 {c[2]:.2f}s")
                else:
                    print(f"[3.3 Step 4] {len(t)} captures, attacker never in view at capture")
                self._capture_log = []
        # ▲▲▲ END OF INSERT ▲▲▲
```

**Run the trained policy and read the printout:**

> **Environment:** `env_drone`

Keep `attacker_speed` and `attacker_span_range` at the values of the checkpoint you load. Replace `<run-folder>` with the Step 3 run that passed.

*Run from:* `C:\projects\drone_pursuit\drone_pursuit`
```bat
cd C:\projects\drone_pursuit\drone_pursuit
python scripts\skrl\play.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 64 --headless --checkpoint C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\<run-folder>\checkpoints\best_agent.pt

### Play with the best checkpoint. In this case:
python scripts\skrl\play.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 64 --headless --checkpoint C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\2026-09-30_13-27-20_ppo_torch\checkpoints\best_agent.pt
```

With 64 drones capturing every few seconds, a `[3.3 Step 4]` line prints within a minute or two. Wait for three or four lines, then stop with **Ctrl+C**. A line looks like this (example numbers):

```
[3.3 Step 4] 200 captures | in view: 91% | ang_size p10 0.152 median 0.301 p90 0.528 | time-to-contact p10 0.18s median 0.27s p90 0.41s
```

How to read it:

- **"in view"** is the share of captures where the attacker was inside the camera frame. Below about 80% means the defender often reaches the attacker from outside its view. Chapter 6 cannot confirm those captures from the camera, so expect its camera-declared capture count to be lower than the simulator's by about that share.
- **`ang_size` spreads widely** because each episode's attacker has a different width. With the 3.1 Part E camera, an attacker at exactly 0.35 m fills `(cam_focal_mm ÷ cam_aperture_mm) × width ÷ 0.35` of the frame: 0.13 for an 8 cm drone, 0.57 for a 35 cm one. Values spread upward from there, because captures are detected once per decision step (20 per second), so the defender is often already slightly closer than 0.35 m.
- **Time-to-contact** does not depend on width, but it does depend on how fast the defender closes. Judge it by its spread: if p90 is no more than about twice p10 (as in the example, 0.41 vs 0.18), the defender arrives at a consistent closing speed and a time-to-contact rule will work.
- If it spreads more it means the closing speed from the defender to its target also varies widely depending on the size of the drone. This means that the success metric "capture" will mean different distances for different attacker sizes. Eg: A 0.24 s threshold would therefore fire anywhere between about 0.2 m and 0.6 m, depending on how fast the defender is flying.
- If you are ok with this spread, choose the capture rule below to = ttc, if not choose, "none". If you know the exact attacker size than replace it in attacker_span_m, reduce attacker_span_range and choose and_size. Knowing the exact attacker size yields better results as it is easier to train. 

**Choose the capture rule Chapter 6 will use:**

| Your situation | Rule | Value to store |
|---|---|---|
| You know the target's width, and narrowed `attacker_span_range` around it in 3.2B | frame share | `capture_ang_size` = median `ang_size` |
| Width unknown, and time-to-contact p90 ≤ about 2 × p10 | time-to-contact | `capture_ttc_s` = median time-to-contact |
| Width unknown, and time-to-contact spreads wider | neither is reliable | skip capture declaration; Chapter 7 uses a safety stop (back off when the attacker fills more than about half the frame) |

**Edit 4 of 4 — store your results, and switch the measurement off:**

Store both values even if you only use one: 5.2 anchors its camera block on `capture_ang_size`, and the rule can be switched later without re-measuring.

```python
# ── SECTION: class QuadcopterEnvCfg, below reading_noise_px ─────────────────

    reading_noise_px = 2.0            # ← EXISTING, from 3.3 Step 0

    # CHANGE: was True for the measurement above
    log_capture_size = False   <<< change it to false now

    # ▼▼▼ INSERT HERE! — YOUR measured medians - replace these values  ▼▼▼
    capture_rule = "ttc"              # "ang_size" (known target width) or "ttc" (unknown width) or "none" (safety stop only)
    capture_ang_size = 0.4            # get median ang_size after running `python scripts\skrl\play.py
                                        # --task Template-Drone-Pursuit-Direct-v0 --num_envs 64 --headless --checkpoint
                                        # C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\
                                        #<run-folder>\checkpoints\best_agent.pt`
    capture_ttc_s = 0.27              # get median time-to-contact at capture, seconds — 3.3 Step 4
    # ▲▲▲ END OF INSERT ▲▲▲
```

Record them in `C:\projects\drone_pursuit\drone_pursuit\project_notes.txt` alongside the 1.4 measurements, for example:

```
capture (3.3 Step 4) : rule ttc | capture_ttc_s 0.27 (p10 0.18, p90 0.41) | capture_ang_size 0.301
                       attacker_speed 0.6, attacker_span_range (0.08, 0.35), in view 91%
```

Values you derive by measurement are not in the lockfile and are not recoverable from it.

**What changes on real hardware.** In simulation, `_camera_readings()` computes `ang_size` from distance and width alone, so the attacker's orientation has no effect. A real detector's box is wider when the attacker is seen face-on than edge-on, which widens the `ang_size` spread. The camera's time-to-contact estimate `ang_size ÷ (d_ang_size × 20)` also jitters with the detector's box, so Chapter 6.1 averages it over 3–5 frames before comparing it to `capture_ttc_s`. Chapter 7.4 re-checks both values against the real detector.

</details>


### Step 5 — Play the trained policy and check for interception

<details>
<summary>Expand Step 5</summary>

> **Environment:** `env_drone`

*Run from:* `C:\projects\drone_pursuit\drone_pursuit` — *the script lives in:* `C:\projects\drone_pursuit\drone_pursuit\scripts\skrl\`
```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\skrl\play.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 16
```

Watch for the *lead*: a well-trained defender cuts the corner toward where the attacker is going rather than following its path from behind. Tail-chasing means the rate-of-change readings (`d_bearing_x`, `d_ang_size`) are not influencing the policy, which usually points back to a delay buffer that is returning fresh values instead of delayed ones.

</details>

> ✅ **Checkpoint 3.3: Problem 1 (control) SOLVED**
> 1. Capture rate > 80% at `attacker_speed` ≥ 0.6
> 2. Play shows visible interception (corner-cutting), not just tail-chasing
> 3. Best checkpoint path recorded in `project_notes.txt` — Chapters 6 and 7 both need it
> 4. `capture_ang_size` measured and written into the cfg

</details>

</details>

</details>

</details>

</details>

</details>

</details>

</details>

</details>

</details>

---
# 🏁 MILESTONE 3 — The Defender Learns to Catch the Attacker With Reinforcement Learning

<details>
<summary>Expand Milestone 3 — what was achieved and how to demo it</summary>

**What was achieved**

A reward function pays the defender for flying toward the attacker, staying close, and capturing it (closer than 0.35 m), and penalises crashes and jerky commands. PPO trained a policy across 2,048 arenas, first against a slow attacker (0.3 m/s), then a faster one (0.6 m/s). The best checkpoint captures the attacker in over 80% of chases and cuts corners to intercept it. Caveat: its "camera" readings are calculated from the simulator's exact attacker position, which a real drone would never know.

**Scripts and files behind it**

| File | Role |
|---|---|
| `source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py` | `_get_observations` (the 17 inputs), `_get_rewards` (the reward), `_get_dones` (capture / crash / time-out) |
| `source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\agents\skrl_ppo_cfg.yaml` | PPO training settings |
| `scripts\skrl\train.py` / `scripts\skrl\play.py` | Train a policy / play a trained one |
| `logs\skrl\quadcopter_direct\2026-09-30_13-27-20_ppo_torch\checkpoints\best_agent.pt` | The best checkpoint (attacker at 0.6 m/s, 400 iterations) |

**Demo A — show the training curves (Chapter 3.3, Step 3)**

> **Environment:** `env_drone` · **Run from:** `C:\projects\drone_pursuit\drone_pursuit`

```bat
conda activate env_drone
cd C:\projects\drone_pursuit\drone_pursuit
tensorboard --logdir logs\skrl\quadcopter_direct
```

Open `http://localhost:6006`. In the run list on the left, tick only `2026-09-30_13-27-20_ppo_torch`, and optionally `2026-09-26_14-33-37_ppo_torch` (the slow-attacker stage it resumed from). Show three charts:

| Chart | What it proves |
|---|---|
| **Info / Metrics/capture_rate** | Share of chases that end in a capture; ends at 0.8 or higher |
| **Info / Episode_Termination/captured** vs **died** | Captures far outnumber crashes |
| **Episode / Total timesteps (mean)** | Chases get shorter: the defender catches the attacker sooner |

Best run, for slides:

<img width="2612" height="706" alt="PPO training curves of the best run" src="https://github.com/user-attachments/assets/1734c0c0-32f3-4035-afe8-a163b32c1e05" />

**Demo B — play the trained policy in 16 arenas at once**

> **Environment:** `env_drone` · **Run from:** `C:\projects\drone_pursuit\drone_pursuit`

```bat
conda activate env_drone
cd C:\projects\drone_pursuit\drone_pursuit
python scripts\skrl\play.py --task Template-Drone-Pursuit-Direct-v0 --num_envs 16 --real-time --checkpoint C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\2026-09-30_13-27-20_ppo_torch\checkpoints\best_agent.pt
```

**What the audience sees:** a 4 × 4 grid of arenas. In each one, a blue defender takes off and flies straight at its grey attacker. The good chases cut across the circle toward where the attacker is *going*, rather than following behind it. Whenever a defender gets within 0.35 m, that arena resets and a new chase starts. `--real-time` plays at real speed, so the audience can follow. Close the window to stop.

</details>

---
---
# ██ BLOCK D — Generate Labelled Synthetic Images of a Drone ██

> 💻 **NO HARDWARE — simulation only.**

<details>
<summary>Expand Block D</summary>

**What this block produces:** roughly 2500 rendered images of several drone models under randomised lighting, backgrounds and viewpoints, each with a bounding box label, converted into the folder layout Ultralytics reads. No detector is trained here and no policy is touched — the output is a dataset on disk, which Block E consumes.

**Why the images are generated rather than photographed.** Labelling real photographs means a person drawing a rectangle on every one. In Isaac Sim the renderer already knows which pixels belong to the drone prim, so the `bounding_box_2d_tight` annotator reports the label for the same frame the photo comes from, with no drawing and no pixel error. Your work reduces to deciding what varies between frames.

**This block is independent of Block C.** Run it in a second terminal while Chapter 3.3 trains.

**The files created in this block:**

```
C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py      ← 4.1, edited in 4.2 and 4.2B
C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\preview_boxes.py            ← 4.1
C:\projects\drone_pursuit\drone_pursuit\scripts\checker_code\check_bg_assets.py ← 4.2B
C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\convert_to_yolo.py          ← 4.3
C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\check_yolo_labels.py        ← 4.3
C:\projects\drone_pursuit\drone_pursuit\data\yolo\drone.yaml                    ← 4.3
```

---

## If running block D out of a separate machine: 

**Complete these steps before proceeding with the tasks on Block D**

<details><summary>Expand</summary>

1- Build the environment

2- Install IsaacSIM and IsaacLab (if not yet done) **note**: this tutorial runs on IsaacSim 5.1. Other verions might face compatibility issues: 
```py
conda create -n env_drone python=3.11
conda activate env_drone
pip install --upgrade pip
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
git clone https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
cd ~/IsaacLab
./isaaclab.sh --install
```
3- Match the code version
```
# paste the SHA  
cd ~/IsaacLab
git checkout <SHA-from-isaaclab_commit.txt>
./isaaclab.sh --install          # re-run after changing commit
```
4- Pin setuptools
```
pip install "setuptools<81"
```
5- Create the two folders
```
mkdir -p ~/projects/drone_pursuit/drone_pursuit/scripts/sdg
mkdir -p ~/projects/drone_pursuit/drone_pursuit/data/raw
```
6- Smoke test: prove the render path works on this GPU
```
cd ~/IsaacLab
./isaaclab.sh -p scripts/reinforcement_learning/skrl/train.py \
  --task Isaac-Cartpole-RGB-Camera-Direct-v0 --num_envs 64 --headless \
  --enable_cameras --max_iterations 5
```
Success is simply: it runs without a rendering or VRAM error. If it reports vkCreateInstance failed, the problem is Vulkan/driver-level, not Isaac Lab — fix it here. If it runs out of memory, lower --num_envs; Block D itself renders one camera, so that ceiling does not constrain it.

Linux translation: 
> | Block D says (🖥️ Windows) | 🐧 HELPER uses (Linux) |
> |---|---|
> | `C:\projects\drone_pursuit\drone_pursuit` | `~/projects/drone_pursuit/drone_pursuit` (or `$HOME/...`) |
> | `C:\Users\[YOUR_USER]\IsaacLab` | `~/IsaacLab` |
> | backslashes `\` in every path | forward slashes `/` |
> | `mkdir A B` | `mkdir -p A B` |
> | `isaaclab.bat -p` | `./isaaclab.sh -p` |
> | `copy` / `findstr` | `cp` / `grep` |
> | ```bat``` code fences | ```bash``` |

</details>

# Chapter 4 — Photograph a Drone in Isaac Sim with Replicator and Label It Automatically

> 💻 **NO HARDWARE — simulation only.**

<details>
<summary>Expand Chapter 4</summary>

## 4.1 Build a Replicator Script That Photographs and Auto-Labels a Drone (≤1.5h)

<details>
<summary>Expand 4.1</summary>

> **What this subchapter does:** creates a standalone script, separate from the RL environment, that loads a Crazyflie tagged with the semantic class "drone". It points a camera at the drone from randomly chosen positions, and Replicator saves each photo together with the drone's bounding box. The script runs outside the pursuit env because data generation wants high-quality rendering while the RL env wants step speed, and mixing the two makes both harder to tune. The 20 trial frames it produces are checked by eye before 4.2 scales the run to 2500.

### Why synthetic images arrive pre-labelled

The renderer knows which object produced every pixel. Tagging the Crazyflie with the label `class: drone` marks it as the object that matters. A Replicator *annotator*, a reader attached to the camera's image, then reports the rectangle around that object's visible pixels for every frame, with no manual labelling. That leaves you three jobs: tag the right object, photograph it from varied positions, and (in 4.2) randomise everything else, so the network learns the drone's shape rather than the scenery behind it.

### Why this script starts Isaac Sim directly, not through Isaac Lab

Every other script in this tutorial starts Isaac Sim through Isaac Lab's `AppLauncher`. This one uses Isaac Sim's own `SimulationApp`, for two reasons.

`AppLauncher` starts Isaac Sim with one of Isaac Lab's app configuration files (`IsaacLab\apps\*.kit`). Every one of those files contains this line, which switches off Replicator's **orchestrator**, the part of Replicator that captures a photo on request and tells the writer to save it:

```
exts."omni.replicator.core".Orchestrator.enabled = false
```

Isaac Lab does this to speed up RL training, which never needs the orchestrator. Synthetic data generation does: the standard Replicator calls `rep.orchestrator.step()` and `rep.orchestrator.wait_until_complete()` wait for the orchestrator to report that a photo is done, and a disabled orchestrator never reports it, so the script waits forever. `SimulationApp` loads Isaac Sim's default configuration, where the orchestrator is on.

The second reason is portability. Written this way, the script follows the pattern of NVIDIA's Isaac Sim 5.1 Replicator tutorials (*Synthetic Data Generation → Getting Started Scripts*) line for line. Any Replicator example from NVIDIA's documentation can be pasted into it without translation, and anyone who knows those tutorials can read it.

The script uses nothing from Isaac Lab, so it runs in `env_drone` with plain `python` instead of `isaaclab.bat`.

### How the script is built

The script has four sections, written in Steps 1–3:

```
SECTION 0  start-up      start Isaac Sim, empty stage in metres, z up, capture only on request
SECTION 1  the scene     floor, two lights, the tagged Crazyflie
SECTION 2  the camera    a Tello-shaped camera, the image it renders, the writer that saves it,
                         and one annotator that prints a check to the console
SECTION 3  the loop      for each photo: move camera → rep.orchestrator.step() → print the check
```

Each call to `rep.orchestrator.step()` renders one photo and makes Replicator's `BasicWriter` save four files for it. The script never saves anything itself.

### Step 1 — Create the folders and the script's opening sections

<details>
<summary>Expand Step 1</summary>

> **Environment:** `env_drone` (the `mkdir` needs no environment; the script does)

This step writes Sections 0 and 1: starting Isaac Sim, then a floor, two lights, and the Crazyflie carrying its label. The label is the one line that makes labels possible: without it the box annotator returns nothing, and every frame is dropped in 4.3.

*Run from:* `C:\projects\drone_pursuit\drone_pursuit`
```bat
cd C:\projects\drone_pursuit\drone_pursuit
mkdir C:\projects\drone_pursuit\drone_pursuit\scripts\sdg C:\projects\drone_pursuit\drone_pursuit\data\raw
```

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py
# ── This is a NEW file. Everything below is sections 0 and 1; sections 2 and 3
# ──          are appended in Step 2 and Step 3, in this order, at the END.

"""Standalone SDG: labelled images of a Crazyflie for detector training."""
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--num_frames", type=int, default=200)
parser.add_argument("--out_dir", type=str, default=r"C:\projects\drone_pursuit\drone_pursuit\data\raw")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--headless", action="store_true")
args = parser.parse_args()

# ── SECTION 0 — start Isaac Sim ─────────────────────────────────────────────
from isaacsim import SimulationApp

simulation_app = SimulationApp(launch_config={"headless": args.headless})

# ---- everything below runs inside the sim app ----
import os
import random

import carb.settings
import omni.replicator.core as rep
import omni.usd
from isaacsim.core.utils.semantics import add_labels
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, Sdf, Usd, UsdGeom

omni.usd.get_context().new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageMetersPerUnit(stage, 1.0)        # 1 unit = 1 metre, as in Isaac Lab
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)  # z is "up", as in Isaac Lab
rep.orchestrator.set_capture_on_play(False)      # save only when step() is called
carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)   # DLSS Quality: NVIDIA's advice below 600x600
rng = random.Random(args.seed)

ASSETS = get_assets_root_path()
if ASSETS is None:
    raise RuntimeError("Isaac Sim asset root not found: check your internet connection")

RT_SUBFRAMES = 8      # renders per photo, so the image settles after the camera move
WARMUP_STEPS = 3      # photos taken before the writer is attached, so assets finish loading

# ── SECTION 1 — the scene ───────────────────────────────────────────────────
# a grid floor (the same file Isaac Lab's ground plane loads)
add_reference_to_stage(f"{ASSETS}/Isaac/Environments/Grid/default_environment.usd", "/World/ground")
grid_light = stage.GetPrimAtPath("/World/ground/SphereLight")
if grid_light.IsValid():
    UsdGeom.Imageable(grid_light).MakeInvisible()   # the floor file's own light would add to ours

# ambient fill — stands in for skylight bouncing around
dome = stage.DefinePrim("/World/Light", "DomeLight")
dome.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(2000.0)

# the sun — a single strong source coming from one direction
sun = stage.DefinePrim("/World/Sun", "DistantLight")
sun.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(3000.0)
sun.CreateAttribute("inputs:angle", Sdf.ValueTypeNames.Float).Set(0.53)

# the subject of every photo: a Crazyflie, 1.5 m above the floor, tagged with its class
DRONE_POS = (0.0, 0.0, 1.5)
drone = stage.DefinePrim("/World/Drone", "Xform")             # holder we position
UsdGeom.Xformable(drone).AddTranslateOp().Set(Gf.Vec3d(*DRONE_POS))
add_reference_to_stage(f"{ASSETS}/Isaac/Robots/Bitcraze/Crazyflie/cf2x.usd", "/World/Drone/cf2x")
add_labels(drone, labels=["drone"], instance_name="class")      # ← this is what produces the labels

# ── SECTION 2 (Step 2) GOES HERE — camera, writer and annotator ─────────────
# ── SECTION 3 (Step 3) GOES BELOW THAT — the capture loop ───────────────────
```

**Linux version:** replace the `--out_dir` line above with:
```python
# BEFORE: parser.add_argument("--out_dir", type=str, default=r"C:\projects\...\data\raw")
import os
parser.add_argument("--out_dir", type=str,
                    default=os.path.expanduser("~/projects/drone_pursuit/drone_pursuit/data/raw"))
```

**What the less obvious lines do:**

- **`from isaacsim import SimulationApp` comes before every other Omniverse import.** Modules such as `omni.replicator.core` and `pxr` only exist once Isaac Sim is running, so they are imported after `SimulationApp(...)`, never at the top of the file.
- **`SetStageMetersPerUnit(stage, 1.0)` and `SetStageUpAxis(...)`** make the empty stage use metres and a vertical z axis, as every Isaac Lab scene does. The Crazyflie file is stored in metres. On a stage left in another unit, Isaac Sim rescales it on load, and a 10 cm drone becomes several metres wide.
- **`set_capture_on_play(False)`.** By default, Replicator saves a photo on every rendered frame while the simulation plays. Turning that off means files are saved only when the script calls `rep.orchestrator.step()`, so 20 requested photos give exactly 20 saved photos.
- **The drone sits inside a holder, `/World/Drone`.** The Crazyflie file is loaded one level down, at `/World/Drone/cf2x`, and the script positions and labels the holder. The file's own top level already carries a position of its own, and adding a second one there would fail. The label on the holder applies to every part of the drone below it.
- **`add_labels(drone, labels=["drone"], instance_name="class")`** is Isaac Sim's labelling call. It attaches the label `drone` under the label type `class`, which is what the box annotator reports and what 4.3 filters on.
- **The floor stays bluish.** The grid file's own colour is blue-grey. That colour never reaches the training data: 4.2B replaces this floor with a randomly textured one.

Note the asset path. Isaac Sim 5.x moved the Crazyflie to `Robots/Bitcraze/Crazyflie/cf2x.usd`, while older tutorials say `Robots/Crazyflie/`. The rename is listed in the Isaac Lab release notes, and it is a concrete example of why 1.0 pinned a commit.

</details>

### Step 2 — Add the camera, the writer and the annotator

<details>
<summary>Expand Step 2</summary>

> **Environment:** none needed — you are editing a file.

This step creates four things:

- **The camera** that takes each photograph.
- **The render product**, the 640×480 image the camera exposes onto.
- **`BasicWriter`**, Replicator's standard writer. On every `rep.orchestrator.step()` it saves four files per photo: the colour image and three files describing the boxes.
- **One annotator**, `bounding_box_2d_tight`, attached to the same image. It is not needed to save anything; the script reads it after each photo only to print a one-line check to the console.

The camera settings are not free choices. A 12 mm focal length on a 20.955 mm-wide sensor gives a field of view of about 82°, and 640×480 gives a 4:3 image; together they match the Tello's lens. The reason is the same as in Chapter 3.1 Part E: a detector trained with a different field of view sees a differently sized drone at the same distance.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py`

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: append directly BELOW the add_labels(...) line from Step 1 ─────

# ▼▼▼ INSERT HERE! ▼▼▼
# ── SECTION 2 — camera, render product, writer and one annotator ────────────
# a plain USD camera: 12 mm lens on a 20.955 mm sensor ≈ 82° wide, like a Tello
CAM_PATH = "/World/Camera"
cam = UsdGeom.Camera.Define(stage, CAM_PATH)
cam.GetFocalLengthAttr().Set(12.0)
cam.GetHorizontalApertureAttr().Set(20.955)
cam.GetVerticalApertureAttr().Set(20.955 * 480 / 640)     # 4:3, like the real drone
cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 1000.0))
cam_pose_op = UsdGeom.Xformable(cam.GetPrim()).AddTransformOp()
target = Gf.Vec3d(*DRONE_POS)


def place_camera():
    """Put the camera at a random spot and turn it to face the drone."""
    eye = Gf.Vec3d(rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(0.5, 3.0))
    view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))   # z is "up"
    cam_pose_op.Set(view.GetInverse())


render_product = rep.create.render_product(CAM_PATH, (640, 480))

# BasicWriter saves rgb_XXXX.png + the three bounding_box_2d_tight_* files
os.makedirs(args.out_dir, exist_ok=True)
writer = rep.writers.get("BasicWriter")
writer.initialize(output_dir=args.out_dir, rgb=True, bounding_box_2d_tight=True)

# a separate box annotator, only to print a per-photo check to the console
bbox_annot = rep.annotators.get("bounding_box_2d_tight")
bbox_annot.attach(render_product)
# ▲▲▲ END OF INSERT ▲▲▲
```

**Moving the camera is ordinary Python, not a Replicator randomiser.** `place_camera()` picks a random spot between 0.5 m and 3 m high, within 3 m of the drone on each side, and turns the camera to face the drone. NVIDIA's Getting Started Scripts use the same approach, a plain function that edits the scene through the USD API before each capture, for changes that follow a custom rule.

**Tight versus loose boxes:** a *loose* box encloses the object's full extent, even where another object hides part of it. A *tight* box encloses only the pixels actually visible. The detector is trained on what it can see, so tight is the matching choice.

</details>

### Step 3 — Add the capture loop and generate 20 trial frames

<details>
<summary>Expand Step 3</summary>

> **Environment:** `env_drone`

This step adds the loop that takes the photos. It starts with three warm-up photos that are not saved, because the writer is attached only after them. They give the drone and floor files, which load from NVIDIA's servers, time to appear; they also avoid a known Windows issue in which the writer skips the first photo. After the warm-up, the script prints the drone's measured size once. Then, for each photo, it does three things in order:

1. Move the camera with `place_camera()`.
2. Call `rep.orchestrator.step(rt_subframes=8)`. Replicator renders the photo 8 times over so the image settles after the move, and `BasicWriter` saves its four files.
3. Read the box annotator and print how many boxes it found, and how many pixels wide and tall each one is.

At the end, `rep.orchestrator.wait_until_complete()` waits until every file has reached the disk before Isaac Sim closes.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py`

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: append at the very END of the file, below bbox_annot.attach(...)

# ▼▼▼ INSERT HERE! ▼▼▼
# ── SECTION 3 — the capture loop ────────────────────────────────────────────
print("warming up renderer...", flush=True)
for _ in range(WARMUP_STEPS):          # writer not attached yet: these photos are not saved
    place_camera()
    rep.orchestrator.step(rt_subframes=RT_SUBFRAMES)

# check: the drone loaded at its real size (about 0.1 m across)
size = (UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        .ComputeWorldBound(drone).ComputeAlignedRange().GetSize())
print(f"drone size: {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m", flush=True)

writer.attach(render_product)
print("capturing", flush=True)

for i in range(args.num_frames):
    place_camera()                                          # 1. new camera spot
    rep.orchestrator.step(rt_subframes=RT_SUBFRAMES)        # 2. render; the writer saves 4 files
    boxes = bbox_annot.get_data()["data"]                   # 3. read the boxes, print a check
    sizes = [f"{int(b['x_max'] - b['x_min'])}x{int(b['y_max'] - b['y_min'])}px" for b in boxes]
    print(f"frame {i + 1}/{args.num_frames}  boxes={len(boxes)}  {' '.join(sizes)}", flush=True)

# release resources, then wait until every file is on disk
writer.detach()
bbox_annot.detach()
render_product.destroy()
rep.orchestrator.wait_until_complete()
print("done", flush=True)
simulation_app.close()
# ▲▲▲ END OF INSERT — this is the end of the file ▲▲▲
```

Before every run, empty the output folder, so files from an earlier run can't mix with the new ones:

*Run from:* `any folder` — *the script lives in:* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\`
```bat
del /q C:\projects\drone_pursuit\drone_pursuit\data\raw\*
python C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py --num_frames 20 --headless
```

Use plain `python`, not `isaaclab.bat -p`. The script needs no Isaac Lab code, and plain `python` keeps Isaac Lab's configuration out of the run entirely.

**What you should see**, after a long block of start-up lines and warnings:

```
warming up renderer...
drone size: 0.13 x 0.13 x 0.03 m
capturing
frame 1/20  boxes=1  14x6px
frame 2/20  boxes=1  22x9px
...
frame 20/20  boxes=1  11x5px
done
```

Your exact numbers will differ. What matters:

- **`drone size`**: the first two numbers should be around a tenth of a metre. Numbers around 10 mean the drone was rescaled on load; see *Troubleshooting 2*.
- **`boxes=1`** on every line: the drone was found and labelled in every photo.
- **The pixel sizes**: mostly between about 8 and 40 pixels wide. The section *Why the drone is so small* in Step 4 explains why that is correct.
- **`done`**, then the script exits on its own. Isaac Sim can take up to a minute to shut down afterwards; if it doesn't, press `Ctrl+C`, because every file has already been saved.

These lines appear on every run and are harmless:

- `Skipping unsupported non-NVIDIA GPU` refers to a laptop's built-in graphics chip, which Isaac Sim ignores.
- Many `... has been deprecated in favor of ...` warnings come from older Isaac Sim modules that are still loaded for compatibility.
- `pxr.Semantics is deprecated` comes from Replicator's own start-up.
- `rendervar copy ... is counter-performant` means copying images is slightly slower than it could be.

**Linux version:**
```bash
conda activate env_drone
export OMNI_KIT_ACCEPT_EULA=YES
rm -f ~/projects/drone_pursuit/drone_pursuit/data/raw/*
python ~/projects/drone_pursuit/drone_pursuit/scripts/sdg/generate_drone_data.py --num_frames 20 --headless
```
On a Linux machine with no display attached, always pass `--headless`; without it Kit tries to open a window and fails. If the first run stalls at `vkCreateInstance failed`, install the Vulkan loader and ICD for your driver. This is the most common Linux-only failure, and it is a driver problem, not an Isaac Sim one.

</details>

### Step 4 — Inspect the frames and check the boxes by eye

<details>
<summary>Expand Step 4</summary>

> **Environment:** `env_drone`

*Folder to open:* `C:\projects\drone_pursuit\drone_pursuit\data\raw\`

`BasicWriter` saves four files per frame, so 20 frames give 80 files:

| File | What it holds |
|---|---|
| `rgb_0000.png` | The photo, clean with nothing drawn on it |
| `bounding_box_2d_tight_0000.npy` | The box, as four pixel numbers: `x_min, y_min, x_max, y_max`, plus a `semanticId` |
| `bounding_box_2d_tight_labels_0000.json` | Translates the `semanticId` into a class name, e.g. `{"0": {"class": "drone"}}` |
| `bounding_box_2d_tight_prim_paths_0000.json` | Which scene object each box belongs to (`/World/Drone`) |

Count them:
```bat
dir /b C:\projects\drone_pursuit\drone_pursuit\data\raw | find /c /v ""
```
It should print `80`.

**Why the boxes are not on the photos.** The detector learns from these photos, and in real flight the Tello's camera never sees rectangles. Photos with boxes drawn on them would teach it to look for red rectangles instead of drones. So the photo and the box are stored separately: the photo is the question, and the box is the answer sheet that goes with it.

**Why the drone is so small.** At a distance of *d* metres, the camera's 82° lens covers a strip about 1.74 × *d* metres wide, spread across 640 pixels. The Crazyflie is about 0.1 m across, so it appears roughly 37 ÷ *d* pixels wide: about 37 pixels at 1 m, 18 at 2 m, 12 at 3 m and 9 at 4 m. The camera lands between about 0.5 m and 4.4 m from the drone, so most photos show it 10–20 pixels wide. That is correct, not a fault. During the chase in Chapter 7, the flight code shrinks each 960×720 Tello frame to 640×480 before the detector sees it, so a real drone 3 m away also arrives about 12 pixels wide. The training images match the size the detector meets in flight.

To check that the boxes match the photos, draw each box onto a **copy** of its photo. Because the drone is so small, the script also saves an 8× enlarged copy of the area around it. The enlarged copy is cut from the clean photo and its box is drawn 3 pixels outside the drone, so the red line never covers the drone's pixels.

*File to CREATE:* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\preview_boxes.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\preview_boxes.py
# ── Draws each frame's saved box onto a COPY of its photo, for checking by eye,
# ──   plus an enlarged copy of the area around the drone.
# ──   The originals in data\raw are never changed.

import glob
import os

import numpy as np
from PIL import Image, ImageDraw

RAW = r"C:\projects\drone_pursuit\drone_pursuit\data\raw"
OUT = r"C:\projects\drone_pursuit\drone_pursuit\data\preview"
os.makedirs(OUT, exist_ok=True)

for png in sorted(glob.glob(os.path.join(RAW, "rgb_*.png"))):
    idx = os.path.basename(png)[4:8]                                  # "0000" from rgb_0000.png
    boxes = np.load(os.path.join(RAW, f"bounding_box_2d_tight_{idx}.npy"))

    img = Image.open(png).convert("RGB")
    draw = ImageDraw.Draw(img)
    for b in boxes:
        draw.rectangle([b["x_min"], b["y_min"], b["x_max"], b["y_max"]], outline=(255, 0, 0), width=2)

    img.save(os.path.join(OUT, f"preview_{idx}.png"))

    # enlarged copy, so a 12-pixel drone can be checked by eye
    if len(boxes):
        b = boxes[0]
        Z = 8                                                     # enlargement factor
        cx, cy = (b["x_min"] + b["x_max"]) / 2, (b["y_min"] + b["y_max"]) / 2
        half = max(b["x_max"] - b["x_min"], b["y_max"] - b["y_min"], 16)   # window at least 32x32 px
        x0, y0 = int(cx - half), int(cy - half)
        clean = Image.open(png).convert("RGB")                    # the photo WITHOUT the box drawn on it
        crop = clean.crop((x0, y0, x0 + 2 * int(half), y0 + 2 * int(half)))
        crop = crop.resize((crop.width * Z, crop.height * Z), Image.NEAREST)
        zd = ImageDraw.Draw(crop)
        zd.rectangle([(b["x_min"] - x0) * Z - 3, (b["y_min"] - y0) * Z - 3,       # 3 px outside the drone,
                      (b["x_max"] - x0 + 1) * Z + 2, (b["y_max"] - y0 + 1) * Z + 2],  # so it never covers it
                     outline=(255, 0, 0), width=1)
        crop.save(os.path.join(OUT, f"zoom_{idx}.png"))

    print(f"{idx}: {len(boxes)} box(es)  {[(int(b['x_min']), int(b['y_min']), int(b['x_max']), int(b['y_max'])) for b in boxes]}")

print(f"done — open {OUT}")
```

**Linux version:** replace the two folder lines with:
```python
RAW = os.path.expanduser("~/projects/drone_pursuit/drone_pursuit/data/raw")
OUT = os.path.expanduser("~/projects/drone_pursuit/drone_pursuit/data/preview")
```

*Run from:* `any folder`
```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\preview_boxes.py
```

Open `C:\projects\drone_pursuit\drone_pursuit\data\preview\`. It holds two images per frame:

- **`preview_00XX.png`**, the full photo with the box drawn on it. On a distant drone the 2-pixel red line covers most of the drone; that is expected.
- **`zoom_00XX.png`**, the area around the drone enlarged 8×. The drone appears as a blocky shape, because each block is one real pixel. The thin red line should enclose all of the drone's dark pixels, touching them on all four sides, with little empty space inside.

Then open one `..._labels_*.json` in Notepad and confirm it contains `"drone"`, and one `..._prim_paths_*.json` and confirm it contains `/World/Drone`.

The `data\preview` folder is for your eyes only. Nothing later reads it, and you can delete it once you're satisfied.

A labelling problem found here costs a few minutes. The same problem found in Chapter 5 looks like a detector whose mAP won't rise however long it trains, and it takes a full training run to notice.

</details>

### Troubleshooting 1 — Python package compatibility: NumPy 2 breaks Isaac Sim (`Unable to write from unknown dtype`)

<details>
<summary>Expand</summary>

> **Environment:** `env_drone`
> **Where this appears:** the first run of `generate_drone_data.py` (Step 3)

#### What you see

The script starts Isaac Sim, then stops at one of the Replicator lines (for example `rep.create.render_product(...)`, an annotator's `.attach(...)`, or `writer.attach(...)`) with:

```
TypeError: Unable to write from unknown dtype, kind=i, size=0
```

A long crash report follows, ending in `Windows fatal exception: access violation`. That crash is only Isaac Sim shutting down badly after the first error; ignore it. `data\raw` stays empty because the script stopped before any frame was captured.

#### Why it happens

Replicator hands values such as the image size (640 × 480) to Isaac Sim's compiled code as NumPy numbers. Isaac Sim 5.1 was built against **NumPy 1.x**. **NumPy 2.x** changed how it stores the description of a number type internally, so Isaac Sim's code reads that description from the wrong place, gets a size of 0, and rejects the value.

`env_drone` ends up with NumPy 2 because of subchapter 1.4. Its command `pip install djitellopy opencv-python` installs the newest OpenCV (5.x), and that version requires NumPy 2. Pip upgrades NumPy without asking, and `constraints.txt` doesn't stop it, because at that point it only protects `setuptools`.

The upgrade can also leave the environment holding two NumPy versions at once: pip's records list 1.26.x, but the files Python actually loads are 2.x. When that happens, `pip show numpy` reports the correct version while Isaac Sim still fails, which makes the problem hard to spot.

#### 1 — Check which NumPy Python really loads

```bat
python -c "import numpy; print(numpy.__version__, numpy.__file__)"
```

This command imports NumPy, so it reports the version that actually runs. `pip show numpy` only reads pip's records, which can be wrong here, so don't use it for this check.

- Prints `1.26.x` → NumPy is not the cause. Stop here and look for a different problem.
- Prints `2.x` → continue to 2.

If the path printed is **not** inside `...\envs\env_drone\Lib\site-packages`, a different folder is being searched first:

- Under `AppData\Roaming\Python\...`, run `conda env config vars set PYTHONNOUSERSITE=1`, then `conda deactivate` and `conda activate env_drone`, and repeat 1.
- Otherwise, run `echo %PYTHONPATH%`. If it prints a folder rather than the literal text `%PYTHONPATH%`, that folder is the source.

#### 2 — List every NumPy install record

```bat
dir /b C:\Users\<you>\miniconda3\envs\env_drone\Lib\site-packages | findstr /i numpy
```

Each `numpy-<version>.dist-info` folder is pip's record of one install. A healthy environment has exactly one. Seeing two, for example `numpy-1.26.4.dist-info` and `numpy-2.4.6.dist-info`, confirms the mixed state described above.

#### 3 — Remove NumPy completely

Run this command repeatedly. Each run removes one install record. Stop when pip prints `Skipping numpy as it is not installed`:

```bat
pip uninstall -y numpy
```

Then check that nothing is left:

```bat
dir /b C:\Users\<you>\miniconda3\envs\env_drone\Lib\site-packages | findstr /i numpy
```

The command should print nothing. If a `numpy` or `numpy.libs` folder remains, delete it:

```bat
rmdir /s /q C:\Users\<you>\miniconda3\envs\env_drone\Lib\site-packages\numpy
rmdir /s /q C:\Users\<you>\miniconda3\envs\env_drone\Lib\site-packages\numpy.libs
```

#### 4 — Reinstall NumPy 1.x with an OpenCV that accepts it

Both OpenCV packages are pinned below 4.12, because newer versions require NumPy 2 and would undo the fix:

```bat
pip install "numpy==1.26.4" "opencv-python<4.12" "opencv-python-headless<4.12"
```

Pip may then list dependency conflicts. One is expected and harmless: `isaacsim-kernel ... requires numpy==1.26.0, but you have numpy 1.26.4`. Versions 1.26.0 and 1.26.4 belong to the same release series, so their internal layout is identical; only the 1.x → 2.x change breaks Isaac Sim. Conflicts about `torchaudio`, `pin` or `scipy` existed before this fix. To confirm they belong to your tested setup, check that the same versions appear in your lock file:

```bat
findstr /i "numpy scipy torchaudio pin opencv" C:\projects\drone_pursuit\requirements-lock.txt
```

#### 5 — Stop it from happening again

Run this as a separate command, on its own line:

```bat
(echo numpy^<2)>> C:\projects\drone_pursuit\constraints.txt
```

This adds `numpy<2` to the constraints file, which pip reads on every install. Any later package that asks for NumPy 2 now fails with a visible error instead of silently upgrading NumPy. The `^` lets Windows' command prompt accept `<` as text instead of reading it as a command symbol.

Check the file:

```bat
type C:\projects\drone_pursuit\constraints.txt
```

It should contain exactly two lines, `setuptools<81` and `numpy<2`.

#### 6 — Verify and rerun

Run this exactly as written:

```bat
python -c "import numpy, cv2; print(numpy.__version__, cv2.__version__)"
```

Expected output: `1.26.4 4.11.0`. Then empty `data\raw` and rerun the trial:

```bat
del /q C:\projects\drone_pursuit\drone_pursuit\data\raw\*
python C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py --num_frames 20 --headless
```

#### Does this fix affect `env_isaaclab`?

No. `env_drone` was cloned from `env_isaaclab` in 1.0, so each environment has its own `site-packages` folder containing its own Isaac Sim and its own NumPy:

```
miniconda3\envs\env_isaaclab\Lib\site-packages\   ← isaacsim + numpy (copy 1)
miniconda3\envs\env_drone\Lib\site-packages\      ← isaacsim + numpy (copy 2)
```

Pip commands run while `env_drone` is active only change `env_drone`. To confirm, check `env_isaaclab`'s NumPy version before and after the fix; it should not change:

```bat
conda activate env_isaaclab
pip show numpy
conda activate env_drone
```

Moving the generator to a separate environment would not avoid the fix either. Replicator is part of Isaac Sim, so the script can only run in an environment that has Isaac Sim installed, and that environment needs NumPy 1.x.

</details>

### Troubleshooting 2 — the script never finishes, or the drone is missing or huge

<details>
<summary>Expand</summary>

> **Environment:** `env_drone`
> **Where this appears:** Step 3

#### The script never prints `capturing`, or never prints `done`

If the script stops printing after `warming up renderer...` and no files appear, `rep.orchestrator.step()` is waiting for an orchestrator that is switched off. That happens when Isaac Sim was started with Isaac Lab's configuration, in one of two ways:

- **It was run with `isaaclab.bat -p`**, or
- **the script was edited to use `AppLauncher`**, for example by copying the opening of another script in this tutorial.

You can see the setting that causes this in your own Isaac Lab installation:

```bat
cd C:\Users\[YOUR_USER]\IsaacLab
findstr /n "Orchestrator" apps\*.kit
```

Each of the four files it lists contains `Orchestrator.enabled = false`.

**Fix:**

1. Stop the run with `Ctrl+C`. Isaac Sim often ignores it, so check whether the process is still alive:

    ```bat
    tasklist /fi "imagename eq python.exe"
    ```

    If it lists anything and you have no other Python work open, stop it:

    ```bat
    taskkill /f /im python.exe
    ```

2. Empty the output folder:

    ```bat
    del /q C:\projects\drone_pursuit\drone_pursuit\data\raw\*
    ```

3. Make sure Section 0 starts Isaac Sim with `SimulationApp`, exactly as in Step 1, and run the script with plain `python` as in Step 3.

Do not fix this by editing Isaac Lab's `.kit` files. They configure every Isaac Lab run, including RL training, and a later Isaac Lab update would undo the edit without warning.

#### Other symptoms

| What you see | Cause | Fix |
|---|---|---|
| Stops at `warming up renderer...` and the console shows an error | Rendering itself failed, not Replicator | Read the last 30 lines of the log file named in the `Logging to file:` line |
| `RuntimeError: Isaac Sim asset root not found` | The drone and floor files load from NVIDIA's servers, which could not be reached | Check the internet connection and rerun |
| `drone size` shows numbers around 10, and the photos show no drone | The stage was not in metres, so the drone was rescaled about 100× on load | Check the two `SetStage...` lines in Section 0 |
| A frame prints a box of about `640x480px` | The camera is inside an oversized drone (same cause as the row above) | Same fix as the row above |
| Many frames print `boxes=0` | The drone was out of view, or the `add_labels` line is missing | Check the `add_labels` line in Step 1; a rare `boxes=0` is fine |
| 76 files instead of 80 | The writer skipped the first photo (a known Windows issue) | Raise `WARMUP_STEPS` from `3` to `5` |
| Photos look smeared, or drones show ghost edges | The image had not settled after the camera moved | Raise `RT_SUBFRAMES` from `8` to `16` |
| In `zoom_*.png` the box sits beside the drone | The box was read before the image settled | Raise `RT_SUBFRAMES` from `8` to `16` |
| Terminal sits after `done` | Isaac Sim is slow to shut down | Wait a minute or press `Ctrl+C`; the files are already saved |

</details>

> ✅ **Checkpoint 4.1** — The run prints `drone size` with values around 0.1 m, prints `boxes=1` on every frame, reaches `done` and exits on its own. `data\raw` holds 80 files (4 per frame). In every `data\preview\zoom_*.png` the red line encloses the drone's pixels. The labels JSON contains the `drone` class, and the prim-paths JSON contains `/World/Drone`.

</details>

## 4.2 Randomise Lighting, Camera, Drone Pose and Distractors (≤1.5h)

<details>
<summary>Expand 4.2</summary>

> **What this subchapter does:** twenty photographs of one drone in one grey world would train a detector that only works in that grey world. This subchapter varies camera distance and elevation, both light sources, the drone's orientation, and a set of distractor shapes. 4.2B then extends it to the floor, sky, surrounding scenery, and the drone's model and colour, so the only thing all frames share is that each contains a drone. The production batch of 2500 frames runs at the end of 4.2B (*4.2 Step 3*), and 4.3 converts it for 5.1's training.

> **How the randomisation works in this tutorial.** NVIDIA documents two official ways to change a scene between photos in Isaac Sim 5.1. One is Replicator's *graph randomisers*: a `with rep.trigger...:` block whose changes Replicator replays each time the trigger fires. The other is NVIDIA's *Randomization Snippets* (Isaac Sim docs → *Synthetic Data Generation → Randomization Snippets*): plain Python functions that change the scene's USD attributes directly, before each `rep.orchestrator.step()`. NVIDIA presents the second for cases the graph randomisers don't cover well.
>
> This tutorial uses the second way, and copies two helper functions from those snippets (`set_transform_attributes` and an OmniPBR material helper). Two reasons. First, several changes follow custom rules, such as keeping the camera between 0.5 m and 6 m from the drone, which a graph randomiser cannot express. Second, on Isaac Sim 5.1 Replicator's shortcut for dome-light brightness fails with `Type mismatch for .../DomeLight.intensity: expected 'int'`, while setting the light's USD attribute `inputs:intensity` directly works.
>
> The capture loop from 4.1 calls `randomise_scene()` once per photo, just before it moves the camera:
> The script starts Isaac Sim with SimulationApp, as in 4.1, so Replicator's orchestrator is available
> 
> ```
> for each photo:   randomise_scene()  →  place_camera()  →  rep.orchestrator.step()  (render + BasicWriter saves)
>                   └ lights, distractors, drone (4.2) + sky, floor, scenery, drone model (4.2B)
> ```

-> Why train with random objects and unrealistic backgrounds and colors? 
> If we only train the model with images of a drone against trees, walls or roads, it will learn that any compact object in front of trees, walls or roads is a drone. It will take this shortcut (are there trees on the background, hence it's a drone) instead of learning the drone shape. By training the model with a wide variety of backgrounds (even unrealistic ones) and on images of drones together with other compact objects (cubes, spheres, cones) it will learn what a drone looks like, instead of using the shortcut to assume that any compact object against a forest or road background is a drone. Cubes, spheres, cones, work as negative examples, forcing the model to focus on the drone instead of  just any compact object. Also, using training images of drones in unrealistic colors (pink, orange) forces the model to learn the drone shape. Otherwise, it could take the color shortcut and assume that any gray compact object is a drone. The rule is: Randomise what the model should ignore, add objects it must reject; the object of interest's shape is what's left and that's what the model will detect.

### Step 1 — Decide what to randomise, and what each dial buys at demo time

<details>
<summary>Expand Step 1</summary>

> **Environment:** none needed — this step is explanation only.

Each row below is one dial: something that changes between frames, how far it changes, and the demo-time situation it prepares the detector for. The dials fall into three groups. The first group, added in this subchapter's Step 2, controls **how the drone is seen**. The second group, added in 4.2B, controls **what surrounds it**. The third group, also in 4.2B, controls **what the drone itself looks like**. The detector learns only what stays true across all of them: a drone is present, whatever its shape, colour, lighting or backdrop.


**Group 1 — how the drone is seen (this subchapter, Step 2)**

| Randomise | Range | Because at demo time… |
|---|---|---|
| Camera distance | 0.5–6 m from drone, every distance about equally often | the attacker's apparent size changes continuously as the chase closes |
| Camera elevation | below AND above the drone | a defender below the attacker sees it against **sky**; above it, against **ground**. The two backgrounds differ completely in brightness and texture. |
| Dome light intensity/colour | 500–6000, warm↔cool | arena and room lighting are not fixed across sessions |
| **Sun direction and intensity** | full azimuth, 10–80° elevation, wide intensity range | outdoors, one strong directional source produces harsh shadows, silhouettes and blown highlights that a dome light never creates |
| Drone tilt and heading | full heading, ±20° tilt | a banking drone presents a different silhouette from a level one |
| Distractor objects | 3–8 shapes, random colour and scale, within 5 m | teaches "this is NOT a drone"; without negative examples, any small dark object becomes a detection |

**Group 2 — what surrounds the drone (4.2B, Steps 3–4 and 6)**

| Randomise | Range | Because at demo time… |
|---|---|---|
| Floor | 6+ ground pictures plus your own, any rotation; hidden 1 frame in 5 | the ground under a real flight is grass, asphalt, concrete or a gym floor, never a grey grid |
| Sky | 12 sky photographs (outdoor and indoor) plus your own, any facing | behind the attacker there are clouds, a horizon of trees and roofs, or the walls of a room, not an evenly coloured void |
| Walls | 8 textured walls, 12–25 m away, each hidden ~40% of frames | walls and fences are the most common thing directly behind a low-flying drone |
| Trees and props | up to 8 models, 2–12 m tall, 15–40 m away, each hidden ~30% of frames | foliage breaks up the outline of a small dark object |
| Buildings | 12 textured blocks, 22–70 m away, each hidden ~40% of frames | window frames and roof edges produce straight dark lines that resemble propeller arms |

**Group 3 — what the drone itself looks like (4.2B, Steps 5–6)**

| Randomise | Range | Because at demo time… |
|---|---|---|
| Drone model | Crazyflie, other quadcopters, your own models (a Tello if you add one); exactly one per frame | a detector that has seen only one airframe learns that airframe's exact outline and misses any other |
| Paint | half the frames original paint, half random colours per part | real drones mix colours: a white Tello body, black arms, orange propeller guards |
| Size | largest side 8–35 cm | combined with camera distance, the detector meets both a small drone nearby and a larger one further away |

**Why the surroundings stay behind the drone.** Every Group 2 object is placed at least 6 m (the camera's limit) plus half its own width away from the drone. It can therefore never stand between the camera and the drone. The distractors are the only exception, on purpose: partial occlusion is a real demo-time case.

**Why the scenes are allowed to look unrealistic.** Some frames will show an indoor room photograph behind an outdoor tree, or a drone with a green body and pink propellers. Realism is not the goal. The goal is that nothing except "a drone is here" stays the same across 2500 frames, which forces the detector to learn exactly that.

**What this does not change.** The detector still has **one class**, `"drone"`, so 4.3's converter, 5.1's `drone.yaml` and the ONNX output shape in 5.2 all stay as they are. Detecting other drone types does not mean the policy chases them equally well. As 0.4 explains, reading #3 ("share of view") means *small = far* only for an attacker about the Tello's size.

### Why the sun needs its own light, separate from the dome

A **dome light** illuminates evenly from every direction at once — the look of an overcast sky or an evenly lit room. With 4.2B's sky photographs on it, the dome also carries each photo's own brightness pattern. It still cannot cast one sharp shadow. A **distant light** is a single source infinitely far away with parallel rays, which is what the sun is. It produces three things a dome light cannot:

- **A lit side and a dark side.** With the sun behind the attacker, the drone becomes a near-black silhouette against bright sky. This is the hardest case the detector will face outdoors, and without a directional light it never sees one.
- **Cast shadows**, which give the detector a drone-shaped dark region it must learn *not* to box. With 4.2B's buildings and trees, those objects also cast large shadows across the floor.
- **Blown-out highlights**, where bright sky saturates the sensor and detail disappears.

**What rendering still does not reproduce** is lens flare — the streaks and rings from light scattering inside a real lens, which a Tello camera produces heavily when pointed near the sun. If the detector fails specifically when flying toward the sun, this is the cause, and Chapter 7.4's retraining on real footage is the fix. Flying with the sun behind you avoids it entirely.

</details>


### Step 2 — Add the randomisers and call them once per photo

<details>
<summary>Expand Step 2</summary>

> **Environment:** none needed for Parts A–E — you are editing files. Part F runs the script in `env_drone`.

This step makes five edits to the 4.1 files, then runs a 20-frame test:

| Part | What it adds | Where |
|---|---|---|
| A | three more imports | top of `generate_drone_data.py` |
| B | **Section 2B**: two helper functions from NVIDIA's Randomization Snippets, 8 distractor shapes, and one function per dial | between Section 2 and Section 3 |
| C | a wider camera range, 0.5–6 m from the drone, with every distance about equally likely | `place_camera()` in Section 2 |
| D | one call to `randomise_scene()` per photo, and a console line that tells the drone apart from the distractors | Section 3, replaced whole |
| E | a preview that draws drones and distractors in different colours, and zooms on the drone | `preview_boxes.py`, replaced whole |
| F | a 20-frame test run and its checks | — |

**Part A — imports.**

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py`

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: the imports below "everything below runs inside the sim app" ──

# BEFORE:
# import os
# import random
#
# import carb.settings
# import omni.replicator.core as rep
# import omni.usd
# ...
# from pxr import Gf, Sdf, Usd, UsdGeom
# AFTER:
import math                                  # ← NEW: used to aim the camera in a random direction
import os
import random

import carb.settings
import omni.kit.commands                     # ← NEW: used to create materials
import omni.replicator.core as rep
import omni.usd
# ... (the three isaacsim imports stay as they are)
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade   # ← EDITED: UsdShade added
```

**Part B — Section 2B.** Paste it directly below `bbox_annot.attach(render_product)`, the last line of Section 2, and above the `# ── SECTION 3` line.

The section has three layers. Two **helpers** come from NVIDIA's Randomization Snippets: `set_transform_attributes` places, turns or resizes any object, and `create_omnipbr_material` creates a paint whose colour can be changed. Then the **scene additions**: a colour setting on each light and 8 distractor shapes. Last, one **randomiser function per dial** from the Step 1 table, and `randomise_scene()`, which calls them all.

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: directly BELOW bbox_annot.attach(render_product) (end of Section 2)
# ──          and ABOVE "# ── SECTION 3"                                     ─

# ▼▼▼ INSERT HERE! ▼▼▼
# ── SECTION 2B — randomisers: change the scene before every photo (4.2) ──────
# Written in the style of NVIDIA's Isaac Sim 5.1 "Randomization Snippets":
# plain USD attribute edits, made just before each rep.orchestrator.step().
rand = random.Random(args.seed + 1)   # the dice for every scene change


def set_transform_attributes(prim, location=None, rotation=None, scale=None):
    """NVIDIA's helper (Randomization Snippets): add a transform op if missing, then set it.
    location in metres, rotation in degrees about x, then y, then z."""
    if location is not None:
        if not prim.HasAttribute("xformOp:translate"):
            UsdGeom.Xformable(prim).AddTranslateOp()
        prim.GetAttribute("xformOp:translate").Set(location)
    if rotation is not None:
        if not prim.HasAttribute("xformOp:rotateXYZ"):
            UsdGeom.Xformable(prim).AddRotateXYZOp()
        prim.GetAttribute("xformOp:rotateXYZ").Set(rotation)
    if scale is not None:
        if not prim.HasAttribute("xformOp:scale"):
            UsdGeom.Xformable(prim).AddScaleOp()
        prim.GetAttribute("xformOp:scale").Set(scale)


def create_omnipbr_material(mtl_path):
    """NVIDIA's helper (Randomization Snippets), shortened to the one input used here:
    an OmniPBR material whose base colour can be changed."""
    omni.kit.commands.execute("CreateMdlMaterialPrim", mtl_url="OmniPBR.mdl", mtl_name="OmniPBR", mtl_path=mtl_path)
    material_prim = stage.GetPrimAtPath(mtl_path)
    shader = UsdShade.Shader(omni.usd.get_shader_from_material(material_prim, get_prim=True))
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f)
    return UsdShade.Material(material_prim), shader


def random_color():
    return Gf.Vec3f(rand.random(), rand.random(), rand.random())


# a colour setting on both lights (their intensity settings already exist from Section 1)
dome.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
sun.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))

# distractors: 4 cubes + 4 spheres, 1 m across before scaling, each with its own paint,
# tagged "distractor" so 4.3 can drop their boxes
DISTRACTORS = []                       # (prim, shader)
for i in range(8):
    if i % 2 == 0:
        shape = UsdGeom.Cube.Define(stage, f"/World/Distractors/Cube_{i:02d}")
        shape.CreateSizeAttr(1.0)                                   # USD's default cube is 2 m
    else:
        shape = UsdGeom.Sphere.Define(stage, f"/World/Distractors/Sphere_{i:02d}")
        shape.CreateRadiusAttr(0.5)                                 # USD's default sphere is 2 m across
    shape.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])   # the size the renderer assumes
    prim = shape.GetPrim()
    add_labels(prim, labels=["distractor"], instance_name="class")
    material, shader = create_omnipbr_material(f"/World/Looks/Distractor_{i:02d}")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)
    UsdGeom.Imageable(prim).MakeInvisible()                         # hidden until a randomiser shows it
    DISTRACTORS.append((prim, shader))


def randomise_lights():
    # ambient fill: brightness and a warm-to-cool tint
    dome.GetAttribute("inputs:intensity").Set(rand.uniform(500, 6000))
    dome.GetAttribute("inputs:color").Set(
        Gf.Vec3f(rand.uniform(0.7, 1.0), rand.uniform(0.7, 1.0), rand.uniform(0.6, 1.0)))
    # the sun: 10–80° elevation, any compass direction, golden to neutral, dim to blinding
    set_transform_attributes(sun, rotation=Gf.Vec3f(rand.uniform(-80, -10), 0.0, rand.uniform(0, 360)))
    sun.GetAttribute("inputs:intensity").Set(rand.uniform(1000, 12000))
    sun.GetAttribute("inputs:color").Set(Gf.Vec3f(1.0, rand.uniform(0.85, 1.0), rand.uniform(0.7, 1.0)))


def randomise_distractors():
    # show 3–8 of the 8 shapes; each shown one gets a new place, angle, size and colour
    shown = set(rand.sample(range(len(DISTRACTORS)), rand.randint(3, len(DISTRACTORS))))
    for i, (prim, shader) in enumerate(DISTRACTORS):
        if i not in shown:
            UsdGeom.Imageable(prim).MakeInvisible()
            continue
        s = rand.uniform(0.05, 0.4)                                 # 5–40 cm across
        set_transform_attributes(
            prim,
            location=Gf.Vec3d(rand.uniform(-5, 5), rand.uniform(-5, 5), rand.uniform(0.0, 3.5)),
            rotation=Gf.Vec3f(rand.uniform(0, 360), rand.uniform(0, 360), rand.uniform(0, 360)),
            scale=Gf.Vec3f(s, s, s),
        )
        shader.GetInput("diffuse_color_constant").Set(random_color())
        UsdGeom.Imageable(prim).MakeVisible()


def randomise_drone():
    # a banking drone looks different from a level one: ±20° tilt, any heading (4.2B replaces this)
    set_transform_attributes(
        drone, rotation=Gf.Vec3f(rand.uniform(-20, 20), rand.uniform(-20, 20), rand.uniform(0, 360)))


def randomise_scene():
    """Called once per photo, just before the camera moves."""
    randomise_lights()
    randomise_distractors()
    randomise_drone()
# ▲▲▲ END OF INSERT ▲▲▲
```

**Part C — widen the camera range, with every distance about equally likely.** Replace the whole `place_camera()` function in Section 2.

*Why the camera picks its distance first.* The simplest way to place a camera within 6 m is to pick random spots in a 12 m × 12 m box and keep those 0.5–6 m from the drone. But there is far more space far from the drone than near it: the shell between 4 m and 6 m holds about twice the volume of everything inside 4 m. Picked that way, most photos are taken from far away, where a 10 cm drone covers only a few pixels. A drone narrower than about 8 pixels teaches the detector little, and mostly teaches it that any small dark blob is a drone, which causes false detections in flight. Drawing the distance first, then a direction, spreads photos evenly across distances instead:

| Share of photos | Spots in a box (simple way) | Distance first (this function) |
|---|---|---|
| 0.5–2 m from the drone | 7% | 41% |
| 2–4 m | 35% | 37% |
| 4–6 m | 58% | 22% |
| Crazyflie (10 cm) narrower than 8 px | 43% | 14% |
| Same, with 4.2B's 8–35 cm drone models | 7% | 2% |

Near distances come out slightly more often than far ones, because far spots more often land outside the allowed height (below 0.2 m or above 4 m) and are drawn again. Far views stay well represented, and the detector still meets every distance from 0.5 m to 6 m.

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: REPLACE place_camera() in Section 2 ────────────────────────────

# BEFORE (4.1):
# def place_camera():
#     eye = Gf.Vec3d(rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(0.5, 3.0))
#     ...
# AFTER:
def place_camera():
    """Put the camera 0.5–6 m from the drone, below or above it, turned to face it.
    The distance is drawn first, so near and far views appear about equally often."""
    while True:
        dist = rng.uniform(0.5, 6.0)                        # 1. how far: any distance, equally likely
        up = rng.uniform(-1.0, 1.0)                         # 2. which direction: up = vertical share,
        turn = rng.uniform(0.0, 2.0 * math.pi)              #    turn = compass angle
        flat = math.sqrt(1.0 - up * up)
        eye = target + Gf.Vec3d(dist * flat * math.cos(turn), dist * flat * math.sin(turn), dist * up)
        if 0.2 <= eye[2] <= 4.0:                            # 3. keep the camera 0.2–4 m above the floor
            break
    view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))   # z is "up"
    cam_pose_op.Set(view.GetInverse())
```

How the direction is drawn: `up` is how far the direction points up (+1) or down (−1), and `turn` is its compass angle. Drawing `up` evenly between −1 and +1 makes every direction around the drone equally likely, so the camera ends up below the drone as often as above it, before the height limits apply.

**Part D — call the randomisers once per photo.** Replace everything from `# ── SECTION 3` to the end of the file with:

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: REPLACE Section 3, from "# ── SECTION 3" to the end of the file

# ── SECTION 3 — the capture loop ────────────────────────────────────────────
def drone_and_distractor_boxes():
    """Split the boxes in the photo just captured into drone boxes and the rest."""
    out = bbox_annot.get_data()
    drone_ids = {int(k) for k, v in out["info"]["idToLabels"].items() if "drone" in str(v)}
    drone_boxes = [b for b in out["data"] if int(b["semanticId"]) in drone_ids]
    return drone_boxes, len(out["data"]) - len(drone_boxes)


print("warming up renderer...", flush=True)
for _ in range(WARMUP_STEPS):          # writer not attached yet: these photos are not saved
    randomise_scene()                  # ← NEW: also lets the distractor paints finish loading
    place_camera()
    rep.orchestrator.step(rt_subframes=RT_SUBFRAMES)

# check: the drone loaded at its real size (about 0.1 m across)
size = (UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        .ComputeWorldBound(drone).ComputeAlignedRange().GetSize())
print(f"drone size: {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m", flush=True)

writer.attach(render_product)
print("capturing", flush=True)

for i in range(args.num_frames):
    randomise_scene()                                       # 1. NEW: lights, distractors, drone pose
    place_camera()                                          # 2. new camera spot
    rep.orchestrator.step(rt_subframes=RT_SUBFRAMES)        # 3. render; the writer saves 4 files
    drone_boxes, n_other = drone_and_distractor_boxes()     # 4. print a check
    sizes = " ".join(f"{int(b['x_max'] - b['x_min'])}x{int(b['y_max'] - b['y_min'])}px" for b in drone_boxes)
    print(f"frame {i + 1}/{args.num_frames}  drone={len(drone_boxes)} {sizes}  distractors={n_other}", flush=True)

# release resources, then wait until every file is on disk
writer.detach()
bbox_annot.detach()
render_product.destroy()
rep.orchestrator.wait_until_complete()
print("done", flush=True)
simulation_app.close()
```

**Part E — tell drones and distractors apart in the preview.** 4.1's `preview_boxes.py` draws every box in red and zooms on the first box in the file. With distractors in the photo, the first box is often a distractor. Replace the whole file with this version, which reads each frame's labels file, draws drone boxes in **red** and distractor boxes in **yellow**, and zooms on the drone:

*File to edit (replace all of it):* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\preview_boxes.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\preview_boxes.py
# ── Draws each frame's saved boxes onto a COPY of its photo (drone red,
# ──   distractors yellow), plus an enlarged copy of the area around the drone.
# ──   The originals in data\raw are never changed.

import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw

RAW = r"C:\projects\drone_pursuit\drone_pursuit\data\raw"
OUT = r"C:\projects\drone_pursuit\drone_pursuit\data\preview"
os.makedirs(OUT, exist_ok=True)

for png in sorted(glob.glob(os.path.join(RAW, "rgb_*.png"))):
    idx = os.path.basename(png)[4:8]                                  # "0000" from rgb_0000.png
    boxes = np.load(os.path.join(RAW, f"bounding_box_2d_tight_{idx}.npy"))
    with open(os.path.join(RAW, f"bounding_box_2d_tight_labels_{idx}.json")) as f:
        labels = json.load(f)
    drone_ids = {int(k) for k, v in labels.items() if "drone" in str(v)}
    drone_boxes = [b for b in boxes if int(b["semanticId"]) in drone_ids]

    img = Image.open(png).convert("RGB")
    draw = ImageDraw.Draw(img)
    for b in boxes:
        colour = (255, 0, 0) if int(b["semanticId"]) in drone_ids else (255, 220, 0)
        draw.rectangle([b["x_min"], b["y_min"], b["x_max"], b["y_max"]], outline=colour, width=2)
    img.save(os.path.join(OUT, f"preview_{idx}.png"))

    # enlarged copy of the drone, so a 10-pixel drone can be checked by eye
    if drone_boxes:
        b = drone_boxes[0]
        Z = 8                                                     # enlargement factor
        cx, cy = (b["x_min"] + b["x_max"]) / 2, (b["y_min"] + b["y_max"]) / 2
        half = max(b["x_max"] - b["x_min"], b["y_max"] - b["y_min"], 16)   # window at least 32x32 px
        x0, y0 = int(cx - half), int(cy - half)
        clean = Image.open(png).convert("RGB")                    # the photo WITHOUT boxes drawn on it
        crop = clean.crop((x0, y0, x0 + 2 * int(half), y0 + 2 * int(half)))
        crop = crop.resize((crop.width * Z, crop.height * Z), Image.NEAREST)
        zd = ImageDraw.Draw(crop)
        zd.rectangle([(b["x_min"] - x0) * Z - 3, (b["y_min"] - y0) * Z - 3,       # 3 px outside the drone,
                      (b["x_max"] - x0 + 1) * Z + 2, (b["y_max"] - y0 + 1) * Z + 2],  # so it never covers it
                     outline=(255, 0, 0), width=1)
        crop.save(os.path.join(OUT, f"zoom_{idx}.png"))

    print(f"{idx}: drone={len(drone_boxes)}  distractors={len(boxes) - len(drone_boxes)}")

print(f"done — open {OUT}")
```

**Linux version:** replace the two folder lines with:
```python
RAW = os.path.expanduser("~/projects/drone_pursuit/drone_pursuit/data/raw")
OUT = os.path.expanduser("~/projects/drone_pursuit/drone_pursuit/data/preview")
```

**What each piece does, in plain terms:**

- **`set_transform_attributes` adds a setting the first time, then only changes it.** The first call on an object adds a rotation (or position, or size) setting to it; every later call overwrites that same setting. Nothing accumulates between photos. The drone keeps the position it got in 4.1 and gains only a rotation setting.
- **The camera's distance is drawn first** (Part C), so near and far views appear in similar numbers. The 6 m limit matters in 4.2B, where all scenery is placed beyond it.
- **The distractors carry their own class, `"distractor"`.** The box annotator therefore reports them too, which is why the console prints a separate `distractors=` count. 4.3's converter keeps only `"drone"` boxes. The distractors exist only as visual noise in the image, never as a class the detector is taught.
- **Hidden distractors produce no boxes.** A shape hidden with `MakeInvisible()` is not rendered, so it has no visible pixels and no box.
- **The sun's angles.** The rotation range sweeps it through every compass direction, from low sun (long shadows, frequent backlighting) to nearly overhead. The colour range spans golden low sun through neutral midday. **The intensity ceiling of 12000 is deliberately high**, so that a meaningful share of frames are genuinely difficult: overexposed, with the drone reduced to a dark shape. Those are the frames that teach the detector to survive the conditions Chapter 7 flies in.
- **Each distractor has its own material.** A material is the paint on a surface. Giving each shape its own lets each one take a different random colour on every photo.
- **Two dice, two seeds.** `rng` (seed `--seed`) moves the camera; `rand` (seed `--seed` + 1) changes the scene. Running the script twice with the same `--seed` produces the same photos.

**Part F — run a 20-frame test.**

> **Environment:** `env_drone`

*Run from:* `any folder`
```bat
del /q C:\projects\drone_pursuit\drone_pursuit\data\raw\*
del /q C:\projects\drone_pursuit\drone_pursuit\data\preview\*
python C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py --num_frames 20 --headless
python C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\preview_boxes.py
```

**What you should see** from the generator, after the start-up lines:

```
warming up renderer...
drone size: 0.14 x 0.14 x 0.05 m
capturing
frame 1/20  drone=1 24x11px  distractors=4
frame 2/20  drone=1 61x27px  distractors=0
...
frame 20/20  drone=1 9x5px  distractors=6
done
```

Your exact numbers will differ. The checks:

1. **No red `[Error]` lines** between `capturing` and `done`, and the run exits on its own.
2. **`drone=1` on almost every line.** A distractor occasionally hides the drone completely, which gives `drone=0`; one or two in 20 is fine.
3. **The drone sizes vary widely**, from under 10 pixels to well over 50, with no single size dominating.
4. **`distractors=` varies** between 0 and 8. It is often lower than the number of shapes shown, because some are outside the camera's view.
5. **80 files** in `data\raw`:
    ```bat
    dir /b C:\projects\drone_pursuit\drone_pursuit\data\raw | find /c /v ""
    ```
6. **In `data\preview`:** every `zoom_*.png` shows the drone inside a thin red line. In the `preview_*.png` images, distractor boxes are yellow, the shapes have different colours from photo to photo, and the overall brightness and shadow direction change between photos.
> At this point it is possible that the Replicator has created images where the drone is so small or far that is nearly invisible. Even then, because the simulator has the exact that about the drone's position, it will draw a bounding box anyways, around its reported position. In these cases, all you'll see is a thin and tiny red bounding box with no drone inside. Step 4.3 drops these cases where the bounding box is too small for training. 

</details>

> **Next:** complete 4.2B, which adds the floor, sky, scenery and drone-model randomisers to the same script. The production batch (*4.2 Step 3*) and Checkpoint 4.2 are at the end of 4.2B.

</details>

---

## 4.2B Randomise the Background and Drone (≤1.5h)

<details>
<summary>Expand 4.2B</summary>

> **What this subchapter does:** 4.2 varies the light, the camera and the drone, but every frame is still taken in the same place: a grey grid floor under an empty, evenly coloured sky. This subchapter replaces that place with one that changes every frame — a textured floor, a real sky photograph, and trees, buildings and walls standing behind the drone — and it swaps the drone itself between several models and colours. It edits the same `generate_drone_data.py` from 4.1 and 4.2, so **do it after 4.2 Step 2 and before 4.2 Step 3's production run**, which closes this subchapter.

**Why the background matters to the detector.** YOLO (the detector network trained in 5.1) learns whatever visual rule best separates "inside a drone box" from "everything else" in the training images. If "everything else" is always a grey grid or a plain sky, the cheapest rule it can learn is "a small dark shape on a plain surface is a drone". At demo time in Chapter 7 that rule fires on a window corner, a ceiling lamp or a tree branch (false detections), and fails when the attacker passes in front of a bookshelf or a hedge (missed detections). Chapter 5.2 is where you would first notice this, as a detector that scores well on its own validation images and poorly on arena frames.

---

### Step 1 — Understand the five background layers and where each one sits

<details>
<summary>Expand Step 1</summary>

> **Environment:** none needed — this step is explanation only.

Every frame is assembled from layers, ordered from the camera outwards. Everything new in this subchapter sits **behind** the drone, never between the camera and the drone, so it can never hide the drone and never removes a label.

```
WHAT THE CAMERA SEES, NEAR TO FAR

camera ─▶ distractors ─▶ DRONE* ─▶ walls ─▶ trees & props ─▶ buildings ─▶ sky photo
          (4.2, 0–5 m)   (0 m)    12–25 m     15–40 m         22–70 m     infinitely far
                        └────────────── textured floor underneath, 200 m × 200 m ──────────────┘

* one of several drone models, in its original paint or random colours (Step 5)
```

```
TOP VIEW — why the new objects can never block the drone

 ┌─────────────────────────────────────────────────┐
 │ buildings: 22–70 m from the drone               │
 │   ┌─────────────────────────────────────────┐   │
 │   │ trees & props: 15–40 m                  │   │
 │   │   ┌─────────────────────────────────┐   │   │
 │   │   │ walls: 12–25 m                  │   │   │
 │   │   │   ┌─────────────────────────┐   │   │   │
 │   │   │   │ CAPTURE AREA            │   │   │   │
 │   │   │   │ camera stays within ±6 m│   │   │   │
 │   │   │   │         ✈ drone         │   │   │   │
 │   │   │   └─────────────────────────┘   │   │   │
 │   │   └─────────────────────────────────┘   │   │
 │   └─────────────────────────────────────────┘   │
 └─────────────────────────────────────────────────┘
```

The camera (4.2) is always within 6 m of the drone, so the straight line from camera to drone stays inside that ±6 m box. Each object type starts at **6 m + half its largest width**: a 12 m wall is at least 12 m out, a 20 m × 20 m building at least 22 m out. That arithmetic is what guarantees no background object ever crosses the camera-to-drone line.

| Layer | What varies every frame | Because at demo time… |
|---|---|---|
| **Floor** | its picture (gravel, planks, stone, your own grass/asphalt), its rotation; hidden 1 frame in 5 | a defender above the attacker sees it against whatever the ground happens to be |
| **Sky** | which sky photograph, which way it faces | outdoors the sky has clouds and a horizon of trees and roofs; indoors the "sky" is the room itself |
| **Walls** | position, heading, surface picture; each hidden ~40% of frames | walls, fences and hoardings are the most common thing directly behind a low-flying drone |
| **Trees & props** | position, heading, size (2–12 m); each hidden ~30% of frames | foliage breaks up the outline of a small dark object, which is exactly the case the detector must survive |
| **Buildings** | position, heading, surface picture; each hidden ~40% of frames | windows, roof edges and gutters produce straight dark lines that a lazy detector confuses with propeller arms |
| **The drone itself** | which model (Crazyflie, other quadcopters, your own), original paint or random colours per part, size 8–35 cm | a detector that has only seen one grey Crazyflie learns *that* drone's exact outline and colour, and misses a white Tello or any other airframe |

Two new terms used throughout:

- A **texture** is an image painted onto a 3D surface. `project_uvw=True` paints it by the surface's position in space rather than by a UV map (the per-model instructions that say which image pixel lands where), which lets you paint any box without preparing it first.
- An **HDRI** (high-dynamic-range image) is a 360° photograph wrapped around the whole scene as a sphere. Put on the dome light, it is both the visible background and a source of light, so the sky and the lighting on the drone change together.

**Mixed scenes are intentional.** Some frames will show an indoor room photograph behind an outdoor tree. The detector does not need realistic scenes, it needs the drone to be the only thing that stays the same across 2500 frames; any combination that breaks the "plain background" rule does that job.

</details>

### Step 2 — Create folders for your own textures, skies and 3D models

<details>
<summary>Expand Step 2</summary>

> **Environment:** none needed

The script uses NVIDIA-hosted images and models, and also picks up any files you drop into four folders under `data\bg\`. This matters because NVIDIA's hosted material library, as far as this tutorial could verify, has no grass, asphalt or concrete pictures — the most common ground under a real flight.

*Run from:* `any folder`
```bat
mkdir C:\projects\drone_pursuit\drone_pursuit\data\bg\floor C:\projects\drone_pursuit\drone_pursuit\data\bg\wall C:\projects\drone_pursuit\drone_pursuit\data\bg\sky C:\projects\drone_pursuit\drone_pursuit\data\bg\props C:\projects\drone_pursuit\drone_pursuit\data\drones
```

**Linux version**
```
mkdir -p ~/projects/drone_pursuit/drone_pursuit/data/bg/{floor,wall,sky,props} ~/projects/drone_pursuit/drone_pursuit/data/drones
```

**Recommended (15 minutes): add your own files.** [Poly Haven](https://polyhaven.com) publishes textures and HDRIs under CC0 (free for any use, no attribution needed).

| Folder | What to put in it | Where to get it |
|---|---|---|
| `data\bg\floor\` | 5–10 ground pictures: grass, asphalt, concrete, dirt, gym floor | Poly Haven → Textures. Download **only the colour map** at 1K or 2K JPG — its file name contains `diff` or `color`. Normal, roughness and displacement maps look wrong when painted as a picture. |
| `data\bg\wall\` | 5–10 wall pictures: brick, plaster, concrete, siding, fence | Same as above |
| `data\bg\sky\` | 5–10 `.hdr` files matching where you will fly: parks, fields, streets, sports halls | Poly Haven → HDRIs, 2K `.hdr` |
| `data\bg\props\` | any ready-made 3D models (`.usd`, `.usdc`, `.usdz`) — houses, trees, cars | Optional. Leave empty if you have none. |
| `data\drones\` | extra **drone** models (`.usd`, `.usdc`, `.usdz`) — every file here becomes an attacker model in Step 5 | See the two downloads below; add a Tello model here if you find or convert one |

**Recommended (2 minutes): download two more drone models.** Isaac Sim ships only a few aerial models, so this adds two quadcopters from the open-source [Pegasus Simulator](https://github.com/PegasusSimulator/PegasusSimulator) project (BSD-3 licence): the **Iris**, a 52 cm PX4 research quad, and the **Pegasus**, a 38 cm quad. Both files were checked for this tutorial: they are Z-up, in metres, and the Pegasus file needs nothing else to render. The Iris file pulls two material pictures from NVIDIA's server; without them it renders grey, which Step 5's recolouring covers anyway.

*Run from:* `any folder`
```bat
curl -L -o C:\projects\drone_pursuit\drone_pursuit\data\drones\iris.usd https://raw.githubusercontent.com/PegasusSimulator/PegasusSimulator/main/extensions/pegasus.simulator/pegasus/simulator/assets/Robots/Iris/iris.usd
curl -L -o C:\projects\drone_pursuit\drone_pursuit\data\drones\pegasus_optimized.usdc https://raw.githubusercontent.com/PegasusSimulator/PegasusSimulator/main/extensions/pegasus.simulator/pegasus/simulator/assets/Robots/Pegasus/pegasus_optimized.usdc
```

**Linux version**
```
cd ~/projects/drone_pursuit/drone_pursuit/data/drones
curl -L -O https://raw.githubusercontent.com/PegasusSimulator/PegasusSimulator/main/extensions/pegasus.simulator/pegasus/simulator/assets/Robots/Iris/iris.usd
curl -L -O https://raw.githubusercontent.com/PegasusSimulator/PegasusSimulator/main/extensions/pegasus.simulator/pegasus/simulator/assets/Robots/Pegasus/pegasus_optimized.usdc
```

**About a Tello model.** DJI does not publish one. Community 3D models of the Tello exist on model-sharing sites under varying licences; if you use one, convert it to USD with Isaac Sim's Asset Converter (it accepts `.obj`, `.fbx` and `.gltf`) and save it into `data\drones\`. It is the single most useful model you can add, because it is the drone the defender actually chases in Chapter 7.

If you skip all of this, the script still runs on the NVIDIA-hosted files alone.

</details>


### Step 3 — Replace the grid floor with a paintable one, give the sky a photograph, and remove the single Crazyflie

<details>
<summary>Expand Step 3</summary>

> **Environment:** none needed — you are editing a file. **Don't run the script again until Step 7**: Steps 3–6 change parts that depend on each other, and the script only works once all four are done.

This step replaces two parts of the script: the import block and Section 1.

**The floor.** 4.1's grid floor is a prebuilt file whose internal layout this script does not know, so there is nothing reliable to paint. `make_box()` instead builds a flat 200 m × 200 m slab at a known path, `/World/Floor`. Step 4 gives it a material, and Step 6 repaints it every frame.

**Why the boxes are built as meshes in metres.** A picture is painted onto a surface by the surface's own coordinates (`project_uvw`, explained in Step 1). `make_box()` writes the box's corners in metres, so one repeat of a floor or brick picture covers about one metre whatever the box's size. A 1 m box stretched 200 times by a scale setting would instead stretch one copy of the picture across the whole floor. The same function builds the buildings and walls in Step 4.

**The sky.** The dome light gets a starting sky photograph, a `latlong` format (the usual layout of a 360° photo) and `visibleInPrimaryRay = True`. That last setting makes the camera see the photograph itself rather than only receive its light.

**The single Crazyflie is removed.** Step 5 loads the Crazyflie together with several other drone models. Keeping 4.1's `/World/Drone` would put a second, always-visible drone in every frame. `DRONE_POS` stays: the camera still aims at it, and the drone chosen for each photo is placed there.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py`

**Part A — imports.**

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: REPLACE the whole import block below                          ─
# ──          "# ---- everything below runs inside the sim app ----"        ─

import glob                                  # ← NEW: finds your own files in data\bg\ and data\drones\
import math
import os
import random
from collections import Counter              # ← NEW: counts how often each drone look appears

import carb.settings
import omni.client                           # ← NEW: asks NVIDIA's server whether a file exists
import omni.kit.commands
import omni.replicator.core as rep
import omni.usd
from isaacsim.core.utils.semantics import add_labels
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade   # ← EDITED: UsdLux added
```

**Part B — Section 1.** Replace everything from `# ── SECTION 1 — the scene` down to and including the `add_labels(drone, ...)` line with:

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: REPLACE Section 1, from "# ── SECTION 1" to add_labels(drone, ...) ─

# REMOVED from 4.1: the grid floor and its SphereLight lines, and the /World/Drone holder
# with its add_labels(...) line. DRONE_POS stays.

# ── SECTION 1 — the scene ───────────────────────────────────────────────────
ISAAC_NUCLEUS_DIR = f"{ASSETS}/Isaac"        # Isaac Sim's robots, props and pattern textures
NVIDIA_NUCLEUS_DIR = f"{ASSETS}/NVIDIA"      # NVIDIA's skies and material pictures


def make_box(path, size_x, size_y, size_z):
    """A box mesh whose corners sit at ±size/2 in metres, so a picture painted on it keeps its real scale."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    x, y, z = size_x / 2, size_y / 2, size_z / 2
    mesh.CreatePointsAttr([(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z),
                           (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1,  4, 5, 6, 7,  0, 1, 5, 4,
                                      1, 2, 6, 5,  2, 3, 7, 6,  3, 0, 4, 7])
    mesh.CreateExtentAttr([(-x, -y, -z), (x, y, z)])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)     # sharp edges, not a rounded blob
    return mesh.GetPrim()


# the floor: a 200 m x 200 m slab, top surface at height 0, repainted every photo (Step 6)
floor = make_box("/World/Floor", 200.0, 200.0, 0.05)
UsdGeom.Xformable(floor).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.025))

# ambient fill — now also the sky: a 360° photograph, swapped every photo (Step 6)
dome = stage.DefinePrim("/World/Light", "DomeLight")
dome.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(1000.0)
UsdLux.DomeLight(dome).CreateTextureFileAttr(
    Sdf.AssetPath(f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Clear/qwantani_4k.hdr"))    # first sky
UsdLux.DomeLight(dome).CreateTextureFormatAttr(UsdLux.Tokens.latlong)             # a 360° photo
dome.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)    # the camera sees the photo

# the sun — a single strong source coming from one direction
sun = stage.DefinePrim("/World/Sun", "DistantLight")
sun.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(3000.0)
sun.CreateAttribute("inputs:angle", Sdf.ValueTypeNames.Float).Set(0.53)

# the camera aims here, and the drone look chosen for each photo is placed here (Step 5)
DRONE_POS = (0.0, 0.0, 1.5)
```

**Why the floor has no collision.** Nothing in this script falls or collides; the drone is placed, not flown. The slab only needs to be visible.

</details>

### Step 4 — List the background files and build the background objects

<details>
<summary>Expand Step 4</summary>

> **Environment:** none needed — you are editing a file.

This step adds **Section 2C**, which runs once, before any photo is taken, and does three things:

1. **Builds the lists** of sky photos, floor pictures, wall pictures and 3D models. It checks that each file really exists and prints any that don't. `exists()` looks on your disk first, then asks NVIDIA's asset server through `omni.client`, Omniverse's file-access library.
2. **Builds 12 buildings and 8 walls** as boxes with fixed random sizes, and **loads up to 8 trees or props**.
3. **Gives each building, wall and the floor its own material**, so each can wear a different picture in the same photo.

Step 6 then moves, repaints and hides all of these on every photo.

**Why buildings and walls are boxes.** The Isaac Sim asset library contains warehouses, offices and a hospital, but no outdoor houses or city buildings. At 22–70 m from a 640×480 camera, a building appears as a large textured block with straight edges, which a box with a brick or cladding picture on it reproduces. Real house models you place in `data\bg\props\` are added alongside them.

**Why every 3D model sits inside a holder of its own.** `load_model()` creates an empty holder, for example `/World/Background/Prop_00`, and loads the model one level below it, at `.../Prop_00/model`. The script then moves, turns and resizes only the holder. A model's own top level often carries its own position, rotation and size settings; overwriting those would distort the model, and adding a second set beside them can fail. 4.1 placed the Crazyflie the same way.

**Why every 3D model is measured when it loads.** Models from different sources are authored in different units: the same tree can arrive 10 m tall or 1000 m tall, depending on whether its author worked in metres or centimetres. The script measures each model's largest side and stores the scale that makes it exactly 1 m. Step 6 can then size every model in real metres.

#### Check that every path for the background assets is working

<details><summary>Expand:</summary>

The script pulls skies, textures and models from NVIDIA's online asset servers, and paths there sometimes move between Isaac Sim releases. Before editing the generator, check that every path answers. This checker needs only plain Python, no Isaac Sim, so it runs in any environment.

*File to CREATE:* `C:\projects\drone_pursuit\drone_pursuit\scripts\checker_code\check_bg_assets.py`

*Run from:* `any folder`
```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\checker_code\check_bg_assets.py
```

Part 1 of its output marks each path `OK` or `MISSING`. For any `MISSING` entry, Part 2 lists every file that really exists in that folder, so you can swap in a working one in both this checker and the Step 4 code.

```py
"""
check_bg_assets.py (v2) — tests every background AND drone asset URL used in 4.2B, and lists
what really exists in each NVIDIA folder so broken entries can be replaced with working ones.

Needs only plain Python 3 (no Isaac Sim). Run it in any env:
    python check_bg_assets.py
"""
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BUCKET = "https://omniverse-content-production.s3-us-west-2.amazonaws.com"
ROOT = f"{BUCKET}/Assets/Isaac/5.1"          # = NUCLEUS_ASSET_ROOT_DIR on Isaac Sim 5.1
NVIDIA_NUCLEUS_DIR = f"{ROOT}/NVIDIA"
ISAAC_NUCLEUS_DIR = f"{ROOT}/Isaac"
NV_CONTENT = f"{BUCKET}/Assets"
PEGASUS = ("https://raw.githubusercontent.com/PegasusSimulator/PegasusSimulator/main/"
           "extensions/pegasus.simulator/pegasus/simulator/assets/Robots")

# ── the exact paths used in 4.2B Step 4 ─────────────────────────────────────
PATHS = {
    "skies": [
        f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Clear/qwantani_4k.hdr",
        f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Clear/mealie_road_4k.hdr",
        f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Clear/noon_grass_4k.hdr",
        f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/champagne_castle_1_4k.hdr",
        f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/kloofendal_48d_partly_cloudy_4k.hdr",
        f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/abandoned_parking_4k.hdr",
        f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/lakeside_4k.hdr",
        f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/autoshop_01_4k.hdr",
        f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/carpentry_shop_01_4k.hdr",
        f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/old_bus_depot_4k.hdr",
        f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/wooden_lounge_4k.hdr",
    ],
    "floor textures": [
        f"{NVIDIA_NUCLEUS_DIR}/Materials/vMaterials_2/Ground/textures/aggregate_exposed_diff.jpg",
        f"{NVIDIA_NUCLEUS_DIR}/Materials/vMaterials_2/Ground/textures/gravel_track_ballast_diff.jpg",
        f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Patterns/nv_brick_grey.jpg",
        f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Patterns/nv_wood_boards_brown.jpg",
        f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Wood/Plywood/Plywood_BaseColor.png",
        f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Stone/Marble/Marble_BaseColor.png",
    ],
    "wall textures": [
        f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Patterns/nv_brick_grey.jpg",
        f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Patterns/nv_wooden_wall.jpg",
        f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Wood/Timber_Cladding/Timber_Cladding_BaseColor.png",
        f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Wood/Oak/Oak_BaseColor.png",
        f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Metals/RustedMetal/RustedMetal_BaseColor.png",
        f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Metals/Steel_Carbon/Steel_Carbon_BaseColor.png",
    ],
    "trees & props": [
        f"{NV_CONTENT}/Vegetation/Trees/Red_Maple.usd",
        f"{NV_CONTENT}/Vegetation/Trees/Japanese_Cherry.usd",
        f"{NV_CONTENT}/Vegetation/Shrub/Boxwood.usd",
        f"{NV_CONTENT}/Vegetation/Shrub/Cedar_Shrub.usd",
    ],
    # 4.2B Step 5 — models loaded straight from the Isaac Sim asset server
    "drone models (Isaac Sim)": [
        f"{ISAAC_NUCLEUS_DIR}/Robots/Bitcraze/Crazyflie/cf2x.usd",
        f"{ISAAC_NUCLEUS_DIR}/Robots/IsaacSim/Quadcopter/quadcopter.usd",
        f"{ISAAC_NUCLEUS_DIR}/Robots/NTNU/ARL-Robot-1/arl_robot_1.usd",
        f"{ISAAC_NUCLEUS_DIR}/Robots/NASA/Ingenuity/ingenuity.usd",
    ],
    # 4.2B Step 2 — the two curl downloads into data\drones\
    "drone models (Pegasus downloads)": [
        f"{PEGASUS}/Iris/iris.usd",
        f"{PEGASUS}/Pegasus/pegasus_optimized.usdc",
    ],
    # pictures that iris.usd pulls from NVIDIA's server when it renders (without them it renders grey)
    "iris.usd material files": [
        f"{BUCKET}/Materials/Base/Carpet/Carpet_Gray.mdl",
        f"{BUCKET}/Materials/Base/Carpet/Carpet_Gray/Carpet_Gray_BaseColor.png",
        f"{BUCKET}/Materials/Base/Textiles/Linen_Blue.mdl",
        f"{BUCKET}/Materials/Base/Textiles/Linen_Blue/Linen_Blue_BaseColor.png",
    ],
}

# ── folders to inventory, and which files in them are useful ────────────────
FOLDERS = [
    ("skies",          f"{ROOT}/NVIDIA/Assets/Skies/",                           (".hdr", ".exr")),
    ("skies",          f"{ROOT}/Isaac/Materials/Textures/Skies/",                (".hdr", ".exr")),
    ("floor/wall tex", f"{ROOT}/Isaac/Materials/Textures/Patterns/",             (".jpg", ".png")),
    ("floor tex",      f"{ROOT}/NVIDIA/Materials/vMaterials_2/Ground/textures/", ("_diff.jpg", "_diff.png")),
    ("floor/wall tex", f"{ROOT}/NVIDIA/Materials/Base/",                         ("_BaseColor.png", "_BaseColor.jpg")),
    ("trees & props",  f"{BUCKET}/Assets/Vegetation/",                           (".usd",)),
    ("drone models",   f"{ROOT}/Isaac/Robots/Bitcraze/",                         (".usd", ".usda")),
    ("drone models",   f"{ROOT}/Isaac/Robots/IsaacSim/Quadcopter/",              (".usd", ".usda")),
    ("drone models",   f"{ROOT}/Isaac/Robots/NTNU/",                             (".usd", ".usda")),
    ("drone models",   f"{ROOT}/Isaac/Robots/NASA/",                             (".usd", ".usda")),
]

# searched across the whole Isaac/Robots folder: any file whose path mentions one of these words
DRONE_WORDS = ("drone", "quad", "copter", "uav", "aerial", "crazyflie", "iris", "tello", "dji", "arl_robot")


def exists(url):
    """HTTP HEAD: returns (True/False, short reason)."""
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 200, f"HTTP {r.status}"
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}"
    except Exception as e:                     # DNS, proxy, timeout, no internet
        return False, f"{type(e).__name__}: {e}"


def list_keys(folder_url):
    """All object keys under a folder, via the S3 ListObjectsV2 API (follows pagination)."""
    prefix = folder_url[len(BUCKET) + 1:]
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        with urllib.request.urlopen(f"{BUCKET}/?{urllib.parse.urlencode(q)}", timeout=60) as r:
            root = ET.fromstring(r.read())
        ns = {"s3": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
        find = (lambda el, tag: el.findall(f"s3:{tag}", ns)) if ns else (lambda el, tag: el.findall(tag))
        keys += [c.find("s3:Key", ns).text if ns else c.find("Key").text for c in find(root, "Contents")]
        truncated = (root.find("s3:IsTruncated", ns) if ns else root.find("IsTruncated")).text == "true"
        if not truncated:
            return keys
        token = (root.find("s3:NextContinuationToken", ns) if ns else root.find("NextContinuationToken")).text


def main():
    print("=" * 78, "\nPART 1 — testing the paths used in 4.2B\n" + "=" * 78)
    broken = 0
    for label, urls in PATHS.items():
        print(f"\n[{label}]")
        for url in urls:
            ok, why = exists(url)
            broken += not ok
            print(f"  {'OK     ' if ok else 'MISSING'}  {why:<10} {url.replace(BUCKET, '')}")
    print(f"\n{broken} broken path(s)\n")

    print("=" * 78, "\nPART 2 — this is the list of all the available assets that exist in each folder (use these as replacements in case any of the path above are broken)\n" + "=" * 78)
    for label, folder, suffixes in FOLDERS:
        try:
            keys = [k for k in list_keys(folder) if k.lower().endswith(tuple(s.lower() for s in suffixes))
                    and "/.thumbs/" not in k]
        except Exception as e:
            print(f"\n[{label}] {folder.replace(BUCKET, '')}\n  could not list folder: {e}")
            continue
        print(f"\n[{label}] {folder.replace(BUCKET, '')}  — {len(keys)} file(s)")
        for k in keys:
            print(f"  {BUCKET}/{k}")

    print("\n" + "=" * 78, "\nPART 3 — any other drone-like robot file in Isaac/Robots (candidates for 4.2B Step 5)\n" + "=" * 78)
    try:
        keys = list_keys(f"{ROOT}/Isaac/Robots/")
        hits = [k for k in keys if k.lower().endswith((".usd", ".usda")) and "/.thumbs/" not in k
                and any(w in k.lower() for w in DRONE_WORDS)
                and "quadruped" not in k.lower()]            # "quad" also matches legged robots
        print(f"\n{len(hits)} candidate file(s) out of {len(keys)} files scanned")
        for k in hits:
            print(f"  {BUCKET}/{k}")
    except Exception as e:
        print(f"  could not list Isaac/Robots: {e}")


if __name__ == "__main__":
    sys.exit(main())

```

</details>

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py`

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: directly BELOW Section 2B (below randomise_scene())            ─
# ──          and ABOVE "# ── SECTION 3"                                     ─

# ▼▼▼ INSERT HERE! ▼▼▼
# ── SECTION 2C — background pools and objects (4.2B Step 4) ─────────────────
BG_DIR = r"C:\projects\drone_pursuit\drone_pursuit\data\bg"


def local_files(subfolder, extensions):
    """Every file in data\\bg\\<subfolder>\\ with one of the given extensions."""
    found = []
    for ext in extensions:
        found += glob.glob(os.path.join(BG_DIR, subfolder, f"*{ext}"))
    return [p.replace("\\", "/") for p in found]


def exists(path):
    """True if the file is on this computer, or answers on NVIDIA's asset server."""
    if os.path.isfile(path):
        return True
    result, _ = omni.client.stat(path)
    return result == omni.client.Result.OK


def keep_existing(label, paths, required=True):
    """Keep only paths that exist; print the ones that are missing."""
    usable = [p for p in paths if exists(p)]
    for p in paths:
        if p not in usable:
            print(f"[bg] {label}: NOT FOUND, skipped -> {p}")
    print(f"[bg] {label}: {len(usable)} usable")
    if required and not usable:
        raise RuntimeError(f"[bg] {label}: none usable - read the NOT FOUND lines above")
    return usable


SKIES = keep_existing("skies", [
    # outdoor
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Clear/qwantani_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Clear/mealie_road_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Clear/noon_grass_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/champagne_castle_1_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/kloofendal_48d_partly_cloudy_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/abandoned_parking_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/lakeside_4k.hdr",
    f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
    # indoor — for flights in a room or a gym
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/autoshop_01_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/carpentry_shop_01_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/old_bus_depot_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/wooden_lounge_4k.hdr",
] + local_files("sky", [".hdr", ".exr"]))

FLOOR_TEX = keep_existing("floor textures", [
    f"{NVIDIA_NUCLEUS_DIR}/Materials/vMaterials_2/Ground/textures/aggregate_exposed_diff.jpg",
    f"{NVIDIA_NUCLEUS_DIR}/Materials/vMaterials_2/Ground/textures/gravel_track_ballast_diff.jpg",
    f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Patterns/nv_brick_grey.jpg",
    f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Patterns/nv_wood_boards_brown.jpg",
    f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Wood/Plywood/Plywood_BaseColor.png",
    f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Stone/Marble/Marble_BaseColor.png",
] + local_files("floor", [".jpg", ".jpeg", ".png"]))

WALL_TEX = keep_existing("wall textures", [
    f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Patterns/nv_brick_grey.jpg",
    f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Patterns/nv_wooden_wall.jpg",
    f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Wood/Timber_Cladding/Timber_Cladding_BaseColor.png",
    f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Wood/Oak/Oak_BaseColor.png",
    f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Metals/RustedMetal/RustedMetal_BaseColor.png",
    f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Metals/Steel_Carbon/Steel_Carbon_BaseColor.png",
] + local_files("wall", [".jpg", ".jpeg", ".png"]))

# trees come from NVIDIA's general content library, which is separate from the Isaac Sim pack
NV_CONTENT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets"
PROP_USDS = keep_existing("trees & props", [
    f"{NV_CONTENT}/Vegetation/Trees/Red_Maple.usd",
    f"{NV_CONTENT}/Vegetation/Trees/Japanese_Cherry.usd",
    f"{NV_CONTENT}/Vegetation/Shrub/Boxwood.usd",
    f"{NV_CONTENT}/Vegetation/Shrub/Cedar_Shrub.usd",
] + local_files("props", [".usd", ".usda", ".usdc", ".usdz"]), required=False)

PROP_SIZE_M = (2.0, 12.0)   # every tree/prop is resized so its largest side is 2–12 m
PROP_TILT_X = 0.0           # set to 90.0 or -90.0 only if trees appear lying on their side


def strips(near, far):
    """Four ((x_min, y_min), (x_max, y_max)) rectangles, all at least `near` m from the drone."""
    return [
        ((-far,  near), ( far,  far)),     # north
        ((-far, -far),  ( far, -near)),    # south
        (( near, -near), ( far,  near)),   # east
        ((-far, -near), (-near,  near)),   # west
    ]


# near = 6 m camera limit + half the object's largest width (Step 1)
WALL_STRIPS     = strips(near=12.0, far=25.0)   # walls up to 12 m long  → half = 6 m
PROP_STRIPS     = strips(near=15.0, far=40.0)   # props up to 12 m wide  → half-diagonal ≈ 8.5 m
BUILDING_STRIPS = strips(near=22.0, far=70.0)   # up to 20 m x 20 m      → half-diagonal ≈ 14 m


def show(prim, visible):
    """Show or hide a prim and everything under it."""
    img = UsdGeom.Imageable(prim)
    img.MakeVisible() if visible else img.MakeInvisible()


def create_textured_material(mtl_path, prim):
    """An OmniPBR material that wears a picture, bound to `prim`. The texture inputs follow
    NVIDIA's full create_omnipbr_material helper (Randomization Snippets)."""
    material, shader = create_omnipbr_material(mtl_path)
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
    shader.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(True)   # paint by position, no UV map needed
    shader.CreateInput("texture_rotate", Sdf.ValueTypeNames.Float)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)
    return shader


def set_texture(shader, file, rotate_deg=0.0):
    shader.GetInput("diffuse_texture").Set(Sdf.AssetPath(file))
    shader.GetInput("texture_rotate").Set(float(rotate_deg))


def measure(prim):
    """Largest side of a prim's visible geometry, in metres (0 if nothing loaded)."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    size = cache.ComputeWorldBound(prim).ComputeAlignedRange().GetSize()
    return max(size[0], size[1], size[2]), size


def load_model(holder_path, usd):
    """Load a 3D model one level below a holder of our own, and return the holder.
    The script moves, turns and resizes the holder, never the model's own top level."""
    holder = stage.DefinePrim(holder_path, "Xform")
    add_reference_to_stage(usd, f"{holder_path}/model")
    return holder


build_rng = random.Random(7)       # fixed seed = the same building and wall sizes on every run

FLOOR_SHADER = create_textured_material("/World/Looks/Floor", floor)

BUILDINGS = []                     # (prim, height, shader)
for i in range(12):
    w, d, h = build_rng.uniform(6, 20), build_rng.uniform(6, 20), build_rng.uniform(4, 30)
    box = make_box(f"/World/Background/Building_{i:02d}", w, d, h)
    BUILDINGS.append((box, h, create_textured_material(f"/World/Looks/Building_{i:02d}", box)))
    show(box, False)

WALLS = []                         # (prim, height, shader)
for i in range(8):
    length, h = build_rng.uniform(6, 12), build_rng.uniform(2.5, 6)
    box = make_box(f"/World/Background/Wall_{i:02d}", length, 0.3, h)
    WALLS.append((box, h, create_textured_material(f"/World/Looks/Wall_{i:02d}", box)))
    show(box, False)

PROPS = []                         # (holder prim, scale that makes the model's largest side 1 m)
for i in range(8 if PROP_USDS else 0):
    usd = PROP_USDS[i % len(PROP_USDS)]
    path = f"/World/Background/Prop_{i:02d}"
    try:
        holder = load_model(path, usd)
        largest, size = measure(holder)
    except Exception as e:
        print(f"[bg] {path}: FAILED to load {usd} -> {e}; skipped")
        continue
    if not largest > 0:            # file opened but no geometry arrived: nothing to scale from
        print(f"[bg] {path}: {usd} loaded with no geometry; hidden and skipped")
        show(holder, False)
        continue
    print(f"[bg] {path}: {usd.rsplit('/', 1)[-1]} authored size {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f}")
    show(holder, False)            # shown per photo by randomise_background()
    PROPS.append((holder, 1.0 / largest))
# ▲▲▲ END OF INSERT ▲▲▲
```

**Linux version:** replace the `BG_DIR` line with:
```python
BG_DIR = os.path.expanduser("~/projects/drone_pursuit/drone_pursuit/data/bg")
```

**None of the background objects carry a class label,** so the box annotator reports no boxes for them. If a downloaded model arrives with its own class label (a tree labelled `"tree"`, for example), its boxes appear in the console's `other=` count, and 4.3's converter discards them, because it keeps only `"drone"`.

</details>

### Step 5 — Vary the drone: several models, original paint or random colours

<details>
<summary>Expand Step 5</summary>

> **Environment:** none needed — you are editing a file.

Until now every frame showed the same grey Crazyflie. A detector trained that way learns one airframe's outline and colours, so it can miss a white Tello or any other drone. This step loads every available drone model twice:

- once in its **original paint**, and
- once as a **recolourable copy**, whose parts get random colours on every photo.

For each photo, exactly one of these looks is chosen, moved to the drone spot and shown. Every other look stays hidden. Every look carries the same label, class `drone`, so the detector still learns **one class**, "drone", from many shapes and colours.

```
ONE PHOTO = ONE LOOK, CHOSEN BY WEIGHT

models found          looks built                      photo 1   photo 2   photo 3  …
────────────          ───────────                      ───────   ───────   ───────
Crazyflie      ──▶    Drone_00_original  (weight 1.5)     ✈
                      Drone_00_recolor   (weight 1.5)                         ✈
Quadcopter     ──▶    Drone_01_original  (weight 0.5)               ✈
                      Drone_01_recolor   (weight 0.5)
iris.usd       ──▶    Drone_04_original  (weight 1.5)
(your folder)         Drone_04_recolor   (weight 1.5)
…
shown look: moved to DRONE_POS, visible  │  every other look: hidden
```

**How exactly one drone per photo is guaranteed.** Before each photo, `randomise_drone_look()` (Step 6) hides the look shown in the previous photo, then picks one new look with `random.choices`. A higher weight makes a look more likely to be picked. Because one Python call does both the hiding and the showing, two drones or zero drones in a frame can't happen.

**Why the recolourable copy has its instancing turned off.** Isaac Sim robot files are usually *instanceable*: many copies share one read-only set of parts, which saves memory. A shared read-only part cannot be given its own material, so recolouring it would have no effect. The copy has instancing switched off (`deinstance()`), which turns its parts into ordinary editable prims, each of which then gets its own material. The original copy keeps its authored paint untouched.

**Why every model is resized to 8–35 cm.** The source models range from a 9 cm Crazyflie to a 52 cm Iris. Each one is measured on load (as the props were in Step 4) and rescaled on every photo so its largest side falls between 8 and 35 cm. The Tello is about 10 cm, and larger hobby quadcopters are about 35 cm. The upper limit keeps a large model from filling the whole view when the camera is 0.5 m away.


Each look is loaded with `load_model()` from Step 4, so it sits inside a holder of its own, and the class label `drone` is attached to the holder. The label applies to every part of the model below it.

**Part A — build the drone looks.** (The 4.1 Crazyflie was already removed in Step 3.)

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py`

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: directly BELOW Section 2C (after its "END OF INSERT" line)     ─
# ──          and ABOVE "# ── SECTION 3"                                     ─

# ▼▼▼ INSERT HERE! ▼▼▼
# ── SECTION 2D — the attacker drone: several models × two looks (4.2B Step 5) ─
DRONE_DIR = r"C:\projects\drone_pursuit\drone_pursuit\data\drones"
DRONE_SIZE_M = (0.08, 0.35)        # largest side after resizing, in metres
RECOLOR_SHARE = 0.5                # share of photos that show a recoloured look

drone_files = []
for ext in (".usd", ".usda", ".usdc", ".usdz"):
    drone_files += [p.replace("\\", "/") for p in glob.glob(os.path.join(DRONE_DIR, f"*{ext}"))]

DRONE_SOURCES = [                  # (file, weight) — a higher weight is chosen more often
    (f"{ISAAC_NUCLEUS_DIR}/Robots/Bitcraze/Crazyflie/cf2x.usd", 3.0),        # ~9 cm, closest to a Tello
    (f"{ISAAC_NUCLEUS_DIR}/Robots/IsaacSim/Quadcopter/quadcopter.usd", 1.0),
    (f"{ISAAC_NUCLEUS_DIR}/Robots/NTNU/ARL-Robot-1/arl_robot_1.usd", 1.0),     # newer docs list it; may be absent in 5.1
    (f"{ISAAC_NUCLEUS_DIR}/Robots/NASA/Ingenuity/ingenuity.usd", 0.3),        # coaxial helicopter: rare on purpose
] + [(p, 3.0) for p in drone_files]                                            # your own models (Step 2)

usable = keep_existing("drone models", [p for p, _ in DRONE_SOURCES])
DRONE_SOURCES = [(p, w) for p, w in DRONE_SOURCES if p in usable]


def deinstance(root):
    """Switch instancing off under `root` so every part can take its own material."""
    while True:
        instances = [p for p in Usd.PrimRange(root) if p.IsInstance()]
        if not instances:
            return
        for p in instances:        # repeat: switching one off can reveal instances nested inside it
            p.SetInstanceable(False)


DRONE_LOOKS = []                   # dicts: holder prim, path, unit scale, weight, part shaders (empty = original paint)
for k, (usd, weight) in enumerate(DRONE_SOURCES):
    for look in ("original", "recolor"):
        path = f"/World/Drones/Drone_{k:02d}_{look}"
        try:
            holder = load_model(path, usd)
            add_labels(holder, labels=["drone"], instance_name="class")   # every look is class "drone"
            if look == "recolor":
                deinstance(holder)
            largest, size = measure(holder)
        except Exception as e:
            print(f"[drone] {path}: FAILED to load {usd} -> {e}; skipped")
            continue
        if not largest > 0:
            print(f"[drone] {path}: {usd} loaded with no geometry; hidden and skipped")
            show(holder, False)
            continue
        shaders = []
        if look == "recolor":      # one material per part, so each part can get its own colour
            meshes = [p for p in Usd.PrimRange(holder) if p.IsA(UsdGeom.Mesh)]
            for j, mesh in enumerate(meshes):
                material, shader = create_omnipbr_material(f"/World/Looks/Drone_{k:02d}_part_{j:03d}")
                UsdShade.MaterialBindingAPI.Apply(mesh).Bind(material, UsdShade.Tokens.strongerThanDescendants)
                shaders.append(shader)
        show(holder, False)        # every look starts hidden; one is shown per photo
        share = RECOLOR_SHARE if look == "recolor" else 1.0 - RECOLOR_SHARE
        print(f"[drone] {path}: {usd.rsplit('/', 1)[-1]} size {size[0]:.3f} x {size[1]:.3f} x {size[2]:.3f}"
              + (f", {len(shaders)} editable meshes" if look == "recolor" else ""))
        DRONE_LOOKS.append({"prim": holder, "path": path, "unit": 1.0 / largest,
                            "weight": weight * share, "shaders": shaders})

if not DRONE_LOOKS:
    raise RuntimeError("[drone] no drone model loaded - read the [drone] and [bg] lines above")

SHOWN = Counter()                  # how many saved photos each look appeared in, printed at the end
# ▲▲▲ END OF INSERT ▲▲▲
```

**Linux version:** replace the `DRONE_DIR` line with:
```python
DRONE_DIR = os.path.expanduser("~/projects/drone_pursuit/drone_pursuit/data/drones")
```

**Reading the `editable meshes` number.** For a `_recolor` look it should be above 0. If it prints 0, the model keeps its geometry somewhere a material can't be attached, and that look will keep its original paint. That's harmless, but it means that model gets no colour variety.

</details>

### Step 6 — Randomise every layer and the drone on every photo

<details>
<summary>Expand Step 6</summary>

> **Environment:** none needed — you are editing a file.

This step connects everything built in Steps 3–5 to the capture loop, in four edits:

| Part | Change | Why |
|---|---|---|
| A | add `randomise_background()`, `randomise_drone_look()` and `preload_assets()` at the end of Section 2D | the per-photo changes for sky, floor, scenery and drone model, and a one-time download of every sky and texture |
| B | in Section 2B, delete `randomise_drone()` and update `randomise_scene()` | `/World/Drone` no longer exists after Step 3 |
| C | raise `RT_SUBFRAMES` from `8` to `16` | a freshly swapped sky or texture needs more renders to finish loading; with 8, some photos show a white sky or unpainted grey buildings |
| D | replace Section 3 | preload the downloads, count only saved photos, show which drone look each photo used, and print the mix at the end |

**Part A — the new per-photo functions.**

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py`

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: directly BELOW `SHOWN = Counter()` (end of Section 2D)         ─
# ──          and ABOVE "# ── SECTION 3"                                     ─

# ▼▼▼ INSERT HERE! ▼▼▼
def randomise_background():
    # sky: a different photo, turned to face a different way
    UsdLux.DomeLight(dome).GetTextureFileAttr().Set(Sdf.AssetPath(rand.choice(SKIES)))
    set_transform_attributes(dome, rotation=Gf.Vec3f(0.0, 0.0, rand.uniform(0, 360)))

    # floor: new picture at a new angle; hidden 1 photo in 5, so the sky photo's own ground shows
    set_texture(FLOOR_SHADER, rand.choice(FLOOR_TEX), rand.uniform(0, 360))
    show(floor, rand.random() < 0.8)

    # buildings and walls: stand on the floor (centre at half height) in their strip, any heading
    for group, strip_set in ((BUILDINGS, BUILDING_STRIPS), (WALLS, WALL_STRIPS)):
        for i, (box, h, shader) in enumerate(group):
            visible = rand.random() < 0.6
            show(box, visible)
            if not visible:
                continue
            (x0, y0), (x1, y1) = strip_set[i % 4]
            set_transform_attributes(box,
                                     location=Gf.Vec3d(rand.uniform(x0, x1), rand.uniform(y0, y1), h / 2),
                                     rotation=Gf.Vec3f(0.0, 0.0, rand.uniform(0, 360)))
            set_texture(shader, rand.choice(WALL_TEX), rand.choice([0.0, 90.0]))

    # trees & props: base on the floor, any heading, resized to 2–12 m
    for i, (holder, unit) in enumerate(PROPS):
        visible = rand.random() < 0.7
        show(holder, visible)
        if not visible:
            continue
        (x0, y0), (x1, y1) = PROP_STRIPS[i % 4]
        s = unit * rand.uniform(*PROP_SIZE_M)
        set_transform_attributes(holder,
                                 location=Gf.Vec3d(rand.uniform(x0, x1), rand.uniform(y0, y1), 0.0),
                                 rotation=Gf.Vec3f(PROP_TILT_X, 0.0, rand.uniform(0, 360)),
                                 scale=Gf.Vec3f(s, s, s))


_last_look = [None]


def randomise_drone_look():
    """Exactly one drone per photo: hide the previous look, show a new one at DRONE_POS."""
    if _last_look[0] is not None:
        show(_last_look[0]["prim"], False)
    d = rand.choices(DRONE_LOOKS, weights=[x["weight"] for x in DRONE_LOOKS])[0]
    s = d["unit"] * rand.uniform(*DRONE_SIZE_M)
    set_transform_attributes(d["prim"],
                             location=Gf.Vec3d(*DRONE_POS),
                             rotation=Gf.Vec3f(rand.uniform(-20, 20), rand.uniform(-20, 20), rand.uniform(0, 360)),
                             scale=Gf.Vec3f(s, s, s))
    for shader in d["shaders"]:    # recolour looks: every part its own colour
        shader.GetInput("diffuse_color_constant").Set(random_color())
    show(d["prim"], True)
    SHOWN[d["path"]] += 1
    _last_look[0] = d


def preload_assets():
    """Show every sky and texture once, so downloads finish before the first photo, not during it."""
    print(f"preloading {len(SKIES)} skies and {len(set(FLOOR_TEX + WALL_TEX))} textures...", flush=True)
    show(floor, True)
    for sky in SKIES:
        UsdLux.DomeLight(dome).GetTextureFileAttr().Set(Sdf.AssetPath(sky))
        for _ in range(5):
            simulation_app.update()
    for tex in sorted(set(FLOOR_TEX + WALL_TEX)):
        set_texture(FLOOR_SHADER, tex)
        for _ in range(3):
            simulation_app.update()
# ▲▲▲ END OF INSERT ▲▲▲
```

**Part B — update `randomise_scene()` in Section 2B.**

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: Section 2B (from 4.2 Step 2) ───────────────────────────────────

# DELETE the whole randomise_drone() function — randomise_drone_look() replaces it:
# def randomise_drone():
#     ...
#     set_transform_attributes(drone, ...)

# REPLACE randomise_scene() with:
def randomise_scene():
    """Called once per photo, just before the camera moves."""
    randomise_lights()             # ← EXISTING (4.2)
    randomise_distractors()        # ← EXISTING (4.2)
    randomise_background()         # ← NEW: sky, floor, buildings, walls, trees
    randomise_drone_look()         # ← NEW: replaces randomise_drone()
```

`randomise_scene()` calls functions defined later in the file (Sections 2C and 2D). That is fine in Python: a function looks up the names it uses when it runs, and it first runs in Section 3, after everything is defined.

**Part C — more renders per photo.**

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: the two constants near the top of the file (Section 0) ─────────

# BEFORE: RT_SUBFRAMES = 8
RT_SUBFRAMES = 16     # renders per photo (4.2B: raised from 8 — new skies and textures need more renders)
```

**Part D — replace Section 3.** Replace everything from `# ── SECTION 3` to the end of the file with:

```python
# ── FILE: ...\scripts\sdg\generate_drone_data.py ────────────────────────────
# ── SECTION: REPLACE Section 3, from "# ── SECTION 3" to the end of the file

# ── SECTION 3 — the capture loop ────────────────────────────────────────────
def drone_and_distractor_boxes():
    """Split the boxes in the photo just captured into drone boxes and the rest."""
    out = bbox_annot.get_data()
    drone_ids = {int(k) for k, v in out["info"]["idToLabels"].items() if "drone" in str(v)}
    drone_boxes = [b for b in out["data"] if int(b["semanticId"]) in drone_ids]
    return drone_boxes, len(out["data"]) - len(drone_boxes)


preload_assets()                       # ← NEW: download every sky and texture before the first photo

print("warming up renderer...", flush=True)
for _ in range(WARMUP_STEPS):          # writer not attached yet: these photos are not saved
    randomise_scene()
    place_camera()
    rep.orchestrator.step(rt_subframes=RT_SUBFRAMES)
SHOWN.clear()                          # ← NEW: count only the saved photos

writer.attach(render_product)
print("capturing", flush=True)

for i in range(args.num_frames):
    randomise_scene()                                       # 1. lights, distractors, background, drone look
    place_camera()                                          # 2. new camera spot
    rep.orchestrator.step(rt_subframes=RT_SUBFRAMES)        # 3. render; the writer saves 4 files
    drone_boxes, n_other = drone_and_distractor_boxes()     # 4. print a check
    sizes = " ".join(f"{int(b['x_max'] - b['x_min'])}x{int(b['y_max'] - b['y_min'])}px" for b in drone_boxes)
    look = _last_look[0]["path"].rsplit("/", 1)[-1]
    print(f"frame {i + 1}/{args.num_frames}  drone={len(drone_boxes)} {sizes}  other={n_other}  {look}", flush=True)

# release resources, then wait until every file is on disk
writer.detach()
bbox_annot.detach()
render_product.destroy()
rep.orchestrator.wait_until_complete()

for path, n in sorted(SHOWN.items()):   # ← NEW: how often each drone look appeared
    print(f"[drone] {path}: shown in {n} of {args.num_frames} photos", flush=True)
print("done", flush=True)
simulation_app.close()
```

Compared with 4.2's Section 3, the drone-size check is gone, because there is no single drone any more; Step 5 prints each model's size as it loads instead. Each frame line now ends with the name of the drone look used, and `distractors=` becomes `other=`, because a downloaded tree with its own class label would be counted there too.

**Why objects are hidden at random rather than always shown.** If every photo contained 12 buildings, 8 walls and 8 trees, the detector would never see a drone against open sky or a bare field, and both are common at demo time. Hiding each object independently gives a spread from nearly empty scenes to cluttered ones across the dataset.

**Why buildings and walls face random directions.** A box that always faces the camera squarely shows one flat face. Random headings show corners and two faces at once, which produces the diagonal edges and shading changes that a real street or courtyard has.

**Why each part gets its own colour rather than one colour for the whole drone.** Real drones mix colours: a white body with black arms, orange propeller guards, a grey battery. Independent colours per part cover those combinations. The original-paint looks, shown in the other half of the photos, keep the realistic single-scheme case in the dataset.

**These functions run once per photo.** Every value (sky, floor angle, positions, colours, which drone) is drawn fresh by Python each time `randomise_scene()` is called, just before the photo is taken.

</details>

### Step 7 — Generate 20 trial frames and inspect them

<details>
<summary>Expand Step 7</summary>

> **Environment:** `env_drone`

Twenty frames reveal a missing texture, a white sky or a giant tree in a couple of minutes. The first run also downloads the 4K sky photographs and the tree models during the `preloading ...` line, so expect it to spend extra minutes there. Later runs read them from the local cache.

*Run from:* `any folder`
```bat
del /q C:\projects\drone_pursuit\drone_pursuit\data\raw\*
del /q C:\projects\drone_pursuit\drone_pursuit\data\preview\*
python C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py --num_frames 20 --headless
python C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\preview_boxes.py
```

**Linux version**
```bash
conda activate env_drone
export OMNI_KIT_ACCEPT_EULA=YES
rm -f ~/projects/drone_pursuit/drone_pursuit/data/raw/* ~/projects/drone_pursuit/drone_pursuit/data/preview/*
python ~/projects/drone_pursuit/drone_pursuit/scripts/sdg/generate_drone_data.py --num_frames 20 --headless
python ~/projects/drone_pursuit/drone_pursuit/scripts/sdg/preview_boxes.py
```

**Emptying `data\raw` first** prevents old frames from mixing into the new dataset. The writer numbers files from `0000` again on every run, so a shorter run leaves older, higher-numbered frames in place.

**What the console shows, in order:**

```
[bg] skies: 12 usable                 ← one line per list; NOT FOUND lines above it name any missing file
[bg] /World/Background/Prop_00: Red_Maple.usd authored size ...
[drone] /World/Drones/Drone_00_recolor: cf2x.usd size ..., 14 editable meshes
preloading 12 skies and 11 textures...
warming up renderer...
capturing
frame 1/20  drone=1 22x9px  other=3  Drone_00_original
...
frame 20/20  drone=1 48x20px  other=5  Drone_04_recolor
[drone] /World/Drones/Drone_00_original: shown in 6 of 20 photos
...
done
```

Each prop's `authored size` tells you whether the model arrived in metres (a tree around `10 x 10 x 12`) or centimetres (around `1000 x 1000 x 1200`). The script rescales both correctly.

**Check the boxes by eye** in `data\preview`: in every `zoom_*.png` the thin red line encloses the drone, whichever model it is. Distractor boxes in `preview_*.png` are yellow; background objects have no boxes.

</details>

> ✅ **Checkpoint 4.2B** — In the console, every `[bg] ... usable` line shows at least 1 (skies, floor textures and wall textures stop the script if they reach 0). The run prints `done` and stops on its own, with no red `[Error]` lines, and the `shown in N of 20 photos` counts add up to 20. `data\raw` holds 80 files.
>
> Flipping through the 20 trial frames, you see:
> - **several different floors**, including at least one frame where the floor is absent and the sky photo's ground shows;
> - **several different skies**, some outdoor and some indoor;
> - **boxes with brick, wood or metal surfaces** behind the drone in some frames, and open views in others, with each picture repeating at roughly metre scale rather than stretched across the whole box;
> - **trees standing upright** at plausible sizes (if `trees & props: 0 usable` printed, frames simply have no trees);
> - **different drone models from frame to frame**, some in their original paint and some with brightly mixed part colours;
> - **exactly one drone per frame**, never hidden by a background object;
> - **near and far drones**, from under 10 pixels to well over 50 pixels wide.
>
> In `data\preview`, the red line around the drone hugs it in every `zoom_*.png`.

### Troubleshooting 4.2 / 4.2B

| What you see | Cause | Fix |
|---|---|---|
| The run never finishes, or nothing prints after the start-up warnings | Isaac Sim was started with Isaac Lab's configuration (`isaaclab.bat -p`, or `AppLauncher` copied into the script), which switches Replicator's orchestrator off | Run with plain `python`; see 4.1, *Troubleshooting 2* |
| `NameError: name 'drone' is not defined` | `randomise_drone()` is still in Section 2B, or 4.2's drone-size check is still in Section 3 | Delete `randomise_drone()` (Step 6 Part B) and replace Section 3 (Step 6 Part D) |
| `NameError` for `randomise_background`, `randomise_drone_look` or `preload_assets` | Step 6 Part B or D was done but Part A was not | Add the Part A functions at the end of Section 2D |
| Two drones in one frame | 4.1's `/World/Drone` lines are still in Section 1 | Replace Section 1 as in Step 3 Part B |
| `NOT FOUND` for every NVIDIA path | No connection to NVIDIA's asset server, or you use the offline Isaac Sim asset pack, which does not include `NVIDIA/Assets/Skies` or the vegetation library | Fill `data\bg\floor`, `wall` and `sky` from Step 2; the script uses local files on their own |
| Buildings, walls or floor pink, flat white or untextured grey in some frames | The texture had not finished loading when the photo was taken | Raise `RT_SUBFRAMES` from `16` to `32` |
| Floor or buildings show one huge stretched picture | The box was built with a scale setting instead of `make_box()` sizes | Build every textured box with `make_box(path, x, y, z)` |
| Sky pure white or black in some frames | Same loading delay, for the sky photograph | Raise `RT_SUBFRAMES` from `16` to `32` |
| The run sits at `preloading ...` for a long time on the first run | The 4K skies and tree models are downloading | Wait; later runs read them from the local cache |
| More than about 1 frame in 10 washed out to white | A bright sky photo multiplied by 4.2's dome intensity of up to 6000 | In `randomise_lights()`, lower `rand.uniform(500, 6000)` to `rand.uniform(500, 3000)` |
| Trees appear as bare trunks without leaves | The leaf materials failed to load, a known NVIDIA vegetation asset issue | Bare trunks are still valid clutter; to remove trees, delete the four `Vegetation` lines |
| Trees lie on their side | The model was authored with a different "up" direction | Set `PROP_TILT_X = 90.0` (or `-90.0` if they now lie the other way) |
| Trees float above or sink into the floor | The model's origin is not at its base | Harmless for detection; remove that model from the list if it bothers you |
| Script stops with `none usable` | A required list (skies, floor or wall textures) ended up empty | Read the `NOT FOUND` lines above the error; add local files to that folder |
| A `_recolor` drone always shows its original paint | Its parts are still instanced (`0 editable meshes` printed), so no material can be attached | Harmless; that model simply gets no colour variety |
| A drone appears tilted 90°, or far off-centre | The model was authored with a different "up" axis, or its origin is not at its centre | Remove that file from `data\drones\`, or leave it; the tight box still follows the drone wherever it is in the image |
| `drone models: 0 usable` and the script stops | No Isaac Sim robot files reachable and `data\drones\` empty | Check the connection, or download the two Pegasus models from Step 2 |
| Local files listed as usable but render pink | The file is not a colour map (a normal or roughness map), or it is corrupt | Open it in an image viewer; replace it with the `diff` / `color` version |

---

### 4.2 Step 3 — Run the production batch of 2500 frames

<details>
<summary>Expand Step 3</summary>

> **Environment:** `env_drone`
> **Do this after Checkpoint 4.2B.** It is the last step of 4.2 and produces the dataset 4.3 converts.

*Run from:* `any folder` — *the script lives in:* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\` — *output goes to:* `C:\projects\drone_pursuit\drone_pursuit\data\raw\`
```bat
rmdir /s /q C:\projects\drone_pursuit\drone_pursuit\data\raw
mkdir C:\projects\drone_pursuit\drone_pursuit\data\raw
python C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\generate_drone_data.py --num_frames 2500 --headless
```

**Linux version**
```bash
rm -rf ~/projects/drone_pursuit/drone_pursuit/data/raw && mkdir -p ~/projects/drone_pursuit/drone_pursuit/data/raw
python ~/projects/drone_pursuit/drone_pursuit/scripts/sdg/generate_drone_data.py --num_frames 2500 --headless
```

2000–3000 frames is a solid single-class dataset, and variety across the dials matters more than raw count. The `frame N/2500` lines show progress throughout. Time the first 100 frames and multiply by 25 to estimate the total, then work through 4.3's conversion script while it runs.

**Monitoring from a second terminal**, without disturbing the run:
```bat
dir /b C:\projects\drone_pursuit\drone_pursuit\data\raw\rgb_*.png | find /c /v ""
```

When the run prints `done`, `data\raw` holds exactly 10 000 files: `BasicWriter` saves 4 per frame, and every requested frame is saved.

**Do not stop the run early and keep the files.** `rep.orchestrator.wait_until_complete()` at the end is what guarantees the last frames reach the disk. If a run is interrupted, empty `data\raw` and start again.

</details>

> ✅ **Checkpoint 4.2** — The run prints `frame 2500/2500`, the `shown in N of 2500 photos` lines, then `done`, and stops on its own. `data\raw` holds 10 000 files. Run `preview_boxes.py`, and flip through 30 random `preview_*.png` and their `zoom_*.png`. You see:
> - near and far drones, with most drones at least 10 pixels wide;
> - sky and ground backgrounds;
> - bright and dark scenes, with distractors present;
> - **some frames with the drone strongly backlit and nearly a silhouette**;
> - different floors, skies, scenery, and drone models and colours.
>
> In every frame the drone is findable by you, at least in its `zoom_*.png`. If a human cannot find it, the network will not.
>
> If no frame looks harshly lit, the sun is not being changed. Check that `/World/Sun` exists in Section 1, and that `randomise_scene()` still calls `randomise_lights()`.

</details>

---
---


## 4.3 Convert Replicator Output to YOLO Format and Verify the Labels (≤1.5h)

<details>
<summary>Expand 4.3</summary>

> **What this subchapter does:** Ultralytics, the library that trains the detector in 5.1, does not read the `.npy` box files written by `generate_drone_data.py`. This subchapter converts each pixel-corner box into YOLO's normalised centre-and-size text format. Along the way it:
>
> - discards frames that are empty, incomplete, or contain a drone smaller than 10 pixels;
> - filters out distractor boxes;
> - splits the result 85/15 into train and val folders.
>
> It ends with a visual check, because a conversion bug (a swapped width and height, for instance) shows up in Chapter 5 as a low mAP that no amount of extra training fixes.

### The format translation

```
GENERATOR OUTPUT (absolute pixel corners)  YOLO (normalized center + size)
(x_min,y_min)                              one line per object in a .txt:
   ┌─────────┐                             class  x_c     y_c     w      h
   │  drone  │                             0      0.512   0.430   0.146  0.118
   └─────────┘(x_max,y_max)                        └── all divided by image size (0..1) ──┘
```

**What the converter reads.** For every frame, `generate_drone_data.py` (4.1–4.2B) wrote four files with Replicator's standard names. The converter uses three of them:

| File | Used for |
|---|---|
| `rgb_0000.png` | the photo, copied as-is into the YOLO folders |
| `bounding_box_2d_tight_0000.npy` | the box corners, plus a `semanticId` per box |
| `bounding_box_2d_tight_labels_0000.json` | turns each `semanticId` into a class name, e.g. `{"0": {"class": "drone"}, "1": {"class": "distractor"}}` |

Frame numbers can have gaps. A frame the generator printed as `skipped` has no files, and the converter simply moves on to the next.

### Step 1 — Write the conversion and filtering script

<details>
<summary>Expand Step 1</summary>

> **Environment:** none needed to write it; `env_drone` to run it.

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\convert_to_yolo.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\convert_to_yolo.py
# ── This is a NEW file — the whole content, nothing to insert into.
# ── Reads : C:\projects\drone_pursuit\drone_pursuit\data\raw
# ── Writes: C:\projects\drone_pursuit\drone_pursuit\data\yolo

import json, random, shutil
from pathlib import Path
import numpy as np

RAW = Path(r"C:\projects\drone_pursuit\drone_pursuit\data\raw")
OUT = Path(r"C:\projects\drone_pursuit\drone_pursuit\data\yolo")
IMG_W, IMG_H = 640, 480
MIN_BOX_PX = 10          # boxes smaller than this are unlearnable specks — drop them


def class_name(entry):
    """A labels-file entry is usually {"class": "drone"}; return the class name either way."""
    return entry.get("class") if isinstance(entry, dict) else entry


# start clean: images and labels from an earlier conversion would mix with this one
# (drone.yaml, written in Step 2, lives in OUT and is kept)
for sub in ("images", "labels"):
    shutil.rmtree(OUT / sub, ignore_errors=True)

kept, dropped = 0, 0
samples = []
for rgb in sorted(RAW.glob("rgb_*.png")):
    idx = rgb.stem.split("_")[-1]
    npy = RAW / f"bounding_box_2d_tight_{idx}.npy"
    lbl = RAW / f"bounding_box_2d_tight_labels_{idx}.json"
    if not npy.exists() or not lbl.exists() or rgb.stat().st_size == 0:   # incomplete or corrupt frame
        dropped += 1; continue
    boxes = np.load(npy)
    id2label = {int(k): class_name(v) for k, v in json.loads(lbl.read_text()).items()}
    lines = []
    for b in boxes:
        if id2label.get(int(b["semanticId"])) != "drone":    # distractor boxes: ignore
            continue
        w, h = b["x_max"] - b["x_min"], b["y_max"] - b["y_min"]
        if w < MIN_BOX_PX or h < MIN_BOX_PX:
            continue
        xc, yc = (b["x_min"] + w / 2) / IMG_W, (b["y_min"] + h / 2) / IMG_H
        lines.append(f"0 {xc:.6f} {yc:.6f} {w/IMG_W:.6f} {h/IMG_H:.6f}")
    if lines:                                                # keep only frames with a drone
        samples.append((rgb, lines)); kept += 1
    else:
        dropped += 1

random.seed(42); random.shuffle(samples)
n_val = max(1, int(0.15 * len(samples)))
for split, chunk in [("val", samples[:n_val]), ("train", samples[n_val:])]:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    for rgb, lines in chunk:
        shutil.copy(rgb, OUT / "images" / split / rgb.name)
        (OUT / "labels" / split / f"{rgb.stem}.txt").write_text("\n".join(lines))
print(f"kept {kept}, dropped {dropped}, val {n_val}")
```

**For Linux version: replace the corresponding content in the code above with:**
```python
RAW = Path.home() / "projects/drone_pursuit/drone_pursuit/data/raw"
OUT = Path.home() / "projects/drone_pursuit/drone_pursuit/data/yolo"
```

*Run from:* `any folder`
```bat
conda activate env_drone
python C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\convert_to_yolo.py
```

Expected output, for the 2500-frame production batch, is one line such as `kept 2210, dropped 290, val 331`.

**Why the converter empties `images` and `labels` first.** If you regenerate the dataset and convert again, images from the earlier conversion would otherwise stay in the YOLO folders next to the new ones and be trained on. Only those two folders are emptied, so `drone.yaml` from Step 2 survives a rerun.

**Why `class_name()` instead of reading `["class"]` directly.** A downloaded drone or prop model can arrive with its own labels in a different format. Reading the entry defensively means such a model's boxes are skipped as "not a drone" instead of crashing the script.

**Image clean up rules:**
. we asked the script to generate images of the drone + background and distractors (trees, cubes etc)
. it generated also some images where  only a small part of the drone is visible (looks empty but actually have a drone). These would teach the model that if we see part of a drone, this is not a drone - which we want to avoid. So we dropped these images. 
. we also created images with birds. some bird images were deliberately free of a drone. We did these because birds are easily mistakable by drones so keeping both drone and no-drone bird images works better to train the model on differentiating the two. That is why we are keeping images with no drones but with birds. (only bird batch images can be empty of drones). And for these we deliverately excluded the drone (no risk of having part of a drone being classified as "no drone"). So its safe to keep those. 

</details>

### Step 2 — Write the dataset descriptor

<details>
<summary>Expand Step 2</summary>

> **Environment:** none needed — you are creating a text file.

**Why this step exists.** Step 1 put the images and their label files into folders inside `data\yolo`. YOLO still has to be told where those folders are and what the labels mean: inside the label files, the drone is written only as the number `0`, so YOLO needs to know that `0` means "drone". In this step you create a small new text file that tells it: `drone.yaml`.

Think of it as the dataset's table of contents. It does not change or convert any image or label (Step 1's script already did that). It only lists where each part is and what it is called:

- where the **training** images are (`images\train`, the ones YOLO learns from);
- where the **validation** images are (`images\val`, the ones it tests itself on);
- which **classes** (kinds of object to look for) exist: here only one, `0: drone`.

YOLO finds each image's label file by itself, in the matching `labels` folder. A `.yaml` file is a plain text file that stores settings as `name: value` lines.

**Where it is used:** in Chapter 5.1 you start the training by giving YOLO this file's path. It reads this table of contents first, then loads the images it lists.

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\data\yolo\drone.yaml`

```yaml
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\data\yolo\drone.yaml ──────
# ── NEW file — the whole content.

path: C:\projects\drone_pursuit\drone_pursuit\data\yolo
train: images\train
val: images\val
names:
  0: drone
```

**Linux version**
```yaml
path: /home/<user>/projects/drone_pursuit/drone_pursuit/data/yolo
train: images/train
val: images/val
names:
  0: drone
```

</details>

### Step 3 — Draw ten converted boxes onto their images and look at them

<details>
<summary>Expand Step 3</summary>

> **Environment:** `env_drone`

**Why this step exists.** Step 1's script changed every box from corner pixels into YOLO's centre-and-size fractions. If that arithmetic has a bug, for example width and height swapped, every number still looks plausible and the file counts still match, so nothing warns you. The bug only shows up in Chapter 5, as a detector that never scores well after 20–40 minutes of training.

So this step creates a small script, `check_yolo_labels.py`, that runs the conversion backwards: it reads 10 YOLO label files, turns the fractions back into pixels, and draws the rectangles on copies of their images. You then look at the pictures. A green box hugging each drone proves the conversion is right.

This is different from 4.1's `preview_boxes.py`, which drew the generator's original boxes. This one draws the converted numbers that 5.1 will actually train on. The copies go to `data\yolo_check`, outside `data\yolo`, so they are never trained on.

*File to CREATE:* `C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\check_yolo_labels.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\check_yolo_labels.py
# ── Draws the YOLO labels of 10 random training images back onto COPIES of them.
# ──   Writes to data\yolo_check — outside data\yolo, so nothing here is ever trained on.

import random
from pathlib import Path
from PIL import Image, ImageDraw

YOLO = Path(r"C:\projects\drone_pursuit\drone_pursuit\data\yolo")
OUT = YOLO.parent / "yolo_check"
OUT.mkdir(exist_ok=True)

images = sorted((YOLO / "images" / "train").glob("*.png"))
random.seed(0)
for img_path in random.sample(images, min(10, len(images))):
    label = YOLO / "labels" / "train" / f"{img_path.stem}.txt"
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)
    for line in label.read_text().splitlines():
        cls, xc, yc, w, h = line.split()
        xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H   # back to pixels
        draw.rectangle([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], outline=(0, 255, 0), width=2)
        print(f"{img_path.name}: class {cls}, box {w:.0f} x {h:.0f} px")
    img.save(OUT / f"check_{img_path.name}")

print(f"done — open {OUT}")
```

**Linux version:** replace the `YOLO` line with:
```python
YOLO = Path.home() / "projects/drone_pursuit/drone_pursuit/data/yolo"
```

*Run from:* `any folder`
```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\sdg\check_yolo_labels.py
```

Open `C:\projects\drone_pursuit\drone_pursuit\data\yolo_check\`. Every green rectangle should hug its drone, every printed line should say `class 0`, and no distractor should have a rectangle.

</details>

> ✅ **Checkpoint 4.3 — MILESTONE: the detector's training data is ready**
> 1. ~85/15 train/val split on disk in the YOLO folder layout.
> 2. Drop rate under about 20%. A much higher rate usually means many drones end up smaller than 10 pixels: the camera is too far for the drone's size. Lower the `6.0` distance limit in `place_camera()`, or raise the lower end of `DRONE_SIZE_M`, then regenerate.
> 3. 10 out of 10 green rectangles in `data\yolo_check` hug the drone.

</details>

</details>

</details>

---

# 🏁 MILESTONE 4 — 9,500 Labelled Synthetic Drone Photos Generated in Isaac Sim

<details>
<summary>Expand Milestone 4 — what was achieved and how to demo it</summary>

**What was achieved**

Isaac Sim's Replicator photographed drones and labelled each one automatically: the renderer knows which pixels belong to the drone, so every photo comes with an exact box. Each frame varied drone models, sizes and colours, sky photos, floor and wall materials, trees, light, and camera distance and angle, plus distractor shapes and birds. The final set has 9,500 frames (ground-view and small-drone batches were added during Chapter 5's detector rounds). 8,069 were kept in YOLO format: 6,859 for training, 1,210 for validation.

**Scripts behind it**

| File | Role |
|---|---|
| `scripts\sdg\generate_drone_data.py` | Builds the randomised scene, takes the photos, saves each photo's box |
| `scripts\sdg\merge_raw_batches.py` | Merges extra batches (birds, ground view, small drones) into `data\raw` |
| `scripts\sdg\convert_to_yolo.py` | Filters frames, converts boxes to YOLO format, splits train / val |
| `scripts\sdg\preview_boxes.py` | Draws the saved boxes on copies of the photos, for checking by eye |
| `scripts\sdg\check_yolo_labels.py` | Draws the converted YOLO boxes back onto copies of 10 training photos |
| `data\yolo\drone.yaml` | The dataset's table of contents for YOLO |

**Where to open the images already made**

| Folder | What's in it |
|---|---|
| `C:\projects\drone_pursuit\drone_pursuit\data\raw\` | All 9,500 raw photos (`rgb_XXXX.png`) |
| `C:\projects\drone_pursuit\drone_pursuit\data\yolo\images\train\` and `...\val\` | The 8,069 photos kept for training and validation |
| `C:\projects\drone_pursuit\drone_pursuit\data\yolo_check\` | 10 training photos with their green label box drawn on |
| `C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v4\train_batch0.jpg` | A grid of 16 training photos with their labels, made by YOLO |

**Run the demo — generate 20 fresh labelled photos live**

This writes to a separate `demo_raw` folder, so the real dataset in `data\raw` is not touched.

> **Environment:** `env_drone` · **Run from:** `C:\projects\drone_pursuit\drone_pursuit`

```bat
conda activate env_drone
cd C:\projects\drone_pursuit\drone_pursuit
if exist data\demo_raw rmdir /s /q data\demo_raw
if exist data\demo_preview rmdir /s /q data\demo_preview
python scripts\sdg\generate_drone_data.py --num_frames 20 --headless --out_dir C:\projects\drone_pursuit\drone_pursuit\data\demo_raw
python scripts\sdg\preview_boxes.py --raw data\demo_raw --out data\demo_preview --every 1
explorer data\demo_preview
```

**What the audience sees:** the terminal counts `frame 1/20` … `frame 20/20`, each line naming the drone model and its size in pixels, then `done`. The folder that opens holds two images per photo. `preview_XXXX.png` is the full photo with a red box on the drone and yellow boxes on distractors. `zoom_XXXX.png` is an 8× close-up showing the red box hugging the drone. Every photo has a different sky, floor, light, drone and viewpoint. It takes a few minutes, mostly start-up.

</details>

---

# ██ BLOCK E — Train the Object Detection Model That Finds the Drone ██

> 💻 **NO HARDWARE — simulation only.**

<details>
<summary>Expand Block E</summary>

**What this block is for.** Block D gave you about 2,500 labelled drone images. This block uses them to train a **detector**: a neural network that looks at a camera frame and draws a rectangle around the drone in it. The policy from Block C cannot read images; it needs to know where the attacker sits in the frame, and from Chapter 6 on the detector is what tells it.

The result is one file, `drone_detector.onnx`. ONNX is a file format that stores a trained network without the library that trained it. Training happens in `drone_vision`, the environment that has the YOLO library. The policy runs in `env_drone`, which needs a different torch version, as you saw in 1.3. The `.onnx` file is how the detector moves from one environment to the other.

The workflow below follows the images from generation to the final test.

**MODEL TRAINING WORKFLOW:**

- **Generation (4.1–4.2B):** `generate_drone_data.py` creates synthetic images of drones and distractors. Each image's box coordinates are saved in separate `.npy` files. Preview images draw those boxes, only for human visual checking.
- **Conversion (4.3):** `convert_to_yolo.py` keeps only images where the drone is visible and converts the drone box location coordinates into YOLO `.txt` files. Splits train (85%) and validation (15%).
   - Why it is ok to use synthetic images as test and validation?: Replicator always creates the exact objects we ask it and correctly draws bounding boxes around the correct objects because it knows, by its code, exactly where each object is (deterministic process, not probabilistic)
- **Training data:** synthetic images with no boxes drawn on them, plus separate `.txt` files giving each drone's box location.
- **Training (5.1):** YOLO receives the training images, with no box information, and predicts box locations. It compares those predictions to the `.txt` box locations, measures the error (`box_loss`) and adjusts its weights to reduce it.
- **Validation:** with its weights frozen, the model predicts boxes on the unseen validation images and compares them to their `.txt` box coordinates. It scores itself with precision, recall and mAP50: mean Average Precision at IoU (Intersection over Union) min 0.50 of intersection surface, and the best-scoring version is saved as `best.pt`.
- **Reality Test (5.2):** the detector is checked on real life arena frames it has never seen.




**Folders used in this block:**

```
C:\projects\drone_pursuit\drone_pursuit\data\yolo\            ← input, from 4.3
C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v1\ ← YOLO's own output
C:\projects\drone_pursuit\drone_pursuit\data\arena_frames\    ← 5.2 test frames
C:\projects\drone_pursuit\drone_pursuit\models\               ← the exported .onnx
```

---

# Chapter 5 — Train YOLOv8 on the Synthetic Images and Export It for Isaac Lab

> 💻 **NO HARDWARE — simulation only.**

<details>
<summary>Expand Chapter 5</summary>

## 5.1 Fine-Tune YOLOv8-nano on Your Synthetic Drone Images (≤1.5h)

<details>
<summary>Expand 5.1</summary>

> **What this subchapter does:** trains the detector. Training one from zero would need far more images than you have, so you start from **YOLOv8n**, a detector Ultralytics already trained on a large public photo collection covering 80 everyday object types. It already knows how to find edges, shapes and objects in general. This subchapter continues its training on your drone images (this is called **fine-tuning**) until it specialises in one class, `drone`. Step 1 runs the training; Step 2 reads its scores. The result is `best.pt`, the best-scoring version of the trained network, which 5.2 tests on chase footage and converts to ONNX.

### Why the nano size

YOLOv8 comes in five sizes, from n (nano: smallest and fastest) to x (largest and most accurate). This tutorial uses nano because the detector has to run on every control step. On the real drone (Chapter 7.2) the control loop runs 20 times a second, which leaves 50 ms per pass for everything; a slower detector delays every command. Nano has about 3 million parameters (the adjustable numbers inside the network) and finds an object in a few milliseconds. The larger sizes pay off on scenes with many kinds of objects; here there is one.

### Step 1 — Run the training

<details>
<summary>Expand Step 1</summary>

> **Environment:** `drone_vision`

This step starts the training. The command gives YOLO three things: the `drone.yaml` from 4.3 (where the images are), the starting model `yolov8n.pt` (downloaded automatically the first time), and how long to train (`epochs=100`: 100 full passes through all training images). Everything YOLO produces goes into a new folder named after `name=`, here `runs\detect\drone_v1\`.

*Run from:* `C:\projects\drone_pursuit\drone_pursuit` — *output lands in:* `C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v1\`
```bat
conda activate drone_vision
cd C:\projects\drone_pursuit\drone_pursuit
yolo detect train data=C:\projects\drone_pursuit\drone_pursuit\data\yolo\drone.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16 name=drone_v1
```
-> This command trains the drone detector: it starts from YOLOv8n and fine-tunes it on your images saved in `C:\projects\drone_pursuit\drone_pursuit\data\yolo\`
- **Train** (learning/fine-tuning): Uses images from `C:\projects\drone_pursuit\drone_pursuit\data\yolo\images\train` and labels from `C:\projects\drone_pursuit\drone_pursuit\data\yolo\labels\train`
- **Test** (during training): Uses images from `C:\projects\drone_pursuit\drone_pursuit\data\yolo\images\val` and labels from `C:\projects\drone_pursuit\drone_pursuit\data\yolo\labels`

About 1.5–2 hours for 100 epochs on roughly 7,000–8,000 images (`drone_v4`: 107 min on an RTX 4090 Laptop GPU). While it runs, open the output folder.

**Every retraining gets a new name.** 5.2 Step 3 may send you back here after adding images. Train again with the next name (`name=drone_v2`, `drone_v3`, …), so earlier results are never overwritten and you can compare runs.

</details>

### Step 2 — Read the metrics

<details>
<summary>Expand Step 2</summary>

> **Environment:** none needed — you are reading the output files.

Training ends with a folder of scores. This step tells you which numbers to read and which values mean the detector is good enough to move on. The question they answer: does the detector find the drone on the validation images, the 15% it never trained on?

*Folder to open:* `C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v1\` (or the name of your latest run)

- **mAP50** | `drone_v1\results.csv`, last row, `metrics/mAP50(B)` | how often the predicted box overlaps the true box by at least 50% | ≥ 0.9
- **mAP50-95** | `drone_v1\results.csv`, last row, `metrics/mAP50-95(B)` | the same, averaged over stricter overlaps up to 95% | ≥ 0.6
- **Loss curves** | `drone_v1\results.png` | box_loss = box position error, cls_loss = "is it a drone" error | both fall steadily, then flatten
- **Training labels** | `drone_v1\train_batch0.jpg` | the training images with their true boxes drawn | every visible drone boxed, label `0`
- **Predictions vs truth** | `drone_v1\val_batch0_labels.jpg` vs `val_batch0_pred.jpg` | true boxes vs the model's boxes on unseen images | predicted boxes sit on the true ones, confidence > 0.5
- **Confusion matrix** | `drone_v1\confusion_matrix_normalized.png` | share of drones found, missed, or false alarms | drone→drone ≥ 0.9; background cells near 0
- **Precision-recall curve** | `drone_v1\BoxPR_curve.png` | trade-off between false alarms and misses | curve hugs the top-right corner
- **F1 curve** | `drone_v1\BoxF1_curve.png` | balance of precision and recall at each confidence level | peak ≥ 0.9

If mAP50 comes in below 0.8, the cause is almost always the data rather than the hyperparameters: check 4.3's drop rate, re-run the box spot-check, and confirm the training set actually contains hard cases such as a distant drone against ground clutter.

</details>

> ✅ **Checkpoint 5.1** — mAP50 ≥ 0.9 on val; `val_batch0_pred.jpg` shows tight, confident boxes.

#### OBSERVED RESULTS

The detector was trained several times while writing this tutorial. Each run added the images that the previous run's arena test (5.2 Step 3) showed were missing:

| Run | Raw frames | What was added | Epochs | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| `drone_v2` | 6,500 | partner's 5,000 standard frames + 1,500 bird frames | 60 | 0.972 | 0.754 |
| `drone_v3` | 8,500 | + 2,000 ground-view frames (camera above the drone, grey floor behind it) | 100 | 0.975 | 0.761 |
| `drone_v4` | 9,500 | + 1,000 small-drone frames (10–26 px wide, near the edges, ground and sky behind) | 100 | **0.979** | **0.754** |

The detailed results below are from `drone_v4`, the detector used from 5.2 Step 4 onward.

**Input** (`drone_v4`):
- 9,500 raw frames: 5,000 standard + 1,500 with birds + 2,000 ground-view + 500 small drones against the ground + 500 small drones against the sky
- Dropped 1,431 (15%) in 4.3: drones too small or too thin to label, and frames from one drone model that produces broken boxes
- Kept 8,069: 7,523 with a drone + 546 background images (no drone, to teach the detector what isn't a drone)
- Train-test split: 6,859 training images (85%), 1,210 validation images (15%)
- Run: `runs\detect\drone_v4` · YOLOv8n · 100 epochs (107 min) · 1 class: `drone`

**Results** (`best.pt`, from the best epoch, 90):

| Metric | Target | Result |
|---|---|---|
| mAP50 | ≥ 0.9 | **0.979** ✅ |
| mAP50-95 | ≥ 0.6 | **0.754** ✅ |
| Precision / Recall | — | 0.979 / 0.953 |

---

**1. mAP50-95 (Mean Average Precision at 0.50 and 0.95 Intersection over Union)**

**What they mean and measure**
They are overall detector scores from 0 to 1. A box counts as correct when it overlaps the true box enough. In mAP50, "enough" means 50% overlap, so it asks "did it find the drone?". mAP50-95 averages ten stricter overlap levels, from 50% up to 95%, so it also asks "is the box drawn tightly?".

**What a good result is, and why**
mAP50 ≥ 0.9 and mAP50-95 ≥ 0.6. mAP50-95 is always lower, because a 95% overlap is very hard to hit, especially on boxes only a few pixels wide.

**What was observed, and what it means**
mAP50 = 0.979 and mAP50-95 = 0.754, both clearly above target. The detector finds almost every drone and draws reasonably tight boxes.

Compared with `drone_v3`, mAP50 went up (0.975 → 0.979) and mAP50-95 went slightly down (0.761 → 0.754). Both make sense: the validation set now contains many more 10–26 px drones. The detector finds them (mAP50 up), but on a drone 12 px wide, a box off by 2 px already misses the stricter overlap levels (mAP50-95 down a little). The gap between the two numbers is expected for the same reason.

---

**2. Loss curves**

**What they mean and measure**
A loss is the model's error score, and lower is better. There are three:

- **box loss:** how far off the boxes are;
- **cls loss:** how sure it is that an object is a drone;
- **dfl loss:** how precise the box edges are.

`train/` losses are measured on images the model learns from. `val/` losses are measured on images it never trains on.

**What a good result is, and why**
Both train and val losses should go down and flatten out, with val following train closely. If train keeps falling while val turns upward, the model is **overfitting**: memorising its training photos instead of learning what a drone looks like. Val losses are the honest ones, because they come from unseen images.

**What was observed, and what it means**
All six losses fall and flatten:

- cls loss 2.03 → 0.36 (train) and 1.13 → 0.37 (val);
- box loss 1.38 → 0.78 (train) and 1.25 → 0.80 (val);
- dfl loss 0.98 → 0.82 (train) and 0.93 → 0.82 (val);
- the val losses flatten from about epoch 85 and never turn upward, so there is **no overfitting**.

Two details in the curves are normal:

- **The spike at epochs 2–5** (val box loss briefly up to 1.87, mAP50 briefly down to 0.50). During the first 3 epochs, YOLO "warms up": it raises its learning speed step by step, and the first large steps overshoot before settling. It recovers within a few epochs.
- **The sudden drop in the three train losses near epoch 90.** For the last 10 epochs, Ultralytics switches off **mosaic** (training on four photos pasted into one), so the training photos become easier. The val losses don't jump, because they never use mosaic. mAP50-95 peaks at epoch 90 (0.754); that epoch is the one saved as `best.pt`.

<img width="2353" height="1156" alt="image" src="https://github.com/user-attachments/assets/5837cec1-6c42-42f5-8e5d-2ae55f29a554" />


---

**3. Confusion matrix**

**What it means and measures**
A table comparing what the model predicted (rows) with the truth (columns):

- **drone/drone:** True positives: drones correctly found;
- **background row:** False negatives: real drones it missed;
- **background column:** False positives: false alarms, where it boxed something that wasn't a drone.
(A detection model doesn't count true negatives)

**What a good result is, and why**
A big drone/drone count, and small numbers in the two error cells.

**What was observed, and what it means**
Of 1,140 drones in the 1,210 validation images:

- **1,111 found**: True positives (97%);
- **29 missed**: False negatives (3%);
- **55 false alarms**: False positives.

The found and missed shares match `drone_v3`'s (97% and 3%), although the validation set now holds many more tiny drones. The 55 false alarms are spread over 1,210 images that include birds and busy ground. In the arena test (5.2 Step 3), which is what matters, `drone_v4` made 1 false alarm in 85 frames without a drone.

<img width="2007" height="1806" alt="image" src="https://github.com/user-attachments/assets/3608ea31-9be9-48dc-9fca-aa7f9b822e2c" />

---

**4. Precision-Recall curve**

**What it means and measures**
- **Precision:** of the boxes it drew, how many were real drones (True positives).
- **Recall:** of the real drones, how many it found (To get a higher recall, you need to loosen up precision - accept having some false positives and vice-versa).

The curve shows the trade-off between the two as the confidence threshold slides from strict to loose. mAP50 is the area under this curve.

**What a good result is, and why**
The ideal curve hugs the top-right corner: precision stays near 1.0 while recall climbs toward 1.0, then drops off as late as possible. A curve that sags early means the model can only find more drones by also making many mistakes. A square-shaped curve means you get high precision and high recall at the same time.

**What was observed, and what it means**
The curve is almost square:

- precision stays at about 1.0 up to about 85% recall, and above 0.98 up to about 95%;
- it then falls steeply at about 97–98% recall;
- area under the curve = **0.979** (mAP50).

So **the detector finds 95% of drones with almost no false alarms**. The last 2–3% it can never find are the smallest or most hidden drones; no threshold setting recovers them.

<img width="2173" height="1443" alt="image" src="https://github.com/user-attachments/assets/51411200-411d-42ad-8c43-c2768d10c19a" />


---

**5. F1-Confidence curve, with the Precision and Recall curves**

**What it means and measures**
F1 combines precision and recall into one score, which is high only when both are high. The curve shows F1 at every confidence threshold (the minimum score a box needs before it's reported). Its peak marks the threshold that best balances catching drones against avoiding false alarms. The separate Precision and Recall curves show each side on its own.

**What a good result is, and why**
A high peak (≥ 0.9), on a wide, flat plateau. The flat part matters: it means the exact threshold chosen isn't critical, so small differences between training images and the real chase won't push the detector off a cliff. Ideally, the threshold used in the pipeline sits on that plateau, close to the peak.

**What was observed, and what it means**
F1 peaks at **0.97 at confidence 0.471**, and stays above about 0.93 across the whole range from 0.1 to 0.65.

The two side curves show what happens on each side of the peak:

- **Precision** (`BoxP_curve.png`) rises with the threshold: about 0.97 at 0.4, and 1.00 from 0.84. A strict threshold almost never boxes something that isn't a drone.
- **Recall** (`BoxR_curve.png`) falls with the threshold: 0.98 at the loosest setting, about 0.96 at 0.4, then dropping fast above 0.55. A strict threshold misses more drones.

This pipeline uses **0.4**, both in `vision_bridge.py` and in `score_arena_frames.py`. The peak moved from 0.39 (`drone_v3`) to 0.47, but 0.4 is still on the flat top, where F1 differs from the peak by less than 0.01. So no change is needed. Keeping 0.4 also slightly favours recall, which suits the chase: a missed attacker costs more than an occasional false box.

Above about 0.7, F1 collapses, because recall drops sharply. Never raise the threshold that high.

<img width="2166" height="1435" alt="image" src="https://github.com/user-attachments/assets/b6a922f0-a340-4199-8748-37c1759dc259" />


---

**6. Training labels (`labels.jpg`)**

**What it shows**
Four summaries of every training box: how many there are (top left), their sizes overlaid on one another (top right), where their centres sit in the picture (bottom left), and their width against their height (bottom right).

**What was observed, and what it means**
- **6,383 drone boxes**, all class `drone`: about 690 more than `drone_v3`'s 5,692, from the small-drone batches.
- **Most boxes are tiny.** The width-height plot is darkest at about 2–5% of the picture's size, which is 13–32 px at 640 px wide: the far drones the chase depends on.
- **The centre plot still shows one bright dot in the middle.** The standard and bird batches always put the drone in the centre of the photo. The ground-view and small-drone batches place most of their drones anywhere in the picture, but they are spread so thinly that each spot gets only a few, and they barely show next to the thousands at the centre.

<img width="1506" height="1552" alt="image" src="https://github.com/user-attachments/assets/cdf54c3f-7e3c-4d3a-bdf8-c66609bbc544" />


---

**caveats**:

- **These scores come from validation images made by the same generator** as the training images, so they share its habits: mostly centred drones, the same backgrounds, the same drone models. A detector can score well here and still miss the attacker in the pursuit arena.

The real exam is **5.2 Step 3**: it uses frames from the defender's own camera, with the attacker off-centre, at real chase distances, against the arena's floor and sky.

</details>

---

## 5.2 Test the Detector on Arena Frames and Export It to ONNX (≤1.5h)

<details>
<summary>Expand 5.2</summary>

> **What this subchapter does:** 5.1 scored the detector on images from the same generator it trained on. The pursuit arena from Chapters 2–3 looks different: other lighting, other backgrounds, and the attacker usually far away and small. A detector can score well in 5.1 and still miss the attacker there. So Step 1 attaches a camera to the defender, Step 2 records 200 frames from it during simulated chases, Step 3 runs the detector on them to see where it fails, and Step 4 converts it into `drone_detector.onnx` so Chapter 6 can run it inside `env_drone`. If Step 3 shows gaps, you go back to 4.2 for a targeted batch of images, retrain in 5.1, and test again.

### Step 1 — Attach a camera to the defender and capture chase frames

<details>
<summary>Expand Step 1</summary>

> **Environment:** `env_drone` — this runs Isaac Lab to capture the frames.

Until now, the defender had no camera in our simulations. We generated synthetic drone images from different vantage points but not necessarily from the point of view of a camera placed on the defender drone. This chapter places a virtual camera on the defender drone in the simulation, so we can run the simulation and generate attacker drone images from the defender's angle.
Why?: we will use these images to test whether the model can identify drones filmed from a defender camera's angle just as well as the generated images it trained on

*Run from:* `any folder`
```bat
mkdir C:\projects\drone_pursuit\drone_pursuit\data\arena_frames
```

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`


```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: the imports at the top of the file ─────────────────────────────

from __future__ import annotations                  # ← EXISTING

# ▼▼▼ INSERT HERE! ▼▼▼
import carb                 # reads whether Isaac Sim started with --enable_cameras
# ▲▲▲ END OF INSERT ▲▲▲
import gymnasium as gym                             # ← EXISTING
import math                                         # ← EXISTING
import torch                                        # ← EXISTING

# ... other existing imports ...
from isaaclab.utils.math import subtract_frame_transforms, quat_apply   # ← EXISTING, from 3.1

# ▼▼▼ INSERT HERE! ▼▼▼
from isaaclab.sensors import TiledCamera, TiledCameraCfg
# ▲▲▲ END OF INSERT ▲▲▲


# ── SECTION: class QuadcopterEnvCfg, directly below capture_ttc_s ───────────
# ──          (must sit BELOW cam_width, cam_height and cam_focal_mm,        ─
# ──           because the camera block reads those three values)          ─

    capture_ang_size = 0.19      # ← EXISTING, from 3.3 Step 4
    capture_ttc_s = 0.27         # ← EXISTING, from 3.3 Step 4

    # ▼▼▼ INSERT HERE! — the camera that RENDERS (3.1 Part E only described it) ▼▼▼
    tiled_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/body/front_cam",       # rides on the defender
        offset=TiledCameraCfg.OffsetCfg(pos=(0.04, 0.0, 0.01), rot=(1.0, 0.0, 0.0, 0.0),
                                        convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=cam_focal_mm,           # linked to 3.1 Part E
                                         horizontal_aperture=cam_aperture_mm, # linked to 3.1 Part E
                                         clipping_range=(0.05, 30.0)),
        width=cam_width, height=cam_height,                                   # linked to 3.1 Part E
    )
    # ▲▲▲ END OF INSERT ▲▲▲


# ── SECTION: class QuadcopterEnv, method _setup_scene ───────────────────────

    # Builds the world once, before the simulation starts. It creates the drone from the recipe, 
    # adds a floor and a light, and then duplicates the whole arrangement thousands of times
    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self._attacker = Articulation(self.cfg.attacker)               # NEW: register the attacker on the scene

        # ▼▼▼ NEW! - adding a camera to the defender drone, ONLY when the run asked for cameras ▼▼▼
        # Isaac Lab sets "/isaaclab/cameras_enabled" when a script starts with --enable_cameras
        # (capture_arena_frames.py and vision_pursuit_demo.py always do). Without it, no camera
        # is built, so training, play.py and the demos can run any number of arenas.
        if carb.settings.get_settings().get("/isaaclab/cameras_enabled"):
            # The camera works with ONE arena only: the other arenas are copied in Fabric
            # (clone_in_fabric=True), where the camera cannot find them.
            if self.cfg.scene.num_envs > 1:
                raise ValueError(
                    f"The defender's camera works with ONE arena only, but num_envs = "
                    f"{self.cfg.scene.num_envs}. Use --num_envs 1, or run without --enable_cameras."
                )
            self._camera = TiledCamera(self.cfg.tiled_camera)
            self.scene.sensors["camera"] = self._camera
        # ▲▲▲ END OF INSERT ▲▲▲

        self.scene.articulations["robot"] = self._robot
        self.scene.articulations["attacker"] = self._attacker          # NEW: register the attacker on the scene

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)
```
The camera is built only when the run starts with `--enable_cameras`, so training and the earlier chapters keep running many arenas.

**Why the camera reads `cam_focal_mm`, `cam_aperture_mm`, `cam_width` and `cam_height` instead of typing numbers.** The policy was trained on readings calculated with those four values (3.1 Part E). If the rendered camera used different ones, the same attacker would appear at a different size and position in the image than the policy expects, and Chapter 6.1 Step 2 would report a constant-factor disagreement. Linking them means that if you change a value in 3.1 Part E after measuring your Tello, the rendering camera changes with it. This only works because the camera block sits below those four lines in the same class. Python reads a class from top to bottom, so placing it above them gives a `NameError`.

Nothing else in 5.2 Step 1 changes: the `mkdir` line, the *File to edit* line and the `tiled_camera` config section stay as they are.

</details>

### Step 2 — Record frames from the defender's camera during a chase

<details>
<summary>Expand Step 2</summary>

> **Environment:** `env_drone` — this runs Isaac Lab.

Step 1 gave the defender a camera, but nothing saves what it sees yet. This step creates a script, `capture_arena_frames.py`, that runs chases with your trained policy and saves a picture from the defender's camera every quarter of a second, until it has 200. Each file name records the attacker's true distance and whether it was in view, for example `frame_012_d03.45m_v1.png` means 3.45 m away and in view (`v0` = out of view). Step 3 uses those tags to show at which range the detector starts missing.

**Why 200 pictures.** Step 3 reports a found rate per distance range. With 40 pictures, the 2–5 m range held only 4 of them, so a single miss moved its rate by 25 points. With 200, it holds about 50, and each picture moves the rate by about 2 points.

The script also writes a small table, `readings.csv`, next to the pictures. For each picture it stores two kinds of information:

- **What the simulator *calculated* for that moment:** where the attacker should appear in the picture and how big (`bx`, `by`, `asz`, `visible`). Chapter 6.1 compares these with readings measured from the pictures, so the same pictures serve both chapters.
- **What the picture *really* contains:** how many pixels the attacker covers and the tight box around them (`drone_px`, `box_x`, `box_y`, `box_w`, `box_h`). The camera learns this from a second output, `instance_id_segmentation_fast`, which labels every pixel with the object it shows. From that box the script decides whether the attacker is big enough to grade (`gradeable` = 1). It uses the same limit 4.3 uses for training labels: at least 10 px long and 4 px thick. A smaller drone is a speck that no detector can be expected to find, so Step 3 leaves it out of the score.

For the calculated readings to match the picture, the calculation must use the width of the drone actually drawn on screen. Since 3.2B, training pretends the attacker has a random width every episode, while the 3D model is always the same Crazyflie. So during this capture only, the script locks that width to the Crazyflie's, 0.13 m. Likewise, the extra camera output is switched on inside this script only. Neither changes your training settings.

**Two problems the script prevents.**

- **Pictures from a restart step.** When a chase ends, Isaac Lab restarts it within the same step. The camera picture of that step is taken *before* the restart, but the readings are calculated *after* it. Such a picture shows the end of the old chase while its readings describe the start of the new one. NVIDIA's documentation confirms that by default no render step is performed after a reset, so sensor data collected after a reset is stale. The script therefore skips every step in which a chase ended.
- **Smeared pictures.** By default, Isaac Lab renders cameras with DLSS, which builds each picture from a lower-resolution image plus previous frames. When the defender turns quickly, parts of the previous frame show through: doubled floor lines, blurred drone edges. Running with `--rendering_mode quality` removes most of this. That option is added to every Isaac Lab script by `AppLauncher.add_app_launcher_args(parser)`, so the script needs no code for it.

*Run from:* `any folder`
```bat
mkdir C:\projects\drone_pursuit\drone_pursuit\scripts\demo
```

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\capture_arena_frames.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\demo\capture_arena_frames.py
# ── NEW file — the whole content, nothing to insert into.
# ── Loads : your Ch.3 checkpoint, passed on the command line
# ── Writes: data\arena_frames\frame_XXX_dDD.DDm_vN.png        (clean, for the detector test in 5.2)
# ──         data\arena_frames\readings.csv                     (the calculated readings, for 6.1 Step 2,
# ──                                                              plus the drone's real pixels, for 5.2 Step 3)
# ──         data\arena_frames_check\frame_XXX_dDD.DDm_vN.png  (red box = where the attacker should be,
# ──                                                              green box = the pixels the attacker really covers)
# ──   v1 = attacker in the camera's view right now, v0 = out of view (or too small to detect)
# ── EDITED after drone_v3's 5.2 test:
# ──   1. skips the picture of any step in which a chase ended (the picture showed the old chase,
# ──      the readings the new one)
# ──   2. the camera also records which object each pixel shows, so every row says how many pixels
# ──      the attacker really covers and whether it is big enough to grade (same 10 x 4 px rule as
# ──      convert_to_yolo.py uses for training labels)

import argparse, os, csv
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)   # your Ch.3 best_agent.pt
parser.add_argument("--num_frames", type=int, default=200)     # ← EDITED: 200 (was 40), so each distance row has enough frames
parser.add_argument("--every", type=int, default=5)            # 1 picture every 5 control steps = 0.25 s at 20 Hz
parser.add_argument("--out", type=str,
                    default=r"C:\projects\drone_pursuit\drone_pursuit\data\arena_frames")
parser.add_argument("--fixed_span", type=float, default=0.13)  # attacker width used in the calculation, metres.
                                                               # 0.13 = the Crazyflie drawn on screen, so the
                                                               # calculated size matches the picture (6.1 Step 2).
                                                               # Pass 0 to keep 3.2B's random width instead.
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True                                     # the camera renders nothing without this
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw
from skrl.utils.runner.torch import Runner
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry
import drone_pursuit.tasks  # noqa: F401  (registers your task)

TASK = "Template-Drone-Pursuit-Direct-v0"
SEG = "instance_id_segmentation_fast"                          # ← NEW: per pixel, the ID of the object it shows
MIN_LONG, MIN_THIN = 10, 4                                     # ← NEW: same limits as convert_to_yolo.py

env_cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
env_cfg.scene.num_envs = 1                                     # one chase is enough
if args.fixed_span > 0:                                        # lock the width: same in the calculation as on screen
    env_cfg.attacker_span_range = (args.fixed_span, args.fixed_span)
# ← NEW: for this capture only, the camera also outputs object IDs (training settings unchanged)
env_cfg.tiled_camera.data_types = ["rgb", SEG]
env_cfg.tiled_camera.colorize_instance_id_segmentation = False # plain ID numbers, not colours
env = gym.make(TASK, cfg=env_cfg, render_mode=None)
raw_env = env.unwrapped                                        # to reach the camera and the true distance
env = SkrlVecEnvWrapper(env)

# rebuild the skrl agent exactly as train.py does, then load your checkpoint
agent_cfg = load_cfg_from_registry(TASK, "skrl_cfg_entry_point")
runner = Runner(env, agent_cfg)
runner.agent.load(args.checkpoint)
runner.agent.set_running_mode("eval")

check_dir = args.out + "_check"
os.makedirs(args.out, exist_ok=True)
os.makedirs(check_dir, exist_ok=True)


def attacker_pixels():
    """← NEW: the attacker's real footprint in this picture: pixel count and tight box (or None)."""
    seg = raw_env._camera.data.output[SEG][0, ..., 0]           # (480, 640) object ID per pixel
    info = raw_env._camera.data.info[SEG]
    if isinstance(info, list):                                  # some versions keep one dict per camera
        info = info[0]
    ids = [int(k) for k, path in info["idToLabels"].items() if "/Attacker" in str(path)]
    if not ids:
        return 0, None
    mask = torch.isin(seg, torch.tensor(ids, device=seg.device, dtype=seg.dtype)).cpu().numpy()
    count = int(mask.sum())
    if count == 0:
        return 0, None
    ys, xs = np.nonzero(mask)
    return count, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


# the answer key for 6.1 Step 2 and 5.2 Step 3: one row per saved picture
csv_file = open(os.path.join(args.out, "readings.csv"), "w", newline="")
writer = csv.writer(csv_file)
writer.writerow(["name", "dist_m", "bx", "by", "asz", "visible",
                 "drone_px", "box_x", "box_y", "box_w", "box_h", "gradeable"])   # ← NEW columns

obs, _ = env.reset()
step, saved = 0, 0
while app.is_running() and saved < args.num_frames:
    with torch.no_grad():
        outputs = runner.agent.act(obs, timestep=0, timesteps=0)
        actions = outputs[-1].get("mean_actions", outputs[0])  # best guess, no random variation
    obs, _, terminated, truncated, _ = env.step(actions)       # ← EDITED: keep the two "chase ended" flags
    step += 1
    if (terminated | truncated).any():                         # ← NEW: a chase ended and a new one began in this step.
        continue                                               #   The picture was taken before the restart,
                                                               #   the readings after it, so the two would not match.
    if step % args.every:                                      # not a saving step: keep flying
        continue

    rgb = raw_env._camera.data.output["rgb"][0].cpu().numpy()  # (480, 640, 3)
    if rgb.dtype != np.uint8:                                  # some versions return 0..1 floats
        rgb = (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
    dist = raw_env._dist[0].item()                             # true distance, metres

    # where the attacker is in the frame RIGHT NOW (no delay, no noise), from 3.1 Part F
    bx_t, by_t, asz_t, vis_t = raw_env._camera_readings()
    bx, by, asz, visible = bx_t[0].item(), by_t[0].item(), asz_t[0].item(), vis_t[0].item()
    v = int(visible > 0.5)

    # ← NEW: what the picture really contains
    drone_px, box = attacker_pixels()
    if box:
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        box_x, box_y = (x0 + x1) / 2, (y0 + y1) / 2
    else:
        bw = bh = 0
        box_x = box_y = -1
    gradeable = int(v == 1 and max(bw, bh) >= MIN_LONG and min(bw, bh) >= MIN_THIN)

    name = f"frame_{saved:03d}_d{dist:05.2f}m_v{v}.png"
    img = Image.fromarray(rgb[..., :3])
    img.save(os.path.join(args.out, name))                     # clean copy: for the detector test
    writer.writerow([name, f"{dist:.3f}", f"{bx:.4f}", f"{by:.4f}", f"{asz:.4f}", v,
                     drone_px, f"{box_x:.1f}", f"{box_y:.1f}", bw, bh, gradeable])

    check = img.copy()                                         # marked copy: for you to look at
    draw = ImageDraw.Draw(check)
    if v:
        W, H = img.size
        xc, yc = W / 2 + bx * W / 2, H / 2 + by * H / 2        # bearing → pixel position
        half = max(asz * W / 2, 6)                             # at least 12 px wide, so you can see it
        draw.rectangle([xc - half, yc - half, xc + half, yc + half], outline=(255, 0, 0), width=2)
    if box:                                                    # ← NEW: the attacker's real pixels
        draw.rectangle([x0 - 2, y0 - 2, x1 + 1, y1 + 1], outline=(0, 200, 0), width=1)
    check.save(os.path.join(check_dir, name))

    print(f"saved {name}  bx={bx:+.2f} by={by:+.2f} size={asz:.3f}  "
          f"drone {drone_px} px, box {bw}x{bh}, gradeable {gradeable}", flush=True)
    saved += 1

csv_file.close()
print(f"done — {saved} frames and readings.csv in {args.out}", flush=True)
env.close()
app.close()
```

*Run from:* `any folder` — *checkpoints live in:* `C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct`

Use the best checkpoint from Chapter 3.3 Step 3, whose path you recorded in `project_notes.txt`:

```bat
conda activate env_drone
python C:\projects\drone_pursuit\drone_pursuit\scripts\demo\capture_arena_frames.py --checkpoint C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\<run-folder>\checkpoints\best_agent.pt --num_frames 200 --headless --rendering_mode quality
```

For example, with the run used while writing this tutorial:

```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\demo\capture_arena_frames.py --checkpoint C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\2026-09-30_13-27-20_ppo_torch\checkpoints\best_agent.pt --num_frames 200 --headless --rendering_mode quality
```

The width lock (`--fixed_span`) is on by default at 0.13 m, so the command needs no extra option for it. If `--rendering_mode` is rejected, your Isaac Lab version doesn't have it: run `capture_arena_frames.py --help` to check, and leave the option out.

**Before capturing again** (for example after retraining the detector), rename or delete the old folders. Otherwise, files with old names stay mixed in with the new ones:

```bat
ren C:\projects\drone_pursuit\drone_pursuit\data\arena_frames arena_frames_old
ren C:\projects\drone_pursuit\drone_pursuit\data\arena_frames_check arena_frames_check_old
```

The script stops by itself after 200 pictures. Because it saves at regular intervals across several chases, the pictures cover the whole approach: far, mid-range and close. The same policy flies the same way every run, so a new capture repeats the same chases. That makes before/after comparisons between two detectors fair.

Open `data\arena_frames\` and check three things:

- **Distances range from several metres down to under one.** If every distance is tiny, the chases are too short: raise `--every` to 10 and run again.
- **Many pictures are tagged `v1`.** About half is normal. At the start of each chase the attacker is often beside or behind the defender, so those pictures are tagged `v0`.
- **`readings.csv` is there**, with 201 lines: one header line, then one line per picture. Its header ends with `gradeable`.

Then open `data\arena_frames_check\`. Each `v1` picture shows two boxes:

- **Red box:** where the *calculated* readings put the attacker. It is drawn at least 12 px wide so you can always see it, so it is often looser than the drone.
- **Green box:** the attacker's *real* pixels in the picture. It hugs the drone.

The two boxes should overlap on the attacker. A red box far from its green box, or a `v1` picture with no green box, would mean picture and readings disagree.

In the terminal output, out-of-view pictures can show very large readings, such as `bx=-53.29`. That is expected: when the attacker is beside or behind the defender, the calculation divides by a tiny forward distance. Those pictures are tagged `v0`, so no later step treats them as sightings.

⚠️ If the script fails at `runner.agent.act(...)` or at loading the checkpoint, the cause is usually the skrl version. Compare those lines with your own `scripts\skrl\play.py`, which loads the same checkpoint successfully, and copy its version of them. If it fails in `attacker_pixels()`, the segmentation output is laid out differently in your Isaac Lab version; the error message shows which line.

**Check the capture automatically.** A short script tests every picture against its readings, and compares sharpness with an earlier capture if you kept one.

> **Environment:** `drone_vision`

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\check_capture.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\demo\check_capture.py
# ── NEW file — the whole content, nothing to insert into.
# ── Environment: drone_vision
# ── Checks the arena frames made by the new capture_arena_frames.py:
# ──   1. RESTART BUG: does every picture agree with its readings?
# ──      - no two rows with identical readings (the old bug repeated the chase's start position)
# ──      - in view (v1): the drone's real pixels (green box) sit where the readings say (red box)
# ──      - in view (v1): the picture really contains the drone
# ──   2. PICTURE QUALITY: average sharpness of the new pictures, and of an old folder if given.
# ──      Sharper = higher number. Smeared, doubled grid lines lower it.
# ── Usage:
# ──   python check_capture.py                                   (restart check + new sharpness)
# ──   python check_capture.py --old data\arena_frames_old       (also compares with the old pictures)
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(r"C:\projects\drone_pursuit\drone_pursuit")
parser = argparse.ArgumentParser()
parser.add_argument("--new", type=str, default=r"data\arena_frames")
parser.add_argument("--old", type=str, default=None)      # optional: the earlier capture, for the sharpness comparison
args = parser.parse_args()
NEW = BASE / args.new
W, H = 640, 480

with open(NEW / "readings.csv", newline="") as f:
    rows = list(csv.DictReader(f))
if "gradeable" not in rows[0]:
    raise SystemExit("STOP: readings.csv has no 'gradeable' column, so these frames came from the OLD capture script")

# ── 1a. identical readings ────────────────────────────────────────────────────
print("1. RESTART BUG")
keys = Counter((r["dist_m"], r["bx"], r["by"]) for r in rows)
repeats = [k for k, n in keys.items() if n > 1]
print(f"   identical readings repeated: {len(repeats)}   (want 0)")
for k in repeats:
    names = [r["name"] for r in rows if (r["dist_m"], r["bx"], r["by"]) == k]
    print(f"      {', '.join(names)}")

# ── 1b/1c. picture vs readings ────────────────────────────────────────────────
far_apart, missing = [], []
for r in rows:
    if r["visible"] != "1":
        continue
    if int(r["drone_px"]) == 0:                            # readings say "in view", picture has no drone
        missing.append(r["name"])
        continue
    xc = W / 2 + float(r["bx"]) * W / 2                    # red box centre: where the readings put the drone
    yc = H / 2 + float(r["by"]) * H / 2
    gx, gy = float(r["box_x"]), float(r["box_y"])          # green box centre: where its pixels really are
    gap = max(abs(gx - xc), abs(gy - yc))
    if gap > max(20.0, float(r["box_w"]), float(r["box_h"])):
        far_apart.append((r["name"], gap))
n_v1 = sum(r["visible"] == "1" for r in rows)
print(f"   in-view frames: {n_v1}")
print(f"   red and green boxes far apart: {len(far_apart)}   (want 0)")
for name, gap in far_apart:
    print(f"      {name}: {gap:.0f} px apart")
print(f"   readings say in view, but no drone in the picture: {len(missing)}   (want 0)")
for name in missing:
    print(f"      {name}")
print(f"   gradeable (at least 10 x 4 px): {sum(r['gradeable'] == '1' for r in rows)} of {n_v1}")


# ── 2. sharpness ──────────────────────────────────────────────────────────────
def sharpness(folder):
    """Average detail per picture: how strongly brightness changes between neighbouring pixels."""
    scores = []
    for png in sorted(folder.glob("frame_*.png")):
        g = np.asarray(Image.open(png).convert("L"), dtype=np.float32)
        lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        scores.append(lap.var())
    return (float(np.mean(scores)), len(scores)) if scores else (0.0, 0)


print("\n2. PICTURE QUALITY (sharpness, higher = sharper)")
s_new, n_new = sharpness(NEW)
print(f"   new: {s_new:8.1f}   ({n_new} pictures)")
if args.old:
    s_old, n_old = sharpness(BASE / args.old)
    print(f"   old: {s_old:8.1f}   ({n_old} pictures)")
    if s_old:
        print(f"   change: {100 * (s_new - s_old) / s_old:+.0f}%   (want clearly positive)")
```

*Run from:* `any folder`
```bat
conda activate drone_vision
python C:\projects\drone_pursuit\drone_pursuit\scripts\demo\check_capture.py --old data\arena_frames_old
```

Leave out `--old data\arena_frames_old` if you have no earlier capture.

**Expected output:** all three restart-bug counts at 0, and, with `--old`, a positive sharpness change. The run used while writing this tutorial:

```
1. RESTART BUG
   identical readings repeated: 0   (want 0)
   in-view frames: 115
   red and green boxes far apart: 0   (want 0)
   readings say in view, but no drone in the picture: 0   (want 0)
   gradeable (at least 10 x 4 px): 111 of 115

2. PICTURE QUALITY (sharpness, higher = sharper)
   new:     68.4   (200 pictures)
   old:     59.3   (40 pictures)
   change: +15%   (want clearly positive)
```

Before the restart fix, 3 of 115 in-view pictures failed this test. All three had identical readings (4.12 m, the start position of a chase), but showed the previous chase: in two, no drone was in the picture at all.

</details>

### Step 3 — Run the detector on those frames and measure where it misses

<details>
<summary>Expand Step 3</summary>

> **Environment:** `drone_vision`

Step 2 produced 200 pictures from the defender's point of view, each labelled with the attacker's true distance and its real pixels. This step answers the question 5.2 exists for: does the detector trained in 5.1 still find the attacker in these pictures, and up to what distance? It does this in two ways. First, YOLO draws its boxes on copies of the pictures, so you can see the hits and misses. Second, a script, `score_arena_frames.py`, grades the detector against the attacker's real pixels.

**1 — See the hits and misses.**

`yolo predict` runs the detector on all 200 pictures and draws a box wherever it is at least 40% sure it sees a drone, labelled with that confidence. It doesn't know where the attacker really is, so it can't say whether a box is right. It is for looking, not for scoring.

*Run from:* `C:\projects\drone_pursuit\drone_pursuit` — *pictures with boxes are saved under:* `C:\projects\drone_pursuit\drone_pursuit\runs\detect\arena_v1\`
```bat
conda activate drone_vision
cd C:\projects\drone_pursuit\drone_pursuit
yolo predict model=C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v1\weights\best.pt source=C:\projects\drone_pursuit\drone_pursuit\data\arena_frames save=True conf=0.4 name=arena_v1
```

`name=arena_v1` keeps each model's pictures in their own folder. Without it, YOLO numbers the folders `predict`, `predict-2`, … and you can't tell which model drew them. For a later model, change both names together: `drone_v4` in `model=` and `arena_v4` in `name=`.

Open the `arena_v1` folder. A box should sit on the attacker, and nowhere else, in most pictures. To check a picture, compare it with the same frame in `data\arena_frames_check\`, which shows where the attacker really is.

**2 — Grade them by distance.**

The scorer runs the detector itself, so it doesn't need the `yolo predict` output. For each picture it:

- **grades only fair pictures:** the attacker must be in view *and* `gradeable` (at least 10 × 4 px). Smaller ones are counted separately as "too small to grade";
- **counts a hit only if a box sits on the attacker's real pixels.** A box elsewhere in the picture doesn't count;
- **checks out-of-view pictures (`v0`) for false alarms;**
- **shows the real confidence of every miss** (below the 0.4 threshold, down to 0.05), and what lower thresholds would give.

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\score_arena_frames.py`

-> in `MODEL`, put the name of the model you are testing

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\demo\score_arena_frames.py
# ── The whole content (replaces the earlier version; diagnose_arena_misses.py is no longer needed).
# ── Environment: drone_vision
# ── Reads: data\arena_frames\*.png and readings.csv (from the new capture_arena_frames.py), best.pt (5.1)
# ── What it does:
# ──   - grades only frames where the attacker is in view AND covers at least 10 x 4 px
# ──     ("gradeable", the same limit convert_to_yolo.py uses for training labels)
# ──   - counts a frame as FOUND only if a box sits on the attacker's real pixels
# ──   - checks out-of-view frames (v0) for false alarms
# ──   - shows what lower thresholds would give, and the real confidence of every miss
import csv
from pathlib import Path
from ultralytics import YOLO

FRAMES = Path(r"C:\projects\drone_pursuit\drone_pursuit\data\arena_frames")
MODEL = r"C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v4\weights\best.pt"   # ← your model
CONF = 0.4                                    # the threshold vision_bridge.py uses
THRESHOLDS = [0.4, 0.3, 0.25, 0.2]
BANDS = [(0, 2), (2, 5), (5, 99)]             # distance ranges in metres
LOW = 0.05                                    # keep almost every box, to read real confidences

model = YOLO(MODEL)
graded, empty, too_small = [], [], 0
with open(FRAMES / "readings.csv", newline="") as f:
    for r in csv.DictReader(f):
        res = model.predict(str(FRAMES / r["name"]), conf=LOW, verbose=False)[0]
        boxes = res.boxes.xywh.cpu().numpy()          # centre x, centre y, width, height (pixels)
        confs = res.boxes.conf.cpu().numpy()
        if r["visible"] != "1":                       # attacker out of view: any box is a false alarm
            empty.append(float(confs.max()) if len(confs) else 0.0)
            continue
        if r["gradeable"] != "1":                     # in view, but too few pixels for any detector
            too_small += 1
            continue
        cx, cy = float(r["box_x"]), float(r["box_y"])
        tol = max(15.0, float(r["box_w"]), float(r["box_h"]))
        on, off = 0.0, 0.0                            # best confidence ON the attacker / ELSEWHERE
        for (x, y, _, _), c in zip(boxes, confs):
            if abs(x - cx) <= tol and abs(y - cy) <= tol:
                on = max(on, float(c))
            else:
                off = max(off, float(c))
        graded.append(dict(name=r["name"], dist=float(r["dist_m"]), w=int(r["box_w"]), h=int(r["box_h"]),
                           bx=float(r["bx"]), by=float(r["by"]), on=on, off=off))

print(f"MISSED AT {CONF} (best confidence on the attacker / elsewhere)")
for g in graded:
    if g["on"] < CONF:
        note = "   <- box in the WRONG place" if g["off"] >= CONF else ""
        print(f"  {g['name']}: on {g['on']:.2f}  elsewhere {g['off']:.2f}   drone {g['w']}x{g['h']} px   "
              f"x {g['bx']:+.2f} y {g['by']:+.2f}{note}")

print(f"\nin view but too small to grade (under 10 x 4 px): {too_small}")
print(f"out-of-view frames: {len(empty)}, false alarms at {CONF}: {sum(c >= CONF for c in empty)}")

print(f"\nAT {CONF}:   distance   graded   found   rate")
for lo, hi in BANDS:
    band = [g for g in graded if lo <= g["dist"] < hi]
    if band:
        hit = sum(g["on"] >= CONF for g in band)
        print(f"            {lo:>2}–{hi:<2} m   {len(band):>6}   {hit:>5}   {hit / len(band):4.0%}")

print("\nthreshold   0–2 m found     2–5 m found     false alarms (v0)")
for t in THRESHOLDS:
    cells = []
    for lo, hi in BANDS[:2]:
        band = [g for g in graded if lo <= g["dist"] < hi]
        hit = sum(g["on"] >= t for g in band)
        cells.append(f"{hit:>3}/{len(band):<3} {hit / max(len(band), 1):4.0%}")
    print(f"   {t:.2f}     " + "    ".join(cells) + f"     {sum(c >= t for c in empty):>3} of {len(empty)}")
```

*Run from:* `any folder`
```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\demo\score_arena_frames.py
```

**How to read it.** The output has four parts:

- **MISSED AT 0.4:** one line per missed attacker. `on` is the detector's best confidence on the attacker: 0.3 means it saw something but wasn't sure; 0.00 means it saw nothing. `elsewhere` above 0.4 means it boxed the wrong spot. `drone W×H px` and `x`, `y` show how big the attacker was and where (−1 to +1, with ±1 at the picture's edges).
- **Too small to grade / false alarms:** specks left out of the score, and boxes drawn in pictures with no attacker in view.
- **AT 0.4:** the found rate per distance range. What matters is the 0–2 m and 2–5 m rows, because the chase is decided at those distances. Target: about 90% or higher in both, with no false alarms. Beyond 5 m the attacker is only a few pixels wide; a low rate there is normal.
- **threshold table:** the same rates at lower thresholds. If a lower threshold gains many hits without adding false alarms, the detector sees the attacker but isn't confident enough. If it gains little, the detector truly doesn't see those attackers, and only more training images help.

**A rate is only as precise as its picture count.** With about 50 pictures in the 2–5 m row, 82% and 90% differ by only 4 pictures; the true rate behind a measured 82% could lie anywhere between about 70% and 90%. Use `--num_frames 800` in Step 2 when you need a firmer number: about 200 pictures in that row narrows it to about ±5 points.

**If a row is low, find out what the misses have in common before adding images.** Open the missed pictures in `data\arena_frames_check\` and look at their sizes, positions and backgrounds in the MISSED lines. Then go back to 4.2 and generate a batch that covers exactly that case. The optional flags of `generate_drone_data.py` exist for this:

| What the misses have in common | Batch to add (4.2 extra batches) |
|---|---|
| Drone against the floor, seen from above | `--ground_view --off_centre 0.8` |
| Small drones (about 10–26 px wide), often near the edges | `--dist_range 2.0 3.5 --size_range 0.10 0.14 --edge_reach 0.95 --off_centre 0.9`, once with `--ground_view` and once with `--sky_view` |
| Boxes on birds | `--birds --no_drone_share 0.3` |

Merge the new batch into `data\raw` (`merge_raw_batches.py`), re-run 4.3, train again in 5.1 with the next `name=`, re-capture (Step 2) and grade again.

**Don't chase every miss.** Some misses can't be fixed with more images: an attacker seen exactly side-on is a line 4–5 px thick with no drone shape, and an attacker cut off by the picture's edge shows only part of itself. Training on such specks would teach the detector to box any dark line, birds included. The real test of whether the detector is good enough is 6.2: does the defender still catch the attacker?

#### OBSERVED RESULTS

Three rounds of training while writing this tutorial (5.1 OBSERVED RESULTS lists their training data):

| Model | Raw frames | What changed from the previous version | Test | 0–2 m | 2–5 m | False alarms | What the misses had in common |
|---|---|---|---|---|---|---|---|
| `drone_v2` | 6,500 | +1,500 bird photos (birds not to box) added to 5,000 standard photos; 60 epochs | 40 pictures, first scorer | 67% (8/12) | 0% (0/4) | 0 | close drones low in the picture, against the grey floor; every far drone |
| `drone_v3` | 8,500 | +2,000 photos seen from above, grey floor behind, drone mostly off-centre; 100 epochs instead of 60 | 200 pictures, first scorer | 93% (57/61) | 69% (37/54) | 0 of 85 | drones under 20 px wide, especially near the edges |
| `drone_v4` | 9,500 | +1,000 small-drone photos (10–26 px), near the edges, ground or sky behind; fairer test (no restart frames, quality rendering, specks not graded) | 200 pictures, current scorer | **95% (58/61)** | **82% (41/50)** | 1 of 85 | side-on slivers 4–5 px thick, mostly near the edges |

The tests differ slightly between rows: `drone_v2` had only 40 pictures, and the first scorer counted a box anywhere in the picture and graded specks too. The trend is still clear. Each targeted batch fixed the problem the previous test found:

- **The ground-view batch fixed the floor problem.** The four close drones `drone_v2` missed against the grey floor, 36–48 px wide, were all found by `drone_v3`, with confidence 0.69–0.85.
- **The small-drone batch raised the 2–5 m row** from 69% to 82%.

**`drone_v4` in detail:**

- **The 9 misses at 2–5 m:** seven are only 4–5 px thick (for example 14×4 px or 24×5 px): drones seen side-on, which look like slivers rather than drones. Six of the nine sit near an edge of the picture.
- **The 3 misses at 0–2 m:** two clear drones near a corner (33×12 px at 1.18 m, and 128×56 px at 0.46 m), plus one at 0.40 confidence, just below the threshold.
- **The 1 false alarm:** a small box on the corner of a floor tile, in one of 85 pictures without an attacker.
- **A lower threshold doesn't help much:** at 0.3 each row gains one picture; at 0.25 a second false alarm appears.

`drone_v4` was accepted as the detector for the MVP. Close range, where the catch happens, is above target. Most far misses are slivers that more images wouldn't fix. A one-picture false alarm steers the defender wrong for a twentieth of a second. 6.2 tests whether these limits matter in a full chase; if they do, come back here.

</details>

### Step 4 — Export the detector to ONNX at 480×640

<details>
<summary>Expand Step 4</summary>

> **Environment:** `drone_vision` for the export, `env_drone` for the test

This step converts `best.pt` into `drone_detector.onnx` and copies it into `models\`. `best.pt` opens only with the Ultralytics library, which lives in `drone_vision`. The chase loop in Chapter 6 runs in `env_drone`, which has no Ultralytics. There, the `.onnx` file runs through onnxruntime, a small library that runs ONNX files without torch. It is the same conversion you tested in 1.3 with the stock model, now applied to your own detector.

Use the model that passed Step 3. While writing this tutorial, that was `drone_v4`.

**1 — Export and copy.**

*Run from:* `C:\projects\drone_pursuit\drone_pursuit` — *the finished model belongs in:* `C:\projects\drone_pursuit\drone_pursuit\models\`
```bat
conda activate drone_vision
cd C:\projects\drone_pursuit\drone_pursuit
yolo export model=C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v4\weights\best.pt format=onnx imgsz=480,640
copy /y C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v4\weights\best.onnx C:\projects\drone_pursuit\drone_pursuit\models\drone_detector.onnx
```
- `yolo export` writes `best.onnx` next to `best.pt`, in the same `weights\` folder.
- `copy /y` puts it in `models\` under the name Chapter 6 expects, replacing an earlier `drone_detector.onnx` without asking.
- For a different model, change `drone_v4` in **both** lines.

**Why `imgsz=480,640` and not plain `640`.** Training letterboxes images internally, which is harmless. At flight time you want the detector's input to be exactly the frame shape you feed it — 640 wide by 480 high — so the rectangle it returns is already in that coordinate space. Exporting square would mean padding every frame and subtracting the padding back out of every box, which is arithmetic with no benefit and one more place for a sign error.

**2 — Test the exported detector inside `env_drone`.**

This is 1.3's smoke test, pointed at your detector. The 1.3 file, `test_onnx.py`, checks the stock `yolov8n.onnx` at 640×640, so it says nothing about `drone_detector.onnx`. This copy, `test_detector_onnx.py`, loads your detector and feeds it one frame of the camera's size, 480×640.

*Create the test file* (no environment needed). Skip this if `test_detector_onnx.py` already exists from an earlier export: the same file tests every new export.

```bat
cd C:\projects\drone_pursuit\drone_pursuit
notepad test_detector_onnx.py
```

Notepad offers to create the file; click **Yes**. Paste this in, save with Ctrl+S, and close:

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\test_detector_onnx.py
# ── NEW file — the whole content, nothing to insert into.
# ── Environment: env_drone
# ── Checks that models\drone_detector.onnx loads and runs with onnxruntime alone
# ──   (no Ultralytics, no torch), with the camera's frame size, 480 x 640.
import numpy as np, onnxruntime as ort

sess = ort.InferenceSession(
    r"C:\projects\drone_pursuit\drone_pursuit\models\drone_detector.onnx",
    providers=["CPUExecutionProvider"],
)
inp = sess.get_inputs()[0]
print("input:", inp.name, inp.shape)

dummy = np.random.rand(1, 3, 480, 640).astype(np.float32)   # one 480x640 frame of random numbers
out = sess.run(None, {inp.name: dummy})
print("output:", out[0].shape)
print("drone_detector.onnx runs inside env_drone")
```

*Run it in `env_drone`:*

```bat
conda activate env_drone
python C:\projects\drone_pursuit\drone_pursuit\test_detector_onnx.py
```

**Expected output:**

```
input: images [1, 3, 480, 640]
output: (1, 5, 6300)
drone_detector.onnx runs inside env_drone
```

- **`[1, 3, 480, 640]`:** the detector accepts one 640×480 colour frame, the same size the defender's camera produces.
- **`(1, 5, 6300)`:** the detector proposes 6,300 candidate boxes per frame. Each is described by 5 numbers: 4 for the box position and size, and 1 for how sure it is that the box contains a drone.

**3 — Confirm it's the new model.** Open `C:\projects\drone_pursuit\drone_pursuit\models\` and check that `drone_detector.onnx` has today's date. An older date means the `copy` line didn't run, and Chapter 6 would still use the previous detector.

**If something is off:**

- **Input reads `[1, 3, 640, 640]`:** the export ran without `imgsz=480,640`. Run step 1 again.
- **Output reads `(1, 84, ...)`:** the stock `yolov8n.onnx` was copied instead of your `best.onnx`. YOLOv8n knows 80 object types, so its output has 84 numbers per box (4 + 80) instead of 5 (4 + 1). Check the path in the `copy` line.
- **`No such file` or `NO_SUCHFILE`:** `drone_detector.onnx` isn't in `models\`. Check that the `copy` line ran without an error.
- **`ModuleNotFoundError: onnxruntime`:** you are in `drone_vision`, not `env_drone`. Run `conda activate env_drone` first.

</details>


> ✅ **Checkpoint 5.2 — MILESTONE: Problem 2 (perception) SOLVED for the MVP**
> 1. `data\arena_frames\` holds 200 defender-camera pictures, spanning far to close distances, plus `readings.csv` (201 lines, ending with a `gradeable` column)
> 2. `check_capture.py` reports 0 repeated readings, 0 far-apart red/green boxes and 0 in-view pictures without a drone
> 3. `score_arena_frames.py` reports about 90% or more found in the 0–2 m row, and as close to 90% as the pictures allow in the 2–5 m row, with no more than an occasional false alarm
> 4. `drone_detector.onnx` loads and runs inside `env_drone`, input `[1, 3, 480, 640]`, output `(1, 5, 6300)`
>
> **Result while writing this tutorial (`drone_v4`):**
>
> | Check | Target | Result |
> |---|---|---|
> | 0–2 m found | ≥ 90% | **95%** (58/61) ✅ |
> | 2–5 m found | ≈ 90% | **82%** (41/50) — accepted for the MVP |
> | False alarms | 0 | **1 of 85** (a floor-tile corner) — accepted for the MVP |
> | Gradeable in-view pictures | — | 111 of 115 |
> | Capture check | 0 / 0 / 0 | 0 / 0 / 0 ✅ |
> | ONNX shapes | `[1, 3, 480, 640]`, `(1, 5, 6300)` | as expected ✅ |
>
> **Known limitations, carried into Chapter 6:** side-on slivers 4–5 px thick at 2–5 m, drones near the picture's edges, and a rare false alarm on floor-tile corners. If 6.2 shows the defender losing the attacker at 2–5 m, or swerving toward the floor, come back to Step 3.

</details>

</details>

</details>
---

# 🏁 MILESTONE 5 — An Object Detector That Finds the Drone in Images It Has Never Seen

<details>
<summary>Expand Milestone 5 — what was achieved and how to demo it</summary>

**What was achieved**

YOLOv8-nano, a small detector that draws a box wherever it sees a drone, was fine-tuned on the synthetic photos (model `drone_v4`). On 1,210 photos it never trained on, it found 97% of the drones. On 200 new pictures from the defender's own camera during chases, it found the attacker 95% of the time within 2 m and 82% at 2–5 m, with 1 false alarm in 85 pictures without a drone. It was exported as `drone_detector.onnx` for the chase loop.

**How the test works: the detector's guess vs the answer key**

| | **The detector's box** (its guess) | **The true box** (the answer key) |
|---|---|---|
| Drawn by | The YOLO model, from the picture's colours and shapes alone | Isaac Sim, which built the scene and knows exactly which pixels show the attacker |
| Can be wrong? | Yes: it can miss the drone or box something else | No |
| Saved in | `runs\detect\arena_v4\` (pictures with its boxes) | `data\arena_frames\readings.csv` (box positions), and as green boxes in `data\arena_frames_check\` |

**Files behind it**

| File | Role |
|---|---|
| `runs\detect\drone_v4\weights\best.pt` | The trained detector |
| `scripts\demo\capture_arena_frames.py` | Recorded the 200 defender-camera pictures and their answer key (5.2 Step 2) |
| `scripts\demo\score_arena_frames.py` | Grades the detector against the answer key |
| `models\drone_detector.onnx` | The exported detector, used by Milestone 6 |

**Run the demo**

> **Environment:** `drone_vision` · **Run from:** `C:\projects\drone_pursuit\drone_pursuit`
>
> Every command below only reads the project's results, or rewrites identical copies. Nothing is lost by running them again.

```bat
conda activate drone_vision
cd C:\projects\drone_pursuit\drone_pursuit
```

**1. Grade the detector live (about 1 minute)**

```bat
python scripts\demo\score_arena_frames.py
```

The detector looks at all 200 chase pictures while the audience watches, and its boxes are compared with the answer key. It prints a report card: the share of pictures where it found the attacker at 0–2 m, 2–5 m and over 5 m, plus false alarms. It draws no pictures and changes no files. **Demo point:** the detector's performance in numbers.

**2. Show the detector's boxes**

```bat
explorer runs\detect\arena_v4
```

Opens the 200 chase pictures with the detector's box and confidence score (0 to 1) drawn wherever it found the attacker. Pictures with no box are misses, or pictures where the attacker was out of view. **Demo point:** what the defender "sees".

**3. Show the answer key next to it**

```bat
explorer data\arena_frames_check
```

Opens the same 200 pictures with Isaac Sim's true box in green. Open the same frame number in both windows to compare guess and truth. (The red box is an older camera-setup check; ignore it.) **Demo point:** proof the detector's boxes are right.

**Optional — re-run the detector on all 200 pictures live (about 1 minute)**

```bat
yolo predict model=C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v4\weights\best.pt source=C:\projects\drone_pursuit\drone_pursuit\data\arena_frames save=True conf=0.4 name=arena_v4 exist_ok=True
```

Rebuilds the pictures in `runs\detect\arena_v4\` (identical to the ones already there). The terminal prints one line per picture, such as `1 drone, 8.2ms`. **Demo point:** speed, a few milliseconds per picture, which matters for a drone that must react quickly.

**Metrics to show** (all in `C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v4\`)

| File | What it shows |
|---|---|
| `results.png` | Training error falls and flattens, with no overfitting |
| `confusion_matrix_normalized.png` | Share of drones found vs missed on the validation photos |
| `BoxPR_curve.png` | Precision vs recall: an almost square curve |
| `val_batch0_labels.jpg` vs `val_batch0_pred.jpg` | True boxes vs the detector's boxes on validation photos |

A picture counts as **found** when the detector's box lands on the true box, **missed** when no box lands there, and a **false alarm** when the detector boxes something in a picture with no attacker.

**How well the boxes fit: IoU and mAP50.** Finding the drone is one question; drawing a box that fits it is another. Box fit is measured with **IoU (intersection over union)**: lay the detector's box over the true box and divide the area they share by the total area they cover together. 1.0 is a perfect fit and 0 means no overlap. On the 1,210 validation photos, YOLO counts a box as correct only when its IoU with the true box is at least 0.5, and summarises the result as **mAP50 = 0.979**: almost every drone was boxed with at least half-overlap, and almost no boxes were drawn where there was no drone. (The stricter **mAP50-95 = 0.754** repeats the test at tighter overlaps, up to 95%.) The arena test above uses a box-centre rule instead, because many arena drones are only 10–30 pixels wide, and a few pixels' offset would fail them on overlap even when the detector clearly found them. 

To show the mAP50 score, run `start runs\detect\drone_v4\BoxPR_curve.png` from `C:\projects\drone_pursuit\drone_pursuit`: the legend reads **all classes 0.979 mAP@0.5**, and the curve hugging the top-right corner shows the detector stays accurate even while finding nearly every drone.

</details>

---

---
# ██ BLOCK F — Connect the Detector to the Policy and Run the Whole Loop in Simulation ██

> 💻 **NO HARDWARE — simulation only.** This is the rehearsal for Block G: the same converter code and the same seven readings run unchanged on the Tello, so any error found here is found without a drone in the air.

<details>
<summary>Expand Block F</summary>

**What this block is for.** The policy (Block C) was trained on attacker readings calculated from the simulator's exact positions. The detector (Block E) works on images. The real drone has no exact positions, only camera images. This block connects the two inside the simulation: the defender's camera renders a frame, the detector draws a rectangle, and new code turns that rectangle into the seven attacker readings the policy expects (defined in 3.1). If the defender still catches the attacker this way, the whole chain works before any hardware is involved.

The only new code is that converter (6.1) and a script that runs the full loop (6.2). The policy, the detector and the camera already exist.

**The files created in this block:**

```
C:\projects\drone_pursuit\drone_pursuit\scripts\demo\vision_bridge.py         ← 6.1
C:\projects\drone_pursuit\drone_pursuit\scripts\demo\vision_pursuit_demo.py   ← 6.2
```

`vision_bridge.py` is imported again, unchanged, by Chapter 7.2's flight script.

---

# Chapter 6 — Feed the Policy Camera Readings Instead of Simulator Truth

> 💻 **NO HARDWARE — simulation only.**

<details>
<summary>Expand Chapter 6</summary>

## 6.1 Write the Converter That Turns a Bounding Box into the Seven Policy Inputs (≤1.5h)

<details>
<summary>Expand 6.1</summary>

> **What this subchapter does:** creates `vision_bridge.py`, the code between the detector and the policy. The detector outputs a rectangle in pixels. The policy expects seven readings, such as how far left or right of the image centre the attacker is and how wide it looks. Because 3.1 already defined those readings in image terms, converting is mostly dividing pixel values by the image width and height. Steps 2 and 3 then check that the converter gives the same seven numbers `_camera_readings()` produced in training, so that if the chase misbehaves in 6.2, you know this file is not the cause.

### What the converter has to do

The detector hands you a rectangle: a centre point and a size, both in pixels. The policy wants the seven readings - where the drone is in the x,y axis (2), drone size (1), how those are changing - deltas (3), and whether it is seen (1) - from §0.4. The whole translation is division by the image dimensions:

```
   the 640-wide camera image
 ┌──────────────────────────────┐
 │              ┌──┐            │   rectangle centre, measured from the
 │              │▪▪│            │   image centre → horizontal + vertical bearing
 │      ·  ·  · │+ │ ·  ·  ·    │
 │              └──┘            │   rectangle width, as a fraction of the
 │                              │   image width → angular size
 └──────────────────────────────┘
   image centre = dead ahead
```

There is still one thing to get wrong here, and Step 2 exists to catch it: the image dimensions you construct the converter with must match the frames you feed it. Construct it for 640×480 and hand it a 960×720 Tello frame without resizing, and every bearing is scaled by 2/3 with no error raised.

### Step 1 — Write the converter file

<details>
<summary>Expand Step 1</summary>

> **Environment:** none needed — you are creating a folder and a file.

This step creates the converter file. It holds two **classes** (Python blueprints for objects that keep data between calls). `DroneDetector` loads `drone_detector.onnx` and, for each frame, returns the single most confident rectangle, or `None` when nothing scores above the 0.4 confidence threshold. `CameraReadingBridge` turns that rectangle into the seven readings. It remembers the previous frame's values for two reasons: to compute the three rates of change (how much each reading moved since the last frame), and to keep the last values when the detector misses, as the policy saw in training whenever the attacker looked too small. Chapter 7.2's flight script reuses both classes unchanged.

*Run from:* `any folder`
```bat
mkdir C:\projects\drone_pursuit\drone_pursuit\scripts\demo
```

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\vision_bridge.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\demo\vision_bridge.py
# ── This is a NEW file — the whole content, nothing to insert into.
# ── Reads : C:\projects\drone_pursuit\drone_pursuit\models\drone_detector.onnx
# ── Imported by: vision_pursuit_demo.py (6.2) and fly_real.py (7.2)

from collections import deque
import numpy as np, onnxruntime as ort


class DroneDetector:
    """Runs the exported YOLO model and returns the single best rectangle."""

    def __init__(self, onnx_path, conf_thresh=0.4):
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.conf = conf_thresh

    def detect(self, rgb_uint8_hwc):
        """480x640x3 uint8 (H, W, C) → (x_center, y_center, width, height) in pixels, or None."""
        x = rgb_uint8_hwc.astype(np.float32) / 255.0        # scale to 0..1
        x = np.transpose(x, (2, 0, 1))[None]                # HWC → 1,C,H,W
        out = self.sess.run(None, {self.input_name: x})[0][0]   # (5, 6300)
        boxes, scores = out[:4, :], out[4, :]
        best = int(np.argmax(scores))
        if scores[best] < self.conf:
            return None                                     # attacker not seen this frame
        return boxes[:, best]


class CameraReadingBridge:
    """Rectangle → the seven numbers the policy was trained on. Holds last value on a miss."""

    def __init__(self, img_w=640, img_h=480):   # MUST match the frame you feed it
        self.img_w, self.img_h = img_w, img_h
        self.bx = self.by = self.asz = 0.0
        self.has_seen = False
        self._growth = deque(maxlen=4)   # last 4 size changes between CONSECUTIVE sightings, to smooth jitter
        self._was_visible = False        # was the attacker seen in the previous picture?

    def update(self, bbox):
        prev = (self.bx, self.by, self.asz)
        if bbox is not None:
            x_c, y_c, w, h = bbox
            self.bx = (x_c - self.img_w / 2) / (self.img_w / 2)     # −1 … +1
            self.by = (y_c - self.img_h / 2) / (self.img_h / 2)     # −1 … +1
            self.asz = w / self.img_w                               #  0 … 1
            self.has_seen = True
            if self._was_visible:                                   # growth only between two real sightings:
                self._growth.append(self.asz - prev[2])             # the jump from "nothing" to a first box is not growth
            self._was_visible = True
            visible = 1.0
        else:
            visible = 0.0                                           # values stay frozen
            self._was_visible = False
            self._growth.clear()                                    # a gap breaks the step-by-step growth series
        d = (self.bx - prev[0], self.by - prev[1], self.asz - prev[2])
        return np.array([self.bx, self.by, self.asz, d[0], d[1], d[2], visible],
                        dtype=np.float32)

    def captured(self, threshold):
        """Camera-only victory condition, using the value calibrated in Chapter 3.3."""
        return self.has_seen and self.asz > threshold

    def time_to_contact(self, dt):
        """Seconds until the drones meet at the current closing speed: size ÷ growth per second.
        Needs no attacker width — a bigger drone looks bigger AND grows faster, so the width cancels.
        dt = seconds between control steps (0.05 at 20 decisions per second)."""
        if len(self._growth) < 2:                                   # needs 3 consecutive sightings
            return float("inf")
        n = len(self._growth)
        growth_per_s = float(np.mean(self._growth)) / dt
        if growth_per_s <= 0:
            return float("inf")                                     # not closing → no contact coming
        # Averaging n steps measures growth as it was ~n steps ago, which adds n×dt to the
        # result. Training's 3.3 Step 4 measured over ONE step (adds 1×dt), so remove the
        # extra (n−1)×dt to stay on the same scale as capture_ttc_s.
        return self.asz / growth_per_s - (n - 1) * dt

    def captured_ttc(self, ttc_threshold_s, dt):
        """Camera-only victory condition that works for any attacker size (3.3 Step 4's capture_ttc_s)."""
        return self.time_to_contact(dt) < ttc_threshold_s
```

> Why time-to-contact needs no attacker width. A drone twice as wide looks twice as big and grows twice as fast as it approaches, so "size ÷ growth per second" cancels the width and leaves only distance ÷ closing speed: the seconds left until contact. Growth is measured only between consecutive sightings, because the jump from "nothing seen" to a first box is not growth. It is averaged over the last 4 pictures to smooth the detector's jitter, and the result is corrected so it stays on the same one-picture-behind scale as the 0.24 s measured in 3.3 Step 4.

</details>

### Step 2 — Compare the converter's output against the training-time projection

<details>
<summary>Expand Step 2</summary>

> **Environment:** `env_drone`

Step 1 wrote the converter, but nothing has proved it gives the policy the same numbers it learned on. In training, `_camera_readings()` (3.1 Part F) calculated the attacker's readings from exact positions. From now on, the policy gets readings measured from camera pictures. If the two disagree, the policy receives numbers that mean something different from what it learned, and no error appears: the chase just gets worse and looks like a training problem.

**Why:** to confirm that, for the same moment, the calculated readings and the readings measured from the picture match.

This step uses the 200 pictures you captured during the chase in Part B, and the calculated readings saved next to them in readings.csv. A new script measures the same readings from each picture, using your detector and the converter, and compares the two..

*Folders involved:* pictures and readings in `C:\projects\drone_pursuit\drone_pursuit\data\arena_frames\` (from 5.2 Step 2), converter in `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\vision_bridge.py`

#### Part A — Create the checking script

<details>
<summary>Expand Part C</summary>

> **Environment:** none needed — you are creating a file.

This step creates a new file, `check_bridge.py`. It runs without Isaac Lab, on the saved pictures only, and has two parts.

- **Part 1 (this step).** For every picture where the attacker is in view, it runs your detector and the converter, then prints the result beside the row from `readings.csv`. It uses a fresh converter for each picture: the pictures are a quarter of a second apart, so the three rates of change would mean nothing here. Only position and size are compared.
- **Part 2 (used in Step 3).** It tests what the converter does when the attacker is out of view.

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\check_bridge.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\demo\check_bridge.py
# ── NEW file — the whole content, nothing to insert into.
# ── Reads  : data\arena_frames\frame_*.png and data\arena_frames\readings.csv (6.1 Step 2 Part B)
# ── Imports: vision_bridge.py, in this SAME folder (scripts\demo\)
# ── NOTE   : no Isaac Lab here — it only reads saved files

import csv
from pathlib import Path
import numpy as np
from PIL import Image
from vision_bridge import DroneDetector, CameraReadingBridge

ROOT = Path(r"C:\projects\drone_pursuit\drone_pursuit")
FRAMES = ROOT / "data" / "arena_frames"
BEAR_TOL = 0.05        # bearings must agree within 0.05 ("a few hundredths")
SIZE_TOL = 0.20        # size must agree within 20 %
FAKE_BOX = np.array([400.0, 200.0, 32.0, 24.0])   # a fake last sighting: right of and above centre

detector = DroneDetector(str(ROOT / "models" / "drone_detector.onnx"))
with open(FRAMES / "readings.csv", newline="") as f:
    rows = list(csv.DictReader(f))


def load(name):
    rgb = np.array(Image.open(FRAMES / name).convert("RGB"))
    assert rgb.shape == (480, 640, 3), f"{name} is {rgb.shape}, the bridge expects (480, 640, 3)"
    return rgb


# ── PART 1 (Step 2): attacker in view — the same moment computed two ways ─────
print("STEP 2 — projected (training) vs bridge (from image)\n")
results = []                                         # (projected, bridge, ok)
for r in rows:
    if r["visible"] != "1":
        continue                                     # out-of-view frames are for Part 2
    box = detector.detect(load(r["name"]))
    if box is None:
        print(f"{r['name']}: detector found nothing, skipped (a 5.2 issue, not a bridge issue)")
        continue
    b = CameraReadingBridge().update(box)[:3]        # fresh bridge: only bx, by, size matter here
    p = np.array([float(r["bx"]), float(r["by"]), float(r["asz"])])
    ok = abs(b[0] - p[0]) <= BEAR_TOL and abs(b[1] - p[1]) <= BEAR_TOL and abs(b[2] / p[2] - 1) <= SIZE_TOL
    results.append((p, b, ok))
    print(f"{r['name']}\n   projected: bx={p[0]:+.3f} by={p[1]:+.3f} size={p[2]:.3f}"
          f"\n   bridge   : bx={b[0]:+.3f} by={b[1]:+.3f} size={b[2]:.3f}   {'OK' if ok else 'MISMATCH'}")

n_ok = sum(ok for _, _, ok in results)
print(f"\nmatching frames: {n_ok} of {len(results)} compared   (need 15 or more)")


def scale(i):                                        # how much bigger the bridge reading is, typically
    v = [b[i] / p[i] for p, b, _ in results if abs(p[i]) > 0.1]
    return float(np.median(v)) if v else float("nan")


print(f"typical ratio bridge/projected:  horizontal {scale(0):+.2f}   vertical {scale(1):+.2f}   "
      f"size {np.median([b[2] / p[2] for p, b, _ in results]) if results else float('nan'):.2f}")
print("   all three near +1.00 → same camera on both sides")
print("   a negative ratio     → that axis is flipped")
print("   all three off by the same factor → field of view differs (focal length / aperture)")
print("   only size off        → --fixed_span differs from the rendered drone's width")

# ── PART 2 (Step 3): attacker out of view — the bridge must hold its last values ─
print("\nSTEP 3 — out-of-view behaviour\n")
out_frames = [r for r in rows if r["visible"] == "0"
              and (abs(float(r["bx"])) >= 1 or abs(float(r["by"])) >= 1)]   # centre outside the picture
if out_frames:
    inputs = [(r["name"], detector.detect(load(r["name"]))) for r in out_frames]
else:
    print("no out-of-view frames were captured — testing a simulated detector miss instead")
    inputs = [("simulated miss", None)]

all_ok = True
n_tested = 0
for name, box in inputs:
    if box is not None:
        # The attacker's centre is outside the picture, but the detector still found a box
        # (part of the drone at the edge, or a false detection). Not a bridge test.
        print(f"{name}: detector found a box, skipped (a 5.2 issue, not a bridge issue)")
        continue
    bridge = CameraReadingBridge()                   # fresh bridge for every picture,
    last = bridge.update(FAKE_BOX)                   # so one picture cannot affect the next
    out = bridge.update(box)
    frozen = np.allclose(out[:3], last[:3])          # bx, by, size held unchanged
    zero_d = np.allclose(out[3:6], 0.0)              # the three rates of change are zero
    ok = out[6] == 0.0 and frozen and zero_d         # visible flag is 0
    all_ok &= ok
    n_tested += 1
    print(f"{name}: visible={out[6]:.0f}  bearings held={frozen}  rates zero={zero_d}  "
          f"{'OK' if ok else 'FAIL'}")

if n_tested == 0:
    all_ok = False
    print("no frames left to test — every out-of-view picture had a detection")
print(f"\nout-of-view check: {'PASS' if all_ok else 'FAIL'}   ({n_tested} frames tested)")
```

</details>

#### Part B — Run the comparison and read the result

<details>
<summary>Expand Part D</summary>

> **Environment:** `env_drone` — it needs onnxruntime and Pillow, both already installed there.

*Run from:* `any folder`

```bat
conda activate env_drone
python C:\projects\drone_pursuit\drone_pursuit\scripts\demo\check_bridge.py
```

Each in-view picture prints two lines, one per method:

```
frame_012_d03.45m_v1.png
   projected: bx=+0.109 by=-0.250 size=0.053
   bridge   : bx=+0.115 by=-0.244 size=0.049   OK
```

Then a summary:

```
matching frames: 27 of 30 compared   (need 15 or more)
typical ratio bridge/projected:  horizontal +1.01   vertical +0.98   size 1.06
```

**Acceptance.**

- **Bearings** (`bx`, `by`): how far left/right and up/down of the image centre the attacker is. They must agree within 0.05.
- **Size:** must agree within about 20%. Some spread is expected, because the drone looks wider when seen corner-on than side-on.

You need at least 15 matching pictures, with distances in their file names ranging from far to close.

**Reading the ratio line.** Each kind of mistake leaves a different fingerprint, so this line tells you where to look:

- **All three near +1.00:** both methods use the same camera. This is the result you want.
- **A negative ratio:** that axis is flipped. Left and right, or up and down, are swapped between `_camera_readings()` and the converter.
- **All three off by the same factor**, for example 0.70: the rendered camera's field of view (how wide the lens sees) differs from the one used in the calculation. Check that `TiledCameraCfg` uses `cam_focal_mm` and `cam_aperture_mm` (see Checkpoint item 2).
- **Only the size off, bearings fine:** 0.13 is not the on-screen drone's real width. Repeat the 5.2 Step 2 capture with `--fixed_span` added, set to the value that brings the size ratio close to 1.00 (for example `--fixed_span 0.11`). Then run this script again. Your real hardware settings do not change.

**Normal exceptions.** A few single mismatches are fine. They usually come from pictures closer than about 1 m, because the calculation measures from the drone's centre while the camera sits 4 cm in front of it. They can also come from a picture taken just as a chase restarted.

A "detector found nothing, skipped" line is a detector miss, already measured in 5.2. It says nothing about the converter.

</details>

</details>

### Step 3 — Test the out-of-view behaviour

<details>
<summary>Expand Step 3</summary>

> **Environment:** `env_drone` — no new command. This is Part 2 of the output you produced in Step 2 Part B.

Step 2 tested the converter while the attacker was visible. The policy also met the opposite case in training: whenever the attacker left the picture or looked too small, its last readings were held unchanged and the visible flag dropped to 0.

**Why:** to confirm the converter does exactly the same when the detector finds nothing. If it reset the bearings to zero instead, that would mean "the attacker is straight ahead", so after losing sight the defender would fly straight on.

Part 2 of `check_bridge.py` first gives the converter one fake sighting, right of and above the centre. Then it feeds it the pictures from 5.2 Step 2 in which the attacker was truly outside the picture. For each one, the converter must report three things:

- **`visible = 0`**
- **The same bearings and size as the fake sighting** ("bearings held")
- **All three rates of change at zero** ("rates zero")

Expected output:

```
STEP 3 — out-of-view behaviour

frame_031_d04.12m_v0.png: visible=0  bearings held=True  rates zero=True  OK
frame_032_d04.60m_v0.png: visible=0  bearings held=True  rates zero=True  OK

out-of-view check: PASS
```

**If a line ends with "← detector saw a drone that is not there",** the detector reported a box in a picture with no attacker in it, such as a false detection on the background. That is a detector problem (go back to 5.2), not a converter problem.

**If it prints "no out-of-view frames were captured",** the policy kept the attacker in sight the whole time. The script then tests a simulated detector miss, which still checks the converter's logic. To also test real empty pictures, repeat the 5.2 Step 2 capture with `--every 10` added. That spreads the 40 pictures over longer chases, which makes it likelier the attacker leaves the picture. Then run Step 2 Part B again.

</details>

> ✅ **Checkpoint 6.1**

> 1. `check_bridge.py` reports **15 or more matching frames**, with distances in the file names ranging from far to close.
> 2. **Field of view identical** on both sides. The ratio line shows all three values near +1.00, and the camera reads the 3.1 values rather than typed numbers. To confirm the second part, run:
>    ```bat
>    findstr /n "focal_length= horizontal_aperture= width=cam_width" C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py
>    ```
>    The lines found must show `cam_focal_mm`, `cam_aperture_mm`, `cam_width` and `cam_height`, not numbers.
> 3. **Out-of-view check: PASS.** Pictures without the attacker produce `visible = 0`, held readings and zero rates of change.
   
</details>

---

## 6.2 Run the Full See-Decide-Act Loop in Simulation (≤1.5h)

<details>
<summary>Expand 6.2</summary>

> **Why this subchapter is needed:** So far each piece has been tested on its own. The policy learned to chase with perfect readings calculated by the simulator. The detector learned to find drones in pictures. In 6.1 the converter turned saved pictures into the right seven readings, one at a time. In a real chase the pieces feed each other in a circle: the defender moves, the next picture changes, the detector draws a new box, and the policy reacts. Small errors, such as a box a few pixels off or a missed detection, can add up inside that circle. If you skipped this test, the first full chase would happen on the real Tello, where a failure could come from any piece and could cost a crash.
>
> **What this subchapter does:** In this step you create a new script, `vision_pursuit_demo.py`, that runs the same chases twice. In the **calculated** round the policy gets its seven readings from the simulator's math, as in training. In the **camera** round the readings come from the rendered camera picture, through the detector and the converter. Everything else is the same. Comparing the two rounds tells you how much catching ability the camera costs. The defender's own speed and tilt come from the simulator in both rounds, as they will come from the Tello's own sensors in Chapter 7.

```
Training (Ch. 3):  simulator's exact positions → perfect 7 readings → policy → flies
Demo (6.2):        camera picture → detector → converter → imperfect 7 readings → policy → flies
```

The question 6.2 answers is: can a pilot trained on perfect readings still catch the attacker when it gets imperfect ones from the camera? The camera’s readings are imperfect in three ways:

- Slightly off. The boxes miss by a few pixels, as you saw in the 6.1 mismatches.
- Sometimes missing. The detector finds nothing in some pictures, like the “detector found nothing” lines.
- Feeding back on themselves. Each move changes the next picture.

### The demo architecture

```
              ┌─────────────────── every control step ───────────────────┐
              │                                                          │
 TiledCamera ─┤→ rgb frame → DroneDetector → rectangle → CameraReadingBridge │
 (on defender)│                    │ (None?)                  │          │
              │                    ▼                          ▼          │
              │        visible = 0, hold last values    7 numbers        │
              │                                               │          │
              │   obs[0:6]  ← simulator (the drone's sensors) │          │
              │   obs[6:13] ← CAMERA ────────────────────────┘          │
              │                        │                                 │
              │                        ▼                                 │
              │                policy.act(obs) → thrust + moments        │
              │                        │                                 │
              │      bridge.captured(capture_ang_size)? → declare win    │
              └──────────────────────────────────────────────────────────┘
```

- **Self-state stays from the simulator, and that is not cheating.** A real drone reads its own velocity and attitude from its inertial sensors, and Chapter 7.2 gets those same six numbers from `get_speed_x` and `get_roll`. Only knowledge about the attacker has to be earned through the camera, and that is exactly what slots 6 to 12 hold.
- **Losing sight is already trained for.** When the detector returns nothing, the converter holds the previous readings and sets `visible = 0` — the pattern the policy met thousands of times during training whenever the attacker fell below the 0.012 detection threshold.

### Step 1 — Write the demo script

<details>
<summary>Expand Step 1</summary>

> **Environment:** none needed to write it; `env_drone` to run it.

This step creates the demo script.

It generates 2 runs: 
- run 1: **calculated**: input for defender: `exact attacker position > converted into 7 image readings (xy axis, size, deltas, drone present or not) > policy > actions.` Shows how well the policy chases when its readings are perfect. That is its best possible score, the baseline.
- run 2: **camera**: input for defender: `its own camera images > detector algorithm > converted into 7 image readings (xy axis, size, deltas, drone present or not) > policy > actions.` Shows how well it chases with real camera readings, which are slightly off and sometimes missing.

The comparison tells you:
- Run 1 low: the policy or checkpoint is the problem. Fix that before looking at the camera.
- Run 1 high, Run 2 much lower: the detector or converter is losing information. Improve the vision side.
- Both high, small gap (expected): the camera works well enough. The loop is ready for the real Tello.

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\vision_pursuit_demo.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\demo\vision_pursuit_demo.py
# ── NEW file — the whole content, nothing to insert into.
# ── Imports  : vision_bridge.py, sitting in this SAME folder (scripts\demo\)
# ── Loads    : C:\projects\drone_pursuit\drone_pursuit\models\drone_detector.onnx
# ── Loads    : your Ch.3 checkpoint, passed on the command line
#
# By default it runs TWO rounds of chases and stops by itself:
#   round 1 "calculated": splice OFF — the policy gets the simulator's calculated readings (Chapter 3 baseline)
#   round 2 "camera"    : splice ON  — the policy gets the readings measured from the camera picture
# Then it prints a summary table and PASS/FAIL checks.
#
#   --episodes 20                    chases per round (default 20)
#   --mode both|calculated|camera    which rounds to run (default both)
#   --print_steps                    also print one line per control step
#   --attacker_scale 2.5             render the attacker this many times its normal size (6.3)
#   --light_random                   new random light brightness and tint at every chase (6.3)
#   --show_view                      live window: the defender's camera, the detector's box, distances (6.3)
#   --record view.mp4                save that same view as a video file (6.3)
#   --results_json out.json          also save the results as a file, for run_robustness.py (6.3)

import argparse, torch
import numpy as np
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)   # your Ch.3 best_agent.pt
parser.add_argument("--episodes", type=int, default=20)
parser.add_argument("--mode", choices=["both", "calculated", "camera"], default="both")
parser.add_argument("--attacker_scale", type=float, default=1.0)   # 6.3: 0.6 ≈ 8 cm, 2.5 ≈ 33 cm
parser.add_argument("--light_random", action="store_true")          # 6.3: random brightness + tint per chase
parser.add_argument("--show_view", action="store_true")             # 6.3: live window of the defender's camera
parser.add_argument("--record", type=str, default="")               # 6.3: save the view as an .mp4 file
parser.add_argument("--results_json", type=str, default="")         # 6.3: save results for run_robustness.py
parser.add_argument("--print_steps", action="store_true")   # one line per control step (--verbose is taken by AppLauncher)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym
from skrl.utils.runner.torch import Runner
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry
import drone_pursuit.tasks  # noqa: F401  (registers your task)
from vision_bridge import DroneDetector, CameraReadingBridge

# ── Pass marks (edit if you want stricter or looser checks) ───────────────────
BASELINE_MIN = 0.80     # calculated round must capture ≥ 80% (same bar as Checkpoint 3.3)
CAMERA_MIN = 0.60       # camera round must capture ≥ 60%
MAX_GAP = 0.25          # camera may be at most 25 percentage points below calculated
SKIP_FRAMES = 2         # pictures ignored after each reset: they can still show the PREVIOUS chase
NEAR_FACTOR = 1.25      # camera "nearly confirms" a capture if its lowest time-to-contact got within 1.25x the threshold

TASK = "Template-Drone-Pursuit-Direct-v0"
env_cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
env_cfg.scene.num_envs = 1


# ── 6.3: make the RENDERED attacker bigger or smaller ─────────────────────────
# Finds the attacker's config (any config whose name or prim path contains "attacker")
# and multiplies its spawn scale BEFORE the scene is built. Only the picture changes:
# the simulator's true distance and capture radius stay exactly the same.
def scale_attacker(cfg, s):
    scaled = []
    for holder in (cfg, getattr(cfg, "scene", None)):
        if holder is None:
            continue
        for name in dir(holder):
            if name.startswith("_"):
                continue
            try:
                v = getattr(holder, name)
            except Exception:
                continue
            path = getattr(v, "prim_path", None)
            spawn = getattr(v, "spawn", None)
            if isinstance(path, str) and "attacker" in (name + path).lower() and spawn is not None \
                    and hasattr(spawn, "scale"):
                base = spawn.scale if spawn.scale is not None else (1.0, 1.0, 1.0)
                spawn.scale = tuple(b * s for b in base)
                scaled.append(f"{name} ({path}) scale {base} -> {spawn.scale}")
    if not scaled:
        raise RuntimeError("--attacker_scale: no attacker config with a spawn scale was found. "
                           "Run: findstr /n \"attacker\" quadcopter_env.py and paste the config lines.")
    for line in scaled:
        print(f"[6.3] attacker rendered x{s}: {line}")


if args.attacker_scale != 1.0:
    scale_attacker(env_cfg, args.attacker_scale)

env = gym.make(TASK, cfg=env_cfg, render_mode=None)
raw_env = env.unwrapped                      # to reach the camera and the ground truth
env = SkrlVecEnvWrapper(env)

# rebuild the skrl agent exactly as train.py does, then load your checkpoint
agent_cfg = load_cfg_from_registry(TASK, "skrl_cfg_entry_point")
runner = Runner(env, agent_cfg)
runner.agent.load(args.checkpoint)
runner.agent.set_running_mode("eval")

detector = DroneDetector(r"C:\projects\drone_pursuit\drone_pursuit\models\drone_detector.onnx")
TTC = raw_env.cfg.capture_ttc_s           # camera capture threshold in seconds, measured in Chapter 3.3 Step 4
DT = raw_env.step_dt                      # seconds between control steps

# ── 6.3: random lighting at every chase ───────────────────────────────────────
# Collects every light in the scene once, remembers its original brightness, then at each
# reset sets a new brightness (30–150 % of the original) and a slight colour tint.
lights = []
if args.light_random:
    import omni.usd
    from pxr import Gf
    stage = omni.usd.get_context().get_stage()
    for prim in stage.Traverse():
        if prim.HasAttribute("inputs:intensity"):
            lights.append((prim, prim.GetAttribute("inputs:intensity").Get()))
    print(f"[6.3] random lighting on {len(lights)} light(s): {[str(p.GetPath()) for p, _ in lights]}")


def randomize_lights():
    for prim, base in lights:
        prim.GetAttribute("inputs:intensity").Set(float(base) * float(np.random.uniform(0.3, 1.5)))
        if prim.HasAttribute("inputs:color"):
            prim.GetAttribute("inputs:color").Set(Gf.Vec3f(*np.random.uniform(0.75, 1.0, 3).tolist()))
RADIUS = raw_env.cfg.capture_radius       # simulator capture distance in metres, set in Chapter 2.1

# ── 6.3: live view of what the defender sees ──────────────────────────────────
# Draws on each camera picture: the detector's box, the image centre, the TRUE distance
# (from the simulator), the camera's ESTIMATED distance and the time-to-contact.
# The estimated distance needs the attacker's real width, which a camera alone cannot
# know. Here we use the rendered drone's width (0.13 m × --attacker_scale), so the number
# shows how well the camera COULD judge distance if the width were known. The capture
# decision does not use it: that is time-to-contact, which needs no width.
VIEW = args.show_view or bool(args.record)
if VIEW:
    import cv2
    LENS = raw_env.cfg.cam_focal_mm / raw_env.cfg.cam_aperture_mm           # 3.1 Part E
    SPAN = getattr(raw_env.cfg, "attacker_span_m", 0.13) * args.attacker_scale
    view_state = {"window": args.show_view, "writer": None}


def put(img, text, y, color):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)   # outline
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def show_view(rgb, box, readings, true_dist, ttc, cam_captured, label, warming_up):
    if not VIEW or rgb is None:
        return
    img = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]).astype(np.uint8), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    cv2.drawMarker(img, (w // 2, h // 2), (200, 200, 200), cv2.MARKER_CROSS, 20, 1)   # "dead ahead"
    if box is not None:
        xc, yc, bw, bh = [float(v) for v in box]
        p1, p2 = (int(xc - bw / 2), int(yc - bh / 2)), (int(xc + bw / 2), int(yc + bh / 2))
        cv2.rectangle(img, p1, p2, (0, 0, 255) if cam_captured else (0, 255, 0), 2)
        cv2.line(img, (w // 2, h // 2), (int(xc), int(yc)), (0, 255, 255), 1)          # bearing
    green, gray, white, red = (0, 255, 0), (170, 170, 170), (255, 255, 255), (0, 0, 255)
    put(img, label, 20, white)
    put(img, f"true distance (simulator): {true_dist:.2f} m", 44, white)
    if warming_up:
        put(img, "first frames after reset: ignored", 68, gray)
    elif readings[6] == 1.0 and readings[2] > 0:
        put(img, f"camera estimate: {LENS * SPAN / readings[2]:.2f} m  (assumes {SPAN * 100:.0f} cm width)", 68, green)
    else:
        put(img, "attacker NOT seen - holding last reading", 68, gray)
    put(img, f"time-to-contact: {ttc:.2f} s   (capture below {TTC:.2f} s)" if ttc != float("inf")
        else "time-to-contact: --  (needs 3 sightings in a row)", 92, white)
    if cam_captured:
        put(img, "CAMERA SAYS: CAPTURED", 120, red)
    if args.record:
        if view_state["writer"] is None:
            view_state["writer"] = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                                   int(round(1 / DT)), (w, h))
        view_state["writer"].write(img)
    if view_state["window"]:
        try:
            cv2.imshow("Defender camera", img)
            cv2.waitKey(1)
        except cv2.error:
            view_state["window"] = False
            print("[6.3] cannot open a window (opencv-python-headless is installed). "
                  "Use --record view.mp4 instead, or: pip install opencv-python")


def run_round(splice):
    """Run args.episodes chases. splice=True → camera readings replace slots 6..12."""
    name = "camera" if splice else "calculated"
    print(f"\n── Round '{name}': splice {'ON' if splice else 'OFF'}, {args.episodes} chases "
          f"(camera time-to-contact threshold {TTC:.2f} s, capture radius {RADIUS:.2f} m) ──")
    res = {"captures": 0, "crashes": 0, "timeouts": 0, "confirmed": 0, "near": 0,
           "steps": 0, "seen": 0, "jitter": []}
    obs, _ = env.reset()
    raw_env.episode_length_buf.zero_()                      # full time for every chase (see note below)
    randomize_lights()                                      # 6.3, does nothing without --light_random
    bridge = CameraReadingBridge()
    ep = {"steps": 0, "seen": 0, "min_ttc": float("inf"), "last_dist": 0.0,
          "cam_says": False, "jitter": []}
    prev_action = None
    done_eps = 0

    while app.is_running() and done_eps < args.episodes:
        # 1) SEE — this step's rendered frame, (1, H, W, 3) uint8 → numpy HWC
        # The first pictures after a reset are rendered before the scene moved, so they still
        # show the end of the previous chase. Treat them as "nothing seen".
        rgb = raw_env._camera.data.output["rgb"][0].cpu().numpy()
        warming_up = ep["steps"] < SKIP_FRAMES
        box = None if warming_up else detector.detect(rgb)
        readings = bridge.update(box)                           # 7 numbers

        # 2) SPLICE — the camera replaces exactly the slots it owns
        if splice:
            obs[:, 6:13] = torch.tensor(readings, device=obs.device)

        # record this moment BEFORE stepping: if the chase ends, the scene resets at once
        ep["steps"] += 1
        ep["last_dist"] = raw_env._dist[0].item()
        if readings[6] == 1.0:                              # "camera saw it" = detector found a box
            ep["seen"] += 1
        ttc = bridge.time_to_contact(DT)
        ep["min_ttc"] = min(ep["min_ttc"], ttc)
        if bridge.captured_ttc(TTC, DT):
            ep["cam_says"] = True
        show_view(rgb, box, readings, ep["last_dist"], ttc, bridge.captured_ttc(TTC, DT),
                  f"{name} round | chase {done_eps + 1}/{args.episodes} | step {ep['steps']}", warming_up)
        if args.print_steps:
            print(f"   true dist {ep['last_dist']:5.2f} m | seen {readings[6]:.0f} | size {readings[2]:.3f} "
                  f"| time-to-contact {ttc:5.2f} s | camera says captured: {bridge.captured_ttc(TTC, DT)}")

        # 3) ACT
        with torch.no_grad():
            actions = runner.agent.act(obs, timestep=0, timesteps=0)[0]
        a = actions[0].detach().cpu().numpy()
        if prev_action is not None:                         # how much the command changed since last step
            ep["jitter"].append(float(np.abs(a - prev_action).mean()))
        prev_action = a
        obs, reward, terminated, truncated, info = env.step(actions)

        # 4) END OF A CHASE
        if bool(terminated.any()) or bool(truncated.any()):
            done_eps += 1
            if hasattr(raw_env, "_captured"):
                captured = bool(raw_env._captured[0])        # set by _get_dones in Chapter 2
            else:
                captured = ep["last_dist"] < RADIUS * 1.2
            if captured:
                result = "CAPTURE "
                res["captures"] += 1
                res["confirmed"] += ep["cam_says"]
                res["near"] += ep["min_ttc"] <= NEAR_FACTOR * TTC
            elif bool(terminated.any()):
                result = "CRASH   "
                res["crashes"] += 1
            else:
                result = "TIME OUT"
                res["timeouts"] += 1
            jit = float(np.mean(ep["jitter"])) if ep["jitter"] else 0.0
            print(f"chase {done_eps:2d}: {result} | last true dist {ep['last_dist']:.2f} m "
                  f"| camera saw it {ep['seen']:3d}/{ep['steps']:3d} steps "
                  f"| min time-to-contact {ep['min_ttc']:.2f} s / threshold {TTC:.2f} s "
                  f"| camera says captured: {ep['cam_says']} | jitter {jit:.3f}")
            res["steps"] += ep["steps"]
            res["seen"] += ep["seen"]
            res["jitter"].append(jit)
            bridge = CameraReadingBridge()                   # fresh memory for the next chase
            # With one environment, every reset is a reset of ALL environments, and the quadcopter
            # template then gives each chase a RANDOM amount of time left (to spread resets out
            # in training). Give every chase its full time instead.
            raw_env.episode_length_buf.zero_()
            randomize_lights()                               # 6.3, does nothing without --light_random
            ep = {"steps": 0, "seen": 0, "min_ttc": float("inf"), "last_dist": 0.0,
                  "cam_says": False, "jitter": []}
            prev_action = None

    n = max(done_eps, 1)
    res["episodes"] = done_eps
    res["rate"] = res["captures"] / n
    res["seen_share"] = res["seen"] / max(res["steps"], 1)
    res["jitter_mean"] = float(np.mean(res["jitter"])) if res["jitter"] else 0.0
    return res


rounds = {}
if args.mode in ("both", "calculated"):
    rounds["calculated"] = run_round(splice=False)
if args.mode in ("both", "camera"):
    rounds["camera"] = run_round(splice=True)

# ── SUMMARY ───────────────────────────────────────────────────────────────────
cols = list(rounds)
def row(label, fn):
    print(f"{label:<34}" + "".join(f"{fn(rounds[c]):>14}" for c in cols))

CONDITION = f"attacker x{args.attacker_scale:g}" + (", random light" if args.light_random else "")
print(f"\n================ 6.2 SUMMARY ({CONDITION}) ================")
print(f"{'':<34}" + "".join(f"{c:>14}" for c in cols))
row("chases run", lambda r: f"{r['episodes']}")
row("capture rate", lambda r: f"{100 * r['rate']:.0f}%")
row("crashes / time-outs", lambda r: f"{r['crashes']} / {r['timeouts']}")
row("camera saw attacker (of steps)", lambda r: f"{100 * r['seen_share']:.0f}%")
row("action jitter (avg change/step)", lambda r: f"{r['jitter_mean']:.3f}")
row("captures camera confirmed", lambda r: f"{r['confirmed']}/{r['captures']}")
row(f"captures camera nearly confirmed", lambda r: f"{r['near']}/{r['captures']}")

print("\nCHECKS")
checks = []
if "calculated" in rounds:
    r = rounds["calculated"]["rate"]
    checks.append((r >= BASELINE_MIN, f"calculated capture rate ≥ {100*BASELINE_MIN:.0f}%   ({100*r:.0f}%)"
                   "   ← if this fails, the problem is the checkpoint, not the camera"))
if "camera" in rounds:
    r = rounds["camera"]["rate"]
    checks.append((r >= CAMERA_MIN, f"camera capture rate ≥ {100*CAMERA_MIN:.0f}%       ({100*r:.0f}%)"))
if len(rounds) == 2:
    gap = rounds["calculated"]["rate"] - rounds["camera"]["rate"]
    checks.append((gap <= MAX_GAP, f"gap ≤ {100*MAX_GAP:.0f} points               ({100*gap:.0f} points)"))
for ok, text in checks:
    print(f"  [{'PASS' if ok else 'FAIL'}] {text}")

if "camera" in rounds:
    c = rounds["camera"]
    print(f"  [INFO] camera nearly confirmed {c['near']} of {c['captures']} captures "
          f"(lowest time-to-contact within {NEAR_FACTOR:.2f}x of {TTC:.2f} s).")
    print("         Most of them → the simulator just ends the chase one step before the camera's threshold. Harmless.")
    print("         Few of them  → the detector loses the attacker up close. Look at 'camera saw it' near the end.")
if len(rounds) == 2:
    j0, j1 = rounds["calculated"]["jitter_mean"], rounds["camera"]["jitter_mean"]
    print(f"  [INFO] action jitter camera/calculated = {j1 / max(j0, 1e-9):.2f}x "
          "(above 1 = the defender corrects more often with camera readings)")

all_ok = all(ok for ok, _ in checks)
print(f"\nRESULT: {'PASS' if all_ok else 'FAIL'}")
if "camera" in rounds:
    c = rounds["camera"]
    print("\nCopy this line into project_notes.txt (6.3 robustness table):")
    print(f"6.3 [{CONDITION}] ({args.episodes} chases): camera capture {100*c['rate']:.0f}% | "
          f"crashes {c['crashes']} | camera saw {100*c['seen_share']:.0f}% | "
          f"confirmed {c['confirmed']}/{c['captures']} | nearly {c['near']}/{c['captures']} | "
          f"jitter {c['jitter_mean']:.3f}")
if len(rounds) == 2:
    print("\nCopy this line into project_notes.txt:")
    print(f"6.2 capture rate ({args.episodes} chases): calculated {100*rounds['calculated']['rate']:.0f}% | "
          f"camera {100*rounds['camera']['rate']:.0f}% | gap "
          f"{100*(rounds['calculated']['rate'] - rounds['camera']['rate']):.0f} points")

if args.results_json:                                       # 6.3: machine-readable results
    import json
    keep = ("episodes", "rate", "captures", "crashes", "timeouts", "confirmed", "near", "seen_share", "jitter_mean")
    with open(args.results_json, "w", encoding="utf-8") as f:
        json.dump({"condition": CONDITION, "attacker_scale": args.attacker_scale,
                   "light_random": args.light_random, "all_checks_ok": all_ok,
                   "rounds": {k: {x: v[x] for x in keep} for k, v in rounds.items()}}, f, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))   # numpy numbers → plain
    print(f"[6.3] results saved: {args.results_json}")

if VIEW:
    if view_state["writer"] is not None:
        view_state["writer"].release()
        print(f"[6.3] video saved: {args.record}")
    if args.show_view:
        cv2.destroyAllWindows()
env.close()
app.close()
```

</details>

### Step 2 — Run both rounds and read the summary
 
<details>
<summary>Expand Step 2</summary>
> **Environment:** `env_drone`
 
*Run from:* `any folder`
```bat
conda activate env_drone
python C:\projects\drone_pursuit\drone_pursuit\scripts\demo\vision_pursuit_demo.py --checkpoint C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\YOUR-RUN-FOLDER\checkpoints\best_agent.pt --enable_cameras --episodes 100
```
 
Replace `YOUR-RUN-FOLDER` with the run folder of your best Chapter 3 checkpoint, for example `2026-09-30_13-27-20_ppo_torch`. To list all saved checkpoints, run `dir /s /b C:\projects\drone_pursuit\drone_pursuit\logs\skrl\best_agent.pt`. Never type the `< >` of a placeholder: Windows reads `<` as a special symbol.
 
The run takes about 20 minutes and stops by itself. Useful options:
 
- `--mode calculated` or `--mode camera` runs only one round.
- `--episodes 20` gives a quicker, rougher result.
- `--print_steps` prints one line per control step, for debugging.
Keep the Isaac Sim window open: don't add `--headless`. On Windows, a headless run sometimes starts with a camera that never shows the attacker, and every chase of that run then reads "camera saw it 0/…". The same command can work one time and go blind the next; with the window open this does not happen.
 
**One line per chase.** For example:
 
```
chase 12: CAPTURE  | last true dist 0.39 m | camera saw it  31/ 37 steps | min time-to-contact 0.22 s / threshold 0.24 s | camera says captured: True | jitter 0.630
```
 
- **CAPTURE / CRASH / TIME OUT:** how the chase ended, decided by the simulator.
- **last true dist:** the true distance on the last step; about 0.35–0.45 m for a capture.
- **camera saw it:** on how many steps the detector found a box.
- **min time-to-contact:** the camera's lowest estimate in the chase, against the 0.24 s threshold.
- **camera says captured:** whether the camera alone reached the threshold before the chase ended.
- **jitter:** how much the policy's command changed from step to step, on average.

</details>

> ✅ **Checkpoint 6.2 — MILESTONE: Problem 3 (integration) SOLVED**
> 1. The summary ends with `RESULT: PASS`: calculated capture rate ≥ 80%, camera capture rate ≥ 60%, gap ≤ 25 points.
> 2. "Camera nearly confirmed" is clearly above "confirmed" (the camera reaches the threshold a step or two after the simulator's capture).
> 3. The summary line is saved in `project_notes.txt`.
> 4. A video of a camera-round chase is recorded. The option for it, `--record`, is added in 6.3 Step 2.

| Check | Pass | If it fails |
|---|---|---|
| Calculated capture rate | ≥ 80% | The checkpoint is the problem, not the camera. Use the best Chapter 3 run. |
| Camera capture rate | ≥ 60% | The vision side loses too much information. Look at "camera saw it" and at crashes. |
| Gap between the two | ≤ 25 points | Same as above. |

**RESULTS**:

<img width="1627" height="568" alt="image" src="https://github.com/user-attachments/assets/4bd54dd9-6de8-44ca-8e02-02a5f51e29e8" />

<img width="1123" height="271" alt="image" src="https://github.com/user-attachments/assets/ca8df70d-9eaa-45fc-b878-7eaa20f07fa7" />

What this shows: the defender catches the attacker almost as well with its camera as with perfect readings. The full loop (see → detect → convert → decide → act) works in simulation. That is the Block F milestone.

1. “Camera confirmed” is about 50%, and that is expected. The 0.24 s threshold is the median of the camera’s estimate at capture, and by definition about half of the captures sit below the median and half above. So at the exact moment the simulator says “captured,” the camera agrees only about half the time. In the other half it would agree a step or two later, slightly closer, but the simulator had already ended the chase. This is one more reason to use a larger threshold, such as 0.5 s, for the real flight, so the camera’s stop reliably comes before 0.35 m.

2. The camera saw the attacker in only about 50% of steps, yet the defender still caught it 98% of the time. The policy copes well with losing sight: it holds the last reading and finds the attacker again. That’s encouraging for the real world, where the detector will miss more often.

</details>

---

## 6.3 Test the Camera Loop with Different Attacker Sizes and Lighting (≤1h)
 
<details>
<summary>Expand 6.3</summary>
> **Why this subchapter is needed:** In 6.2 the defender caught the attacker almost every time using only its camera. But every one of those chases used the same 13 cm Crazyflie under the same light. In training (3.2B) the attacker's width varied from 8 to 35 cm, and the capture rule from 3.3 Step 4, time-to-contact, was chosen precisely because it should work for any size. Until now that rule has only been checked with calculated readings, never with rendered pictures of different-sized drones. If the detector or the capture rule breaks for another size or lighting, finding out here costs a few minutes of simulation. On the Tello it would cost a crash.
>
> **What this subchapter does:** You first watch the chase through the defender's own camera, with the detector's box drawn on each picture. Then a new script, `run_robustness.py`, runs the 6.2 test again plus three new conditions (a small attacker, a large attacker, and changing light) one after another, and prints a table that marks each check PASS or FAIL. The changes in size and light are options already built into the 6.2 script.
 
### What changes and what stays the same
 
Only the **picture** changes. The attacker is drawn bigger or smaller, or the scene gets brighter, darker or tinted. The simulator's true distance, the 0.35 m capture radius, the policy and the detector stay exactly the same. So any drop in results comes from what the camera sees.
 
| Option | What it does | What it tests |
|---|---|---|
| `--attacker_scale 0.6` | draws the attacker at about 8 cm | Can the detector still find a small drone far away? |
| `--attacker_scale 2.5` | draws the attacker at about 33 cm | Does a big drone still give the same time-to-contact verdict? Does its box get cut off up close? |
| `--light_random` | new brightness (30–150%) and a slight colour tint at every chase | Does the detector cope with lighting it has not seen in the arena? |
 
The calculated round is not repeated. Its policy ignores the picture, so it would give the same result as in 6.2.
 
**How the size option works.** Before the scene is built, the script finds the attacker's settings (any setting whose name or path contains "attacker") and multiplies its drawing scale. Only the drawing changes; the attacker's motion and the capture distance do not.
 
**How the lighting option works.** The script collects every light in the scene once, remembers its original brightness, and sets a new brightness and tint at every reset. The first two pictures after a reset are already ignored (6.2), so the new light is in place before the detector looks.
 
### Step 1 — Watch the chase through the defender's camera
 
<details>
<summary>Expand Step 1</summary>
> **Environment:** `env_drone`
 
So far you have judged the chase from numbers printed after each chase, and from the Isaac Sim window, which shows the scene from outside. Neither shows what the defender is actually working with: one camera picture at a time, and the detector's box on it.
 
**Why:** to see failures as they happen. When a chase goes wrong in Step 2, the live view shows whether the detector lost the attacker, drew its box on something else, or drew a box cut off at the picture's edge. It also records the video for Checkpoint 6.2.
 
The script's `--show_view` option opens a second window, **Defender camera**. On every picture it draws:
 
- **The detector's box** around the attacker: green while chasing, red once the camera declares capture.
- **A cross at the picture's centre** ("dead ahead") and a yellow line from it to the box. The line is the bearing the policy steers by.
- **The true distance**, from the simulator.
- **The camera's estimated distance**, worked out from the box's size.
- **The time-to-contact** and the capture threshold.
The `--record` option saves the same view as a video file.
 
**About the estimated distance.** A camera alone can't measure distance: a small drone nearby and a big drone far away draw the same box. To turn box size into metres, the view assumes the attacker's real width, which here is the rendered drone's width (13 cm × `--attacker_scale`). So this number shows how well the camera *could* judge distance if the width were known. The capture decision never uses it. It uses time-to-contact, which needs no width. On the real Tello the width is unknown, so this line would be a guess.
 
**1. Check that OpenCV is installed** (it draws the window):
 
*Run from:* `any folder`
```bat
conda activate env_drone
python -c "import cv2; print(cv2.__version__)"
```
 
If it prints a version number, continue. If it says `No module named 'cv2'`, install it with `pip install opencv-python`.
 
**2. Run three camera chases with the view open, recording a video:**
 
*Run from:* `any folder`
```bat
python C:\projects\drone_pursuit\drone_pursuit\scripts\demo\vision_pursuit_demo.py --checkpoint C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\YOUR-RUN-FOLDER\checkpoints\best_agent.pt --enable_cameras --mode camera --episodes 3 --show_view --record C:\projects\drone_pursuit\drone_pursuit\data\demo_view.mp4
```
 
Replace `YOUR-RUN-FOLDER` with the same run folder you used in 6.2.
 
As the defender closes in, you should see:
 
- the green box grow and move toward the centre cross,
- the true distance and the camera estimate fall together. Up close they stay within a few centimetres. Far away (2–3 m) they can differ by 20–30%, because the box is only a few pixels wide there and one pixel changes the estimate a lot,
- the time-to-contact drop, and the box turn red with "CAMERA SAYS: CAPTURED" at the end of a chase,
- the grey "NOT seen" line whenever the attacker leaves the picture.
The view slows the run down a little, so use it for short runs and leave it off for the 50-chase runs in Step 2. When the run ends, the video is in `C:\projects\drone_pursuit\drone_pursuit\data\demo_view.mp4`. That is the video for Checkpoint 6.2.
 
If you see `[6.3] cannot open a window`, your environment has the window-less version of OpenCV, which often comes with other packages. The video is still recorded; open the .mp4 file afterwards.
 
</details>
### Step 2 — Run all four conditions in a row
 
<details>
<summary>Expand Step 2</summary>
> **Environment:** none needed to create the file; `env_drone` to run it.
 
Running each condition by hand means four long commands, then copying four result lines and comparing them yourself. In this step you create a new script, `run_robustness.py`, that does it for you. It runs `vision_pursuit_demo.py` four times, once per condition, and then prints one table with every check marked PASS or FAIL.
 
| # | Condition | Rounds | Why |
|---|---|---|---|
| 1 | **baseline**: normal size, normal light | calculated + camera | the 6.2 test, repeated so all four use the same number of chases |
| 2 | **small**: attacker ×0.6 (about 8 cm) | camera | small, far drones |
| 3 | **large**: attacker ×2.5 (about 33 cm) | camera | big drones, boxes cut off up close |
| 4 | **light**: normal size, random lighting | camera | unfamiliar lighting |
 
Each condition is a separate run of the demo, because the attacker's size is fixed at the moment the scene is built. The script shows the chase lines of each run as they happen, and saves everything in a new dated folder, `C:\projects\drone_pursuit\drone_pursuit\data\robustness\<date-time>\`: one log and one results file per condition, plus `summary.txt`.
 
*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\run_robustness.py`
 
```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\demo\run_robustness.py
# ── NEW file — the whole content, nothing to insert into.
# ── Runs   : vision_pursuit_demo.py (6.2), in this SAME folder, once per condition
# ── Writes : C:\projects\drone_pursuit\drone_pursuit\data\robustness\<date-time>\
#            one log + one results file per condition, and summary.txt
# ── NOTE   : no Isaac Lab here. Each condition is a separate run of the demo script,
#            because the attacker's size is fixed when the scene is built.
#
# Conditions, in order:
#   1. baseline      normal size, normal light, BOTH rounds (the 6.2 test)
#   2. small         attacker x0.6 (about 8 cm),  camera round only
#   3. large         attacker x2.5 (about 33 cm), camera round only
#   4. light         normal size, random lighting, camera round only
#
#   --checkpoint ...   your Ch.3 best_agent.pt (required)
#   --episodes 50      chases per round (default 50)
#   --headless         no Isaac Sim window (faster; the camera still renders)
#   --only small,large run only some conditions (baseline is always included)
 
import argparse, json, subprocess, sys
from datetime import datetime
from pathlib import Path
 
HERE = Path(__file__).resolve().parent
DEMO = HERE / "vision_pursuit_demo.py"
ROOT = Path(r"C:\projects\drone_pursuit\drone_pursuit")
 
# ── Pass marks from 6.2 Step 2 and 6.3 Step 3 (suggested values for this project) ─
BASELINE_CALC_MIN = 0.80    # 6.2: calculated round captures ≥ 80%
BASELINE_CAM_MIN = 0.60     # 6.2: camera round captures ≥ 60%
BASELINE_MAX_GAP = 0.25     # 6.2: camera at most 25 points below calculated
COND_CAM_MIN = 0.80         # 6.3: every condition captures ≥ 80%
COND_CRASH_MAX = 0.06       # 6.3: crashes ≤ 3 of 50 chases (6%)
CONFIRM_MAX_DIFF = 0.15     # 6.3: size conditions' "confirmed" share within 15 points of the baseline
 
CONDITIONS = [
    ("baseline", "normal size, normal light", ["--mode", "both"]),
    ("small",    "attacker x0.6 (about 8 cm)", ["--mode", "camera", "--attacker_scale", "0.6"]),
    ("large",    "attacker x2.5 (about 33 cm)", ["--mode", "camera", "--attacker_scale", "2.5"]),
    ("light",    "normal size, random lighting", ["--mode", "camera", "--light_random"]),
]
 
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--episodes", type=int, default=50)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--only", type=str, default="", help="e.g. small,light (baseline always runs)")
args = parser.parse_args()
 
wanted = {"baseline"} | {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
conditions = [c for c in CONDITIONS if wanted is None or c[0] in wanted]
 
out_dir = ROOT / "data" / "robustness" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
out_dir.mkdir(parents=True, exist_ok=True)
print(f"Results folder: {out_dir}\n")
 
 
def run(key, label, extra):
    """Run the demo once, show its output live, save it to a log, return its results (or None)."""
    results_file = out_dir / f"{key}.json"
    cmd = [sys.executable, str(DEMO), "--checkpoint", args.checkpoint, "--enable_cameras",
           "--episodes", str(args.episodes), "--results_json", str(results_file)] + extra
    if args.headless:
        cmd.append("--headless")
    print("=" * 90)
    print(f"CONDITION '{key}': {label}")
    print("  " + " ".join(cmd))
    print("=" * 90, flush=True)
    with open(out_dir / f"{key}.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            log.write(line)
            # show only the lines that matter, so the console stays readable
            if line.startswith(("chase", "──", "[6.3]", "RESULT", "Traceback", "  [", "Error")) \
                    or "Error" in line[:40]:
                print(line, end="", flush=True)
        proc.wait()
    if proc.returncode != 0 or not results_file.exists():
        print(f"\n!! Condition '{key}' did not finish (exit code {proc.returncode}). "
              f"See {out_dir / (key + '.log')}\n")
        return None
    return json.loads(results_file.read_text(encoding="utf-8"))
 
 
results = {key: run(key, label, extra) for key, label, extra in conditions}
 
# ── SUMMARY ───────────────────────────────────────────────────────────────────
lines = []
def say(s=""):
    print(s)
    lines.append(s)
 
def pct(x):
    return f"{100 * x:.0f}%"
 
say("\n" + "=" * 90)
say(f"6.3 ROBUSTNESS SUMMARY   ({args.episodes} chases per round, checkpoint {Path(args.checkpoint).parent.parent.name})")
say("=" * 90)
say(f"{'condition':<12}{'capture':>9}{'crashes':>9}{'time-outs':>11}{'camera saw':>12}"
    f"{'confirmed':>11}{'nearly':>9}{'jitter':>8}")
cam = {}
for key, label, _ in conditions:
    r = results[key]
    if r is None:
        say(f"{key:<12}{'did not finish':>40}")
        continue
    c = r["rounds"]["camera"]
    cam[key] = c
    n = max(c["captures"], 1)
    say(f"{key:<12}{pct(c['rate']):>9}{c['crashes']:>9}{c['timeouts']:>11}{pct(c['seen_share']):>12}"
        f"{pct(c['confirmed'] / n):>11}{pct(c['near'] / n):>9}{c['jitter_mean']:>8.3f}")
if results.get("baseline") and "calculated" in results["baseline"]["rounds"]:
    calc = results["baseline"]["rounds"]["calculated"]
    say(f"{'(calculated)':<12}{pct(calc['rate']):>9}{calc['crashes']:>9}{calc['timeouts']:>11}"
        f"{'':>12}{'':>11}{'':>9}{calc['jitter_mean']:>8.3f}")
say("confirmed / nearly = share of captures the camera alone confirmed (fully / within 1.25x the threshold)")
 
say("\nCHECKS")
checks = []
def check(ok, text):
    checks.append(ok)
    say(f"  [{'PASS' if ok else 'FAIL'}] {text}")
 
b = results.get("baseline")
if b is None:
    check(False, "baseline (6.2) finished")
else:
    calc, bc = b["rounds"]["calculated"], b["rounds"]["camera"]
    check(calc["rate"] >= BASELINE_CALC_MIN, f"baseline: calculated capture ≥ {pct(BASELINE_CALC_MIN)}   ({pct(calc['rate'])})")
    check(bc["rate"] >= BASELINE_CAM_MIN, f"baseline: camera capture ≥ {pct(BASELINE_CAM_MIN)}       ({pct(bc['rate'])})")
    gap = calc["rate"] - bc["rate"]
    check(gap <= BASELINE_MAX_GAP, f"baseline: gap ≤ {100 * BASELINE_MAX_GAP:.0f} points               ({100 * gap:.0f} points)")
base_conf = cam["baseline"]["confirmed"] / max(cam["baseline"]["captures"], 1) if "baseline" in cam else None
 
for key, label, _ in conditions[1:]:
    if results[key] is None:
        check(False, f"{key}: finished")
        continue
    c = cam[key]
    check(c["rate"] >= COND_CAM_MIN, f"{key}: camera capture ≥ {pct(COND_CAM_MIN)}           ({pct(c['rate'])})")
    check(c["crashes"] / max(c["episodes"], 1) <= COND_CRASH_MAX,
          f"{key}: crashes ≤ {COND_CRASH_MAX * args.episodes:.0f} of {args.episodes}             ({c['crashes']})")
    if key in ("small", "large") and base_conf is not None:
        conf = c["confirmed"] / max(c["captures"], 1)
        check(abs(conf - base_conf) <= CONFIRM_MAX_DIFF,
              f"{key}: confirmed within {100 * CONFIRM_MAX_DIFF:.0f} points of baseline  "
              f"({pct(conf)} vs {pct(base_conf)})")
 
say("\nIF A CHECK FAILS (details in 6.3 Step 3):")
say("  baseline calculated   → the checkpoint is the problem, not the camera")
say("  small                 → detector misses small, far drones: more small-drone images (Ch.4), retrain detector (Ch.5)")
say("  large                 → box cut off up close: rely on the larger stop threshold in Chapter 7")
say("  light                 → add brightness/colour randomization to the synthetic images (Ch.4), retrain detector")
say("  confirmed differs     → time-to-contact shifts with size in rendered boxes: re-check it in 7.4")
 
say(f"\nRESULT: {'PASS' if checks and all(checks) else 'FAIL'}")
 
say("\nCopy these lines into project_notes.txt:")
for key, label, _ in conditions:
    if key in cam:
        c = cam[key]
        say(f"6.3 [{key}: {label}] ({args.episodes} chases): camera capture {pct(c['rate'])} | crashes {c['crashes']} | "
            f"camera saw {pct(c['seen_share'])} | confirmed {c['confirmed']}/{c['captures']} | "
            f"nearly {c['near']}/{c['captures']} | jitter {c['jitter_mean']:.3f}")
 
(out_dir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"\nSummary saved: {out_dir / 'summary.txt'}")
```
 
**Run it.** Use the same checkpoint as in 6.2. With 50 chases per round, the four conditions take about an hour in total. `--headless` hides the Isaac Sim window, which makes it faster; the camera still renders.
 
*Run from:* `any folder`
```bat
conda activate env_drone
python C:\projects\drone_pursuit\drone_pursuit\scripts\demo\run_robustness.py --checkpoint C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\YOUR-RUN-FOLDER\checkpoints\best_agent.pt --episodes 50 --headless
```
 
Replace `YOUR-RUN-FOLDER` with the same run folder you used in 6.2, for example `2026-09-30_13-27-20_ppo_torch`.
 
While it runs, check the `[6.3]` line at the start of each condition:
 
- **small** and **large** print `[6.3] attacker rendered x0.6: …` (or `x2.5`) with the attacker's setting name. If a condition stops with "no attacker config with a spawn scale was found," the summary shows it as "did not finish." List the attacker settings with `findstr /n "attacker" C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`. The attacker's setting must have "attacker" in its name or prim path, and a `spawn` with a `scale`.
- **light** prints `[6.3] random lighting on N light(s)`. N must be at least 1.
To repeat only some conditions later, add `--only`, for example `--only large,light`. The baseline always runs, because the other checks compare against it.
 
</details>
### Step 3 — Read the summary
 
<details>
<summary>Expand Step 3</summary>
> **Environment:** none — you are reading the output, or `summary.txt` in the results folder.
 
The summary has three parts: a table, the checks, and lines to copy into your notes. An example (illustrative numbers):
 
```
==========================================================================================
6.3 ROBUSTNESS SUMMARY   (50 chases per round, checkpoint 2026-09-30_13-27-20_ppo_torch)
==========================================================================================
condition     capture  crashes  time-outs  camera saw  confirmed   nearly  jitter
baseline          98%        1          0         51%        46%      70%   0.673
small             94%        2          1         38%        44%      66%   0.690
large             90%        3          2         58%        39%      61%   0.702
light             96%        1          1         49%        45%      69%   0.680
(calculated)     100%        0          0                                  0.599
 
CHECKS
  [PASS] baseline: calculated capture ≥ 80%   (100%)
  [PASS] baseline: camera capture ≥ 60%       (98%)
  [PASS] baseline: gap ≤ 25 points               (2 points)
  [PASS] small: camera capture ≥ 80%           (94%)
  ...
RESULT: PASS
```
 
**The columns:**
 
- **capture:** share of chases the simulator counted as captures.
- **crashes / time-outs:** chases that ended in a crash, or ran out of time.
- **camera saw:** share of steps on which the detector found a box.
- **confirmed / nearly:** share of captures the camera alone confirmed in time, fully or within 1.25× the threshold. Near 50% is expected for "confirmed", because 0.24 s is the median (see 6.2).
- **jitter:** how much the policy's command changes from step to step.
**The checks and their pass marks** (suggested values for this project; change them at the top of `run_robustness.py`):
 
| Check | Pass | Why it matters |
|---|---|---|
| Baseline: calculated capture | ≥ 80% | The checkpoint still works (6.2). |
| Baseline: camera capture | ≥ 60% | The camera loop works at all (6.2). |
| Baseline: gap | ≤ 25 points | The camera costs little (6.2). |
| Each new condition: camera capture | ≥ 80% | The chase still works when the picture changes. |
| Each new condition: crashes | ≤ 3 of 50 | Crashes usually mean false or stale detections steering the defender. |
| small and large: "confirmed" | within 15 points of the baseline | Time-to-contact should not depend on size. A big difference means it does in rendered pictures. |
 
**If a check fails, what it points to:**
 
- **small fails, and "camera saw" drops a lot:** the detector misses small, far drones. Add more small-drone images to the synthetic data (Chapter 4) and retrain the detector (Chapter 5). The policy needs no change.
- **large fails, with crashes or low "confirmed":** up close, the big drone overflows the picture and its box gets cut off at the edges, so the size and growth readings go wrong. For the real flight, rely on the larger time-to-contact threshold (Chapter 7), which stops the defender before the attacker fills the picture.
- **light fails:** the detector learned the arena's lighting too well. Add brightness and colour randomization to the synthetic images (Chapter 4) and retrain the detector.
- **"confirmed" differs a lot between small and large:** the detector draws boxes that are tighter or looser depending on the drone's size, so the time-to-contact estimate shifts with size. Note it, and re-check the threshold against the real detector in Chapter 7.4.
- **baseline fails:** go back to 6.2 before reading anything else; the other conditions are compared against it.
A failure here does **not** mean retraining the policy. Every fix above is on the detector side, or in the flight script's stop rule.
 
Finally, copy the four `6.3 [...]` lines printed at the end into `C:\projects\drone_pursuit\drone_pursuit\project_notes.txt`.
 
</details>
> ✅ **Checkpoint 6.3**
> 1. The **Defender camera** view (or `demo_view.mp4`) shows the detector's box following the attacker, and the camera estimate following the true distance.
> 2. `run_robustness.py` finished all four conditions, and **small**, **large** and **light** each printed their `[6.3]` line.
> 3. The summary ends with `RESULT: PASS`.
> 4. The four `6.3 [...]` lines are saved in `project_notes.txt`.

**RESULTS**:

<img width="1240" height="343" alt="image" src="https://github.com/user-attachments/assets/8607e94d-f954-435f-b305-2611ee29cb64" />

<img width="2003" height="1006" alt="image" src="https://github.com/user-attachments/assets/2b457622-0284-4b89-a3c8-fad5153dd775" />

 
</details>

---

## 6.4 Test the Detector on Real Photos (≤1.5h)

> **What / Why / How it contributes:** Every test so far has shown the detector rendered images. This subchapter shows it real photos it has never seen: real drones, real lighting, real cameras. It is the first measurement of the sim-to-real gap for perception, it needs no hardware, and the result decides whether you fix the synthetic data now or go straight to Chapter 7.

### Why test before flying

The 5.2 arena test and the 6.2 full loop both use Isaac Sim renders, so they cannot reveal what the renders get wrong about reality. A detector that fails on real photos will also fail in flight. Finding that out now costs an hour; finding it out in flight costs a flight session, and possibly a drone.

This test also checks the generalisation goal from Chapter 4.2B. Almost none of the drones in these photos are models the detector trained on, so finding them means it learned what a drone looks like in general, not just the models it saw.

### Step 1 — Collect two sets of photos

Create two folders and fill them with photos downloaded from the internet:

```bat
conda activate drone_vision
cd C:\projects\drone_pursuit\drone_pursuit
mkdir data\real_test\drones
mkdir data\real_test\no_drones
```

- **`drones`** — about 50 photos of drones **in flight**: many models, distances, backgrounds and lighting conditions. Prefer real flight shots over product photos, which show a large, sharp drone on a plain background.
- **`no_drones`** — 10–20 photos of things a drone camera could mistake for a drone: birds, empty sky, people, city lights, trees.

Four rules for both folders:

- **Real photos only.** Leave out AI-generated and heavily edited images. They don't show what a real camera sees, which is the whole point of this test.
- **No duplicates.** The same photo saved twice counts its result twice.
- **Never train on these photos.** Once the detector trains on them, they stop being a fair test.
- **Don't commit them to git.** Most internet photos are copyrighted. Add `data/real_test/` to your `.gitignore` and tell readers to collect their own.

> 💡 If YOLO prints `WARNING Image Read Error` for a file, it is usually a WebP image or a web page that the browser saved under a `.jpg` name. Open it in an image viewer and save it again as PNG or JPG.

### Step 2 — Run the detector on both folders

```bat
yolo detect predict model=C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v4\weights\best.pt source=C:\projects\drone_pursuit\drone_pursuit\data\real_test\drones save=True project=C:\projects\drone_pursuit\drone_pursuit\runs\detect name=real_test_drones_v4
yolo detect predict model=C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v4\weights\best.pt source=C:\projects\drone_pursuit\drone_pursuit\data\real_test\no_drones save=True project=C:\projects\drone_pursuit\drone_pursuit\runs\detect name=real_test_no_drones_v4
```

`project=` keeps the results inside your project folder no matter which folder you run the command from. The images with boxes drawn on them are saved in `runs\detect\real_test_drones_v4` and `runs\detect\real_test_no_drones_v4`.

### Step 3 — Count by eye

Open both result folders in Explorer and count three things:

- **Drones folder, hits and misses:** an image is a **hit** only if a box sits on a drone. An image with no box, or with a box only on something else, is a **miss**.
- **Drones folder, extra boxes:** count the images that have a box on something that is *not* a drone, even if the drone was also found.
- **No-drones folder, false alarms:** any image with a box is a **false alarm**.

Don't count from the terminal output. A line like `1 drone` only means YOLO drew one box somewhere; it does not say the box is on the drone.

### Our results (drone_v4)

| Measure | Result |
|---|---|
| Drones found | 45 of 53 photos, **about 85%** |
| Drone photos with an extra box on a non-drone | 4 of 53 |
| False alarms on bird photos | 3 of 14, **about 21%** |

The detector also found a DJI Tello, the drone used as the defender in Chapter 7, flying in a school gym.

What the errors had in common:

| Pattern | What happened |
|---|---|
| **Backlit silhouettes** | Drones against a sunset or bright sky became black shapes with no colour or surface detail. This was the most common cause of misses. |
| **Large, close drones** | Drones filling a big share of the photo were missed, while small, distant drones in the same photos were often found. |
| **Unusual views and shapes** | A hexacopter seen from directly above, and drones with raised or folding arms, were missed more often than flat four-arm drones seen from the side. |
| **Small, low-contrast drone indoors** | A small drone flying level with the camera in a busy gym was missed. |
| **False boxes on people and objects** | People near drones did not stop the detector finding the drone, but some people and objects got boxes of their own: a basketball player seen from above (0.90), the edge of a person's head (0.49), a small object on a gym floor (0.77). |
| **Birds** | Small, dark birds with spread wings against the sky got boxes at 0.30–0.72 confidence, even though bird photos were included in training. |
| **Out of scope** | A drone sitting on snow was missed. The defender only chases flying drones, so this miss does not matter. |

### What the results mean

**For a detector trained only on rendered images, about 85% is a strong result.** It confirms that the variety built into Chapter 4.2B carries over from renders to reality.

**False boxes are the weaker side, and they matter more for a chase.** A missed frame makes the defender lose the target briefly. A false box can steer it toward the wrong object. A false box on something that doesn't move, like the object on the gym floor, is the most dangerous kind: it appears in every frame, so a rule that waits for several readings in a row will not filter it out.

**Birds are partly an unavoidable limit.** A small, distant bird and a small, distant drone are both a few dark pixels with something sticking out on each side. Training on bird photos reduces these errors, but at long range no detector can tell them apart reliably from shape alone.

**Remember that these photos are sharper than Tello video.** Expect the real-flight detection rate to be lower than 85% until the Chapter 7 fine-tune.

### The decision

The detector is good enough for Chapter 7, where the Tello fine-tune closes the biggest remaining gap: the camera.

If you are still waiting for hardware, use the time for one targeted synthetic batch aimed at the patterns above: drones lit from behind, drones close enough to fill a large share of the frame, views from above, and human characters as distractors. Train a new detector with the batch added, rerun this test with the same photos, and compare.

> ✅ **Checkpoint 6.4**
> 1. Two test folders exist with real photos only, no duplicates, excluded from git and from all training
> 2. Detection rate, extra-box count and false-alarm rate recorded for drone_v4
> 3. Failure patterns written down
>
> Rerun this exact test after every change to the detector and compare against these numbers. A change that improves the simulation results but lowers these is a step backwards.

---

## 6.5 Review What Is Complete and Choose the Next Extension

<details>
<summary>Expand 6.3</summary>

**The simulation half is complete.** The defender captures a moving attacker using only what a camera reports, with no privileged information about the target.

**Chapter 7 is the next step**: putting this policy on the Tello you set up in 1.4 and finding out whether it transfers. Nothing needs retraining — the policy already commands stick channels at your measured rate, expects delayed readings, and uses only telemetry a Tello reports.

### Directions beyond that

Each of these builds on what you now have, ordered by effort:

1. **Reactive attacker** (hours): add a velocity component that flees from the defender to `_move_attacker` in 2.2, then re-run the 3.3 curriculum. A harder pursuit problem, entirely in simulation.
2. **Bearing-only range estimation** (a project): add a filter that accumulates bearings across many frames and combines them with the defender's own known motion to recover the attacker's actual position plus an uncertainty estimate. Standard probabilistic state estimation, and it sits *below* the existing policy, so no retraining is needed. It would also restore something Chapter 6 deliberately gave up: an inspectable distance estimate.
3. **True multi-agent** (project): two defenders against one RL-controlled attacker, using skrl's IPPO or MAPPO — the Direct workflow supports multi-agent environments. The reference point is the Tsinghua Multi-UAV pursuit-evasion work: adaptive curriculum, evader prediction network, and sim-to-real on real quadrotors.
4. **OmniDrones** (project): a full drone-RL framework on Isaac Sim with realistic rotor dynamics and controllers, from the same lineage as that paper — the step beyond the simplified force model used here.

</details>

</details>

</details>

---

# 🏁 MILESTONE 6 — The Defender Chases the Attacker Using Only Its Camera

<details>
<summary>Expand Milestone 6 — what was achieved and how to demo it</summary>

**What was achieved**

The chase now runs on vision alone. At each step, the defender's camera renders a picture, the detector draws a box around the attacker, and a converter turns that box into the seven attacker readings the policy was trained on. The simulator's exact attacker position is never given to the policy. Compared with Milestone 3's calculated readings, the camera version catches the attacker almost as often (about 98% of chases), even though the detector sees it in only about half of the steps.

**Scripts and files behind it**

| File | Role |
|---|---|
| `scripts\demo\vision_bridge.py` | Runs the detector and converts its box into the 7 readings |
| `scripts\demo\vision_pursuit_demo.py` | Runs the chases: `calculated` round (simulator readings) vs `camera` round (detector readings) |
| `models\drone_detector.onnx` | The detector from Milestone 5 |
| `logs\skrl\quadcopter_direct\2026-09-30_13-27-20_ppo_torch\checkpoints\best_agent.pt` | The policy from Milestone 3, unchanged |

**Demo A — watch a chase through the defender's eyes (about 1 minute)**

> **Environment:** `env_drone` · **Run from:** `C:\projects\drone_pursuit\drone_pursuit` · needs OpenCV: `python -c "import cv2"` must not error
>
> The camera works with one arena only. This script always uses one arena and switches cameras on.

```bat
conda activate env_drone
cd C:\projects\drone_pursuit\drone_pursuit
python scripts\demo\vision_pursuit_demo.py --checkpoint C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\2026-09-30_13-27-20_ppo_torch\checkpoints\best_agent.pt --enable_cameras --mode camera --episodes 3 --show_view --record C:\projects\drone_pursuit\drone_pursuit\data\demo_view.mp4
```

**What the audience sees:** a **Defender camera** window. A green box sits on the attacker and grows as the defender closes in, with a yellow line from the centre cross to the box (the direction the policy steers by). It also shows the true distance next to the camera's estimate, and the time-to-contact. The box turns red with **CAMERA SAYS: CAPTURED** at the end of each chase. The same view is saved to `data\demo_view.mp4` for slides. Don't add `--headless`: on Windows, headless runs sometimes render a blind camera.

**Demo B — the proof in numbers: camera vs calculated readings (about 5 minutes)**

```bat
python scripts\demo\vision_pursuit_demo.py --checkpoint C:\projects\drone_pursuit\drone_pursuit\logs\skrl\quadcopter_direct\2026-09-30_13-27-20_ppo_torch\checkpoints\best_agent.pt --enable_cameras --episodes 20
```

**What the audience sees:** one line per chase, then a summary comparing the two rounds' capture rates, ending in `RESULT: PASS` (calculated ≥ 80%, camera ≥ 60%, gap ≤ 25 points). The full 100-chase result from Chapter 6.2:

<img width="1627" height="568" alt="6.2 summary: calculated vs camera rounds" src="https://github.com/user-attachments/assets/4bd54dd9-6de8-44ca-8e02-02a5f51e29e8" />

</details>

---

# ██ BLOCK G — Transfer the Trained Models to the Real Drone and Fly It ██

> 🔌 **DRONE HARDWARE REQUIRED — every subchapter.** 7.1 is the only one you can complete with the drone still in its box; 7.2 needs the Tello with its propellers off; 7.3 and 7.4 need the Tello flying, plus the target drone, guards and spare batteries.

<details>
<summary>Expand Block G</summary>

**What this block is for.** Everything so far ran in simulation. This block moves the two trained networks onto the real Tello. First the policy is extracted into its own file, `policy.onnx`, so it can run without Isaac Lab. Then a new flight script on your laptop reads the Tello's camera, runs the detector and the policy, and sends commands to the drone over Wi-Fi. Every flight is recorded, and the recordings are used to improve both networks.

**Nothing is retrained to get here.** The policy already commands stick channels, already decides at your drone's measured rate, already expects delayed readings, and already uses only telemetry a Tello reports. That is what 1.4 bought by coming before Chapter 3.

**What you still need to buy:** the attacker drone (a cheap toy quadcopter, C$50–70), spare propellers, a couple of batteries, and bright tape or a coloured shell for the target so the detector can find it at range. Total remaining spend is under C$100.

**The files created in this block:**

```
C:\projects\drone_pursuit\drone_pursuit\scripts\demo\export_policy.py   ← 7.1
C:\projects\drone_pursuit\drone_pursuit\scripts\demo\fly_real.py        ← 7.2
C:\projects\drone_pursuit\drone_pursuit\models\policy.onnx              ← output of 7.1
C:\projects\drone_pursuit\drone_pursuit\flights\                        ← flight recordings
```

---

# Chapter 7 — Export the Trained Models to the Real Drone and Fly the Chase

> 🔌 **DRONE HARDWARE REQUIRED** from 7.2 onward.

<details>
<summary>Expand Chapter 7</summary>

## 7.1 Export the Trained Policy from the Checkpoint to an ONNX File (≤1.5h)

> 💻 **No hardware needed for this subchapter** — it runs entirely in `env_drone`.

<details>
<summary>Expand 7.1</summary>

> **What this subchapter does:** your trained policy is stored inside a **checkpoint** (a skrl save file, `best_agent.pt`), which needs Isaac Lab and skrl to open. The flight script in 7.2 runs without Isaac Lab. So this subchapter extracts the part of the checkpoint that makes decisions and saves it as `policy.onnx`, the same kind of conversion 5.2 did for the detector. It then checks that the exported file gives the same commands as the checkpoint for the same inputs.

### What a checkpoint contains, and which part you need

A checkpoint is a save file. During training, skrl periodically writes the state of the learning process to a `.pt` file so a run can be resumed or evaluated later — it is what `play.py` loads and what you resumed from in 3.3 Step 3.

| Inside it | Needed at flight time? |
|---|---|
| **The actor** — maps 17 observations to 4 commands | **Yes. This is the policy.** |
| **The critic** — estimated future reward, used only to compute PPO updates | No |
| **Optimiser state** — how PPO was adjusting weights mid-run | No |

Exporting means reaching past the training machinery and taking only the actor.

### Step 1 — Write the export script

<details>
<summary>Expand Step 1</summary>

> **Environment:** `env_drone`

This step creates `export_policy.py`. It loads the checkpoint the same way `play.py` does, keeps only the **actor** (the network that turns the 17 observations into 4 commands), and saves it as `models\policy.onnx`.

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\export_policy.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\demo\export_policy.py
# ── NEW file — the whole content, nothing to insert into.
# ── Reads : your Ch.3 checkpoint (command line)
# ── Writes: C:\projects\drone_pursuit\drone_pursuit\models\policy.onnx

"""Extract the actor network from a skrl checkpoint and save it as ONNX."""
import argparse, torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, default=r"C:\projects\drone_pursuit\drone_pursuit\models\policy.onnx")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
from skrl.utils.runner.torch import Runner
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry
import drone_pursuit.tasks  # noqa: F401

TASK = "Template-Drone-Pursuit-Direct-v0"
env_cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
env_cfg.scene.num_envs = 1
env = SkrlVecEnvWrapper(gym.make(TASK, cfg=env_cfg, render_mode=None))

runner = Runner(env, load_cfg_from_registry(TASK, "skrl_cfg_entry_point"))
runner.agent.load(args.checkpoint)
runner.agent.set_running_mode("eval")


class DeterministicActor(torch.nn.Module):
    """Wraps the policy so ONNX sees a plain observations → actions function."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, obs):
        out = self.net.act({"states": obs}, role="policy")
        return out[2]["mean_actions"]        # the mean, not a random sample


wrapper = DeterministicActor(runner.agent.policy)
dummy = torch.zeros(1, 17, device=runner.agent.device)      # 17 = your obs size
torch.onnx.export(
    wrapper, dummy, args.out,
    input_names=["obs"], output_names=["action"],
    dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
    opset_version=17,
)
print(f"exported → {args.out}")

# ── SECTION 2 (Step 2) IS APPENDED BELOW THIS LINE ──────────────────────────
```

*Run from:* `any folder` — *the script lives in:* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\`
```bat
conda activate env_drone
python C:\projects\drone_pursuit\drone_pursuit\scripts\demo\export_policy.py --checkpoint C:\projects\drone_pursuit\drone_pursuit\logs\skrl\<run-folder>\checkpoints\best_agent.pt
```

**Why the mean and not a sample.** During training the policy draws its action from a distribution so it explores alternatives. In flight you want the same observation to produce the same command every time, so the export takes the centre of that distribution instead of drawing from it. Exporting the sampling version gives a drone that behaves slightly differently each run, which is almost impossible to debug.

⚠️ The dictionary key holding the mean varies between skrl versions. If that line fails, print `out` and inspect the third element — usually `mean_actions`, sometimes `net_output`.

</details>

### Step 2 — Prove the exported file matches the checkpoint

<details>
<summary>Expand Step 2</summary>

> **Environment:** `env_drone`

An export can go wrong without any error: the file loads but returns slightly different commands. On the drone that looks like bad flying, and you would blame the hardware, the detector or the delay. This step feeds the same 17 random numbers to the checkpoint and to the ONNX file and compares the four commands each returns.

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\export_policy.py`

```python
# ── FILE: ...\scripts\demo\export_policy.py ─────────────────────────────────
# ── SECTION: append at the very END of the file ─────────────────────────────

print(f"exported → {args.out}")          # ← last line from Step 1

# ▼▼▼ INSERT HERE! — the faithfulness check ▼▼▼
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
probe = torch.randn(1, 17, device=runner.agent.device)
from_torch = wrapper(probe).detach().cpu().numpy()
from_onnx = sess.run(None, {"obs": probe.cpu().numpy()})[0]
print("max difference:", np.abs(from_torch - from_onnx).max())
# ▲▲▲ END OF INSERT ▲▲▲
```

Below about 1e-4 means faithful.

</details>

### Step 3 — Confirm both models sit together in `models\`

<details>
<summary>Expand Step 3</summary>

> **Environment:** none needed — you are checking that two files exist.

This step confirms that the two files the flight script needs sit in one folder: `drone_detector.onnx` from 5.2 and `policy.onnx` from Step 1.

*Folder to open:* `C:\projects\drone_pursuit\drone_pursuit\models\`

```
C:\projects\drone_pursuit\drone_pursuit\models\
    drone_detector.onnx     ← Chapter 5.2
    policy.onnx             ← this subchapter
```

These two files are the entire transfer. The environment, the reward function, the arena and Isaac Lab itself all stay behind.

</details>

> ✅ **Checkpoint 7.1**
> 1. `policy.onnx` exists and loads under onnxruntime
> 2. Its output matches the checkpoint to within 1e-4 on random input
> 3. Both models sit together in `models\`

</details>

---

## 7.2 Write the Flight Script and Bench-Test It with the Propellers Removed (≤1.5h)

> 🔌 **DRONE HARDWARE REQUIRED** — the Tello, powered on, with its propellers removed for the bench test.

<details>
<summary>Expand 7.2</summary>

> **What this subchapter does:** creates the flight script, `fly_real.py`. It runs on your laptop and repeats the loop below 20 times a second: take the newest Tello camera frame, find the attacker with the detector, convert the rectangle with 6.1's converter, add the drone's own speed and tilt, ask the policy for four commands, and send them to the Tello. It records every reading and command to a CSV file and the video to an MP4, for use in 7.4. You then run it with the propellers removed, so every part can be checked safely, above all that each command moves the drone in the intended direction.

### The loop

```
  ┌─► newest camera frame
  │        ↓
  │   detector → rectangle, or nothing
  │        ↓
  │   seven readings   (Chapter 6.1's converter, unchanged)
  │        ↓
  │   drone's own speed and tilt
  │        ↓
  │   assemble 17 numbers, in the trained order
  │        ↓
  │   policy → four numbers
  │        ↓
  │   send as stick commands
  │        ↓
  └── wait, so the loop runs at the rate you trained at
```

### Step 1 — Create the flight-recording folder

<details>
<summary>Expand Step 1</summary>

> **Environment:** none needed — this is a folder command.

*Run from:* `any folder`
```bat
mkdir C:\projects\drone_pursuit\drone_pursuit\flights
```

This step creates the `flights\` folder, where every flight's CSV and video will be saved.

**Do this before flying, not after.** The script opens its log file immediately after takeoff, and Python's `open()` fails if the parent folder is missing — which would crash the script with the drone already in the air.

</details>

### Step 2 — Write the flight script

<details>
<summary>Expand Step 2</summary>

> **Environment:** `env_drone` to run it; none needed to write it.

This step creates the flight script. It loads both ONNX files, connects to the Tello, starts recording, and runs the loop shown above until you stop it.

*File to CREATE (new, empty file):* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\fly_real.py`

```python
# ── FILE: C:\projects\drone_pursuit\drone_pursuit\scripts\demo\fly_real.py
# ── NEW file — the whole content, nothing to insert into.
# ── Imports: vision_bridge.py, in this SAME folder (scripts\demo\)
# ── Loads  : C:\projects\drone_pursuit\drone_pursuit\models\drone_detector.onnx
# ──          C:\projects\drone_pursuit\drone_pursuit\models\policy.onnx
# ── Writes : C:\projects\drone_pursuit\drone_pursuit\flights\flight_<stamp>.csv / .mp4
# ── NOTE   : this script NEVER imports Isaac Lab.

"""Fly the Tello with the policy trained in simulation."""
import time, threading, csv, datetime
import numpy as np, onnxruntime as ort, cv2
from djitellopy import Tello
from vision_bridge import DroneDetector, CameraReadingBridge

CONTROL_HZ = 20                  # your measurement from 1.4
DT = 1.0 / CONTROL_HZ
MODELS = r"C:\projects\drone_pursuit\drone_pursuit\models"

detector = DroneDetector(rf"{MODELS}\drone_detector.onnx")
bridge = CameraReadingBridge()
policy = ort.InferenceSession(rf"{MODELS}\policy.onnx", providers=["CPUExecutionProvider"])

drone = Tello()
drone.connect()
print(f"battery: {drone.get_battery()}%")
if drone.get_battery() < 30:
    raise SystemExit("charge before flying")
drone.streamon()
reader = drone.get_frame_read()

# --- every flight is recorded, for 7.4 --------------------------------------
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
log = open(rf"C:\projects\drone_pursuit\drone_pursuit\flights\flight_{stamp}.csv", "w", newline="")
writer = csv.writer(log)
writer.writerow(["t", "bx", "by", "asz", "dbx", "dby", "dasz", "visible",
                 "vx", "vy", "vz", "roll", "pitch",
                 "act0", "act1", "act2", "act3", "loop_ms"])
video = cv2.VideoWriter(rf"C:\projects\drone_pursuit\drone_pursuit\flights\flight_{stamp}.mp4",
                        cv2.VideoWriter_fourcc(*"mp4v"), CONTROL_HZ, (960, 720))

# --- emergency stop ----------------------------------------------------------
# The drone already HAS one: drone.emergency() cuts the motors. This thread only
# gives you a keyboard trigger for it. It is a convenience, not a new mechanism.
running = True


def watch_for_stop():
    global running
    choice = input(">>> ENTER = land normally   |   'x' + ENTER = cut motors <<<\n")
    running = False
    if choice.strip().lower() == "x":
        drone.emergency()


threading.Thread(target=watch_for_stop, daemon=True).start()

prev_action = np.zeros(4, dtype=np.float32)
t0 = time.time()
drone.takeoff()                  # ◄── COMMENT OUT for the Step 3 bench test
time.sleep(2)

try:
    while running:
        loop_start = time.time()

        # 1 — SEE
        frame = reader.frame
        if frame is None:
            continue
        video.write(frame)
        rgb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (640, 480))

        # 2 — the seven readings
        readings = bridge.update(detector.detect(rgb))

        # 3 — the drone's own motion (speeds are cm/s → m/s)
        roll = np.radians(drone.get_roll())
        pitch = np.radians(drone.get_pitch())
        self_state = np.array([
            drone.get_speed_x() / 100.0,
            drone.get_speed_y() / 100.0,
            drone.get_speed_z() / 100.0,
            np.sin(roll), np.sin(pitch), -np.cos(roll) * np.cos(pitch),
        ], dtype=np.float32)

        # 4 — assemble the 17 numbers, in the SAME order as 3.1 Part G
        obs = np.concatenate([self_state, readings, prev_action])[None].astype(np.float32)

        # 5 — DECIDE.  ◄── THIS LINE IS THE TRAINED POLICY RUNNING.
        #     `policy` is the ONNX file from 7.1. Everything Chapters 2 and 3
        #     trained lives inside it.
        action = np.clip(policy.run(None, {"obs": obs})[0][0], -1.0, 1.0)
        prev_action = action.copy()

        # 6 — ACT.  Tello channels: left/right, forward/back, up/down, yaw (−100..100)
        #     ◄── THIS MAPPING IS A GUESS until Step 3 verifies it.
        drone.send_rc_control(
            int(action[1] * 100),
            int(action[0] * 100),
            int(action[2] * 100),
            int(action[3] * 100),
        )

        # 7 — record and hold the rate
        loop_ms = (time.time() - loop_start) * 1000
        writer.writerow([f"{time.time() - t0:.3f}", *[f"{v:.4f}" for v in readings],
                         *[f"{v:.3f}" for v in self_state[:5]],
                         *[f"{v:.3f}" for v in action], f"{loop_ms:.1f}"])

        if loop_ms / 1000 < DT:
            time.sleep(DT - loop_ms / 1000)
        else:
            print(f"loop overran: {loop_ms:.0f} ms")
finally:
    drone.send_rc_control(0, 0, 0, 0)
    drone.land()                 # ◄── COMMENT OUT for the Step 3 bench test
    drone.streamoff()
    log.close()
    video.release()
    print(f"flight recorded → flight_{stamp}.csv / .mp4")
```

**Three things worth understanding in that script:**

**The channel mapping in step 6 is a guess until verified.** Which action index drives which stick depends on the order you assigned in 3.1 Part A. Get it wrong and the drone translates sideways when the policy meant forward.

**Every flight is recorded automatically** — a CSV of every observation and command plus the raw video. This costs nothing during flight and is the entire input to 7.4. A flight you did not record teaches you only what you happened to notice while it was happening.

**The Tello lands itself after 15 seconds without a command**, so a crashed script does not leave a drone flying.

</details>

### Step 3 — Bench-test with the propellers removed

<details>
<summary>Expand Step 3</summary>

> **Environment:** `env_drone` — 🔌 **Tello powered on, propellers OFF.**

This step runs the script with the drone powered on but unable to fly, and checks each part while you hold the attacker in your hand. A command pointing the wrong way costs nothing to find here; found in flight, it crashes the drone. Take the propellers off, then disable takeoff and landing:

*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\fly_real.py`

```python
# ── FILE: ...\scripts\demo\fly_real.py ──────────────────────────────────────
# ── SECTION: two lines, one before the loop and one in the finally block ────

# BEFORE the loop:
# drone.takeoff()          ◄── COMMENT OUT for the bench test
time.sleep(2)

# ... and inside `finally:` ...
    drone.send_rc_control(0, 0, 0, 0)
    # drone.land()         ◄── COMMENT OUT for the bench test
    drone.streamoff()
```

*Run from:* `any folder` — *the script lives in:* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\`
```bat
conda activate env_drone
python C:\projects\drone_pursuit\drone_pursuit\scripts\demo\fly_real.py
```

Hold the attacker drone in front of the camera by hand and check all six rows:

| Check | What you should see |
|---|---|
| Detection works | `visible` is 1 with the attacker in view, 0 when hidden |
| Bearings correct | Move it left; `bx` moves consistently one way — note which |
| Size responds | Move it closer; `asz` grows |
| Commands sensible | Attacker to the left → the left/right command is non-zero and correctly signed |
| Rate holds | No "loop overran" messages |
| Emergency stop | Both ENTER and `x` behave as expected |

**If commands point the wrong way, fix the channel mapping now**, before anything spins. Restore `takeoff()` and `land()` afterwards.

</details>

> ✅ **Checkpoint 7.2**
> 1. Bench run passes all six checks
> 2. A CSV and MP4 appeared in `C:\projects\drone_pursuit\drone_pursuit\flights\`
> 3. You know which action index drives which direction

</details>

---

## 7.3 Fly the Chase in Six Staged Tests (≤1.5h per stage)

> 🔌 **DRONE HARDWARE REQUIRED** — Tello flying with propellers and guards, plus the target drone from Stage 3 onward.

<details>
<summary>Expand 7.3</summary>

> **What this subchapter does:** flies the chase for real, in six stages. Each stage adds exactly one new thing: hover only, then the live policy, then a still attacker, a hand-carried one, a slow flying one, and a faster one. If stage 3 fails, the cause is the one thing stage 3 added. Going straight to a flying attacker leaves too many possible causes for any failure, and risks breaking the drone.

### Before every session

Propeller guards on. Eye protection. Clear space. Nobody else present. Battery above 30%. Hand near the keyboard.

### Step 1 — Work through the six stages in order

<details>
<summary>Expand Step 1</summary>

> **Environment:** `env_drone` — 🔌 drone flying.

Run the stages in order, and move on only when the current one works. The command is the same every time; the stages differ in small edits to the script and in where the attacker is.

*Run from:* `any folder` — *the script lives in:* `C:\projects\drone_pursuit\drone_pursuit\scripts\demo\`
```bat
conda activate env_drone
python C:\projects\drone_pursuit\drone_pursuit\scripts\demo\fly_real.py
```

**Stage 1 — Hover only.** Restore `takeoff()`, but force the policy output to zero so the drone just hovers. In `fly_real.py`, immediately after the `action = np.clip(...)` line, temporarily add `action[:] = 0.0`. Checks that the loop holds 20 Hz while flying, that video keeps up, and that landing works. Two minutes.

**Stage 2 — Live policy, no attacker.** Remove the `action[:] = 0.0` line and let the policy run with nothing to detect. It should sit roughly still, holding its last reading with `visible` at 0. If it wanders off aggressively, the lost-sight behaviour is wrong — stop and confirm the converter is holding values rather than zeroing them.

**Stage 3 — Stationary attacker on a stand, two metres away.** The defender should approach and stop at capture distance. This is the first real test of the transfer.

**Stage 4 — Hand-carried attacker.** Walk it slowly across the space.

**Stage 5 — Flying attacker, slow.** Both airborne, attacker near walking pace.

**Stage 6 — Increase attacker speed.** The Chapter 3.3 curriculum again, this time in hardware.

</details>

### Step 2 — Diagnose failures from the log, not from memory

<details>
<summary>Expand Step 2</summary>

> **Environment:** none needed — you are reading CSV files.

When a stage fails, this step shows how to find the cause in the recorded CSV instead of guessing from what you saw. Match what the drone did to a row in the table, then check the column it names.

*Folder to open:* `C:\projects\drone_pursuit\drone_pursuit\flights\`

| What you see | Most likely cause | What to check in the CSV |
|---|---|---|
| Oscillates while hovering | Stand-in stabiliser from 3.1 does not match the Tello's | Commands alternating sign rapidly |
| Overshoots repeatedly | Real delay exceeds the range you trained for | Re-measure delay; widen `obs_delay_*` |
| Drifts to one side | Real drift larger than the randomised range | `vx`/`vy` biased while commands are near zero |
| Stops or wanders when the target moves | Detector losing the target | `visible` dropping to 0 often |
| Works close, fails far | Detector cannot resolve a small target | `asz` small, `visible` flickering |
| Flies the wrong way entirely | Channel mapping wrong | Commands correctly signed but on the wrong axis |

Almost every row above is answered by the CSV rather than by what you saw from across the room. Read the log before forming a theory.

</details>

### On legality

Indoors in a private space is the least regulated situation. Outdoors in Canada, drone operation falls under Transport Canada rules, and deliberately flying one aircraft toward another is not routine. Check current requirements before flying outdoors at all.

> ✅ **Checkpoint 7.3 — SIM-TO-REAL VALIDATED**
> A policy trained entirely in simulation flies a real drone, finds a real target through a real camera, and closes on it. Record it.

</details>

---

## 7.4 Improve the Detector and the Simulation Using Recorded Flight Data (≤1.5h per cycle)

> 🔌 **DRONE HARDWARE REQUIRED** — you need the recordings from 7.3, and each cycle ends with another flight.

<details>
<summary>Expand 7.4</summary>

> **What this subchapter does:** uses the flights recorded in 7.3 to improve the next round, in two ways. Step 1 retrains the detector on real footage of your target drone, which it has never seen. Step 2 adjusts simulator settings (how fast the drone speeds up, how much it drifts, how late the camera is) to match how the real Tello behaved; you then retrain the policy in that corrected simulation. Each cycle brings the simulation closer to reality, so the next policy works better on the drone.

### Why the policy is not trained on flight data directly

PPO needs millions of environment steps; one flight gives a few thousand, and the informative ones are crashes. Nobody trains a task like this on real hardware. The improvements loop through the simulator instead:

```
   real flight ──► what was wrong? ──► fix the SIMULATION ──► retrain ──► fly again
                                            ▲
                                  (the sim becomes more truthful each
                                   cycle, so the policy transfers better)
```

This is **system identification**: using measurements of the real system to correct your model of it.

**What is automatic and what is not.** Collection is automatic and complete — every observation, command, loop time and video frame lands in `flights\` on every run. Interpretation is manual: you read the logs, decide what was wrong, and change a parameter. No code here adjusts the simulator on its own, and writing one would be a research project. What you have is complete data plus the checklist below, which is what makes the manual step twenty minutes rather than guesswork.

### Step 1 — Fine-tune the detector on real footage (largest gain, least effort)

<details>
<summary>Expand Step 1</summary>

> **Environment:** `drone_vision` for the YOLO commands; the frame extraction itself needs none.

The detector was trained only on simulated images of a Crazyflie. The videos recorded in 7.3 show your real target drone through the real Tello camera, so they are the best material for improving it. This step turns them into labelled training images and fine-tunes the detector on them.

**1 — Extract frames** — every tenth, since consecutive frames at 20 Hz are nearly identical:

*Run from:* `any folder` — *source videos in:* `C:\projects\drone_pursuit\drone_pursuit\flights\`
```bat
mkdir C:\projects\drone_pursuit\drone_pursuit\data\real\images
```

**2 — Pre-label them with the detector you already have**, then correct what it got wrong. You never label from a blank slate:

*Run from:* `C:\projects\drone_pursuit\drone_pursuit`
```bat
conda activate drone_vision
yolo detect predict model=C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v1\weights\best.pt source=C:\projects\drone_pursuit\drone_pursuit\data\real\images save_txt=True save_conf=True conf=0.25
```

`save_txt` writes YOLO-format labels beside each image. Load those into any labelling tool and you are reviewing boxes rather than drawing them — five to ten times faster.

**3 — Propagate across nearby frames.** Because these come from continuous video, a box on frame *n* is nearly right for frame *n+1*. CVAT, Label Studio and Roboflow all interpolate between two corrected frames.

**4 — Spend the effort where the detector failed.** Two automatic ways to find those frames: any pre-labelled box below about 0.4 confidence, and any row in the flight CSV where `visible` flickers between 0 and 1. Pull those timestamps and extract the matching frames. Frames where the attacker is large and obvious teach the network almost nothing.

Reviewing 200–400 pre-labelled frames takes roughly 45 minutes, against several hours drawing from scratch. It cannot be fully automated — an auto-labeller good enough to do it unsupervised would already be the detector you are trying to build.

**5 — Fine-tune from your synthetic model**, not from scratch. You also need a `drone.yaml` for this new folder, identical to 4.3's but with `path:` pointing at `data\real`:

*Run from:* `C:\projects\drone_pursuit\drone_pursuit`
```bat
yolo detect train data=C:\projects\drone_pursuit\drone_pursuit\data\real\drone.yaml model=C:\projects\drone_pursuit\drone_pursuit\runs\detect\drone_v1\weights\best.pt epochs=40 imgsz=640 name=drone_real
```

**6 — Re-export to ONNX** at `imgsz=480,640`, copy over `models\drone_detector.onnx`, and re-measure `capture_ang_size`. A target of different width at the same distance fills a different share of the frame, so the old threshold would declare capture at the wrong distance.

</details>

### Step 2 — Correct the simulation constants from the flight logs

<details>
<summary>Expand Step 2</summary>

> **Environment:** none needed — you are reading logs and editing cfg values.

This step compares how the simulated drone behaves with how the real one did, using the flight CSVs, and adjusts four simulation settings to match. Then you retrain the policy.

*Logs to read:* `C:\projects\drone_pursuit\drone_pursuit\flights\flight_<stamp>.csv`
*File to edit:* `C:\projects\drone_pursuit\drone_pursuit\source\drone_pursuit\drone_pursuit\tasks\direct\quadcopter\quadcopter_env.py`

```python
# ── FILE: ...\tasks\direct\quadcopter\quadcopter_env.py ─────────────────────
# ── SECTION: class QuadcopterEnvCfg — four numbers you already added ────────
# ── Change them IN PLACE; nothing new is inserted here.

    max_speed = 2.0        # ◄── LOWER if max forward command produced less speed
    vel_gain = 3.0         # ◄── RAISE if the real drone accelerated faster than sim
    obs_delay_max = 6      # ◄── RAISE if the drone overshoots consistently
    # and in _reset_idx, widen the 0.15 multiplier on self._drift if the real
    # residual velocity at zero command exceeds the randomised range
```

**The stand-in stabiliser.** Find a segment where you commanded a steady forward value and plot how `vx` rose. If the real drone accelerated faster than the simulation does, raise `vel_gain`; slower, lower it. Ten minutes comparing two plots beats any amount of guessing at 3.1's approximation.

**The drift range.** Find segments with near-zero commands and read the residual `vx`/`vy`. That is your Tello's true drift. Widen the randomisation range in 3.3 Step 0 so it comfortably contains that value.

**The delay range.** Consistent overshoot means the real delay exceeds what you trained for. Widen `obs_delay_max`.

**The speed limits.** If maximum forward command produced less speed than `max_speed` assumes, lower `max_speed` — otherwise the policy plans manoeuvres around performance the drone does not have.

Then retrain (3.3 Step 1) and fly again (7.3).

</details>

### What good iteration looks like

| Cycle | Typical change | Typical result |
|---|---|---|
| 1 | Detector fine-tuned on real frames | Far fewer lost-sight events |
| 2 | `vel_gain` and drift corrected from logs | Smoother approach, less weaving |
| 3 | Delay range widened | Overshoot reduced |
| 4 | Attacker speed increased | A harder task, honestly passed |

**Change one thing per cycle.** Two changes and a better result tells you nothing about which helped — the same rule that governed Chapters 2 and 3, now applied to hardware.

> ✅ **Checkpoint 7.4**
> 1. At least one detector fine-tune from real footage, with measurably fewer lost-sight events
> 2. At least one simulation parameter corrected from flight logs
> 3. A second flight session visibly better than the first

</details>

</details>

</details>

---

# Appendix A — Check Versions and Diagnose Compatibility Symptoms

<details>
<summary>Expand Appendix A</summary>

A reference to use when something breaks, not a task. The first table lists the version of each library this tutorial was built with and why it is fixed. The second matches common symptoms to their likely cause.

| Component | Version targeted | Pin reason |
|---|---|---|
| Isaac Sim | 5.1.0 (pip) | Isaac Lab 2.3 is built on it; Python 3.11 required |
| Isaac Lab | 2.3 line — `isaaclab` extension 0.48.0, `isaaclab_tasks` 0.11.8, `isaaclab_assets` 0.2.3 | current API (`isaaclab.*`), TiledCamera, template wizard |
| torch | 2.7.0+cu128 | shipped with this Isaac Lab; do not replace |
| Python (both envs) | 3.11 | dictated by Isaac Sim 5.x |
| torch (env_drone) | 2.7.0+cu128, installed by Isaac Lab — **never upgrade manually** | CUDA build; a re-resolve silently drops GPU support |
| setuptools (env_drone) | 80.10.2 — **must stay below 81** | 82 removed `pkg_resources`, which tensorboard's dependencies still import |
| numpy (env_drone) | 1.26.x — **must stay below 2** | Isaac Sim 5.1's compiled code was built for NumPy 1; pinned with `numpy<2` in `constraints.txt` (1.0 Step 5) |
| opencv-python (env_drone) | below 4.12 | 4.12 and later require NumPy 2 (1.4 Step 1) |
| skrl | as installed by Isaac Lab RL extras | the wizard's yaml targets it |
| ultralytics (drone_vision only) | latest | isolated env → free to float |
| onnxruntime (env_drone) | latest | runs the detector without pulling in torch |

**Symptoms → likely cause quick table**

| Symptom | Check |
|---|---|
| `cuda: False` after any install | something replaced torch — `pip list | findstr torch`, reinstall per Isaac Lab docs |
| Crazyflie USD not found | asset path renamed in 5.x: `Robots/Bitcraze/Crazyflie/cf2x.usd` |
| `TypeError: Unable to write from unknown dtype, kind=i, size=0` in a Replicator call | NumPy 2 in `env_drone`, usually pulled in by an OpenCV upgrade — 4.1, Troubleshooting 1 |
| SDG script never finishes, prints nothing, or floods `data\raw` with thousands of files | Replicator's `BasicWriter` / `rep.orchestrator` pattern hangs under Isaac Lab on Isaac Sim 5.1 — 4.1, Troubleshooting 2 |
| Camera task OOM | fewer envs, smaller resolution; cameras dominate VRAM |
| Ghost imports after refactor | delete `__pycache__` in the task package |
| `isaaclab.__version__` looks too low (0.x) | that is the extension version, not the release; check `pip list | findstr isaacsim` instead |
| `git describe` shows an old tag on `main` | `main` is untagged between releases; the Isaac Sim version is the reliable indicator |
| ONNX output shape ≠ (1,5,6300) | exported the wrong .pt (pretrained 80-class instead of your best.pt) |
| Chase works in Ch.3, degrades badly in Ch.6 | field of view mismatch — `TiledCameraCfg` focal length must match `cam_focal_mm`/`cam_aperture_mm` in the env cfg |
| Defender flies off when attacker leaves frame | `visible` flag not wired, or previous readings not held on a miss |
| Ch.7: policy fine in sim, oscillates on hardware | real delay exceeds the trained range, or the stand-in stabiliser in 3.1 does not match the drone — re-measure, widen `obs_delay_*`, retrain |
| Ch.7: video latency near one second | buffering, not the drone — set the capture buffer size to 1 and read in a thread that discards stale frames |
| Ch.7: works close, fails far | detector cannot resolve a small target — add far-range training frames or brighter markers |
| Ch.7: drone flies sideways when it should go forward | action-to-stick channel mapping wrong in the flight script — verify on the bench with propellers off |
| Ch.7: ONNX policy disagrees with the checkpoint | the export wrapper extracted a sampled action instead of the distribution mean |
| Ch.7: "loop overran" printing constantly | detector or frame conversion too slow for the control rate — lower the detector input size |

</details>

# Appendix B — Plan Your Time, Hardware and Dependencies

<details>
<summary>Expand Appendix B</summary>

A planning table: how long each subchapter takes, whether it needs the drone, and which subchapters must be finished first.

| Block | Subchapter | Hardware | ~Time | Depends on |
|---|---|---|---|---|
| A | 1.0 Isolate the project | 💻 | 1.5h | — |
| A | 1.1 Understand the flight code | 💻 | 1.5h | 1.0 |
| A | 1.2 External project | 💻 | 1.5h | 1.0, 1.1 |
| A | 1.3 Vision env + boundary tests | 💻 | 1.5h | 1.0 |
| A | **1.4 Set up and measure the Tello** | 🔌 | **1.5h** | **drone in hand** |
| B | 2.1 Spawn the attacker in every env | 💻 | 1.5h | 1.2 |
| B | 2.2 Move the attacker along a randomised path | 💻 | 1.5h | 2.1 |
| C | 3.1 Define commands and observations | 💻 | 1.5h | 2.2, **1.4** |
| C | 3.2 Write the reward and episode endings | 💻 | 1.5h | 3.1 |
| C | 3.3 Randomise, train, read the curves | 💻 | 1.5h (+ GPU hours) | 3.2 |
| D | 4.1 Build the Replicator SDG script | 💻 | 1.5h | 1.2 (parallel to Block C) |
| D | 4.2 Randomise and generate 2500 frames | 💻 | 1.5h | 4.1 |
| D | 4.3 Convert to YOLO format and verify | 💻 | 1.5h | 4.2 |
| E | 5.1 Fine-tune YOLOv8-nano | 💻 | 1.5h | 4.3, 1.3 |
| E | 5.2 Test on arena frames and export ONNX | 💻 | 1.5h | 5.1 |
| F | 6.1 Write the bounding-box converter | 💻 | 1.5h | 5.2 |
| F | 6.2 Run the full loop in simulation | 💻 | 1.5h+ | 3.3, 6.1 |
| F | 6.3 Review and choose the next extension | 💻 | — | — |
| G | 7.1 Export the policy to ONNX | 💻 | 1.5h | 6.2 |
| G | 7.2 Write the flight script and bench-test | 🔌 propellers off | 1.5h | 7.1 |
| G | 7.3 Fly in six staged tests | 🔌 flying | 1.5h per stage | 7.2 |
| G | 7.4 Improve from real flight data | 🔌 flying | 1.5h per cycle | 7.3 |

**Buy the hardware early.** Subchapter 1.4 needs the Tello in hand, and everything from Chapter 3 onward is built on its measurements. Ordering the drone while working through 1.0–1.3 keeps the sequence unbroken. The target drone is not needed until 7.3.

</details>

## Sources

<details>
<summary>Expand sources</summary>

[1] Isaac Lab Project Developers, NVIDIA. "Local Installation — Isaac Lab Documentation" (Isaac Sim 5.1 / Python 3.11 requirements). 2026. https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html

[2] Isaac Lab Project Developers, NVIDIA. "Available Environments — Isaac Lab Documentation" (Isaac-Quadcopter-Direct-v0, camera tasks, multi-agent IPPO/MAPPO support). 2026. https://isaac-sim.github.io/IsaacLab/main/source/overview/environments.html

[3] Isaac Lab Project Developers, NVIDIA. "Camera — Sensors — Isaac Lab Documentation" (TiledCamera, annotators, --enable_cameras, VRAM guidance). 2026. https://isaac-sim.github.io/IsaacLab/main/source/overview/core-concepts/sensors/camera.html

[4] Isaac Lab Project Developers, NVIDIA. "Adding sensors on a robot — Isaac Lab Tutorials." 2026. https://isaac-sim.github.io/IsaacLab/main/source/tutorials/04_sensors/add_sensors_on_robot.html

[5] Isaac Lab Project Developers, NVIDIA. "Release Notes — Isaac Lab 2.3.0" (built on Isaac Sim 5.1; Crazyflie asset path migration). 2025–2026. https://isaac-sim.github.io/IsaacLab/main/source/refs/release_notes.html

[6] NVIDIA. "Isaac Sim 5.1 Documentation — Isaac Lab Tutorials." 2025–2026. https://docs.isaacsim.omniverse.nvidia.com/5.1.0/index.html

[7] Jiayu Chen, Chao Yu, et al., Tsinghua University. "Multi-UAV Pursuit-Evasion with Online Planning in Unknown Environments by Deep Reinforcement Learning." arXiv:2409.15866, 2024. https://arxiv.org/abs/2409.15866 (code: https://github.com/thu-uav/Multi-UAV-pursuit-evasion)

[8] Botian Xu et al. "OmniDrones: An Efficient and Flexible Platform for Reinforcement Learning in Drone Control" (framework docs). https://omnidrones.readthedocs.io/en/latest/

[9] Ultralytics. "YOLOv8 / YOLO Documentation — Train, Predict, Export (ONNX)." https://docs.ultralytics.com/

[10] Y. Zhang et al. "AirSwarm: Enabling Cost-Effective Multi-UAV Research with COTS Drones." arXiv:2503.06890, 2025. — Tello video latency measured at 99.3–218.5 ms (mean 174.5, s.d. 37.0) at 720p/30fps H.264, and command latency at 25.9 ms mean. https://arxiv.org/abs/2503.06890

[11] "UAV Control with Vision-based Hand Gesture Recognition over Edge-Computing." arXiv:2505.17303, 2025. — Independent Tello measurement of 80–120 ms video latency and ~150 ms end-to-end sensing-to-movement. https://arxiv.org/abs/2505.17303

[12] Toni-SM et al. "skrl — Multi-agent API Documentation (IPPO, MAPPO)." https://skrl.readthedocs.io/en/latest/api/multi_agents.html

</details>

---

*Built for your learning style: big picture → detail, one hard thing at a time, checkpoints before commitments, and every tool proven compatible before you bet hours on it. Good hunting.* 🛩️
