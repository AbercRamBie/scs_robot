# How to Run the Robot (Obstacle Avoidance)

## Run the Omni3WD simulation

Needs ROS 2 Jazzy + Gazebo Harmonic, plus:
`sudo apt install ros-jazzy-ros-gz ros-jazzy-gz-ros2-control ros-jazzy-omni-wheel-drive-controller ros-jazzy-joint-state-broadcaster ros-jazzy-teleop-twist-keyboard`

Run everything from the repo root (checkpoints are looked up in `./artifacts/checkpoints`).

```bash
cd ~/DiskD/RoboticsWorks/scs_robot
colcon build --packages-select omnibot_control omnibot_description \
  semantic_comm_core semantic_comm_runtime
source install/setup.bash
```

**1. Drive it by hand (no gamepad needed)**

```bash
ros2 launch semantic_comm_runtime sim.launch.py control_mode:=none
# second terminal
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

With a gamepad use `control_mode:=joystick` (hold button 4 to enable).

**2. Train a model once** (about 3 min on CPU, writes `artifacts/checkpoints/{encoder,decoder}_snr10.pth`)

```bash
WANDB_MODE=disabled ros2 run semantic_comm_core train_semcomm \
  --snr-values 10 --epochs 12 --channel-type awgn
```

**3. Autonomous semantic navigation**

```bash
ros2 launch semantic_comm_runtime sim.launch.py control_mode:=semantic snr:=10.0
```

Simple room world (recommended for evaluation):

```bash
ros2 launch semantic_comm_runtime sim.launch.py control_mode:=semantic \
  world_file:=$(ros2 pkg prefix semantic_comm_runtime)/share/semantic_comm_runtime/assets/world/world_Basic.sdf \
  world_name:=semantic_world spawn_x:=-1.0 spawn_y:=0.0 spawn_z:=0.05 spawn_yaw:=0.0
```

Useful topics: `/ground_truth/odom` (true pose from Gazebo, world frame),
`/omnibot_controller/odom` (wheel odometry, over-reports ~20-25% due to wheel slip),
`/semantic/decision` (0 fwd, 1 left, 2 right, 3 stop), `/scan`.

`cmd_vel_stamper_node` converts `/cmd_vel` (Twist) to the `TwistStamped`
input expected by `omnibot_controller`.

## Fast Start: Full Integration Bring-Up

If your goal is to get the whole robot pipeline running first and improve pieces later,
use the integrated launch file below.

```bash
cd ~/DiskD/RoboticsWorks/scs_robot
colcon build --packages-select semantic_comm_core semantic_comm_runtime
source install/setup.bash

ros2 launch semantic_comm_runtime robot.launch.py \
  robot_serial_port:=/dev/ttyUSB0 \
  camera_id:=0 \
  enable_robot_driver:=true \
  enable_vision:=true \
  enable_startup_scan:=true \
  enable_semantic_stack:=true \
  enable_nav:=true \
  autonomy_start_delay_sec:=40.0
```

What this gives you in one command:
- Starts robot serial driver for wheel commands.
- Runs startup scan spin trigger + vision capture/processing.
- Starts semantic encoder/channel/decoder stack.
- Starts nav node to convert decisions into cmd_vel.

If you want the semantic stack to start immediately (no delay), set:

```bash
autonomy_start_delay_sec:=0.0
```

If you only want startup scan + vision + robot driver initially:

```bash
ros2 launch semantic_comm_runtime robot.launch.py \
  enable_semantic_stack:=false \
  enable_nav:=false
```

Default integrated runtime pipeline is:

```
Lidar /scan → encoder_node → channel_node → decoder_node → nav_node → robot_driver_node → Arduino → Motors

Startup scan path at launch:
startup_scan_node → vision_node (record + YOLO summary) → /vision/yolo_done
```

> `vision_node` currently produces scan artifacts and YOLO summaries, not `/semantic/decision`.
> Navigation decisions are currently driven by the semantic stack (decoder) or by your own publisher to `/semantic/decision`.

---

## Prerequisites

- Orin Nano has ROS 2 installed and sourced
- Arduino is flashed and connected via USB (default `/dev/ttyUSB0`)
- Camera is connected (default device index `0`)
- Workspace is built (see Step 1)

---

## Step 1 — Build the workspace

```bash
cd ~/DiskD/RoboticsWorks/scs_robot
colcon build --packages-select semantic_comm_runtime
source install/setup.bash
```

---

## Step 2 — Verify Arduino serial connection

Plug in the Arduino and check which port it appears on:

```bash
ls /dev/ttyUSB*
# or
ls /dev/ttyACM*
```

Test that you can write to it (replace the port if different):

```bash
echo "M127,127,127" > /dev/ttyUSB0
```

That is the "stop all motors" command. Wheels should not spin.

---

## Step 3 — Test the motor driver alone (no camera)

Open **Terminal 1**:

```bash
source install/setup.bash
ros2 run semantic_comm_runtime robot_driver_node \
  --ros-args -p robot_serial_port:=/dev/ttyUSB0
```

Open **Terminal 2** — send a forward command:

```bash
source install/setup.bash
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.2, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
```

The robot should move forward. To stop:

```bash
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.0}, angular: {z: 0.0}}"
```

**Do not proceed until wheels spin correctly.**

---

## Step 4 — Test the camera / vision node

Open **Terminal 1**:

```bash
source install/setup.bash
ros2 run semantic_comm_runtime vision_node \
  --ros-args -p camera_id:=0
```

Open **Terminal 2** — watch what it detects:

```bash
source install/setup.bash
ros2 topic echo /vision/centroids
```

Put a coloured object in front of the camera. You should see `[cx, cy]` values printed.  
If nothing appears, tune the HSV parameters (see `vision_node.py`).

---

## Step 5 — Test the nav node manually

The nav node reads `/semantic/decision` (Int32) and publishes `/cmd_vel`.

Decision codes:
| Value | Behaviour |
|-------|-----------|
| `0`   | Move forward |
| `1`   | Turn left |
| `2`   | Turn right |
| `3`   | Stop |

Run nav_node:

```bash
source install/setup.bash
ros2 run semantic_comm_runtime nav_node
```

Send a manual decision in another terminal:

```bash
# Go forward
ros2 topic pub /semantic/decision std_msgs/msg/Int32 "{data: 0}"

# Stop
ros2 topic pub /semantic/decision std_msgs/msg/Int32 "{data: 3}"
```

---

## Step 6 — Wire your vision code to the decision topic

Your external vision code that detects obstacles needs to publish to `/semantic/decision` (std_msgs/Int32).

The simplest approach — add one publisher to your existing vision script:

```python
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32

# Inside your detection loop, after you decide what to do:
# decision = 0  # forward — no obstacle
# decision = 3  # stop    — obstacle ahead
# decision = 1  # turn left
# decision = 2  # turn right

# Publish it:
self.pub.publish(Int32(data=decision))
```

---

## Step 7 — Run everything together

Once each piece works individually, run all nodes at the same time.

**Terminal 1 — robot driver:**
```bash
source install/setup.bash
ros2 run semantic_comm_runtime robot_driver_node \
  --ros-args -p robot_serial_port:=/dev/ttyUSB0
```

**Terminal 2 — nav node:**
```bash
source install/setup.bash
ros2 run semantic_comm_runtime nav_node
```

**Terminal 3 — vision node:**
```bash
source install/setup.bash
ros2 run semantic_comm_runtime vision_node \
  --ros-args -p camera_id:=0
```

**Terminal 4 — your obstacle detection code:**  
Run your external vision script here. Make sure it publishes to `/semantic/decision`.

---

## Monitoring / Debugging

Check all active topics:
```bash
ros2 topic list
```

Watch the decision stream:
```bash
ros2 topic echo /semantic/decision
```

Watch cmd_vel:
```bash
ros2 topic echo /cmd_vel
```

Check node graph:
```bash
ros2 node list
ros2 run rqt_graph rqt_graph
```

---

## Architecture Reference

```
/vision/centroids  (Float32MultiArray)
    ← published by: vision_node
    → consumed by: your obstacle detection code

/semantic/decision  (Int32: 0=fwd, 1=left, 2=right, 3=stop)
    ← published by: your obstacle detection code
    → consumed by: nav_node

/cmd_vel  (geometry_msgs/Twist)
    ← published by: nav_node
    → consumed by: robot_driver_node

Serial "M<w0>,<w1>,<w2>\n"  (0–255 per wheel, 127=stop)
    ← sent by: robot_driver_node
    → received by: Arduino → Motors
```
