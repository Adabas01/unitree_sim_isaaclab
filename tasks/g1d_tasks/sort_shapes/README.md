# G1-D sorting scene

Task ID: `Isaac-Sort-Shapes-G1D-Dex1-Joint`.

The scene contains a parked G1-D with Dex1 grippers, one table, green cubes,
red cylinders, and green/brown open bins. Each bin has a floor and four collision
walls. The current default is two cubes and one cylinder. The robot holds its initial arm,
lift and torso pose in preview mode. The work area is inside a room with a
storage rack, cabinet and ceiling lights. Robot materials distinguish the body,
motors, wheels and grippers; these are approximate appearance overrides, not
manufacturer textures. Direct lighting, shadows and indirect illumination are
enabled explicitly because the default Isaac Lab preset disables direct light.

## Run

```bash
conda activate unitree_sim_env
cd /home/humanoid/adam_unitree/unitree_sim_isaaclab

python run_g1d_sort.py --device cpu --enable_cameras
```

Use `run_g1d_sort.py` for this task. It now has its own G1-D SDK adapter; the
existing `sim_main.py` launcher remains for the other robot tasks. The OpenPI
client can reuse the real-robot evaluator with `--sim true`; see below.
Close the application window or press Ctrl+C in the terminal to stop.

## SDK control

Start the simulation with arm, torso-yaw and gripper DDS enabled:

```bash
conda activate unitree_sim_env
export CYCLONEDDS_HOME=/home/humanoid/adam_unitree/setup_unitree_sim/cyclonedds-install
cd /home/humanoid/adam_unitree/unitree_sim_isaaclab
python run_g1d_sort.py --device cpu --enable_cameras --sdk --dds-interface lo
```

In a second terminal, run a small movement using the actual Unitree Python SDK:

```bash
conda activate unitree_sim_env
export CYCLONEDDS_HOME=/home/humanoid/adam_unitree/setup_unitree_sim/cyclonedds-install
cd /home/humanoid/adam_unitree/unitree_sim_isaaclab
python tools/g1d_sdk_demo.py --interface lo
```

The demo moves both wrists and torso yaw slightly, closes each gripper in turn,
and returns to the starting pose. Both processes use **DDS domain 1**. `lo`
keeps DDS on this computer; for a client on another machine, select the actual
network interface in both processes. Existing G1 arm clients use motor slots
15–28 and waist-yaw slot 12. Missing leg slots are zero in the published state.

| Topic | Direction | Message |
| --- | --- | --- |
| `rt/lowcmd` | Command | `unitree_hg/LowCmd_`, valid CRC, `mode_pr=0`, active motors `mode=1` |
| `rt/arm_sdk` | Command | Same message; motor 29 `q` supplies the 0–1 blend weight |
| `rt/lowstate` | State | `unitree_hg/LowState_`, valid CRC, published at approximately 100 Hz |
| `rt/dex1/left/cmd`, `rt/dex1/right/cmd` | Command | `unitree_go/MotorCmds_`, one motor each |
| `rt/dex1/left/state`, `rt/dex1/right/state` | State | `unitree_go/MotorStates_`, one motor each |
| `rt/reset_pose/cmd` | Command | `std_msgs/String_`: `"1"` randomizes objects, `"2"` resets the whole task |
| `rt/sim_step/ack` | Command | `std_msgs/String_`: the `LowState.tick` a client has answered (lockstep, below) |

SDK gripper positions are **0=closed, 5.4=open**. The adapter converts these to
the imported robot's finger travel. It uses named joints, not USD joint order.
It holds the initial pose until commands arrive. Each command stream has its
own timeout (default 0.5 s, `--command-timeout`); on expiry, the measured position
is latched and held. A whole-task reset clears cached commands.

Command timing (`--command-timing`, default `lockstep`). Free-running (`free`,
the original behaviour) starts each control step with the newest command that has
arrived, so a command sent in answer to a state acts one control step (33 ms)
later than on the real robot. In lockstep the state is published as soon as it is
computed and the next step waits until the client has acknowledged it on
`rt/sim_step/ack` and its controllers have sent the new targets (the clients in the
thesis repo's `deploy/` do this); with no acknowledging client the sim runs free.
The mode is printed at start-up and stored in every evaluation record
(`command_timing`). The default `robot.joint_dynamics` (identified joint friction)
assumes lockstep: with `free` the delay and the friction both slow the arm.

`robot.controller_alignment: false` restores the original simulator
controller: the bridge consumes position `q` and ignores packet `dq`, `kp`, `kd`,
and `tau`. Its original arm gains and limits are retained. Set the scene option
to `true` and pass `--controller-alignment true` to the client to consume the
full motor packet and use the gains/limits selected from the local G1-29 client
and pinned URDF.

See [controller alignment notes](CONTROLLER_ALIGNMENT.md) for the before/after
values, implementation, checks, and remaining differences. This does not emulate
the full motor firmware, dynamic IMU measurements, or AGV wheel/lift RPCs.
Dex1 remains a position adapter with separately configured simulated gains.
The base, lift and torso pitch remain parked; torso yaw uses slot 12.

For head/wrist camera streaming, add `--stream-cameras` to the simulator command.
It uses `teleimager/cam_config_server.yaml` and the existing ZMQ ports 55555
(head), 55556 (left), 55557 (right), plus configured WebRTC services. SDK motor
control works independently of camera streaming.

On a success or timeout, Isaac Lab resets the robot to `robot.arm_positions`,
the configured torso/lift pose, and open grippers. The launcher verifies the
joint state after reset and prints `robot_pose_error`; a failed automatic reset
is repeated explicitly. With SDK control, incoming commands are ignored for 1.1
seconds after reset so a continuously running policy cannot immediately hide
the initial pose. Change this interval with `--reset-command-hold`.

## OpenPI policy smoke test

The policy server, simulator, and evaluator run as three processes. Start the
simulator with both DDS and camera streaming:

```bash
conda activate unitree_sim_env
export CYCLONEDDS_HOME=/home/humanoid/adam_unitree/setup_unitree_sim/cyclonedds-install
cd /home/humanoid/adam_unitree/unitree_sim_isaaclab
python run_g1d_sort.py --device cpu --enable_cameras \
    --sdk --dds-interface lo --stream-cameras
```

Start the policy server from the `ichrpi` environment. When it shares a GPU
with Isaac Sim, disable JAX's large up-front allocation:

```bash
cd /home/humanoid/adam_unitree/ichrpi
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
    --policy.config=pi05_g1d_sort_lora \
    --policy.dir=/home/humanoid/adam_unitree/checkpoints/g1d-openpi-pr-2026-09-03/pi05_g1d_sort_lora/g1d_sort_lora/4999
```

First query the policy without applying its outputs:

```bash
conda activate unitree_lerobot
export CYCLONEDDS_HOME=/home/humanoid/adam_unitree/setup_unitree_sim/cyclonedds-install
cd /home/humanoid/adam_unitree/unitree_lerobot
PYTHONNOUSERSITE=1 python unitree_lerobot/eval_robot/eval_g1_openpi_simple.py \
    --sim true --policy-host 127.0.0.1 --policy-port 8000 \
    --image-host 127.0.0.1 --network-interface lo \
    --frequency 30 --max-steps 300 \
    --execute-actions false --execute-grippers false \
    --gripper-scale 5.4 --home-before-start false
```

Type `s` at the prompt. Once it prints finite `[30, 16]` action chunks without
any missing-image errors, repeat with `--max-steps 0 --execute-actions true
--execute-grippers true` to control the simulated arms and grippers. The
simulator and evaluator use DDS domain 1; the policy connection and camera
streams use TCP on localhost.

## Evaluation

The environment evaluates every object with five ordered, monotonic stages:

| Stage | Condition |
| --- | --- |
| Reach | Either gripper's configured local pinch point stays within the configured distance of the object surface |
| Grasp | Both opposing fingers of one gripper contact the same object while the gripper is sufficiently closed |
| Lift | The bottom of the object stays above the tabletop by the configured clearance |
| Transport | The object centre moves over its target bin opening |
| Place | The whole object is inside the target bin, moving slowly, released, and remains there for the dwell time |

Each stage begins accumulating dwell time only after the previous stage was
credited. A broken condition resets that stage's dwell timer. Credited stages
remain credited for the rest of the episode. The partial success rate (PSR) is
the weighted mean of credited stages over all configured objects. Binary success
is evaluated independently from that diagnostic history: every object must be
stable and fully inside its target bin, with no finger contact when
`task_success.require_release` is enabled, for the task success dwell. A missed
reach or contact event therefore does not hide a physically completed task. The
evaluator also counts drops after lifting and stable placements in a wrong bin.
These metrics use simulator state and contact sensors and are available only in
`scene_state`; they are not policy inputs.

Thresholds, dwell times, weights, timeout, automatic success termination, and
logging are configured in [configs/evaluation.json](configs/evaluation.json).
The defaults are initial engineering thresholds and should be calibrated using
real rollouts before reporting a simulation-to-real comparison.

`episode_timeout_s` is simulated time. At the 30 Hz control rate, a 30-second
timeout always fires after 900 control steps. Rendering, CPU physics, camera
streaming, and policy inference can make those steps take longer than 30 seconds
of wall-clock time. JSONL records therefore contain both `duration_s` and
`wall_duration_s`. Override the configured timeout for one run with, for example,
`--episode-timeout 30`.

Start a labeled evaluation run like this:

```bash
python run_g1d_sort.py --device cpu --enable_cameras \
    --sdk --dds-interface lo --stream-cameras \
    --episode-timeout 30 \
    --evaluation-run-label pi05_g1d_sort_lora-4999
```

Each completed, timed-out, manually reset, or closed episode is appended as one
JSON object to `logs/g1d_evaluation/episodes.jsonl`. The record contains binary
success, task and per-object PSR, stage completion times, geometric sorting
fraction, drops, wrong-bin events, closest reach distance, opposing-finger force,
maximum lift clearance, simulated/wall duration, seed, and scene/evaluation config hashes.
`rt/reset_pose/cmd` value `"1"` closes the current evaluation episode,
randomizes the objects, and restarts its timeout without moving the robot.

Inspect the latest episode:

```bash
tail -n 1 logs/g1d_evaluation/episodes.jsonl | python -m json.tool
```

Summarize all episodes, grouped by the run labels used for different policy
checkpoints:

```bash
python tools/summarize_g1d_evaluation.py \
    logs/g1d_evaluation/episodes.jsonl
```

Use `--format json` for a machine-readable aggregate or `--group-by run_id` to
separate simulator launches. Alternative protocols and log files can be passed
with `--evaluation-config` and `--evaluation-output`.

To demonstrate randomized resets and save camera views:

```bash
python run_g1d_sort.py --device cpu --enable_cameras \
    --seed 7 --reset-every 10 --capture-dir /tmp/g1d-views
```

`--reset-every` is measured in simulated seconds. After 60 control steps, the
capture folder contains four PNGs plus the settings/seed/object poses in
`scene.json`. Without a reset interval the layout stays in place until the
configured episode timeout is reached (120 seconds by default). Physics
continues while the scene is playing.

For a bounded headless run:

```bash
python run_g1d_sort.py --device cpu --enable_cameras \
    --headless --steps 90 --capture-dir /tmp/g1d-views
```

## Change the scene

Edit [configs/scene.json](configs/scene.json) and restart the launcher. Lengths are metres,
masses are kilograms, and angles are radians. The coordinate axes are +X in
front of the robot, +Y to its left, and +Z upward.

| Setting | Meaning |
| --- | --- |
| `cubes.count`, `cylinders.count` | Object counts; zero is supported |
| `cubes.size` | X/Y/Z dimensions; equal values produce a cube |
| `cylinders.radius`, `cylinders.height` | Cylinder dimensions |
| `table.height` | Height of the upper tabletop surface |
| `bins[].center_xy` | Box position on the tabletop |
| `bins[].inner_size` | Usable inner X/Y dimensions and wall height above the bin floor |
| `bins[].wall_thickness` | Thickness of the floor and walls |
| `randomization.enabled` | New layout on each reset, or repeat a fixed layout |
| `randomization.fixed_seed` | Layout seed when randomization is disabled |
| `randomization.x_range`, `y_range`, `yaw_range` | Allowed object-center positions and upright yaw rotations |
| `randomization.clearance` | Minimum object-to-object, object-to-bin and table-edge separation |
| `robot.arm_positions` | Initial left-arm 7 values followed by right-arm 7 values, in radians |
| `robot.controller_alignment` | `false` selects the original position-only controller; `true` enables packet-level gains, velocity, and feedforward |
| `robot.lift_positions` | Extension of the two lift joints, each from 0 to 0.21 m |
| `robot.torso_pitch`, `torso_yaw` | Parked torso pose |
| `robot.collisions.self_collisions` | Prevent the arms and hands from passing through other robot links |
| `robot.collisions.continuous_collision_detection` | Reduce tunnelling through objects during fast arm motion |
| `robot.collisions.contact_offset_m`, `rest_offset_m` | PhysX contact-generation and resting separation for imported robot colliders |
| `robot.gripper_actuator.velocity_limit_m_s` | Maximum simulated finger speed; raise this to shorten open/close time |
| `robot.gripper_actuator.stiffness_n_m`, `damping_n_s_m` | Position-controller response for the prismatic finger joints |
| `robot.gripper_actuator.effort_limit_n` | Maximum simulated finger actuator force |
| `robot.gripper_control.mode` | `continuous` follows 0–1 commands; `binary` commands fully closed or open |
| `robot.gripper_control.close_threshold`, `open_threshold` | Binary switching thresholds; values between them retain the preceding state |
| `robot.payloads` | Point masses added to links at startup (`body`, `mass_kg`, `com_m` in the link frame); the link's mass, centre of mass and inertia change. Default: the load fitted from real-robot holds (gripper, wrist camera, mount, cables) |
| `robot.camera_mount` | (Overridden by the camera profile's `camera_mount` if it has one.) Boxes fixed to both Dex1 base links (`name`, `size`, `position`, `rpy`, `color`; left gripper frame, mirrored for the right). Visual and collision only, no mass. Default: estimated wrist camera housing and bracket, front face 2 mm behind the wrist camera lens |
| `robot.joint_dynamics` | Arm joint friction and armature, one value per joint name (`shoulder_pitch` ... `wrist_yaw`, both arms): `static_friction_nm`, `dynamic_friction_nm`, `viscous_friction_nm_s_per_rad`, `armature_kg_m2`. Absent keys keep the USD values (all zero). Fitted to the real robot by the umbrella repo's `eval/sim2real/sysid.py` |
| `room.size` | Room X/Y/Z dimensions |
| `room.backdrop` | Optional `{"usd": file, "position": [x, y, z]}`: a visual-only USD shown around the workspace (no collision), e.g. a shell textured with the real cell's camera images; a relative path is taken from the scene file's folder. The window's viewpoint then stands inside the shell |
| `table.roughness` | Optional (belt only, default 0.6): roughness of the belt top's material; lower is glossier |
| `cameras.profiles.<profile>.<camera>.auto_exposure` | Optional `{"target_mean": 0-255, "max_gain": 6}`: every image of that camera is scaled in linear light so that its mean becomes the target, as a camera with automatic exposure does (`mdp.auto_exposure`) |
| `cameras.profiles.<profile>.<camera>.color_gain` | Optional `[r, g, b]`: the channels of that camera's image are scaled by these factors in linear light, before the automatic exposure (the camera's white balance against the camera the scene's textures were taken with) |
| `robot.joint_stiction_nm`, `joint_stiction_kinetic_fraction`, `joint_stiction_moving_fraction` | Optional, aligned controller only (`dds/g1d_bridge.py`): breakaway torque per arm joint name `{shoulder_pitch: Nm, ...}` below which a joint at rest holds its place against the position command; the friction of a moving joint as a share of it (default 0.5); the share of the breakaway torque that holds while another joint of the same arm moves faster than 0.15 rad/s (default 1) |
| `robot.link_kinds` | Optional `{"<part of a link name>": "shell" / "motor" / "aluminium" / "rubber" / "head"}`: which material of `robot.palette` a link gets, overriding the built-in choice (`visuals.py`), e.g. a white forearm with black wrist motors |
| `robot.finger_look` | Optional `{"color": [r, g, b], "roughness": 0.5, "metallic": 0, "texture": image file, "texture_size_m": 0.016}`: own material for the Dex1 fingers (default: the gripper's metal of `robot.palette`); with `texture` the image is tiled over the fingers, one tile `texture_size_m` wide (`visuals.py` gives the meshes texture coordinates); a relative path is taken from the scene file's folder |
| `room.ambient_intensity`, `ceiling_intensity` | Ambient fill and overhead lighting |

An alternative configuration can be selected with
`--scene-config /path/to/scene.json`. Counts/dimensions are set before constructing
the physics scene. Reset changes only object poses and velocities. The sampler
checks whole object footprints, including cube yaw, and excludes both boxes;
impossible packing requests fail with an error. Keep the spawn region clear of
the robot when moving the table or changing its initial pose.

The imported model has collision shapes on the torso, arms, wrist links, Dex1
bases, and fingers. To inspect the shapes in the main Isaac Sim viewport, run:

```bash
python run_g1d_sort.py --device cpu --enable_cameras --show-colliders
```

The colored collider overlay is diagnostic and does not appear in the simulated
camera observations. If self-collision produces resting jitter, first inspect
the overlapping shapes with this overlay; disabling `self_collisions` restores
the permissive behavior but also allows the arms to pass through the body.

The same `--seed` reproduces the sequence of requested layouts on the same
setup. Physics/rendering are not guaranteed to be bitwise deterministic.

## Cameras

The USD imported from URDF did not contain camera sensors. This task adds them
at scene creation; the original USD is unchanged.

| Sensor | Parent frame | Use |
| --- | --- | --- |
| `front_camera` | `Robot/head_link` | Full tabletop view |
| `left_wrist_camera` | `Robot/left_dex1_base_link` | Moves with left gripper |
| `right_wrist_camera` | `Robot/right_dex1_base_link` | Moves with right gripper |
| `world_camera` | Environment root | Overview for inspection |

All four produce 640×480 RGB images. Change resolution in `cameras.width/height`.

Head and wrist cameras come in named **camera profiles** (`cameras.profiles`); `cameras.profile` selects the
default and `--camera-profile <name>` overrides it per run. The active profile is printed at start and stored
in every evaluation record (`camera_profile`, next to `controller_alignment`). Always record which profile an
evaluation used.

| Profile | Cameras | Wrist housing |
| --- | --- | --- |
| `manual` | Used before 2026-10-27. Initial hand-set viewing positions: pinhole lenses (`focal_length`, `horizontal_aperture`), no roll, no distortion | Estimated, lens pitched 25° |
| `calibrated` | Default since 2026-10-27. Real G1-D cameras calibrated on 2026-10-27 (ChArUco + arm kinematics; master-thesis `eval/camera_calib`, `docs/camera_calibration.md`): calibrated pose incl. roll and the OpenCV lens model | Moved behind the calibrated lens (pitched 31°) |

Per camera: `position` and `forward` in the parent link frame, optional `up` (image up; default the parent's
+Z), and either `focal_length` + `horizontal_aperture` or calibrated `intrinsics` (`model` `pinhole` =
OpenCV radial-tangential or `fisheye` = OpenCV equidistant, `K`, `D`, `size`, `render_scale`). Omniverse
cameras support neither lens distortion nor an off-centre principal point, so a camera with `intrinsics` is
rendered as a centred pinhole covering all of its pixel rays and warped into the calibrated lens
(`camera_lens.py`; applied in `mdp.camera_rgb`, i.e. to the policy observations, the camera stream and
`--capture-dir`). A profile may contain `camera_mount`, which replaces `robot.camera_mount`. A scene with the
cameras directly under `cameras` (no `profiles`) is one profile named `default`.

`calibration_targets` (optional) adds a textured ChArUco board and ArUco markers at given poses in link
frames (visual only), for comparing sim and real images at the same arm poses.

## Task interface

The Gym action and `observations["policy"]["state"]` both have 16 elements:

```text
left arm (7), left gripper (1), right arm (7), right gripper (1)
```

Each arm is ordered shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw.
Arm commands are absolute radians. Grippers use 0=closed, 1=open and couple the
two fingers on each side. This imported URDF opens at +0.0245 m and closes at
-0.020 m. The old simulator's Dex1 USD conversion helper uses a different
convention and is not reused here. Arm targets are clamped to joint limits;
gripper inputs are clamped to [0,1]. In binary mode, commands at or below the
close threshold close fully, commands at or above the open threshold open fully,
and commands in the deadband keep the previous state. Non-finite actions are
rejected.

The chassis is fixed to the world; wheels, lift and torso pitch have fixed
position targets. No AGV driving interface is implemented in this task. Robot
configuration and named joints are in [robots/g1d.py](../../../robots/g1d.py).

Policy observations also contain raw uint8 RGB under `head`, `left_wrist`, and
`right_wrist`; these are batched tensors. The separate `scene_state` group has
object poses, geometric sorting progress, flattened per-object stage flags, and
an evaluation summary. Objects are ordered cubes first, then cylinders, using
`cube_000`, `cylinder_000`, etc. The evaluation summary is ordered as reach,
grasp, lift, transport and place rates, then task PSR, binary success, total
drops and total wrong-bin events.

The reward measures the fraction of objects fully inside their target box and
moving slowly. Cubes target the brown box and cylinders the green box by default
(`target_bin` is configurable), matching the OpenPI evaluator prompt. The reward
remains a simple geometric training signal; the separate evaluator supplies the
ordered contact-aware metrics and success termination.

In legacy mode, arm and torso-yaw gains are the original simulation values and
packet gains are ignored. In aligned mode, defaults match the local SDK client
and incoming SDK gains override them. Friction, motor dynamics, and grasp
performance have not been identified against real trajectories. Self-collisions
follow `robot.collisions.self_collisions`; the original URDF has no collisions
on the two moving lift links. The task does not yet establish motor-level
equivalence with the physical robot.

## Checks

Placement checks (no simulator needed):

```bash
python3 -m unittest discover -s tests -p test_g1d_layout.py
```

Layout, geometric predicates, ordered stage progression, protocol mapping, CRC
rejection, gripper units, blend weight and command-timeout checks (CPU only,
simulator environment required, no DDS connections created):

```bash
python -m unittest discover -s tests -p 'test_g1d_*.py'
```

Bounded physics/camera check, including different counts/dimensions and two
environments:

```bash
source /home/humanoid/adam_unitree/setup_unitree_sim/activate.sh
python /home/humanoid/adam_unitree/setup_unitree_sim/check_g1d_sort.py \
    --headless --device cpu --enable_cameras
```

An automated loopback SDK/ZMQ check starts its own simulator, runs the movement
demo against both command topics, receives all three camera streams and stops:

```bash
python /home/humanoid/adam_unitree/setup_unitree_sim/check_g1d_sdk.py
```

Validation so far: the first scene ran for 90 steps with four rendered views;
the room/SDK build ran for 2,400 steps, and an independent SDK client passed
arm, torso-yaw, both-gripper and CRC feedback checks on `rt/lowcmd`. The final
direct-lighting/stream-startup changes have not been rerun on the GPU because
that execution request was declined. The extended two-environment check also
needs rerunning after correcting its partial-reset argument to a tensor.
