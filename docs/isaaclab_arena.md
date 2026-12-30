# Isaac Lab-Arena · Unitree G1

The [G1 benchmark](https://github.com/fei-yang-wu/IsaacLab-Arena/blob/98bb3f77532c633fdbc59965ef05ccb690fc0cd2/isaaclab_arena_environments/g1_benchmark/README.md)
has 20 [task IDs](../simulators/isaaclab_arena/tasks.toml). Galileo is the default. Arena runs
one CUDA environment with standalone OVPhysX and OVRTX at 200 Hz physics and 50 Hz control.
The worker honors terminal flags even without `--early-stop` and limits Arena to one episode.

| Suite | Tasks |
|---|---|
| arena | Galileo pick and place, press button, lift object |
| halo | Door, go to goal, push, crouch, sit |
| locomanip | Local transfer, room transfer, clutter pick, bimanual box, shelf height |
| visnav | Obstacle slalom |
| contact | Drawer retrieval, button then fetch |
| async | Moving target, dynamic obstacle |
| industrial | Floor box lift, cart push |

Galileo uses Arena's native assets. The other 19 tasks reference revision-pinned SimReady
Central packages with calibrated collision geometry, a room lit by Arena's HomeOfficeHDRRobolab
and a spring-driven button where needed. The top drawer uses the source prismatic joint. The cart
uses fixed visual wheels with low-friction rigid contacts. Its push mobility remains unverified.
First use populates the Hugging Face cache. Set `HF_HUB_OFFLINE=1` after warming all packages.
No local HALO or RoboEnv scene directories are used.

## Installation

Use Linux x86-64 with glibc 2.35 or newer, a CUDA-capable GPU, Git LFS and Pixi 0.83 or
newer. The fork pins Isaac Lab 2fa6806b, Python 3.12 and Torch 2.16.0+cu132.
After accepting the NVIDIA license, start in the Kinex-Sim repository root.

```bash
git clone -b feat/align-imitationlab-deps https://github.com/fei-yang-wu/IsaacLab-Arena.git third_party/isaaclab_arena
(
  cd third_party/isaaclab_arena
  git switch --detach 98bb3f77532c633fdbc59965ef05ccb690fc0cd2
  git -c url.https://github.com/.insteadOf=git@github.com: submodule update --init submodules/IsaacLab
  pixi install --locked
)
kinex-sim prepare isaaclab_arena
kinex-sim doctor isaaclab_arena
```

No GR00T client or training repository is needed. The halo overlay provides ROS Jazzy. The worker
uses the fork's `.pixi/envs/default/bin/python`, sets NVIDIA license acceptance for noninteractive launches, and
loads the external sources in place. The asset check verifies Git pins, tracked source cleanliness,
controller digests and files. NVIDIA scene dependencies are resolved at first load by Isaac Lab and
may require network access even after preparation.

- `ARENA_IL_ROOT` defaults to `~/Documents/SL/IsaacLab-Imitation`. It supplies
  `source/imitation_experiments`, its G1 URDF, `logs/bones_hw_finetune/arm_bundles/final/bundle`,
  `logs/system1_spectral_mpc/realtime/pack_held_fast` and `logs/system1_spectral_mpc/e21b_model_turns/model.pt`.
- `ARENA_AGENTIC_ROOT` defaults to sibling `agentic`. It supplies Embodied-Control under
  `external/Embodied-Control/src` and `g1sensorimotor/planner/spectral_mppi.py`.
- The pack contains precomputed encoder latents. Its direction matrix equals the transpose of
  `basis/realtime16.npz`'s V. The runtime uses the frozen final_rate03 WMBPTT policy ONNX on CPU with EC ObservationAssembler,
  LiveTake and the manifest decoder. No training or encoder inference runs in the control loop.

## Controller and measurements

The stock baseline uses Homie v2 + Pink with zero navigation, initial pelvis-relative wrist
targets and a 0.75 m base-height command. The Spectral variant replaces the Pink action with an
absolute position action, removes the Pink-only command echoes, navigation flags and controller
reset callback, and applies final_rate03 Kp/Kd to the 29 body joints. All changes are on the
per-episode configuration. The adapter adds a third-person review camera and robot–prop
contact sensors outside the observation groups.

The only inputs to the WBC are 29 encoder positions and velocities, pelvis xyzw attitude and
body-frame gyro. Gravity comes from attitude. Ankle FK estimates translation from successive
sole offsets, weighted toward the lower foot. It assumes flat ground and negligible slip.
The 71-value planning state uses this estimate, with derivatives filtered at 50 Hz. Odometry drifts.
The stock policy's internal observations are upstream's own. The Spectral path never consumes
Arena's policy observation dictionary. The head sensor is available to clients.

`/world/judge` exposes the saved Arena predicate events, progress, physical measurements,
nominal `object_info`, termination flags, `is_success`, `subtask_progress` and `falls`.
A reset query reads instantaneous measurements without advancing predicates. The timeout is
30 s (1,500 ticks). HALO and Newton-derived tasks count a fall after 50 consecutive ticks below
0.30 m or tilted over 60°. Native and industrial tasks fail immediately below 0.30 m or after five
tilted ticks. Failures override completion.

`arena_passed` and `is_success` describe Arena completion. Where available, `reference_passed`
and `reference.passed` apply the source evaluator to the same trace at the current endpoint.
For example, the HALO campaign allows a 1 m goto radius and Arena requires 0.30 m. Newton
accepts a held slalom fetch while Arena requires gates and placement. Until a primary scorer
is selected, `passed` is null on disagreement and otherwise reports the common verdict.
Use the explicit boolean for the protocol being evaluated. The linked benchmark lists all
predicate differences. Physical contacts can vary across simulators. The judge is offline only.

## Joint contract

Indices are the live articulation and manifest Isaac order, independent of the SDK order.
Kp is in Nm/rad, Kd in Nm s/rad and the last value is the effort limit in Nm.
The physical articulation retains Arena's armature (0.03 kg m²), friction, velocity limits
and effort caps, including **88 Nm on hip roll** where the bundle permits 139 Nm.
The reference MuJoCo harness used 500 Hz PD, manifest armatures and manifest caps.

| Index | Joint (both) | Stock Kp / Kd / Nm | final_rate03 Kp / Kd / Nm |
|--:|---|---|---|
| 0 | `left_hip_pitch_joint` | 150 / 2 / 88 | 40.179237365722656 / 2.557889699935913 / 88 |
| 1 | `right_hip_pitch_joint` | 150 / 2 / 88 | 40.179237365722656 / 2.557889699935913 / 88 |
| 2 | `waist_yaw_joint` | 250 / 5 / 88 | 40.179237365722656 / 2.557889699935913 / 88 |
| 3 | `left_hip_roll_joint` | 150 / 2 / 88 | 99.09842681884766 / 6.308801651000977 / 139 |
| 4 | `right_hip_roll_joint` | 150 / 2 / 88 | 99.09842681884766 / 6.308801651000977 / 139 |
| 5 | `waist_roll_joint` | 250 / 5 / 50 | 28.501245498657227 / 1.8144457340240479 / 50 |
| 6 | `left_hip_yaw_joint` | 150 / 2 / 88 | 40.179237365722656 / 2.557889699935913 / 88 |
| 7 | `right_hip_yaw_joint` | 150 / 2 / 88 | 40.179237365722656 / 2.557889699935913 / 88 |
| 8 | `waist_pitch_joint` | 250 / 5 / 50 | 28.501245498657227 / 1.8144457340240479 / 50 |
| 9 | `left_knee_joint` | 300 / 4 / 139 | 99.09842681884766 / 6.308801651000977 / 139 |
| 10 | `right_knee_joint` | 300 / 4 / 139 | 99.09842681884766 / 6.308801651000977 / 139 |
| 11 | `left_shoulder_pitch_joint` | 100 / 5 / 25 | 14.250622749328613 / 0.9072228670120239 / 25 |
| 12 | `right_shoulder_pitch_joint` | 100 / 5 / 25 | 14.250622749328613 / 0.9072228670120239 / 25 |
| 13 | `left_ankle_pitch_joint` | 40 / 2 / 50 | 28.501245498657227 / 1.8144457340240479 / 50 |
| 14 | `right_ankle_pitch_joint` | 40 / 2 / 50 | 28.501245498657227 / 1.8144457340240479 / 50 |
| 15 | `left_shoulder_roll_joint` | 100 / 5 / 25 | 14.250622749328613 / 0.9072228670120239 / 25 |
| 16 | `right_shoulder_roll_joint` | 100 / 5 / 25 | 14.250622749328613 / 0.9072228670120239 / 25 |
| 17 | `left_ankle_roll_joint` | 40 / 2 / 50 | 28.501245498657227 / 1.8144457340240479 / 50 |
| 18 | `right_ankle_roll_joint` | 40 / 2 / 50 | 28.501245498657227 / 1.8144457340240479 / 50 |
| 19 | `left_shoulder_yaw_joint` | 40 / 2 / 25 | 14.250622749328613 / 0.9072228670120239 / 25 |
| 20 | `right_shoulder_yaw_joint` | 40 / 2 / 25 | 14.250622749328613 / 0.9072228670120239 / 25 |
| 21 | `left_elbow_joint` | 40 / 2 / 25 | 14.250622749328613 / 0.9072228670120239 / 25 |
| 22 | `right_elbow_joint` | 40 / 2 / 25 | 14.250622749328613 / 0.9072228670120239 / 25 |
| 23 | `left_wrist_roll_joint` | 20 / 2 / 25 | 14.250622749328613 / 0.9072228670120239 / 25 |
| 24 | `right_wrist_roll_joint` | 20 / 2 / 25 | 14.250622749328613 / 0.9072228670120239 / 25 |
| 25 | `left_wrist_pitch_joint` | 20 / 2 / 5 | 16.77832794189453 / 1.0681414604187012 / 5 |
| 26 | `right_wrist_pitch_joint` | 20 / 2 / 5 | 16.77832794189453 / 1.0681414604187012 / 5 |
| 27 | `left_wrist_yaw_joint` | 20 / 2 / 5 | 16.77832794189453 / 1.0681414604187012 / 5 |
| 28 | `right_wrist_yaw_joint` | 20 / 2 / 5 | 16.77832794189453 / 1.0681414604187012 / 5 |

Both hands are the stock three-finger G1 model, seven joints per hand (index 2, middle 2,
thumb 3). Each has Kp 4, Kd 0.5, 5 Nm, 10 rad/s. There is no Inspire actuation or tactile
stream. The bundle has no finger channels. `fingers_rad` follows live articulation indices 29–42,
with these names in order (append `_joint` to each):

```text
left_hand_index_0   left_hand_middle_0   left_hand_thumb_0
right_hand_index_0  right_hand_middle_0  right_hand_thumb_0
left_hand_index_1   left_hand_middle_1   left_hand_thumb_1
right_hand_index_1  right_hand_middle_1  right_hand_thumb_1
left_hand_thumb_2   right_hand_thumb_2
```

The body URDF is the existing G1 kinematic chain with the Arena effort and velocity limits.
Fingers are separate from the 29-joint stream. The stock head pinhole camera on `head_link`
has 640×480 RGB, focal length 15 mm, horizontal aperture 20.955 mm, fx = fy = 458.12455 px,
principal point (320,240), near/far 0.1/5 m. Its ROS optical offset is (0.04485,0,0.35325) m
and xyzw (−0.62721,0.62721,−0.32651,0.32651). The catalog references the fixed torso mount.
The RGB stream is sampled at 25 Hz. The spectator has no controller connection.

## Skill API

Send a Json action to `/g1/execute_skill`. Each item has `skill` and `seconds` (0.2–30 in
0.2 s increments). Send a single item or up to 32 as `{"sequence":[...]}`. Unknown keys
invalidate the entire request. The action reports the end of the timed schedule, with odometry
and attitude at each boundary. For paths, inspect `waypoints_remaining` and, if nonzero, `next_distance_m` at the phase boundary. Both are FK estimates. A timed turn or path can end short.

| Skill | Extra fields and semantics |
|---|---|
| `stand_hold` | Idle clip. Return posture toward zero. |
| `walk_forward` | Queue walk_in then looping walk with EC cross-fades. |
| `walk_backward` | Request −0.18 m/s local x through MPPI on idle, heading fixed. Experimental. |
| `sidestep` | `side` is `left` (+y) or `right` (−y). Request 0.18 m/s lateral via MPPI on idle. Experimental. |
| `turn_in_place` | `yaw_rad` is a relative heading command, magnitude ≤ π and ≤ 1.45 rad/s times duration. |
| `set_posture` | `level` in [0,1] blends toward the squat. Increasing the squat level needs 10 settled samples on unblended idle, planar speed < 0.12 m/s, tilt < 0.18 rad and gyro norm < 0.5 rad/s. Ramp ≤ 1/s. Abort if the level is unmet at the deadline. |
| `follow_path` | `points` is 1–256 [forward,left] pairs in metres relative to pose on entry. Advance within 0.12 m. MPPI replans every 10 ticks with six blocks, 256 CUDA candidates, four iterations. During history fill or planner failure use heading pursuit. Reverse and lateral requests have no substitute gait. |
| `set_hands` | Supply `upper` (eight d08–d15 amplitudes, right arm 3, left arm 3, waist 2, each ±2), `fingers_rad` (14 positions within articulation limits), or both. Overlays compose with subsequent movement. |

`/g1/stop` cancels the active schedule and queues idle. The last finger and upper-body targets persist until replaced. The bank limits commands to 10/s. Very short alternating gaits can exhaust the budget and abort, leaving one command for stop. `/g1/robot_state` takes `{}`.
`/g1/joint_state` and `/camera_head/{image,camera_info}` publish the measured streams.
`/world/wait` advances the stepped world and returns when the goal ends. Use `/world/judge`
with `{}` for offline analysis only.

## Verification

Use fresh output directories. Each native smoke writes a side-view MP4 and a JSON report.

```bash
root=$PWD
(
  cd third_party/isaaclab_arena
  export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y LW_API_ENDPOINT=https://api-dev.lightwheel.net
  export PYTHONPATH="$root/src:$root/simulators/isaaclab_arena"
  pixi run python -m pytest -q isaaclab_arena/tests/test_g1_benchmark.py isaaclab_arena/tests/test_scoring_parity.py
  task=g1_pick_place_local
  pixi run python -m kinex_sim_isaaclab_arena.smoke spectral "$root/recordings/arena/$task" --task "$task"
)
pixi run -e halo python -m kinex_sim.provisioning.workspace --simulator isaaclab_arena
.venv/bin/python -m pytest -q
kinex-sim launch isaaclab_arena/galileo-g1-locomanip-pick-and-place --execution-mode stepped \
  --domain-id 95 --seed 0 --record "$root/recordings/arena/ros" --record-rate 25 \
  --record-size 640x480 --timeout 480 --detach
# RUN_ID comes from launch.
kinex-sim exec "$RUN_ID" -- python "$root/simulators/isaaclab_arena/tests/ros/test_isaaclab_arena_ros.py"
kinex-sim stop "$RUN_ID"
ffprobe -v error -count_frames -select_streams v:0 -show_streams recordings/arena/ros/third_person.mp4
ffmpeg -v error -xerror -i recordings/arena/ros/third_person.mp4 -f null -
```

For all 20 layouts, use the `native_task` values from the catalog. The standard smoke runs a
200-tick stand, turn, posture and path sequence. Pass `--reset-only` to record the reset and
ten settling ticks. Every native check uses seed 0, probes the video and decodes every frame.
The ROS probe above targets Galileo. These checks exercise the controller and evaluator
without attempting a task-specific solution.
