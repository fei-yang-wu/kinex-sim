# HALO bedroom

The local IsaacLab-Imitation campaign runs a Unitree G1 in Apple's MuJoCo bedroom.
The whole-skill controller uses simulator object poses. The pick and place actions
can also take positions estimated by an external RGB-D client.
The EGL spectator views are for recording. They are separate from the controller's inputs.

## Install and run

After [bootstrapping the CLI](../README.md#installation), run these commands in the checkout.
The default IL root is shown below. Set it before preparation and launch to use another
checkout with the same campaign, assets and reachable XML references.

```bash
export HALO_IL_ROOT=/home/fwu91/Documents/SL/IsaacLab-Imitation
kinex-sim prepare halo
kinex-sim doctor halo
kinex-sim tasks list --simulator halo
kinex-sim launch halo/door --execution-mode stepped --detach
```

Use the printed run and domain IDs. Export into a new directory.

```bash
kinex-sim setup halo/door --domain-id DOMAIN_ID --directory ../halo-door
kinex-sim exec RUN_ID -- python -m kinex_sim_halo.demos.control
kinex-sim judge RUN_ID --json
kinex-sim stop RUN_ID
```

The default task is `halo/door`. Other single tasks are `halo/sit`, `halo/push`,
`halo/crouch`, `halo/crawl` and `halo/go-to`. Chains are `halo/door-goto`,
`halo/crouch-sit` and `halo/crouch-goto-push`. The seed selects the campaign's
`run.sample` or `chain.sample` layout and start. Single skills have short instructions
derived from their predicates. Chains use the campaign requests and ordered stages,
including its table-height choice and scripted retry budget. One reset initializes
the whole chain. The three box transfer tasks below use a separate seeded fixture layout.

## Local sources

The manifest pins the IL revision. The local source mode checks a digest of the
inputs used here and the manifest's ONNX checksums in place. There is no source
checkout, archive, editable install or asset download during this step. Required inputs
under `HALO_IL_ROOT` include

- `experiments/campaigns/2026-11-29-halo-tasks`, including the narrow-door shuffle
  clip, and `2026-11-17-system1-spectral-mpc/realtime` in the same campaigns directory
- `source/imitation_experiments` for chair staging and the memory-mapped stock bank
  in `data/bones_seed/reference_arrays/g1_bones_seed_sonic_full_129785_e714bbff_v1`
- `logs/halo_tasks/scene/halo_bedroom.xml`, its JSON metadata and all meshes and
  textures referenced by the XML, including external absolute paths
- the frozen final_rate03 bundle at `logs/bones_hw_finetune/arm_bundles/final/bundle`
  and `logs/system1_spectral_mpc/realtime/pack_held_fast/composition.npz`.

The Python 3.12 Jazzy environment uses CPU ONNX Runtime in place of the campaign's
compiled EC tracker binding. The adapter uses the campaign's expert-heading window,
ten frames of observation history and the bundle's joint scales, gains and effort
limits. Native tests check both models against the bundled golden trace. Door uses
the parallel-foot shuffle. Sit uses measured staging and the bounded spectral offset
along direction 14 during descent. The other phases use stock reference edits.

## Devices and timing

The exported `halo/g1` rig declares the following operations.

| Endpoint | Type | Contract |
| --- | --- | --- |
| `/clock`, `/world/now`, `/world/wait`, `/world/stop` | [World contract](devices.md) | World time, advancement and wait cancellation |
| `/world/reset` | Trigger | Restart the same task and seed at time zero when no wait or skill is active |
| `/world/judge` | Json service | Send `{}` for measured evidence and the current verdict |
| `/g1/joint_state` | JointState | 29 measured positions and velocities in URDF order |
| `/g1/robot_state` | Json service | Send `{}` for pelvis pose, joints, camera poses, phase and sampled contact forces |
| `/camera_head/{image,depth,camera_info}` | RGB-D | 640 × 400, 68° vertical field of view, 10 Hz |
| `/camera_chest/{image,depth,camera_info}` | RGB-D | 424 × 240, 58° vertical field of view, 10 Hz |
| `/g1/scene_state` | Json service | Send `{}` for the skill, layout, object and pelvis poses, phase, stage history and contact peaks |
| `/g1/execute_skill` | Json action | Send a whole skill or one subtask in `request`. Feedback gives phase and step |
| `/g1/stop` | Trigger | Abort the active skill and blend to the standing reference over 30 control ticks |

Poses use world metres and scalar-last `orientation_xyzw`. The G1 base link is
the floating pelvis. Stopping commands a standing hold without teleportation.
Balance during recovery depends on the current posture and contacts.

A control tick runs the frozen policy once and advances ten 2 ms physics steps.
A same-thread coroutine suspends the campaign before each tick. In stepped mode,
send the goal, await acceptance, then call `world/wait` with infinite seconds
to advance until it ends. Realtime advances continuously. The 0.6 s initialization
settle precedes clock zero. The complete program includes a 0.5 s lead-in and
a 1 s final hold. A whole-skill goal such as `{"skill":"door"}` ends the episode
when the program completes. A fall always ends the episode. Reset clears the
live evidence and stage history. Previously recorded terminal episodes remain
in the run's judge history.

## Realtime stages and recording

```bash
kinex-sim launch halo/door-goto --seed 0 --execution-mode realtime --detach \
  --record ./door-run --record-rate 10 --record-size 640x360 --record-views third_person,overview
```

The follow camera tracks the pelvis and the overview stays fixed. Each view
hides bedroom walls between the camera and scene. Stop the run to finalize
the MP4 files.

For this chain send `{"subtask":"sidewalk"}` to `/g1/execute_skill`, await its
result, then send `{"subtask":"go_to_human","finish":true}`. Between goals the
tracker holds idle at 50 Hz. The remaining motion stages are `go_to_chair`,
`go_to_box`, `sit`, `crouch_under`, `crawl_through`, `push_box` and `stand`.
A separate `{"subtask":"finish"}` holds for 0.5 s and ends the episode.
Stopping an active goal returns to idle and leaves the episode open.

Stage success describes that attempt. Read `judge.passed` in the action
response for the strict episode verdict. Only successful stages matching the
next required chain step advance progress. The simulator retains the full
trace from the first goal through idle intervals and retries until reset.

## Box transfer

Both cameras use ROS optical axes (right, down, forward). Read the world poses
in `robot_state.cameras` from forward kinematics. ROS depth is 16UC1 in mm.
Native depth is in metres, with 1% multiplicative noise when randomized.
Onboard renderers are created on demand.

- `halo/pick-place-local` uses a lateral carry between adjacent stands.
- `halo/pick-place-box` requires a turn and a loaded walk.
- `halo/door-pick-place` starts with `{"subtask":"sidewalk"}` before the loaded walk.

Send the box centre and the landing surface centre in world metres. For example,
a local transfer uses two consecutive goals with scene-specific coordinates.

```json
{"subtask":"pick_box","box_xyz":[4.25,2.35,0.904]}
```
```json
{"subtask":"place_box","target_xyz":[4.25,3.066,0.804],"local":true,"finish":true}
```

Omitting positions uses simulator state, as does the whole-skill action.
The arm overlay remains engaged between stages while the tracker balances.
The box has a free joint. Only contact supports the load. The three transfer
scenes use elliptic friction with MuJoCo impedance ratio 100 to limit numerical
slip. The other tasks park the fixtures and disable their contacts.

The judge requires a continuous 0.20 s lift at least 4 cm above rest with
both palms above 1 N and no source support. Floor contact or box height
at or below 25 cm permanently fails the episode. The final 0.30 s must show
over 1 N target support, no palm force, speed below 0.08 m/s and centre error
within 12 cm locally or 16 cm after walking. The door variant also requires
a crossing and the doorway contact limit below. `airborne_bilateral_s` is the
longest qualifying interval. Palm peaks include transients during motion.

## Five-finger transfer

The three `suite = "dexterous"` tasks graft two Inspire RH56 hands onto the
wrist yaw links, from SIMPLE's `g1_29dof_with_inspire_hand.xml` (path override:
`HALO_INSPIRE_MODEL`). Each hand has 6 position-servoed and 6 mimic joints
(12 joint equalities in total, no welds). The rubber-hand geoms are removed,
the hand base is weightless and the G1 inertias are unchanged. The tracker
still drives the 29 body joints. The finger targets are applied at every
2 ms substep. The other twelve tasks build the original scene.

- `halo/dex-pick-place` moves the object 0.55 to 0.70 m sideways to an adjacent stand.
- `halo/dex-locomanip` walks it 1.15 to 1.35 m between stands.
- `halo/door-dex-pick-place` starts with `{"subtask":"sidewalk"}` through the doorway.

Even seeds use a coral cylinder and odd seeds a block. The right hand grasps it
from the side, with the palm facing it and the thumb opposed:

```json
{"subtask":"dex_pick","obj_xyz":[4.135,2.34,0.898]}
```
```json
{"subtask":"dex_place","target_xyz":[4.13,2.978,0.827],"local":true,"finish":true}
```

`g1/robot_state` adds `tactile`, `hand_joints`, `hand_joints_rad`,
`hand_targets_rad` and `sim_eval` for these tasks.

`tactile` holds only signals the Inspire RH56DFTP and the G1 provide:

- `wrist_pose`: the `right_wrist_yaw_link` pose from forward kinematics.
- `zones`: thumb, index, middle, ring, pinky and palm. Each zone gives
  `normal_N`, the summed normal force of every contact with anything except
  the robot, its force-weighted centre of pressure `cop_wrist_m` in the wrist
  frame (null without contact), and `active` above 0.4 N.
- `digits`: the six right actuated joints with `q_rad`, `target_rad`,
  `stall_error_rad` and `status`: `open`, `moving` (above 0.25 rad/s),
  `empty_closed` or `stalled_contact` (a closing digit 0.08 rad short of its
  target).
- `opposed_contact`: thumb above 0.4 N and the four fingers together above 0.4 N.
- `reflex`: `slip_detected`, `slip_arrests` and `last_event`.

No shear or tangential force, friction ratio or object pose enters `tactile`
or the controller. `sim_eval.finger_contacts_N` filters contacts by the
object's geom and exists for offline judging only.

`dex_pick` confirms the grasp from `tactile` before the lift: opposed contact
and at least one closing digit stalled on contact. Otherwise it reopens,
retracts, keeps the object untouched and ends with
`grasp_event: "GRASP_INSUFFICIENT_CONTACTS"`; the goal aborts. A retry from
beside the stand keeps the stance when the object is in reach. A confirmed
pick reports `"GRASP_CONFIRMED"`. Both return the `tactile` snapshot taken at
the decision. `dex_place` requires an opposed grasp.

During the carry a 50 Hz reflex compares grip force, finger angles and the
thumb and finger centres of pressure with their values 0.3 s earlier. A grip
drop below half, two fingers closing more than 0.12 rad, or a 12 mm pressure
centre drift for three ticks counts as a slip. It raises the finger targets
once (`SLIP_ARRESTED`), at most three times, within the servo range. One
finger rolling off a curved side and the slow re-seating of a walking carry
are not slips. The judge requires a continuous 0.20 s lift (10 ticks),
4 cm above rest, with no source support, thumb force above 0.4 N and the sum
over the other four fingers above 0.4 N. A drop fails the episode. The final
0.30 s must show over 0.4 N target support, no hand contact, speed below
0.08 m/s and a centre error within 10 cm locally or 14 cm after walking.
Contact sums count every mesh contact point, so `max_*_N` peaks overstate
the true force.

## Strict scoring

The physical evaluator reads the campaign pose and contact traces. Go-to requires
distance at most 1 m, push requires at least 0.3 m horizontal displacement, and
door requires the pelvis beyond x = 5.2 m. Table tasks use the upstream crossing
predicate. Upright and fall tests follow the campaign, including its separate
crawl thresholds. Chains require each stage in order.

The bedroom audit also requires zero falls and sampled peak robot contact below
1 N with the door leaf, partition and table wherever present, including retries
and the final hold. Contact sampling uses the last physics substep of each tick
and can miss shorter peaks. Sit requires at least 100 N mean upward cushion-top
force on pelvis and hip links over the last 50 sit ticks before the hold. The
contact must be within 2 cm of the top and the normal within 30° of vertical.
The vertical wrench includes friction. The single-task legacy peak-normal
diagnostic in `metrics` can disagree with this support measurement. Use the
top-level `passed` field of the episode record.

## Checks

```bash
pixi run --locked -e halo python -m pytest -q simulators/halo/tests/unit
pixi run --locked -e halo smoke
pixi run --locked -e halo test-ros
KINEX_PYTHON=$PWD/../kinex/packages/core/assets/python pixi run --locked -e halo python -m pytest -q tests/kinex/native/test_halo.py
kinex-sim demo halo
```

Regenerate the catalog with `pixi run --locked -e halo python tools/robots/build_halo.py`.
