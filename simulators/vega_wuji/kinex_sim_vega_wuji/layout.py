"""The robot's joint layout, drives and base placement (no heavy imports).

Joint order is the reference bank's (``reference_arrays_manifest.json``):
[0..6] L_arm_j1..7, [7..26] left Wuji (thumb, index, middle, ring, pinky; 4 each),
[27..33] R_arm_j1..7, [34..53] right Wuji. Joints are mapped to Newton by name,
never by position.
"""
import math

ARM = tuple(f"arm_j{i}" for i in range(1, 8))
HAND = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip",
        "index_finger_mcp_flex", "index_finger_mcp_abd", "index_finger_pip", "index_finger_dip",
        "middle_finger_mcp_flex", "middle_finger_mcp_abd", "middle_finger_pip", "middle_finger_dip",
        "ring_finger_mcp_flex", "ring_finger_mcp_abd", "ring_finger_pip", "ring_finger_dip",
        "pinky_mcp_flex", "pinky_mcp_abd", "pinky_pip", "pinky_dip")
NAMES = (*(f"L_{j}" for j in ARM), *(f"l_{j}" for j in HAND), *(f"R_{j}" for j in ARM), *(f"r_{j}" for j in HAND))
assert len(NAMES) == 54
SIDES = ("left", "right")
ARM_IDX = {"left": tuple(range(0, 7)), "right": tuple(range(27, 34))}
HAND_IDX = {"left": tuple(range(7, 27)), "right": tuple(range(34, 54))}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")

# Drives: stiffness (N m/rad), damping (N m s/rad), effort limit (N m), armature (kg m^2).
# The arms: the pipette reference scene's actuators; the fingers: Wuji's own Hand 2 table
# (vega_wuji/config.py drive_table, unchanged).
ARM_DRIVE = {"arm_j1": (500.0, 35.1, 150.0, 0.02), "arm_j2": (500.0, 35.1, 150.0, 0.02),
             "arm_j3": (400.0, 20.1, 80.0, 0.02), "arm_j4": (400.0, 20.1, 80.0, 0.02),
             "arm_j5": (250.0, 12.1, 25.0, 0.02), "arm_j6": (250.0, 12.1, 25.0, 0.02),
             "arm_j7": (250.0, 12.1, 25.0, 0.02)}
HAND_DRIVE = {
    "thumb_cmc_flex": (1.354985, 0.04769, 1.02, 0.0005), "thumb_cmc_abd": (2.198821, 0.062838, 0.83, 0.0005),
    "thumb_mcp": (0.886467, 0.027982, 0.35, 0.0002), "thumb_ip": (0.654026, 0.020457, 0.21, 0.0002),
    "index_finger_mcp_flex": (1.345207, 0.047402, 1.05, 0.0005),
    "index_finger_mcp_abd": (0.88946, 0.027239, 0.38, 0.0002),
    "index_finger_pip": (0.779361, 0.024489, 0.31, 0.0002), "index_finger_dip": (0.656424, 0.020508, 0.30, 0.0002),
    "middle_finger_mcp_flex": (1.299313, 0.045699, 1.06, 0.0005),
    "middle_finger_mcp_abd": (0.942641, 0.027846, 0.39, 0.0002),
    "middle_finger_pip": (0.73725, 0.023408, 0.32, 0.0002), "middle_finger_dip": (0.710314, 0.022366, 0.29, 0.0002),
    "ring_finger_mcp_flex": (1.276892, 0.046209, 1.02, 0.0005),
    "ring_finger_mcp_abd": (1.013334, 0.028704, 0.41, 0.0002),
    "ring_finger_pip": (0.859159, 0.027436, 0.28, 0.0002), "ring_finger_dip": (0.648064, 0.020448, 0.30, 0.0002),
    "pinky_mcp_flex": (1.102915, 0.043816, 0.87, 0.0005), "pinky_mcp_abd": (0.910201, 0.026593, 0.36, 0.0002),
    "pinky_pip": (0.861968, 0.027476, 0.28, 0.0002), "pinky_dip": (0.656704, 0.020611, 0.30, 0.0002)}


def drive(name):
    return ARM_DRIVE[name[2:]] if name[1:2] == "_" and name[2:].startswith("arm_") else HAND_DRIVE[name[2:]]


# The recording scenes' robot base (``<clip>.orig.npz`` robot: xyz + xyzw): 0.891 m in front of the
# table's far side, turned half a turn to face -x, at 0.163 m.
BASE_POS = (0.891, 0.0, 0.163)
BASE_XYZW = (0.0, 0.0, 1.0, 0.0)
BASE_YAW = math.pi
TABLE_TOP_Z = 0.71096

# Tactile channels: per hand (left, then right) the palm, then each finger's proximal, middle and
# distal segment (contact_classes.HAND_LINKS). Values are summed normal force (N) against ANY surface.
HAND_LINKS = tuple(f"{side}/{part}" for side in ("L", "R")
                   for part in ("palm", *(f"{f}_{s}" for f in FINGERS for s in ("proximal", "middle", "distal"))))
assert len(HAND_LINKS) == 32

# Onboard cameras: (body the camera is fixed to, offset in that body (m), resolution, vertical fov (deg)).
CAMERAS = {
    "camera_head": ("zed_left_camera", (0.0, 0.0, 0.0), (640, 360), 70.0),
    "camera_chest": ("torso_flip_link", None, (424, 240), 80.0),
}
