"""Facts about the SO-101 that setup, kinematics and the agent prompt share.

Kept in one module so a RobotSpec (issue #1) can lift them for other robots. No heavy imports.

Frame: the base_link frame of assets/so101.urdf. Its origin sits on the base's center line,
2.2 cm in front of the back edge of the base plate and 2.4 mm above its underside (so on the
table, within a few millimetres); x points forward (where the arm points at shoulder_pan 0),
y to the robot's left, z up. The base turns about a vertical axis PAN_AXIS_X_M in front of
the origin, about 6 cm in front of the back edge.
"""

PAN_AXIS_X_M = 0.0388  # shoulder_pan axis, metres in front of the origin (URDF shoulder_pan)

# Outline of the base plate underside in the base frame (metres, from the URDF meshes).
BASE_FOOTPRINT_M = ((0.0646, -0.0311), (0.0646, 0.0311), (0.0247, 0.0551), (0.0154, 0.0555),
                    (-0.0224, 0.0408), (-0.0224, -0.0408), (0.0154, -0.0555), (0.0247, -0.0551))
BASE_HEIGHT_M = 0.0624  # top of the base, where the shoulder_pan joint sits

# Default workspace: a slice of a ring around the turning axis. A stretched SO-101 reaches
# 41 cm from its shoulder, about 42 cm from the axis at table height, so 35 cm leaves margin.
DEFAULT_WORKSPACE = {"radius": (0.12, 0.35), "angle": (-60.0, 60.0), "z": (0.0, 0.30)}

TURNING_AXIS_TEXT = "the base's turning axis (the vertical axis the arm turns around)"

WORKSPACE_INTRO = (
    "The workspace is where the gripper tip may go: a slice of a ring around "
    f"{TURNING_AXIS_TEXT}. Distance is measured in centimetres from that axis, the turn in "
    "degrees from straight ahead (positive = the robot's left, negative = right), and height "
    "in centimetres up from the table."
)

# (prompt, unit) per workspace field; the unit is how the answer is typed
WORKSPACE_QUESTIONS = {
    "radius": (("How close to the base may the tip come, and how far may it reach? from,to in "
                "cm measured from the base's turning axis"), "cm"),
    "angle": (("How far may the base turn? right,left in degrees, left positive "
               "(one number like 60 means that far both ways)"), "deg"),
    "z": ("Height above the table, from,to in cm", "cm"),
}
