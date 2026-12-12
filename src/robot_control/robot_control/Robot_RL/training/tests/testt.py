import pybullet as p
import pybullet_data
import numpy as np
import time

URDF_PATH = "/home/ali/ros2_arm/src/robot_control/robot_control/urdf/Robot_stable.urdf"
ACTIVE_JOINT = 9
END_EFFECTOR_INDEX = 17

HIGHEST_RADIAN = -1.56
LOWEST_RADIAN  =  1.56

start_pose = {
    1: np.deg2rad(0),
    3: np.deg2rad(0),
    6: np.deg2rad(-45),
    9: np.deg2rad(0),
    12: np.deg2rad(0),
}

p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.loadURDF("plane.urdf")

robot = p.loadURDF(
    URDF_PATH,
    basePosition=[0, 0, 0],
    useFixedBase=True
)

# Put all other joints in the start pose
for j, angle in start_pose.items():
    if j != ACTIVE_JOINT:
        p.resetJointState(robot, j, angle)

# ------------------------------------------------------------
# Move between HIGHEST_RADIAN and LOWEST_RADIAN
# ------------------------------------------------------------

print("\n=== Moving between limits ===")
print(f"HIGHEST_RADIAN = {HIGHEST_RADIAN}")
print(f"LOWEST_RADIAN  = {LOWEST_RADIAN}\n")

step = 0

def move_to(target, name, steps=150):
    global step
    current = p.getJointState(robot, ACTIVE_JOINT)[0]

    print(f"\n--- Going to {name} ({target:.3f} rad) ---")

    for i in range(steps):
        alpha = (i + 1) / steps
        angle = current + alpha * (target - current)

        p.resetJointState(robot, ACTIVE_JOINT, angle)

        for _ in range(2):
            p.stepSimulation()

        tip_z = p.getLinkState(robot, END_EFFECTOR_INDEX)[0][2]
        step += 1

        print(
            f"[{step:4d}] "
            f"pos={angle:+.3f}  "
            f"tip_z={tip_z:.4f}  "
            f"target={target:+.3f}  "
            f"({name})"
        )

        time.sleep(1/240)

    print(f"  >>> Arrived at {name}. Holding 2 seconds...")
    time.sleep(2)


# Sequence using your limits
move_to(HIGHEST_RADIAN, "HIGHEST")
move_to(LOWEST_RADIAN,  "LOWEST")
move_to(HIGHEST_RADIAN, "HIGHEST")
move_to(LOWEST_RADIAN,  "LOWEST")

print("\nDone.")
time.sleep(2)
p.disconnect()