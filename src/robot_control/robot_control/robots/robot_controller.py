import serial
import ikpy.chain
import ikpy.utils.plot as plot_utils
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Header, Float32MultiArray, String, Bool
import threading
from dataclasses import dataclass, field
import math
import numpy as np
from pathlib import Path
import json
import time

# Action queue + safety limits live in their own file 
try:
    from robot_control.robots.action_queue import (
        GestureQueue, clamp_pose, ESP_STARTUP_POSE, HOME_POSE, SERVO_LIMITS)
except ImportError:  # running the file directly, not as a package
    from action_queue import (
        GestureQueue, clamp_pose, ESP_STARTUP_POSE, HOME_POSE, SERVO_LIMITS)

# Connect to Serial
#ser = serial.Serial("/dev/ttyUSB0", 115200, timeout=1)

# -----------------------------
# Load URDF
# -----------------------------

BASE_DIR = Path(__file__).resolve().parents[1]  # robot_control/robot_control

URDF_PATH = BASE_DIR / "urdf" / "Robot_stable.urdf"

my_chain = ikpy.chain.Chain.from_urdf_file(
    URDF_PATH,
    active_links_mask=[
        False, False, True,  # 0:Base, 1:fixed, 2:joint1
        False, True,         # 3:fixed, 4:joint2
        False, False, True,  # 5:fixed, 6:fixed, 7:joint3
        False, False, True,  # 8:fixed, 9:fixed, 10:joint4
        False, False, True,  # 11:fixed, 12:fixed, 13:joint5
        False, False, False, False
    ],
)

# Organizing the dataclasses
@dataclass
class Config:
    ik_start_pose: list = field(default_factory=lambda: [90, 50, 15, 130, 90, 10])
    actions: list = field(default_factory=lambda: ["up_down", "right_left", "look_forward", "look_up", "look_down", "tilt_left", "tilt_right"])
    action_load_time: float = 2

cfg = Config()
print("connected")

class RobotArm(Node):
    def __init__(self):
        super().__init__('RobotArm_Node')
        self.publisher = self.create_publisher(JointState, '/joint_states', 10)
        self.servo_publisher = self.create_publisher(Float32MultiArray, 'servo_angles', 10)
        self.status_publisher = self.create_publisher(String, '/robot_action_status', 10)
        self.ai_action = self.create_subscription(String, "/robot_action", self.action_callback, 10)
        self.estop_sub = self.create_subscription(Bool, "/robot_estop", self.estop_callback, 10)

        # One gesture at a time, in order. Limits are in action_queue.py
        # and MUST be calibrated on the real arm
        self.gesture_queue = GestureQueue()
        self.have_feedback = False
        self.live_servo_movements = self.create_subscription(
            Float32MultiArray, 'live_servo_movements', self.servo_movements_callback, 10)

        self.cur_x = None
        self.cur_y = None
        self.cur_z = None

        # Internally updates the angles of each joint
        self.s0 = None
        self.s1 = None
        self.s2 = None
        self.s3 = None
        self.s4 = None
        self.s5 = None

        self.starting_pose()

        # For Rviz
        self.rviz_timer = self.create_timer(0.2, self.update)
        # For Actions: checks gesture timeouts and the feedback watchdog
        self.timer = self.create_timer(0.2, self.action_update)

        # Debugging purposes
        #self.manual_timer = self.create_timer(0.2, self.manual_command_loop)

    def starting_pose(self):
        # Start from the pose the ESP32 boots into and send NOTHING yet.
        # The first live feedback tells us where the arm really is, so
        # starting the controller no longer makes the arm jump to home.
        # look_forward is still the way to ask for the home pose.
        self.s0, self.s1, self.s2, self.s3, self.s4, self.s5 = ESP_STARTUP_POSE
        print("Ready (waiting for first servo feedback)")

    def servo_movements_callback(self, msg):
        # Update internal servo angles when a live movement message arrives.
        # These are the arm's REAL angles; sendCommand must not overwrite
        # them with targets, or completion detection compares a target
        # against itself.
        if len(msg.data) >= 6:
            self.s0, self.s1, self.s2, self.s3, self.s4, self.s5 = msg.data[:6]
            if not self.have_feedback:
                self.have_feedback = True
                print("First servo feedback received:", list(msg.data[:6]))
            commands, events = self.gesture_queue.on_feedback(list(msg.data[:6]))
            self._run_queue_output(commands, events)
        else:
            self.get_logger().warn("Received servo message with fewer than 6 elements!")

    def _run_queue_output(self, commands, events):
        # Publish whatever the queue decided: status first, then poses.
        for event in events:
            status = String()
            status.data = json.dumps(event)
            self.status_publisher.publish(status)
            print("ACTION STATUS:", status.data)
        for pose in commands:
            self.sendCommand(mode='M', s0=pose[0], s1=pose[1], s2=pose[2],
                             s3=pose[3], s4=pose[4], s5=pose[5])

    def estop_callback(self, msg):
        # /robot_estop true: clear the queue and hold the current pose.
        # false: allow actions again. Nothing resumes by itself.
        if msg.data:
            print("E-STOP: clearing action queue, holding pose")
            commands, events = self.gesture_queue.estop()
        else:
            print("E-STOP cleared")
            commands, events = self.gesture_queue.clear_estop()
        self._run_queue_output(commands, events)

    def action_callback(self, msg):
        # Queue a predefined action (e.g. up_down, right_left).
        # Gestures now play one at a time in the order they arrived,
        # instead of overwriting each other. Waypoints and safety
        # limits live in action_queue.py.
        if msg.data not in cfg.actions:
            print("ACTION DROPPED (unknown):", msg.data)
            return

        print("ACTION IS:", msg.data)
        commands, events = self.gesture_queue.enqueue(msg.data)
        self._run_queue_output(commands, events)

    def action_update(self):
        # Timer tick: waypoint timeouts and the feedback watchdog.
        commands, events = self.gesture_queue.tick()
        self._run_queue_output(commands, events)

    # ----- SENDING THE ANGLES TO RVIZ -----
    def update(self):
        # Publish the current joint angles as a JointState message for Rviz visualization
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5']
        msg.position = [
            math.radians(float(self.s0 - 90)),
            math.radians(float(self.s1 - 90)),
            math.radians(float(self.s2 - 90)),
            math.radians(float(self.s3 - 90)),
            math.radians(float(self.s4 - 90))
        ]
        self.publisher.publish(msg)

    def clamp_angle(self, a, index=0):
        # Keep a servo angle within its calibrated limits (action_queue.py)
        low, high = SERVO_LIMITS[index]
        return max(low, min(high, a))

    def sendCommand(self, mode, s0, s1, s2, s3, s4, s5=0, move_time=1):
        # Package servo angles into a message and publish/send them to the arm.
        # Every command is clamped to the per-servo safety limits here,
        # no matter who asked for it (gesture, IK, or manual). Unusable
        # poses (NaN, wrong shape) are dropped, never sent.
        command = clamp_pose([s0, s1, s2, s3, s4, s5])
        if command is None:
            print("COMMAND DROPPED (invalid pose):", [s0, s1, s2, s3, s4, s5])
            return False
        msg = Float32MultiArray()
        msg.data = [float(a) for a in command]
        print(f"SENDING: {msg.data}")
        self.servo_publisher.publish(msg)
        self.update()
        return True

    def clamp_target(self, pos):
        # Keep a requested x/y/z target within safe reachable bounds
        x, y, z = pos
        limit = 0.4
        x = max(-limit, min(limit, x))
        y = max(-limit, min(limit, y))
        z = max(0.02, min(0.4, z))
        return [x, y, z]

    def forwardKine(self):
        # Compute the end-effector's current x/y/z position from joint angles
        full_ik_radians = np.zeros(len(my_chain.links))
        full_ik_radians[2] = math.radians(self.s0 - 90)
        full_ik_radians[4] = math.radians(self.s1 - 90)
        full_ik_radians[7] = math.radians(self.s2 - 90)
        full_ik_radians[10] = math.radians(self.s3 - 90)
        full_ik_radians[13] = math.radians(self.s4 - 90)

        transformation_matrix = my_chain.forward_kinematics(full_ik_radians)
        return transformation_matrix[0, 3], transformation_matrix[1, 3], transformation_matrix[2, 3]

    def move_smooth(self, x, y, z, claw_angle=0, step_deg=6, mode='M'):
        # Compute inverse kinematics for a target position and move the arm there
        current_angles = np.zeros(len(my_chain.links), dtype=float)
        current_angles[2] = math.radians((self.s0 or 90) - 90)
        current_angles[4] = math.radians((self.s1 or 90) - 90)
        current_angles[7] = math.radians((self.s2 or 90) - 90)
        current_angles[10] = math.radians((self.s3 or 90) - 90)
        current_angles[13] = math.radians((self.s4 or 90) - 90)

        clamped_pos = self.clamp_target([x, y, z])
        target = my_chain.inverse_kinematics(clamped_pos, initial_position=current_angles)

        if target is None:
            return False, False

        self.s0 = math.degrees(target[2]) + 90
        self.s1 = math.degrees(target[4]) + 90
        self.s2 = math.degrees(target[7]) + 90
        self.s3 = math.degrees(target[10]) + 90
        self.s4 = math.degrees(target[13]) + 90
        self.s5 = claw_angle

        return self.sendCommand(mode='M', s0=self.s0, s1=self.s1, s2=self.s2, s3=self.s3, s4=90, s5=self.s5, move_time=step_deg)

    def manual_command_loop(self):
        # Debug helper: prompt for x/y/z coordinates via terminal and move the arm there
        fk = self.forwardKine()
        print(f"FK Result: {fk}")
        print("\n--- Enter Target Coordinates ---")
        try:
            x = float(input("X: "))
            y = float(input("Y: "))
            z = float(input("Z: "))
            self.move_smooth(x=x, y=y, z=z, step_deg=2.0, mode='centering')
            print(f"FK Result: {self.forwardKine()}")
        except Exception as e:
            print(f"ERROR: {e}")


def main():
    rclpy.init()
    node = RobotArm()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()