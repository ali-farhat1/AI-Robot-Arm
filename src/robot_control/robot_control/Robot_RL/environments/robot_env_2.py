import gymnasium as gym
from gymnasium.envs.registration import register
import numpy as np
import pybullet as p
import pybullet_data
import random

# NOTE: Action-Spaces (Planned): 1)energy, 2)nod_low, 3)nod_high, 4)joint_angle_change,
# TODO: make it start on random starting radians (sim-to-real)

# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
URDF_PATH = "/home/ali/ros2_arm/src/robot_control/robot_control/urdf/Robot_stable.urdf"

ACTIVE_JOINTS = [9]                  # joint policy controls
END_EFFECTOR_INDEX = 17              # tip link index

TOTAL_STEPS = 1000                   # max steps per episode
SIM_TIMESTEP = 1 / 240

# Target nod amplitude (Radians) - meaning it goes only forexample 2 radians up and down
HIGH_LOW_NOD = 0.45

# Target nod tolerance
ERROR_ACCEPTANCE = 0.02

# Nods done per episode
NOD_PER_EPISODE = 3

STILL_GRACE_TICKS = 380               # Amount of steps it can stay still

MAX_ACCEL = 50.0  # rad/s²

# Number of previous actions included in the observation
ACTION_HISTORY_LENGTH = 10

# Number of inputs to AI
INPUTS = 6 + ACTION_HISTORY_LENGTH

# Highest and Lowest Radian
HIGHEST_RADIAN = -1.56
LOWEST_RADIAN = 1.56

# Initial fixed pose for the other joints
start_pose = {
    1: np.deg2rad(0),
    3: np.deg2rad(0),
    6: np.deg2rad(-45),
    9: np.deg2rad(0),
    12: np.deg2rad(0),
}

# ------------------------------------------------------------
# Register 
# ------------------------------------------------------------
try:
    register(
        id="robotarm-env",
        entry_point="RobotEnv:RobotArmEnv",  # change module name if needed
    )
except gym.error.Error:
    pass


class RobotArmEnv(gym.Env):
    def __init__(self, render_mode=None):
        super().__init__()

        # Action: continuous value in [-1, 1]
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )

        # [joint_postion, joint_velocity, joint_accelaration,
        #  energy, Phase, goal(target)]
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(INPUTS,), dtype=np.float32
        )

        self.render_mode = render_mode
        self.gui = render_mode == "human"

        if render_mode == "human":
            p.connect(p.GUI)
        else:
            p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(SIM_TIMESTEP)
        p.loadURDF("plane.urdf")

        self.robot = p.loadURDF(
            URDF_PATH,
            basePosition=[0, 0, 0],
            useFixedBase=True,
        )

        self.ddelta = 0 # Accelaration
        self.delta = 0 # Veloctiy
        self.postion = 0 # Postion

        # Setting the nod high and low  (Clamped
        starting_radian = np.deg2rad(random.randint(-75, 75))
        self.nod_high = starting_radian - HIGH_LOW_NOD + ERROR_ACCEPTANCE
        self.nod_low = starting_radian + HIGH_LOW_NOD - ERROR_ACCEPTANCE
        
        
        # Clamp into limits
        self.nod_high = max(self.nod_high, HIGHEST_RADIAN)   # don’t go below -1.56
        self.nod_low  = min(self.nod_low,  LOWEST_RADIAN)    # don’t go above +1.56

        # 0 means going up, 1 means going down
        self.phase = 0  

        # Total Nods in this Episode, should be 3
        self.nods = 0

        # Target Z for this phase
        target_radian = self.nod_high if self.phase == 0 else self.nod_low
        self.prev_dist_to_target = abs(starting_radian - target_radian)

        # Starting Postion
        self.postion = starting_radian

        # Postion difference since last step
        self.postion_differnece = 0

        # ticks stopped or little to no movement
        self.ticks_stopped = 0

        # Energy
        self.energy = random.uniform(0.3, 1.0)

        # Total rewards
        self.total_reward = 0

        self.already_finished = False


        self.friction = random.uniform(0.88, 0.99)(0.88, 0.99)


        # Reset to start pose
        for joint_idx, angle in start_pose.items():
            p.resetJointState(self.robot, joint_idx, angle)

        # How many steps/ticks have been done
        self.step_count = 0

        # Initialize action history
        self.action_history = [0.0] * ACTION_HISTORY_LENGTH

        if self.gui:
            print(f"\n[RESET] start={starting_radian:.3f}  low={self.nod_low:.3f}  high={self.nod_high:.3f}  energy={self.energy:.2f}")
        

        return self._get_obs(), {}

    def step(self, action):
        # Map action [-1, 1]
        
        # Saving previous postion
        prev_postion = self.postion

        # real Time Data
        joint_states = p.getJointStates(self.robot, ACTIVE_JOINTS)
        self.delta = float(joint_states[0][1])
        self.postion = float(joint_states[0][0])

        self.ddelta += action[0] * self.energy * MAX_ACCEL         # Accelaration: scaled with energy
        self.delta += self.ddelta * SIM_TIMESTEP                  # Velocity: because velocity = accelration * dt
        self.delta *= self.friction                               # Light Friction
        self.delta = np.clip(self.delta, -3.0, 3.0)               # simple clamping
        self.postion += self.delta * SIM_TIMESTEP                 # Postion
        self.postion = np.clip(self.postion, HIGHEST_RADIAN, LOWEST_RADIAN)




        # Control the active joint
        p.setJointMotorControl2(
            self.robot,
            ACTIVE_JOINTS[0],
            p.POSITION_CONTROL,
            targetPosition= self.postion,
            force=500,
        )

        # Hold the other joints fixed
        for j, angle in start_pose.items():
            if j != ACTIVE_JOINTS[0]:
                p.setJointMotorControl2(
                    self.robot,
                    j,
                    p.POSITION_CONTROL,
                    targetPosition=angle,
                    force=500,
                )

        p.stepSimulation()
        self.step_count += 1

        # Postion differnce since last step
        self.postion_differnece = abs(self.postion - prev_postion)

        # Updating Action History
        self.action_history.pop(0)
        self.action_history.append(float(action[0]))

        reward, nods_finished = self._compute_reward() 
        obs = self._get_obs()  
        terminated = nods_finished
        truncated = self.step_count >= TOTAL_STEPS

        return obs, reward, terminated, truncated, {}

    # ------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------

    def _get_obs(self):
        joint_states = p.getJointStates(self.robot, ACTIVE_JOINTS)
        joint_position = float(joint_states[0][0])          # radians
        joint_velocity = float(joint_states[0][1])
        joint_accelaration = float(self.ddelta)
        target_radian = self.nod_high if self.phase == 0 else self.nod_low

        return np.array([joint_position, joint_velocity, joint_accelaration,
                            self.energy, self.phase, target_radian] 
                            + self.action_history, dtype=np.float32)

    def _compute_reward(self):
        reward = 0.0


        # Reward progress toward the current target
        target_radian = self.nod_high if self.phase == 0 else self.nod_low

        prev_dist = self.prev_dist_to_target
        dist = abs(self.postion - target_radian)
        self.prev_dist_to_target = dist

        reward += (prev_dist - dist) * 20

        # Penalize jerky motion
        if abs(self.ddelta) > 3:
            reward -= 0.5 * (abs(self.ddelta) / MAX_ACCEL) ** 2 # Random Eq I just came up with

        # Extra bonus if velocity is pointing toward the target
        desired_dir = np.sign(target_radian - self.postion)
        if np.sign(self.delta) == desired_dir:
            reward += 0.05

        # Reward reaching the current target, Plus a saftey check so it deosnt try to go all the way down or up when it cant
        if self.phase == 0 and self.postion <= self.nod_high:
            self.phase = 1
            self.prev_dist_to_target = abs(self.postion - self.nod_low)
            reward += 50.0
            if self.gui:
                print(f"  >>> REACHED HIGH ({self.postion:.3f}) → going DOWN")

        elif self.phase == 1 and self.postion >= self.nod_low:
            self.phase = 0
            self.nods += 1
            self.prev_dist_to_target = abs(self.postion - self.nod_high)
            reward += 50.0
            if self.gui:
                print(f"  >>> REACHED LOW  ({self.postion:.3f}) → going UP   (nods={self.nods})")



        # If it stopped
        if self.postion_differnece < 0.001:
            self.ticks_stopped += 1
        else:
            self.ticks_stopped = 0
            reward += 0.001

        if self.ticks_stopped > STILL_GRACE_TICKS:
            stuck_ticks = self.ticks_stopped - STILL_GRACE_TICKS
            reward -= min(0.05 * stuck_ticks, 5.0)
        

        
        # Bonus for completing all required nods
        nods_finished  = False
        if self.nods >= NOD_PER_EPISODE:
                reward += 100.0
                if self.gui:
                    print("  *** ALL NODS DONE ***")
                nods_finished = True


        self.total_reward += reward

        return reward, nods_finished 