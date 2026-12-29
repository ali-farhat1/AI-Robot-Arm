"""Action queue + safety limits for Skye's arm.

Pure Python on purpose: no ROS imports here, so the queue logic can be
tested on any machine without rclpy, ikpy, or the real arm. The ROS
controller (robot_controller.py) owns the topics and just calls this.

A gesture is a small list of waypoint poses. The queue runs one gesture
at a time, waits until live feedback says the arm arrived (or a timeout
passes), then starts the next one. That is the whole fix for chained
gestures overwriting each other.
"""

import math
import time
from collections import deque

# CALIBRATE THESE. Conservative guesses inside 0-180, chosen to include
# both known poses (ESP32 startup 90/90/45/90/90/0 and controller home
# 90/50/15/130/90/10) while keeping the wrist off the 0/180 extremes.
# They are NOT measured safe limits for the real arm. See WALKTHROUGH.md
# for how to find real limits one servo at a time.
# Order: base, shoulder, elbow, wrist, claw-mover, claw.
SERVO_LIMITS = [
    (10.0, 170.0),   # s0 base
    (20.0, 160.0),   # s1 shoulder
    (10.0, 160.0),   # s2 elbow (home pose uses 15)
    (20.0, 160.0),   # s3 wrist pitch (home pose uses 130)
    (30.0, 150.0),   # s4 claw mover / wrist roll (tilts use 45/135)
    (0.0, 90.0),     # s5 claw (startup 0, home 10)
]

# Pose the ESP32 boots into. The controller starts from this and adopts
# the first real feedback before sending anything, so the arm does not
# jump on controller startup.
ESP_STARTUP_POSE = [90.0, 90.0, 45.0, 90.0, 90.0, 0.0]

# Controller home pose (look_forward). Unchanged from the original code.
HOME_POSE = [90.0, 50.0, 15.0, 130.0, 90.0, 10.0]

ACTIONS = ["up_down", "right_left", "look_forward", "look_up",
           "look_down", "tilt_left", "tilt_right"]


def clamp_angle(angle, index, limits=SERVO_LIMITS):
    """Clamp one servo angle to its calibrated limits. NaN is rejected
    by returning None so callers can drop the whole command."""
    try:
        angle = float(angle)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(angle):
        return None
    low, high = limits[index]
    return max(low, min(high, angle))


def clamp_pose(pose, limits=SERVO_LIMITS):
    """Clamp a 6-angle pose. Returns None if the pose is unusable
    (wrong length, non-numeric, NaN/inf) instead of guessing."""
    if pose is None or len(pose) < 6:
        return None
    clamped = [clamp_angle(pose[i], i, limits) for i in range(6)]
    if any(a is None for a in clamped):
        return None
    return clamped


def gesture_waypoints(action, current_pose, home_pose=HOME_POSE,
                      limits=SERVO_LIMITS):
    """Turn a gesture name into waypoint poses, starting from where the
    arm actually is. Return-to-start gestures (up_down, right_left) get
    a second waypoint back to the original angle, replacing the old
    racy timer state machine. Returns [] for unknown actions."""
    current = clamp_pose(current_pose, limits)
    if current is None or action not in ACTIONS:
        return []

    def with_change(index, value):
        pose = list(current)
        pose[index] = value
        return clamp_pose(pose, limits)

    if action == "up_down":
        return [with_change(3, current[3] - 40), list(current)]
    if action == "right_left":
        # Was min(s0 - 40, 180), which could go negative. Clamping the
        # waypoint fixes that and keeps the base off its hard stop.
        return [with_change(0, current[0] - 40), list(current)]
    if action == "look_forward":
        return [clamp_pose(home_pose, limits)]
    if action == "look_up":
        return [with_change(3, 30)]    # was 0, the hard extreme
    if action == "look_down":
        return [with_change(3, 150)]   # was 180, the hard extreme
    if action == "tilt_left":
        return [with_change(4, 135)]
    if action == "tilt_right":
        return [with_change(4, 45)]
    return []


class GestureQueue:
    """FIFO queue: one gesture at a time, completion from feedback.

    Every method returns (commands, events):
      commands = list of poses the controller should publish now
      events   = list of status dicts for /robot_action_status
    Time is passed in (seconds) so tests and the demo can fake it.
    """

    def __init__(self, limits=SERVO_LIMITS, tolerance_deg=3.0,
                 waypoint_timeout_s=6.0, watchdog_s=2.0, max_queue=20):
        self.limits = limits
        self.tolerance = tolerance_deg
        self.timeout = waypoint_timeout_s
        self.watchdog_s = watchdog_s
        self.max_queue = max_queue

        self.queue = deque()       # waiting action names
        self.current = None        # dict: action, waypoints, index, deadline
        self.estopped = False
        self.paused = False        # watchdog pause: feedback went silent
        self.last_pose = list(ESP_STARTUP_POSE)  # last known real pose
        self.last_feedback_at = None

    # -- helpers ------------------------------------------------------
    def _event(self, action, state, reason=None):
        event = {"action": action, "state": state,
                 "queue_len": len(self.queue)}
        if reason:
            event["reason"] = reason
        return event

    def _feedback_fresh(self, now):
        """True only if real servo angles arrived recently. Before the
        first feedback, last_pose is just the assumed boot pose, and
        building a waypoint from it would command all six joints to
        boot-pose values -- the startup jump this layer exists to stop.
        Same if feedback went stale: the arm may have moved since."""
        return (self.last_feedback_at is not None
                and now - self.last_feedback_at <= self.watchdog_s)

    def _start_next(self, now):
        """Start the next queued gesture if idle. Returns (commands, events).
        Gestures wait in the queue until feedback is fresh, so nothing
        ever moves blind from an assumed or stale pose."""
        if self.current is not None or self.estopped or self.paused:
            return [], []
        if not self._feedback_fresh(now):
            return [], []
        while self.queue:
            action = self.queue.popleft()
            waypoints = gesture_waypoints(action, self.last_pose,
                                          limits=self.limits)
            if not waypoints:
                continue
            self.current = {"action": action, "waypoints": waypoints,
                            "index": 0, "deadline": now + self.timeout}
            return [waypoints[0]], [self._event(action, "started")]
        return [], []

    def _advance(self, now, finished_state="done"):
        """Current waypoint reached (or timed out): move to the next
        waypoint, finish the gesture, or start the next gesture."""
        action = self.current["action"]
        self.current["index"] += 1
        if self.current["index"] < len(self.current["waypoints"]):
            self.current["deadline"] = now + self.timeout
            pose = self.current["waypoints"][self.current["index"]]
            return [pose], []
        self.current = None
        commands, events = self._start_next(now)
        return commands, [self._event(action, finished_state)] + events

    # -- public API ---------------------------------------------------
    def enqueue(self, action, now=None):
        now = time.monotonic() if now is None else now
        if action not in ACTIONS:
            return [], [self._event(str(action), "failed", "unknown action")]
        if self.estopped:
            return [], [self._event(action, "failed", "e-stop active")]
        if len(self.queue) >= self.max_queue:
            return [], [self._event(action, "failed", "queue full")]
        self.queue.append(action)
        commands, events = self._start_next(now)
        # Report queued only if it did not start immediately.
        if not any(e["action"] == action and e["state"] == "started"
                   for e in events):
            reason = (None if self._feedback_fresh(now)
                      else "waiting for servo feedback")
            events = [self._event(action, "queued", reason)] + events
        return commands, events

    def on_feedback(self, pose, now=None):
        """Live servo angles arrived. This is what advances the queue."""
        now = time.monotonic() if now is None else now
        clean = clamp_pose(pose, self.limits)
        if clean is None:
            return [], []
        self.last_pose = clean
        self.last_feedback_at = now
        if self.paused:
            # Feedback is back: resume where we stopped, fresh deadline.
            self.paused = False
            if self.current is not None:
                self.current["deadline"] = now + self.timeout
                pose_now = self.current["waypoints"][self.current["index"]]
                return [pose_now], [self._event(self.current["action"],
                                                "started", "watchdog resume")]
            return self._start_next(now)
        if self.estopped:
            return [], []
        if self.current is None:
            # Idle with gestures waiting (e.g. queued before the first
            # feedback arrived): now we know the real pose, start one.
            return self._start_next(now)
        target = self.current["waypoints"][self.current["index"]]
        if all(abs(clean[i] - target[i]) <= self.tolerance
               for i in range(6)):
            return self._advance(now, "done")
        return [], []

    def tick(self, now=None):
        """Called on a timer: waypoint timeouts + feedback watchdog."""
        now = time.monotonic() if now is None else now
        if self.current is None or self.estopped or self.paused:
            return [], []
        # Watchdog: feedback was flowing, then stopped mid-gesture.
        # Pause rather than blindly firing the next waypoint. (A
        # gesture only starts on fresh feedback, so last_feedback_at
        # is always set while one is running.)
        if (self.last_feedback_at is not None
                and now - self.last_feedback_at > self.watchdog_s):
            self.paused = True
            return [], [self._event(self.current["action"], "failed",
                                    "watchdog: no servo feedback, paused")]
        if now >= self.current["deadline"]:
            return self._advance(now, "timeout")
        return [], []

    def estop(self, now=None):
        """Stop everything and hold the last known pose. The queue is
        cleared; nothing moves again until clear_estop() is called.
        The hold pose is only sent when feedback is fresh: holding an
        assumed or stale pose could itself make the arm jump."""
        now = time.monotonic() if now is None else now
        dropped = ([self.current["action"]] if self.current else []) \
            + list(self.queue)
        self.current = None
        self.queue.clear()
        self.estopped = True
        self.paused = False
        hold = (clamp_pose(self.last_pose, self.limits)
                if self._feedback_fresh(now) else None)
        events = [self._event(a, "failed", "e-stop") for a in dropped]
        return ([hold] if hold else []), events

    def clear_estop(self, now=None):
        self.estopped = False
        return [], [self._event("", "done", "e-stop cleared")]
