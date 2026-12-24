import math
import numpy as np
from semantic_comm_core.obs import N_BINS, MAX_RANGE, MAX_GOAL_DIST
from semantic_comm_core.actions import FORWARD, LEFT, RIGHT, STOP

# ---- thresholds in METRES ----
GOAL_REACHED_M = 0.3
OBSTACLE_M = 0.5        # start avoiding when something is closer than this
CLEAR_M = 0.8           # stop avoiding only when the front is clearer than this
GOAL_ANGLE_RAD = 0.3

# ---- bin ranges (bin 18 = straight ahead) ----
FRONT_BINS = slice(16, 21)
LEFT_BINS = slice(21, 28)
RIGHT_BINS = slice(9, 16)
CENTRE_BIN = 18
GOAL_CHECK_HALF_WIDTH = 2   # check goal bin +/- 2 bins (about +/- 25 deg)

class Expert:
    """Rule-based policy with a little memory so it doesn't wiggle near walls."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Call at the start of every episode / new goal."""
        self.avoiding = False
        self.turn_dir = None

    def act(self, obs):
        bins = obs[:N_BINS]
        goal_dist_m = obs[-2] * MAX_GOAL_DIST
        goal_angle_rad = obs[-1] * math.pi
        front_min_m = np.min(bins[FRONT_BINS]) * MAX_RANGE

        # Rule 1: at the goal
        if goal_dist_m < GOAL_REACHED_M:
            self.reset()
            return STOP

        # Rule 2: obstacle ahead -> pick a side ONCE, then stick to it
        if front_min_m < OBSTACLE_M:
            if not self.avoiding:
                self.avoiding = True
                left_space = np.mean(bins[LEFT_BINS])
                right_space = np.mean(bins[RIGHT_BINS])
                self.turn_dir = LEFT if left_space >= right_space else RIGHT
            return self.turn_dir

        # Still avoiding: keep turning the same way until the front is clearly free
        if self.avoiding:
            if front_min_m < CLEAR_M:
                return self.turn_dir
            self.avoiding = False
            self.turn_dir = None

        # Rule 3: turn toward the goal, but ONLY if that direction is free
        if abs(goal_angle_rad) > GOAL_ANGLE_RAD:
            if self._goal_direction_clear(bins, goal_angle_rad):
                return LEFT if goal_angle_rad > 0 else RIGHT
            return FORWARD   # goal side blocked -> follow along the obstacle

        # Rule 4: path clear and facing goal
        return FORWARD

    def _goal_direction_clear(self, bins, goal_angle_rad):
        goal_bin = CENTRE_BIN + round(math.degrees(goal_angle_rad) / 10)
        idx = range(goal_bin - GOAL_CHECK_HALF_WIDTH, goal_bin + GOAL_CHECK_HALF_WIDTH + 1)
        goal_side_min_m = np.min(np.take(bins, idx, mode='wrap')) * MAX_RANGE
        return goal_side_min_m >= CLEAR_M

# Stateless helper kept for quick tests (no memory between calls).
def expert_action(obs):
    return Expert().act(obs)