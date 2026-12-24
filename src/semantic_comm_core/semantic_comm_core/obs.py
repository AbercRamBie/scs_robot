import math
import numpy as np

MAX_RANGE = 3.5      # metres, matches the Gazebo lidar <max>
N_BINS = 36          # 10 degrees per bin
MAX_GOAL_DIST = 5.0  # metres, distances beyond this are clipped
OBS_DIM = N_BINS + 2

def wrap_angle(a: float) -> float:
    """Wrap any angle to [-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))

def scan_to_bins(ranges, angle_min: float, angle_inc: float) -> np.ndarray:
    """360 raw lidar ranges -> 36 normalised bins (min range per bin)."""
    r = np.asarray(ranges, dtype=np.float32)
    # inf / nan = nothing hit -> treat as max range (free)
    r = np.nan_to_num(r, nan=MAX_RANGE, posinf=MAX_RANGE, neginf=MAX_RANGE)
    r = np.clip(r, 0.0, MAX_RANGE)

    # angle of every beam, wrapped to [-pi, pi)
    angles = angle_min + np.arange(len(r)) * angle_inc
    angles = (angles + np.pi) % (2 * np.pi) - np.pi

    # which bin each beam falls into.
    # +half a bin so bins are CENTRED on multiples of 10 deg:
    # bin 18 = [-5, +5) deg (straight ahead), bin 27 = [85, 95) deg (left)
    bin_width = 2 * np.pi / N_BINS
    idx = np.floor((angles + np.pi + bin_width / 2) / bin_width).astype(int) % N_BINS

    # min range per bin (start at MAX so empty bins read as free)
    bins = np.full(N_BINS, MAX_RANGE, dtype=np.float32)
    np.minimum.at(bins, idx, r)

    return bins / MAX_RANGE

def goal_features(robot_xy, robot_yaw: float, goal_xy):
    """Goal distance and angle relative to the robot heading, both normalised."""
    dx = goal_xy[0] - robot_xy[0]
    dy = goal_xy[1] - robot_xy[1]
    dist = math.hypot(dx, dy)
    angle = wrap_angle(math.atan2(dy, dx) - robot_yaw)
    return min(dist, MAX_GOAL_DIST) / MAX_GOAL_DIST, angle / math.pi

def scan_to_obs(ranges, angle_min, angle_inc, robot_xy, robot_yaw, goal_xy) -> np.ndarray:
    """Full 38-value observation."""
    bins = scan_to_bins(ranges, angle_min, angle_inc)
    g_dist, g_angle = goal_features(robot_xy, robot_yaw, goal_xy)
    return np.concatenate([bins, [g_dist, g_angle]]).astype(np.float32)

# ── quick self-test: python3 obs.py ─────────────────────────────
if __name__ == "__main__":
    n = 360
    a_min = -math.pi
    a_inc = 2 * math.pi / n
    angles = a_min + np.arange(n) * a_inc

    # 1. obstacle straight ahead at 0.5 m -> bin 18 should be small
    ranges = np.full(n, np.inf)
    ranges[np.abs(angles) < math.radians(3)] = 0.5
    obs = scan_to_obs(ranges, a_min, a_inc, (0, 0), 0.0, (3, 0))
    assert obs.shape == (OBS_DIM,)
    assert np.argmin(obs[:N_BINS]) == 18, np.argmin(obs[:N_BINS])
    print("front obstacle  -> bin", np.argmin(obs[:N_BINS]), "value", round(obs[18], 3))

    # 2. obstacle on the LEFT (+90 deg) -> bin 27
    ranges = np.full(n, np.inf)
    ranges[np.abs(angles - math.pi / 2) < math.radians(3)] = 1.0
    obs = scan_to_obs(ranges, a_min, a_inc, (0, 0), 0.0, (3, 0))
    assert np.argmin(obs[:N_BINS]) == 27
    print("left obstacle   -> bin", np.argmin(obs[:N_BINS]))

    # 3. goal straight ahead -> angle 0
    obs = scan_to_obs(np.full(n, 3.0), a_min, a_inc, (0, 0), 0.0, (3, 0))
    assert abs(obs[-1]) < 1e-6
    print("goal ahead      -> dist", round(obs[-2], 3), "angle", round(obs[-1], 3))

    # 4. goal to the left -> angle +0.5 (= +90 deg)
    obs = scan_to_obs(np.full(n, 3.0), a_min, a_inc, (0, 0), 0.0, (0, 3))
    assert abs(obs[-1] - 0.5) < 1e-6
    print("goal left       -> angle", round(obs[-1], 3))

    # 5. facing away, goal just behind-left -> wraps correctly (near +1, not > 1)
    obs = scan_to_obs(np.full(n, 3.0), a_min, a_inc, (0, 0), 0.0, (-3, 0.01))
    assert -1.0 <= obs[-1] <= 1.0

    print("goal behind     -> angle", round(obs[-1], 3))

    print("All checks passed.")