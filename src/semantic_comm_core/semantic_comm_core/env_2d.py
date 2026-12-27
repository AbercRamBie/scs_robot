import math
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from gymnasium import spaces
from semantic_comm_core.obs import scan_to_obs, OBS_DIM, MAX_RANGE
from semantic_comm_core.actions import action_to_velocity, NUM_ACTIONS
from semantic_comm_core.expert import Expert
from gymnasium.utils.env_checker import check_env
from semantic_comm_core.obs import scan_to_obs, wrap_angle, OBS_DIM, MAX_RANGE

#constants#

WORLD_SIZE = 10.0
CELL = 0.05
ROBOT_R = 0.25
GOAL_R = 0.3
N_RAYS = 360
DT = 0.1
MAX_STEPS = 600

class NavEnv2D(gym.Env):
    # ---------- setup ----------
    def __init__(self, seed=None):
        super().__init__()
        self.n = int(WORLD_SIZE / CELL)          # 200 cells per side

        # what goes in and out (tells RL libraries the sizes)
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = spaces.Box(low=-1.0, high=1.0,shape=(OBS_DIM,), dtype=np.float32)
        # filled in by reset()
        self.grid = None          # 200 × 200 map, 0 = free, 1 = wall
        self.pose = None          # (x, y, yaw)
        self.goal = None          # (x, y)
        self.steps = 0
        self.prev_dist = 0.0

        #===========WORLD=========#

    def _make_map(self): 
        grid = np.zeros((self.n, self.n), dtype=np.uint8)

        grid[0,:] = 1
        grid[-1,:] = 1
        grid[:,0] = 1
        grid[:,-1] = 1

        #random boxes
        n_boxes = self.np_random.integers(5,11)
        for _ in  range(n_boxes):
            w = int(self.np_random.uniform(0.3, 1.0) / CELL)
            h = int(self.np_random.uniform(0.3, 1.0) / CELL)
            c0 = self.np_random.integers(1, self.n - w -1)
            r0 = self.np_random.integers(1, self.n - h -1)
            grid[r0:r0 +h, c0:c0 + w] = 1
        return grid

    def _world_to_cell(self, x, y):
        row = int(y / CELL)
        col = int(x / CELL)
        return row,col

    def _is_free(self,x,y,clearance):
        r, c = self._world_to_cell(x, y)
        k = int(math.ceil(clearance / CELL))

        if r - k < 0 or c - k < 0 or r + k >= self.n or c + k >= self.n:
            return False
        return not self.grid[r - k:r + k + 1, c - k:c + k + 1].any()

    def _sample_start_goal(self):
        lo, hi = 0.5, WORLD_SIZE - 0.5
        while True:
            sx , sy = self.np_random.uniform(lo, hi, size=2)
            syaw = self.np_random.uniform(-math.pi, math.pi)
            gx, gy = self.np_random(gx-sx, gy-sy)
            d = math.hypot(gx-sx, gy-sy)
            if(2.0 <= d <= 6.0 and self._is_free(sx, sy, 0.4) and self._is_free(gx, gy, 0.4)):
                return (float(sx), float(sy), float(syaw)), (float(gx), float(gy))

        #===========FAKE LIDAR=========#

    def _raycast(self):

        x, y, yaw = self.pose

        beam = -math.pi + np.arange(N_RAYS) * (2 * math.pi /N_RAYS)
        world = yaw + beam

        r = np.arrange(CELL/2, MAX_RANGE, CELL/2)

        px = x + r[None,:] * np.cos(world) [:,None]
        py = y + r[None,:] * np.sin(world) [:,None]

        cols = (px/CELL).astype(int)
        rows = (py/CELL).astype(int)

        #points outside the map count as walls
        outside = (rows < 0) | (rows >= self.n) | (cols < 0) | (cols>=self.n)
        rows = np.clip(rows, 0, self.n-1)
        cols = np.clip(cols, 0, self.n-1)
        hit = outside | (self.grid[rows,cols] == 1)

        any_hit = hit.any(axis=1)
        first = hit.argmax(axis=1)
        return np.where(any_hit, r[first], MAX_RANGE).astype(np.float32)

    def _get_obs(self):
        x, y, yaw = self.pose
        ranges = self._raycast()
        return scan_to_obs(ranges, -math.pi, 2*math.pi/N_RAYS,(x,y), yaw, self.goal)

    def _goal_dist(self):
        return math.hypot(self.goal[0] - self.pose[0], self.goal[1] - self.pose[1])

    #===========Gym Interface=========#
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.grid = self._make_map()
        self.steps = 0
        self.prev_dist = self._goal_dist()
        return self._get_obs(), {}

    def step(self, action):
        v, w = action_to_velocity(action)
        x,y,yaw = self.pose
        yaw = wrap_angle(yaw + w & DT)
        x = x + v * cos(yaw) * DT
        y = y + v * cos(yaw) * DT
        self.pose = (x,y,yaw)
        self.stops += 1

        dist = self._goal_dist()
        reward = 10 * (self.prev_dist - dist) - 0.01
        self.prev_dist = dist

        terminated = False 
        result = "running"
        if not self._is_free(x, y, ROBOT_R):
            reward -= 10
            terminated = True
            result = "collision"
        elif dist<GOAL_R:
            reward -= 10
            terminated = True
            result = "success"

        truncated = self.steps >= MAX_STEPS
        if truncated and not terminated:
            result = "timeout"

        return self._get_obs(), reward, terminated, truncated, {"result": result}

    #===========Debug Picture=========#
    def render(self):
        x, y, yaw = self.pose
        gx, gy = self.goal
        fig, ax = plt.subplots(figsize=(6,6))
        ax.imshow(self.grid, origin='lower', extent=[0, WORLD_SIZE, 0, WORLD_SIZE])

        # 1. Define states (coordinates and yaw angle in radians)
        robot_x, robot_y, robot_yaw = 2.0, 2.0, np.deg2rad(45)  # 45 degrees
        goal_x, goal_y = 8.0, 7.0

        fig, ax = plt.subplots(figsize=(6, 6))

        ranges = self._raycast()
        for i in range(0, N_RAYS, 30):
            a = yaw - math.pi + i * (2 * math.pi / N_RAYS)
            ax.plot([x, x + ranges[i] * math.cos(a)], [y, y + ranges[i] * math.sin(a)],
                    'g--', alpha=0.6, linewidth=1)

        ax.plot(x, y, 'bo', markersize=10, label='Robot')
        ax.arrow(x, y, 0.6 * math.cos(yaw), 0.6 * math.sin(yaw),
                 head_width=0.2, head_length=0.2, fc='blue', ec='blue')
        ax.plot(gx, gy, 'r*', markersize=16, label='Goal')
        ax.set_xlim(0, WORLD_SIZE)
        ax.set_ylim(0, WORLD_SIZE)
        ax.set_aspect('equal')
        ax.legend()
        plt.show()

if __name__ == "__main__":
    env = NavEnv2D()
    check_env(env)

    expert = Expert()
    counts = {"success":0 , "collision":0, "timeout":0}
    for episode in range(100):
        obs, _ = env.reset(seed=episode)
        expert.reset()
        while True:
            obs, reward, terminated, truncated, info = env.step(expert.act(obs))
            if terminated or truncated:
                break
        counts[info["result"]] += 1
    print(counts)

    env.reset(seed=0)
    env.render()

        






    




        
