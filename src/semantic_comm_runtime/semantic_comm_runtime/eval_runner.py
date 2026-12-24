import os
import csv
import math
import subprocess
import yaml
import numpy as np
import rclpy
import time
from rclpy.node import Node
from rclpy.duration import Duration
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Point
from std_msgs.msg import Bool
from ament_index_python.packages import get_package_share_directory

#parameters
START = (0.0, 0.0, 0.0)
SUCCESS_M = 0.3
COLLISION_M = 0.28
DEFAULT_GOALS = [(3.0, 0.0), (3.0, 2.0), (2.0, -2.0), (4.0, 1.0), (2.0, 3.0)]

class EvalRunner(Node):

    def __init__(self):
        super().__init__('eval_runner')

        #-----ROS2 Parameters----#
        self.declare_parameter('method','rule')
        self.declare_parameter('snr_db',-1.0)
        self.declare_parameter('world','semantic_world')
        self.declare_parameter('runs',5)
        self.declare_parameter('timeout_s',60.0)
        self.declare_parameter('csv_path','results/eval_rule.csv')
        self.declare_parameter('goals_file','')

        self.method = self.get_parameter('method').value
        self.snr_db = float(self.get_parameter('snr_db').value)
        self.world = self.get_parameter('world').value
        self.runs = int(self.get_parameter('runs').value)
        self.timeout_s = float(self.get_parameter('timeout_s').value)
        self.csv_path = self.get_parameter('csv_path').value
        goals_file = self.get_parameter('goals_file').value

        #-----goals-----#
        self.goals = self.load_goals(goals_file)
        self.get_logger().info(f'Loaded {len(self.goals)} goals: {self.goals}')

        self.pose = None
        self.min_scan = math.inf

        self.create_subscription(Odometry, '/omnibot_controller/odom', self.on_odom, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, 10)
        self.goal_pub = self.create_publisher(Point, '/goal', 10)
        self.enable_pub = self.create_publisher(Bool, '/policy/enable', 10)

    def load_goals(self, goals_file):
        if not goals_file:
            share = get_package_share_directory('semantic_comm_runtime')
            goals_file = os.path.join(share, 'config', 'eval_goals.yaml')

        if not os.path.exists(goals_file):
            self.get_logger().warn(f'{goals_file} not found, using DEFAULT_GOALS')
            return DEFAULT_GOALS

        with open(goals_file) as f:
            data = yaml.safe_load(f)
        return [tuple(float(v) for v in g) for g in data['goals']]

    def on_odom(self, msg):
            x = msg.pose.pose.position.x
            y = msg.pose.pose.position.y
            yaw = self.get_yaw_from_quaternion(msg.pose.pose.orientation)

            self.pose = x,y,yaw

    def get_yaw_from_quaternion(self, q):
        return math.atan2(2 * (q.w * q.z + q.x * q.y),
                          1 - 2 * (q.y ** 2 + q.z ** 2))

    def on_scan(self, msg):
         r = np.array(msg.ranges, dtype=float)
         r = r[np.isfinite(r)]
         if r.size == 0:
              self.min_scan = float('inf')
         else:
              self.min_scan = float(np.min(r))

    def wait(self, seconds):
        time_end = self.get_clock().now() + Duration(seconds=seconds)
        while self.get_clock().now() < time_end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def teleport(self):
        msg = Bool()
        msg.data = False
        self.enable_pub.publish(msg)
        self.wait(0.5)

        cmd = [
              'gz', 'service',
              '-s', f'/world/{self.world}/set_pose',
              '--reqtype', 'gz.msgs.Pose',
              '--reptype', 'gz.msgs.Boolean',
              '--timeout', '1000',
              '--req', 'name: "omnibot", position: {x: 0, y: 0, z: 0}, orientation: {w: 1}',
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0 or 'data: true' not in result.stdout:
            self.get_logger().error(f'Teleport failed: {result.stderr} {result.stdout}')
            return False

        self.wait(1.0)
        self.min_scan = math.inf

        return True

    def goal_in_odom(self,start, rel_goal):

        sx , sy, syaw = start
        rx, ry = rel_goal

        gx = sx + rx*math.cos(syaw)- ry*math.sin(syaw)
        gy = sy + rx*math.sin(syaw)+ ry*math.cos(syaw)

        return (gx, gy)

    def run_episode(self, rel_goal):
        self.get_logger().info(f'timeout_s = {self.timeout_s}')
        if not self.teleport():
            return ("teleport_failed" , 0.0, 0.0)

        start = self.pose
        gx, gy = self.goal_in_odom(start, rel_goal)
        msg = Point()
        msg.x = gx
        msg.y = gy

        self.goal_pub.publish(msg)
        t0 = self.get_clock().now().nanoseconds / 1e9

        while True:
            rclpy.spin_once(self, timeout_sec=0.05)
            x,y,_ = self.pose
            dist = math.hypot(gx-x, gy-y)
            elapsed = self.get_clock().now().nanoseconds / 1e9 - t0

            if dist < SUCCESS_M:
                result = "success"
                break

            if self.min_scan < COLLISION_M:
                result = "collision"
                break

            if elapsed > self.timeout_s:
                result = "collision"
                break

        stop = Bool()
        stop.data = False
        self.enable_pub.publish(stop)
        return (result, elapsed, dist)

def main(args=None):
    rclpy.init(args=args)
    node = EvalRunner()

    fieldnames = ['method', 'snr_db', 'goal_id', 'run', 'result', 'time_s', 'final_dist_m']

    counts = {'success':0, 'collision':0, 'timeout':0, 'other':0}

    try:
        node.get_logger().info('Waiting for odom...')
        start = time.time()
        while node.pose is None and time.time() - start < 10.0:
            rclpy.spin_once(node, timeout_sec=0.1)
        if node.pose is None:
            node.get_logger().error('No odom after 10 s. Is the sim running?')
            return

        # ---- check 2: is policy_node listening? ----
        if node.goal_pub.get_subscription_count() == 0:
            node.get_logger().error('No one is listening on /goal. Is policy_node running?')
            return
        folder = os.path.dirname(node.csv_path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        with open(node.csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for goal_id, goal in enumerate(node.goals):
                for run in range(node.runs):
                    result, time_s, final_dist = node.run_episode(goal)
                print(repr(fieldnames)) 
                writer.writerow({
                    'method': node.method,
                    'snr_db': node.snr_db,
                    'goal_id': goal_id,
                    'run': run,
                    'result': result,
                    'time_s': round(time_s, 2),
                    'final_dist_m': round(final_dist, 3),
                })   
                f.flush()
                key = result if result in counts else 'other'
                counts[key] += 1

                node.get_logger().info(
                    f'goal {goal_id} {goal} run {run}: {result}'
                    f'in {time_s:.1f} s (final dist {final_dist:.2f} m)'
                )

        total = sum(counts.values())
        node.get_logger().info(f'===== {node.method} | {total} episodes =====')
        for name, n in counts.items():
            pct = 100.0 * n/ total if total else 0.0
            node.get_logger().info(f'{name:10s} {n:3d}  ({pct:.0f}%)')
        node.get_logger().info(f'saved to {os.path.abspath(node.csv_path)}')

    except KeyboardInterrupt:
        node.get_logger().info('Stopped early, partial results saved.')
    finally:
        stop = Bool()
        stop.data = False
        node.enable_pub.publish(stop)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()




    


    


    


         
        


    

        