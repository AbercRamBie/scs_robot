"""
policy_node: drives the robot to a goal using a chosen policy.

    /scan  +  /omnibot_controller/odom   ->   obs (38 values)   ->   policy   ->   /cmd_vel

Methods:
    rule      -> hand-written expert (baseline)
    semantic  -> (later) encoder -> channel -> decoder
    rl        -> (later) PPO policy

Goal can be set at start (-p goal_x / goal_y) or changed live:
    ros2 topic pub --once /goal geometry_msgs/msg/Point "{x: 3.0, y: 1.0}"
Stop / start driving:
    ros2 topic pub --once /policy/enable std_msgs/msg/Bool "{data: false}"
"""

import math
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, Point
from std_msgs.msg import Bool
from semantic_comm_core.obs import scan_to_obs
from semantic_comm_core.expert import Expert                 # CHANGED
from semantic_comm_core.actions import action_to_velocity

class PolicyNode(Node):

    def __init__(self):
        super().__init__('policy_node')

        # ---- parameters ----
        self.declare_parameter('method', 'rule')
        self.declare_parameter('goal_x', 3.0)
        self.declare_parameter('goal_y', 0.0)
        self.declare_parameter('odom_topic', '/omnibot_controller/odom')

        self.method = self.get_parameter('method').value
        self.goal = (float(self.get_parameter('goal_x').value),
                     float(self.get_parameter('goal_y').value))
        odom_topic = self.get_parameter('odom_topic').value

        # ---- state ----
        self.pose = None      # (x, y, yaw), filled by on_odom
        self.active = True    # drive straight away using the goal parameters
        self.expert = Expert()                                # NEW: expert with memory

        # ---- ROS interfaces ----
        self.create_subscription(Odometry, odom_topic, self.on_odom, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, 10)
        self.create_subscription(Point, '/goal', self.on_goal, 10)
        self.create_subscription(Bool, '/policy/enable', self.on_enable, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.get_logger().info(
            f'policy_node ready | method={self.method} | goal={self.goal} | odom={odom_topic}')

    # ------------------------------------------------------------------
    def on_odom(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y ** 2 + q.z ** 2))
        self.pose = (x, y, yaw)

    def on_goal(self, msg):
        self.goal = (msg.x, msg.y)
        self.active = True
        self.expert.reset()                                   # NEW: forget old avoid state
        self.get_logger().info(f'New goal: {self.goal}')

    def on_enable(self, msg):
        self.active = msg.data
        if not self.active:
            self.cmd_pub.publish(Twist())   # all zeros = stop
            self.expert.reset()                               # NEW
        self.get_logger().info(f'Policy enabled: {self.active}')

    # ------------------------------------------------------------------
    def on_scan(self, msg):
        if not self.active:
            return
        if self.pose is None:
            self.get_logger().warn('Waiting for odom...', throttle_duration_sec=2.0)
            return

        x, y, yaw = self.pose
        obs = scan_to_obs(msg.ranges, msg.angle_min, msg.angle_increment,
                          (x, y), yaw, self.goal)

        # ---- choose action ----
        if self.method == 'rule':
            action = self.expert.act(obs)                     # CHANGED
        else:
            self.get_logger().error(f'Unknown method: {self.method}', throttle_duration_sec=2.0)
            return

        # ---- publish ----
        linear, angular = action_to_velocity(action)
        cmd = Twist()
        cmd.linear.x = float(linear)
        cmd.angular.z = float(angular)
        self.cmd_pub.publish(cmd)

        dist_m = math.hypot(self.goal[0] - x, self.goal[1] - y)
        self.get_logger().info(
            f'pose=({x:.2f},{y:.2f},{math.degrees(yaw):.0f}deg) '
            f'dist={dist_m:.2f}m goal_angle={obs[-1] * 180:.0f}deg '
            f'front_min={obs[16:21].min() * 3.5:.2f}m action={action}',
            throttle_duration_sec=0.5)

def main(args=None):
    rclpy.init(args=args)
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():                                        # CHANGED: safe shutdown
            node.cmd_pub.publish(Twist())   # stop the robot on exit
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()