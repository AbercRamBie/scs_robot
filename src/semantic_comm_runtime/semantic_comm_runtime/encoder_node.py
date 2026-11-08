import os

import numpy as np
import rclpy
import torch
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray

from semantic_comm_core.encoder import SemanticEncoder

DEFAULT_CKPT = os.path.join(os.getcwd(), 'artifacts', 'checkpoints', 'encoder_snr10.pth')


def scan_to_grid(ranges, angle_min, angle_increment, range_max, grid_size=64):
    """LaserScan -> occupancy grid in the SAME convention as the training data
    (semantic_comm_core/occupancy.py):
        1 = wall / unknown, 0 = free
        robot at the centre, forward (+x) = up (row 0), left (+y) = column 0.
    Free space is ray-cast from the robot to each hit; misses (inf) are free
    out to range_max (= grid edge).
    """
    grid = np.ones((grid_size, grid_size), dtype=np.float32)
    c = grid_size // 2
    res = range_max / c                                   # metres per cell
    r = np.nan_to_num(np.asarray(ranges, dtype=np.float32), nan=range_max,
                      posinf=range_max, neginf=range_max)
    r = np.clip(r, 0.0, range_max)
    a = angle_min + angle_increment * np.arange(len(r))
    steps = np.arange(0.0, range_max, res * 0.5)          # half-cell steps
    for ri, ai in zip(r, a):
        d = steps[steps < ri]
        rows = np.round(c - d * np.cos(ai) / res).astype(int)
        cols = np.round(c - d * np.sin(ai) / res).astype(int)
        ok = (rows >= 0) & (rows < grid_size) & (cols >= 0) & (cols < grid_size)
        grid[rows[ok], cols[ok]] = 0.0
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1.0  # border = wall, as in training
    return grid


class EncoderNode(Node):

    def __init__(self):
        super().__init__('encoder_node')
        self.declare_parameter('encoder_checkpoint', DEFAULT_CKPT)
        self.declare_parameter('bottleneck_dim', 2)
        self.declare_parameter('grid_size', 64)

        checkpoint_path = self.get_parameter('encoder_checkpoint').value or DEFAULT_CKPT
        bottleneck_dim = int(self.get_parameter('bottleneck_dim').value)
        self.grid_size = int(self.get_parameter('grid_size').value)

        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f'Encoder checkpoint not found: {checkpoint_path}. '
                'Train first: ros2 run semantic_comm_core train_semcomm --snr-values 10')

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.encoder = SemanticEncoder(bottleneck_dim=bottleneck_dim).to(self.device)
        self.encoder.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
        self.encoder.eval()
        self.get_logger().info(f'Encoder loaded from {checkpoint_path} on {self.device}')
        self.sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.pub = self.create_publisher(Float32MultiArray, '/semantic/compressed', 10)

    def scan_callback(self, msg):
        grid = scan_to_grid(msg.ranges, msg.angle_min, msg.angle_increment,
                            msg.range_max, self.grid_size)
        tensor = torch.from_numpy(grid)[None, None].to(self.device)
        with torch.no_grad():
            mu, _ = self.encoder(tensor)   # deterministic at inference: send the mean
        out = Float32MultiArray()
        out.data = mu.cpu().numpy().flatten().tolist()
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = EncoderNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
