
import math
from collections import defaultdict

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import PointCloud2, Image, CameraInfo


class SensorValidator(Node):

    def __init__(self):
        super().__init__('sensor_validator')

        self.previous_stamp = {}
        self.counts = defaultdict(int)
        self.errors = defaultdict(int)

        self.create_subscription(
            PointCloud2,
            '/point_cloud_raw',
            self.check_cloud,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Image,
            '/zed2i/zed_node/depth/depth_registered',
            self.check_depth,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Image,
            '/zed2i/zed_node/left/image_rect_color',
            self.check_color,
            qos_profile_sensor_data
        )

        self.create_subscription(
            CameraInfo,
            '/zed2i/zed_node/left/camera_info',
            self.check_camera_info,
            qos_profile_sensor_data
        )

        self.create_timer(5.0, self.report)

    def error(self, topic, message):
        self.errors[topic] += 1

        # Limit repeated log messages.
        if self.errors[topic] <= 5:
            self.get_logger().error(
                f'{topic}: {message}'
            )

    def check_stamp(self, topic, header):
        stamp = (
            header.stamp.sec +
            header.stamp.nanosec * 1e-9
        )

        if not header.frame_id:
            self.error(topic, 'Empty frame_id')

        if not (0 <= header.stamp.nanosec < 1_000_000_000):
            self.error(topic, 'Invalid nanosecond value')

        previous = self.previous_stamp.get(topic)

        if previous is not None and stamp < previous:
            self.error(topic, 'Timestamp moved backwards')

        self.previous_stamp[topic] = stamp

    def check_cloud(self, msg):
        topic = 'lidar'
        self.counts[topic] += 1
        self.check_stamp(topic, msg.header)

        expected_row = msg.width * msg.point_step
        expected_data = msg.height * msg.row_step

        if msg.row_step < expected_row:
            self.error(
                topic,
                f'Row too short: {msg.row_step} '
                f'< {expected_row}'
            )

        if len(msg.data) != expected_data:
            self.error(
                topic,
                f'Buffer size: {len(msg.data)}, '
                f'expected {expected_data}'
            )

        if msg.width == 0 or msg.height == 0:
            self.error(topic, 'Empty point cloud')

        datatype_sizes = {
            1: 1, 2: 1,
            3: 2, 4: 2,
            5: 4, 6: 4, 7: 4,
            8: 8
        }

        for field in msg.fields:
            size = datatype_sizes.get(field.datatype)

            if size is None:
                self.error(
                    topic,
                    f'Unknown datatype: {field.name}'
                )
                continue

            field_end = (
                field.offset + size * field.count
            )

            if field_end > msg.point_step:
                self.error(
                    topic,
                    f'Field {field.name} exceeds point_step'
                )

        names = {field.name for field in msg.fields}

        if not {'x', 'y', 'z'}.issubset(names):
            self.error(topic, 'Missing XYZ fields')

        if self.counts[topic] == 1:
            self.get_logger().info(
                f'LiDAR: {msg.width} x {msg.height}, '
                f'point_step={msg.point_step}, '
                f'row_step={msg.row_step}, '
                f'buffer={len(msg.data)}, '
                f'fields={sorted(names)}'
            )

    def check_image(self, topic, msg, bytes_per_pixel):
        self.counts[topic] += 1
        self.check_stamp(topic, msg.header)

        minimum_step = msg.width * bytes_per_pixel
        expected_size = msg.step * msg.height

        if msg.width == 0 or msg.height == 0:
            self.error(topic, 'Empty image')

        if msg.step < minimum_step:
            self.error(topic, 'Image row too short')

        if len(msg.data) != expected_size:
            self.error(
                topic,
                f'Buffer={len(msg.data)}, '
                f'expected={expected_size}'
            )

        if self.counts[topic] == 1:
            self.get_logger().info(
                f'{topic}: {msg.width}x{msg.height}, '
                f'encoding={msg.encoding}, '
                f'step={msg.step}'
            )

    def check_depth(self, msg):
        if msg.encoding != '32FC1':
            self.error(
                'depth',
                f'Unexpected encoding: {msg.encoding}'
            )

        self.check_image('depth', msg, 4)

    def check_color(self, msg):
        if msg.encoding != 'bgra8':
            self.error(
                'color',
                f'Unexpected encoding: {msg.encoding}'
            )

        self.check_image('color', msg, 4)

    def check_camera_info(self, msg):
        topic = 'camera_info'
        self.counts[topic] += 1
        self.check_stamp(topic, msg.header)

        if msg.width == 0 or msg.height == 0:
            self.error(topic, 'Invalid dimensions')

        if not all(math.isfinite(v) for v in msg.k):
            self.error(topic, 'Non-finite camera matrix')

        if msg.k[0] <= 0 or msg.k[4] <= 0:
            self.error(topic, 'Invalid focal lengths')

        if len(msg.d) not in (0, 4, 5, 8, 12, 14):
            self.error(
                topic,
                'Unusual distortion coefficient count'
            )

        if self.counts[topic] == 1:
            self.get_logger().info(
                f'Camera: {msg.width}x{msg.height}, '
                f'fx={msg.k[0]:.3f}, '
                f'fy={msg.k[4]:.3f}, '
                f'cx={msg.k[2]:.3f}, '
                f'cy={msg.k[5]:.3f}'
            )

    def report(self):
        self.get_logger().info(
            f'Messages: {dict(self.counts)} | '
            f'Errors: {dict(self.errors)}'
        )


def main(args=None):
    rclpy.init(args=args)
    node = SensorValidator()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()