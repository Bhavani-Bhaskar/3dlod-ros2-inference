
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2


class LidSub(Node):

    def __init__(self):
        super().__init__('lidar_sub')

        self.cloud_data = self.create_subscription(
            PointCloud2,
            '/point_cloud_raw',
            self.callback_fun,
            10
        )

    def callback_fun(self, msg):
        self.get_logger().info(
            f'Cloud data received: {len(msg.data)} bytes'
        )


def main(args=None):
    rclpy.init(args=args)

    subscription_node = LidSub()

    try:
        rclpy.spin(subscription_node)
    except KeyboardInterrupt:
        pass
    finally:
        subscription_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()