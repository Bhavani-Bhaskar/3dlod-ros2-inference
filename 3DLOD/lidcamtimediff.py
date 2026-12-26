from rclpy import Node
from sensor_msgs.msg import PointCloud2, Image


class Lidcamtime(Node):
    def __init__(self):
        super.__init__('lidcamtime')
        self.cloud_data=self.create_subscription(PointCloud2,'/point_cloud_raw',self.callback_fun,10)
        self.cam_data=self.create_subscription(Image, '/zed2i/zed_node/camera_info', self.callback_fun,10)

    def callback_fun(self):
        pass

    def timediff(self):
        self.diff=self.cloud_data.header.stamp.sec-self.cam_data.header.stamp.sec
        print(self.diff)



