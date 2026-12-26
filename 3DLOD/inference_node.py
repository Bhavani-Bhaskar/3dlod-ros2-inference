"""ROS 2 PointCloud2 inference node for the local PointPillars prototype."""
from __future__ import annotations

import math
import time

from geometry_msgs.msg import Point
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from visualization_msgs.msg import Marker, MarkerArray

from .model_adapter import load_predictor


class LidarDetectionNode(Node):
    def __init__(self):
        super().__init__("lidar_detection_node")

        self.declare_parameter("checkpoint", "")
        self.declare_parameter("input_topic", "/point_cloud_raw")
        self.declare_parameter("output_topic", "/pointpillars/detections")
        # Raw scores are about 0.001-0.004 on this MCAP; 0.5 hides all boxes.
        self.declare_parameter("score_threshold", 0.002)
        self.declare_parameter("log_every_n", 10)

        checkpoint = str(self.get_parameter("checkpoint").value)
        if not checkpoint:
            raise RuntimeError("Set the required 'checkpoint' parameter to best.pt")

        self.threshold = float(self.get_parameter("score_threshold").value)
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("score_threshold must be between 0 and 1")
        self.log_every_n = max(1, int(self.get_parameter("log_every_n").value))
        self.frame_count = 0

        self.predictor = load_predictor(checkpoint)
        output_topic = str(self.get_parameter("output_topic").value)
        input_topic = str(self.get_parameter("input_topic").value)
        self.publisher = self.create_publisher(MarkerArray, output_topic, 10)
        self.subscriber = self.create_subscription(
            PointCloud2, input_topic, self.on_cloud, qos_profile_sensor_data
        )

        self.get_logger().info(
            f"Loaded {self.predictor.checkpoint_path} "
            f"(epoch={self.predictor.checkpoint_epoch}, classes={self.predictor.classes})"
        )
        self.get_logger().info(
            f"Listening on {input_topic}; publishing boxes on {output_topic}; "
            f"score_threshold={self.threshold:g}"
        )

    def on_cloud(self, msg):
        started = time.perf_counter()
        try:
            points = self.cloud_to_xyzi(msg)
            boxes, scores = self.predictor(points)
            boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 7)
            scores = np.asarray(scores, dtype=np.float32).reshape(-1)
            if len(boxes) != len(scores):
                raise ValueError("Box and score counts differ")

            valid = (
                (scores >= self.threshold)
                & np.isfinite(boxes).all(axis=1)
                & np.isfinite(scores)
                & (boxes[:, 3:6] > 0).all(axis=1)
            )
            self.publish_boxes(msg, boxes[valid], scores[valid])

            self.frame_count += 1
            if self.frame_count == 1 or self.frame_count % self.log_every_n == 0:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                maximum = float(scores.max()) if len(scores) else 0.0
                self.get_logger().info(
                    f"Frame={self.frame_count} points={len(points)} "
                    f"boxes={int(valid.sum())} max_score={maximum:.6f} "
                    f"latency={elapsed_ms:.1f}ms"
                )
        except Exception as error:  # Keep later bag frames alive after a malformed cloud.
            self.get_logger().error(f"Point cloud inference failed: {error}")

    @staticmethod
    def cloud_to_xyzi(msg):
        field_names = {field.name for field in msg.fields}
        missing = {"x", "y", "z"} - field_names
        if missing:
            raise ValueError(f"Point cloud missing required fields: {sorted(missing)}")

        selected = ["x", "y", "z"]
        if "intensity" in field_names:
            selected.append("intensity")
        raw = point_cloud2.read_points(msg, field_names=selected, skip_nans=True)

        # Jazzy returns a structured array; the fallback supports older ROS 2.
        if isinstance(raw, np.ndarray) and raw.dtype.names:
            points = np.column_stack([raw[name] for name in selected]).astype(
                np.float32, copy=False
            )
        else:
            points = np.asarray(list(raw), dtype=np.float32).reshape(-1, len(selected))

        if len(selected) == 3:
            points = np.column_stack(
                [points, np.zeros((len(points),), dtype=np.float32)]
            )
        return points

    def publish_boxes(self, msg, boxes, scores):
        markers = MarkerArray()
        clear = Marker()
        clear.header = msg.header
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        for index, (box, _score) in enumerate(zip(boxes, scores)):
            marker = Marker()
            marker.header = msg.header
            marker.ns = "pointpillars_pedestrian_boxes"
            marker.id = index
            marker.type = Marker.LINE_LIST
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.05
            marker.color.r = 0.0
            marker.color.g = 1.0
            marker.color.b = 0.15
            marker.color.a = 1.0

            corners = self.box_corners(box)
            edges = (
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            )
            for first, second in edges:
                for point_index in (first, second):
                    point = Point()
                    point.x, point.y, point.z = map(float, corners[point_index])
                    marker.points.append(point)
            markers.markers.append(marker)

        self.publisher.publish(markers)

    @staticmethod
    def box_corners(box):
        x, y, z, dx, dy, dz, yaw = box
        offsets = np.asarray(
            [
                [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
                [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
            ],
            dtype=np.float32,
        )
        offsets *= np.asarray([dx, dy, dz], dtype=np.float32)
        cosine, sine = math.cos(float(yaw)), math.sin(float(yaw))
        rotation = np.asarray(
            [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        return offsets @ rotation.T + np.asarray([x, y, z], dtype=np.float32)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = LidarDetectionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
