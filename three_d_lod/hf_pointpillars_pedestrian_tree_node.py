"""ROS 2 inference node for the fine-tuned Pedestrian/Trees PointPillars model.

This node loads the two-class checkpoint produced by
``hf_pointpillars_pedestrian_tree_finetune.py`` and publishes both classes.
Pedestrian and tree detections use independent score thresholds and are
suppressed independently so a high-scoring detection from one class cannot
remove a detection from the other class.
"""
from __future__ import annotations

import math
import os
import time

from geometry_msgs.msg import Point
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
import torch
from visualization_msgs.msg import Marker, MarkerArray

from torch_pointcloud.models.pointpillars import PointPillarsDetection
from torch_pointcloud.ops.box3d import nms3d

from three_d_lod.hf_pointpillars_node import (
    hard_voxelize_numpy,
)


CLASS_COLORS = {
    "Pedestrian": (0.05, 1.0, 0.20),
    "Trees": (1.0, 0.60, 0.05),
}


class PedestrianTreePointPillarsNode(Node):
    """Run the locally fine-tuned two-class model on PointCloud2 messages."""

    def __init__(self):
        super().__init__("hf_pointpillars_pedestrian_tree_node")
        self.declare_parameter("input_topic", "/point_cloud_raw")
        self.declare_parameter("output_topic", "/hf_pointpillars/pedestrian_tree_detections")
        self.declare_parameter("checkpoint", "")
        self.declare_parameter("pedestrian_threshold", 0.30)
        self.declare_parameter("tree_threshold", 0.30)
        self.declare_parameter("nms_iou_threshold", 0.01)
        self.declare_parameter("max_detections", 100)
        self.declare_parameter("max_candidates", 4096)
        self.declare_parameter("device", "auto")
        self.declare_parameter("intensity_divisor", 255.0)
        self.declare_parameter("log_every_n", 10)

        self.pedestrian_threshold = float(self.get_parameter("pedestrian_threshold").value)
        self.tree_threshold = float(self.get_parameter("tree_threshold").value)
        if not 0.0 <= self.pedestrian_threshold <= 1.0:
            raise ValueError("pedestrian_threshold must be between 0 and 1")
        if not 0.0 <= self.tree_threshold <= 1.0:
            raise ValueError("tree_threshold must be between 0 and 1")

        self.nms_threshold = float(self.get_parameter("nms_iou_threshold").value)
        self.max_detections = max(1, int(self.get_parameter("max_detections").value))
        self.max_candidates = max(
            self.max_detections, int(self.get_parameter("max_candidates").value)
        )
        self.intensity_divisor = float(self.get_parameter("intensity_divisor").value)
        self.log_every_n = max(1, int(self.get_parameter("log_every_n").value))
        self.frame_count = 0
        self._reported_intensity_divisor = False

        requested_device = str(self.get_parameter("device").value).lower()
        if requested_device == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device=cuda was requested, but CUDA is unavailable")
        self.device = torch.device(requested_device)

        checkpoint = str(self.get_parameter("checkpoint").value).strip()
        if not checkpoint:
            raise RuntimeError(
                "A two-class checkpoint is required. Pass checkpoint:=/path/to/best.pt.zip"
            )
        checkpoint_path = os.path.expanduser(checkpoint)
        self.get_logger().info(
            f"Loading Pedestrian/Trees checkpoint {checkpoint_path} ..."
        )
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if (
            not isinstance(payload, dict)
            or "model_state" not in payload
            or "model_hparams" not in payload
        ):
            raise RuntimeError(
                "Checkpoint must contain 'model_state' and 'model_hparams'. "
                "Use the two-class pedestrian/tree training script."
            )

        self.model = PointPillarsDetection(**payload["model_hparams"])
        self.model.load_state_dict(payload["model_state"], strict=True)
        self.model = self.model.to(self.device).eval()
        self.classes = tuple(str(value) for value in payload.get("classes", ()))
        required = {"Pedestrian", "Trees"}
        if not required.issubset(self.classes):
            raise RuntimeError(
                f"This node requires classes Pedestrian and Trees; checkpoint has {self.classes}"
            )
        self.class_indices = {name: self.classes.index(name) for name in required}

        output_topic = str(self.get_parameter("output_topic").value)
        input_topic = str(self.get_parameter("input_topic").value)
        self.publisher = self.create_publisher(MarkerArray, output_topic, 10)
        cloud_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.subscription = self.create_subscription(
            PointCloud2, input_topic, self.on_cloud, cloud_qos
        )
        self.get_logger().info(
            f"Ready on {self.device}; classes={self.classes}; "
            f"listening={input_topic}; publishing={output_topic}; "
            f"pedestrian_threshold={self.pedestrian_threshold:g}; "
            f"tree_threshold={self.tree_threshold:g}"
        )

    def on_cloud(self, msg: PointCloud2):
        started = time.perf_counter()
        try:
            points = self.cloud_to_xyzi(msg)
            if len(points) == 0:
                self.publish_boxes(
                    msg,
                    np.empty((0, 7), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0,), dtype=np.int64),
                )
                return

            points, divisor = self.normalize_intensity(points)
            if not self._reported_intensity_divisor:
                self.get_logger().info(
                    f"LiDAR intensity divisor={divisor:g} "
                    "(the training run used approximately 0..1 reflectance)"
                )
                self._reported_intensity_divisor = True

            voxels, pos_voxel, voxel_num_points = hard_voxelize_numpy(points)
            if len(pos_voxel) == 0:
                self.publish_boxes(
                    msg,
                    np.empty((0, 7), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0,), dtype=np.int64),
                )
                return

            voxels = voxels.to(self.device)
            pos_voxel = pos_voxel.to(self.device)
            voxel_num_points = voxel_num_points.to(self.device)
            batch = torch.zeros(
                len(pos_voxel), dtype=torch.long, device=self.device
            )

            with torch.inference_mode():
                raw = self.model(voxels, pos_voxel, voxel_num_points, batch)
                detections = self.model.decode(raw)
                boxes = detections["boxes"]
                scores = detections["scores"]
                labels = detections.get("labels", detections.get("label"))
                if labels is None:
                    raise RuntimeError(
                        f"Model decode did not return class IDs; keys={list(detections)}"
                    )
                if scores.ndim == 2:
                    scores, labels = scores.max(dim=1)
                labels = labels.reshape(-1).long()
                scores = scores.reshape(-1)

                valid = (
                    torch.isfinite(scores)
                    & torch.isfinite(boxes).all(dim=1)
                    & (boxes[:, 3:6] > 0).all(dim=1)
                )
                selected_boxes = []
                selected_scores = []
                selected_labels = []
                candidate_counts = {}
                for class_name in ("Pedestrian", "Trees"):
                    class_index = self.class_indices[class_name]
                    threshold = (
                        self.pedestrian_threshold
                        if class_name == "Pedestrian"
                        else self.tree_threshold
                    )
                    mask = valid & (labels == class_index) & (scores >= threshold)
                    candidate_indices = mask.nonzero().flatten()
                    candidate_counts[class_name] = int(len(candidate_indices))
                    if not len(candidate_indices):
                        continue

                    class_boxes = boxes[candidate_indices]
                    class_scores = scores[candidate_indices]
                    kept = nms3d(
                        class_boxes,
                        class_scores,
                        self.nms_threshold,
                        rotated=True,
                        max_keep=self.max_detections,
                        max_candidates=self.max_candidates,
                    )
                    selected_boxes.append(class_boxes[kept])
                    selected_scores.append(class_scores[kept])
                    selected_labels.append(
                        torch.full(
                            (len(kept),), class_index, dtype=torch.long, device=self.device
                        )
                    )

                if selected_boxes:
                    boxes = torch.cat(selected_boxes)
                    scores = torch.cat(selected_scores)
                    labels = torch.cat(selected_labels)
                    if len(scores) > self.max_detections:
                        order = torch.argsort(scores, descending=True)[: self.max_detections]
                        boxes, scores, labels = boxes[order], scores[order], labels[order]
                    boxes = boxes.cpu().numpy()
                    scores = scores.cpu().numpy()
                    labels = labels.cpu().numpy()
                else:
                    boxes = np.empty((0, 7), dtype=np.float32)
                    scores = np.empty((0,), dtype=np.float32)
                    labels = np.empty((0,), dtype=np.int64)

            self.publish_boxes(msg, boxes, scores, labels)
            self.frame_count += 1
            if self.frame_count == 1 or self.frame_count % self.log_every_n == 0:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                final_counts = {
                    name: int(np.sum(labels == index))
                    for name, index in self.class_indices.items()
                }
                self.get_logger().info(
                    f"Frame={self.frame_count} input_points={len(points)} "
                    f"pillars={len(pos_voxel)} candidates={candidate_counts} "
                    f"detections={final_counts} latency={elapsed_ms:.1f}ms"
                )
        except Exception as error:
            self.get_logger().error(f"Pedestrian/tree PointPillars inference failed: {error}")

    def normalize_intensity(self, points: np.ndarray):
        points = points.copy()
        divisor = self.intensity_divisor
        if divisor <= 0.0:
            positive = points[:, 3][np.isfinite(points[:, 3])]
            percentile = float(np.percentile(positive, 99.0)) if len(positive) else 1.0
            divisor = 255.0 if percentile > 1.5 else 1.0
        points[:, 3] = np.clip(points[:, 3] / divisor, 0.0, 1.0)
        return points, divisor

    @staticmethod
    def cloud_to_xyzi(msg: PointCloud2):
        field_names = {field.name for field in msg.fields}
        missing = {"x", "y", "z"} - field_names
        if missing:
            raise ValueError(f"Point cloud missing fields: {sorted(missing)}")

        selected = ["x", "y", "z"]
        if "intensity" in field_names:
            selected.append("intensity")
        raw = point_cloud2.read_points(msg, field_names=selected, skip_nans=True)
        if isinstance(raw, np.ndarray) and raw.dtype.names:
            points = np.column_stack([raw[name] for name in selected]).astype(
                np.float32, copy=False
            )
        else:
            points = np.asarray(list(raw), dtype=np.float32).reshape(
                -1, len(selected)
            )
        if len(selected) == 3:
            points = np.column_stack(
                [points, np.zeros((len(points),), dtype=np.float32)]
            )
        return points

    def publish_boxes(self, msg: PointCloud2, boxes, scores, labels):
        markers = MarkerArray()
        clear = Marker()
        clear.header = msg.header
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        edges = (
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        )
        for index, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            class_name = self.classes[int(label)]
            color = CLASS_COLORS.get(class_name, (1.0, 1.0, 1.0))
            corners = self.box_corners(box)

            marker = Marker()
            marker.header = msg.header
            marker.ns = "hf_pointpillars_pedestrian_tree_boxes"
            marker.id = index * 2
            marker.type = Marker.LINE_LIST
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.06
            marker.color.r, marker.color.g, marker.color.b = color
            marker.color.a = 1.0
            for first, second in edges:
                for corner_index in (first, second):
                    point = Point()
                    point.x, point.y, point.z = map(
                        float, corners[corner_index]
                    )
                    marker.points.append(point)
            markers.markers.append(marker)

            text_marker = Marker()
            text_marker.header = msg.header
            text_marker.ns = "hf_pointpillars_pedestrian_tree_labels"
            text_marker.id = index * 2 + 1
            text_marker.type = Marker.TEXT_VIEW_FACING
            text_marker.action = Marker.ADD
            text_marker.pose.position.x = float(box[0])
            text_marker.pose.position.y = float(box[1])
            text_marker.pose.position.z = float(box[2] + box[5] * 0.65)
            text_marker.pose.orientation.w = 1.0
            text_marker.scale.z = 0.45
            text_marker.color.r = text_marker.color.g = text_marker.color.b = 1.0
            text_marker.color.a = 1.0
            text_marker.text = f"{class_name} {float(score):.2f}"
            markers.markers.append(text_marker)

        self.publisher.publish(markers)

    @staticmethod
    def box_corners(box):
        x, y, z, dx, dy, dz, yaw = map(float, box)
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
        cosine, sine = math.cos(yaw), math.sin(yaw)
        rotation = np.asarray(
            [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        return offsets @ rotation.T + np.asarray([x, y, z], dtype=np.float32)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PedestrianTreePointPillarsNode()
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
