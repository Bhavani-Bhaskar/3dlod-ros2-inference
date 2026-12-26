"""ROS 2 inference node for the Hugging Face KITTI PointPillars model.

This module is intentionally separate from the locally trained PointPillars
pipeline.  It loads ``torch-pointcloud/pointpillars.kitti.openpcdet``, keeps
only the pretrained Pedestrian class, applies rotated NMS, and publishes RViz
line markers in the incoming PointCloud2 frame.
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

import torch_pointcloud as tp
from torch_pointcloud.models.pointpillars import PointPillarsDetection
from torch_pointcloud.ops.box3d import nms3d


MODEL_NAME = "pointpillars.kitti.openpcdet"
POINT_CLOUD_RANGE = np.asarray(
    [0.0, -39.68, -3.0, 69.12, 39.68, 1.0], dtype=np.float32
)
VOXEL_SIZE = np.asarray([0.16, 0.16, 4.0], dtype=np.float32)
MAX_POINTS_PER_VOXEL = 32
MAX_VOXELS = 40000


def hard_voxelize_numpy(points: np.ndarray):
    """Create the hard-pillar tensors expected by the pretrained model.

    The published torch-pointcloud transform delegates this operation to the
    optional spconv package.  This NumPy implementation keeps the ROS runtime
    CPU-compatible and produces the same ``(z, y, x)`` voxel-index layout.
    """
    points = np.asarray(points, dtype=np.float32)
    finite = np.isfinite(points).all(axis=1)
    inside = (
        (points[:, :3] >= POINT_CLOUD_RANGE[:3])
        & (points[:, :3] < POINT_CLOUD_RANGE[3:])
    ).all(axis=1)
    points = points[finite & inside]
    if len(points) == 0:
        return (
            torch.empty((0, MAX_POINTS_PER_VOXEL, 4), dtype=torch.float32),
            torch.empty((0, 3), dtype=torch.int32),
            torch.empty((0,), dtype=torch.int32),
        )

    grid_size = np.rint(
        (POINT_CLOUD_RANGE[3:] - POINT_CLOUD_RANGE[:3]) / VOXEL_SIZE
    ).astype(np.int64)
    coordinates = np.floor(
        (points[:, :3] - POINT_CLOUD_RANGE[:3]) / VOXEL_SIZE
    ).astype(np.int64)
    keys = coordinates[:, 0] + grid_size[0] * (
        coordinates[:, 1] + grid_size[1] * coordinates[:, 2]
    )

    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    is_first = np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]
    starts = np.flatnonzero(is_first)
    voxel_count = min(len(starts), MAX_VOXELS)

    group = np.cumsum(is_first) - 1
    position = np.arange(len(order)) - starts[group]
    keep = (group < voxel_count) & (position < MAX_POINTS_PER_VOXEL)

    voxels = np.zeros(
        (voxel_count, MAX_POINTS_PER_VOXEL, 4), dtype=np.float32
    )
    voxels[group[keep], position[keep]] = points[order[keep]]

    counts = np.minimum(
        np.diff(np.r_[starts, len(order)])[:voxel_count],
        MAX_POINTS_PER_VOXEL,
    ).astype(np.int32)
    xyz_indices = coordinates[order[starts[:voxel_count]]]
    zyx_indices = xyz_indices[:, [2, 1, 0]].astype(np.int32)
    return tuple(
        torch.from_numpy(value) for value in (voxels, zyx_indices, counts)
    )


class HuggingFacePointPillarsNode(Node):
    """Run the pretrained KITTI pedestrian detector on a ROS PointCloud2."""

    def __init__(self):
        super().__init__("hf_pointpillars_node")
        self.declare_parameter("input_topic", "/point_cloud_raw")
        self.declare_parameter("output_topic", "/hf_pointpillars/detections")
        self.declare_parameter("score_threshold", 0.10)
        self.declare_parameter("nms_iou_threshold", 0.01)
        self.declare_parameter("max_detections", 100)
        self.declare_parameter("max_candidates", 4096)
        self.declare_parameter("device", "auto")
        self.declare_parameter("checkpoint", "")
        self.declare_parameter("intensity_divisor", 0.0)
        self.declare_parameter("log_every_n", 10)

        self.threshold = float(self.get_parameter("score_threshold").value)
        self.nms_threshold = float(
            self.get_parameter("nms_iou_threshold").value
        )
        self.max_detections = max(
            1, int(self.get_parameter("max_detections").value)
        )
        self.max_candidates = max(
            self.max_detections,
            int(self.get_parameter("max_candidates").value),
        )
        self.intensity_divisor = float(
            self.get_parameter("intensity_divisor").value
        )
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
        if checkpoint:
            checkpoint_path = os.path.expanduser(checkpoint)
            self.get_logger().info(f"Loading local fine-tuned PointPillars checkpoint {checkpoint_path} ...")
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if not isinstance(payload, dict) or "model_state" not in payload or "model_hparams" not in payload:
                raise RuntimeError(
                    "Local checkpoint must contain 'model_state' and 'model_hparams'. "
                    "Use hf_pointpillars_pedestrian_finetune.py to create it."
                )
            self.model = PointPillarsDetection(**payload["model_hparams"])
            self.model.load_state_dict(payload["model_state"], strict=True)
            classes = tuple(payload.get("classes", ("Pedestrian",)))
            self.model_info = {"weights": {"classes": classes}, "source_checkpoint": checkpoint_path}
        else:
            self.get_logger().info(f"Loading pretrained model {MODEL_NAME} ...")
            self.model, self.model_info = tp.create_model(
                MODEL_NAME, pretrained=True, return_info=True
            )
        self.model = self.model.to(self.device).eval()
        classes = tuple(self.model_info["weights"]["classes"])
        if "Pedestrian" not in classes:
            raise RuntimeError(f"Pretrained classes do not contain Pedestrian: {classes}")
        self.pedestrian_index = classes.index("Pedestrian")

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
            f"Ready on {self.device}; classes={classes}; "
            f"listening={input_topic}; publishing={output_topic}; "
            f"pedestrian_threshold={self.threshold:g}"
        )

    def on_cloud(self, msg: PointCloud2):
        started = time.perf_counter()
        try:
            points = self.cloud_to_xyzi(msg)
            if len(points) == 0:
                self.publish_boxes(msg, np.empty((0, 7)), np.empty((0,)))
                return

            points, divisor = self.normalize_intensity(points)
            if not self._reported_intensity_divisor:
                self.get_logger().info(
                    f"LiDAR intensity divisor={divisor:g} "
                    "(KITTI model expects approximately 0..1 reflectance)"
                )
                self._reported_intensity_divisor = True

            voxels, pos_voxel, voxel_num_points = hard_voxelize_numpy(points)
            if len(pos_voxel) == 0:
                self.publish_boxes(msg, np.empty((0, 7)), np.empty((0,)))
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
                candidate_mask = (
                    (detections["labels"] == self.pedestrian_index)
                    & (detections["scores"] >= self.threshold)
                    & torch.isfinite(detections["scores"])
                    & torch.isfinite(detections["boxes"]).all(dim=1)
                    & (detections["boxes"][:, 3:6] > 0).all(dim=1)
                )
                candidate_indices = candidate_mask.nonzero().flatten()

                if len(candidate_indices):
                    boxes = detections["boxes"][candidate_indices]
                    scores = detections["scores"][candidate_indices]
                    kept = nms3d(
                        boxes,
                        scores,
                        self.nms_threshold,
                        rotated=True,
                        max_keep=self.max_detections,
                        max_candidates=self.max_candidates,
                    )
                    boxes = boxes[kept].cpu().numpy()
                    scores = scores[kept].cpu().numpy()
                else:
                    boxes = np.empty((0, 7), dtype=np.float32)
                    scores = np.empty((0,), dtype=np.float32)

            self.publish_boxes(msg, boxes, scores)
            self.frame_count += 1
            if self.frame_count == 1 or self.frame_count % self.log_every_n == 0:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self.get_logger().info(
                    f"Frame={self.frame_count} input_points={len(points)} "
                    f"pillars={len(pos_voxel)} candidates={len(candidate_indices)} "
                    f"pedestrian_boxes={len(boxes)} latency={elapsed_ms:.1f}ms"
                )
        except Exception as error:
            self.get_logger().error(f"Pretrained PointPillars inference failed: {error}")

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
        raw = point_cloud2.read_points(
            msg, field_names=selected, skip_nans=True
        )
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

    def publish_boxes(self, msg: PointCloud2, boxes, scores):
        markers = MarkerArray()
        clear = Marker()
        clear.header = msg.header
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        for index, (box, score) in enumerate(zip(boxes, scores)):
            marker = Marker()
            marker.header = msg.header
            marker.ns = "hf_pointpillars_pedestrian_boxes"
            marker.id = index
            marker.type = Marker.LINE_LIST
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.06
            marker.color.r = 0.05
            marker.color.g = 1.0
            marker.color.b = 0.20
            marker.color.a = 1.0

            corners = self.box_corners(box)
            edges = (
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            )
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
            text_marker.ns = "hf_pointpillars_pedestrian_scores"
            text_marker.id = index
            text_marker.type = Marker.TEXT_VIEW_FACING
            text_marker.action = Marker.ADD
            text_marker.pose.position.x = float(box[0])
            text_marker.pose.position.y = float(box[1])
            text_marker.pose.position.z = float(box[2] + box[5] * 0.65)
            text_marker.pose.orientation.w = 1.0
            text_marker.scale.z = 0.45
            text_marker.color.r = 1.0
            text_marker.color.g = 1.0
            text_marker.color.b = 1.0
            text_marker.color.a = 1.0
            text_marker.text = f"Pedestrian {float(score):.2f}"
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
        node = HuggingFacePointPillarsNode()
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
