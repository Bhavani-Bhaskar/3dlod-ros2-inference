#!/usr/bin/env python3
"""Export each ROS 2 MCAP segment as an independent SUSTechPOINTS scene.

Run using the system ROS 2 Python interpreter (not the SUSTechPOINTS Conda env).
Each segment is read independently; no frames or timestamps cross segment boundaries.
LiDAR is primary: every valid point cloud is exported; nearest camera image is
optional and may be reused by more than one LiDAR scan.
"""
import argparse
import bisect
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from sensor_msgs_py import point_cloud2

IMAGE = '/zed2i/zed_node/left/image_rect_color'
INFO = '/zed2i/zed_node/left/camera_info'
CLOUD = '/point_cloud_raw'
TF_STATIC = '/tf_static'
TF = '/tf'


def stamp_ns(msg, bag_timestamp):
    stamp = msg.header.stamp
    value = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    return value if value else int(bag_timestamp)


def read_mcap(path):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='mcap'),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr',
                                            output_serialization_format='cdr'))
    wanted = {IMAGE, INFO, CLOUD, TF_STATIC, TF}
    types = {entry.name: get_message(entry.type)
             for entry in reader.get_all_topics_and_types() if entry.name in wanted}
    if CLOUD not in types:
        raise ValueError(f'No {CLOUD} topic in {path}')
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(types)))
    while reader.has_next():
        topic, raw, timestamp = reader.read_next()
        yield topic, deserialize_message(raw, types[topic]), timestamp


def image_to_bgr(msg):
    encoding = msg.encoding.lower()
    if encoding not in {'bgra8', 'rgba8', 'bgr8', 'rgb8', 'mono8'}:
        raise ValueError(f'Unsupported image encoding: {msg.encoding}')
    channels = 4 if encoding in {'bgra8', 'rgba8'} else (1 if encoding == 'mono8' else 3)
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    arr = arr[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
    if encoding == 'bgra8':
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if encoding == 'rgba8':
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if encoding == 'rgb8':
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if encoding == 'mono8':
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return arr.copy()


def save_pcd(msg, path):
    names = {field.name for field in msg.fields}
    if not {'x', 'y', 'z'} <= names:
        raise ValueError('PointCloud2 does not contain x, y and z fields')
    fields = ['x', 'y', 'z'] + (['intensity'] if 'intensity' in names else [])
    raw = point_cloud2.read_points(msg, field_names=fields, skip_nans=True)
    # Works with both ROS versions returning structured arrays or iterators.
    if isinstance(raw, np.ndarray) and raw.dtype.names:
        points = np.column_stack([raw[name].reshape(-1) for name in fields]).astype('<f4')
    else:
        points = np.asarray(list(raw), dtype='<f4').reshape(-1, len(fields))
    if not len(points):
        raise ValueError('Point cloud contains no finite XYZ points')
    header = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n'
              f'FIELDS {" ".join(fields)}\n'
              f'SIZE {" ".join(["4"] * len(fields))}\n'
              f'TYPE {" ".join(["F"] * len(fields))}\n'
              f'COUNT {" ".join(["1"] * len(fields))}\n'
              f'WIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n'
              f'POINTS {len(points)}\nDATA binary\n')
    with path.open('wb') as file:
        file.write(header.encode('ascii'))
        file.write(points.tobytes(order='C'))
    return len(points), fields


def tf_record(transform, is_static):
    p = transform.transform.translation
    q = transform.transform.rotation
    return {'parent': transform.header.frame_id.lstrip('/'),
            'child': transform.child_frame_id.lstrip('/'),
            'stamp_ns': stamp_ns(transform, 0),
            'translation_xyz': [p.x, p.y, p.z],
            'quaternion_xyzw': [q.x, q.y, q.z, q.w],
            'static': is_static}


def camera_info_record(msg):
    return {'frame_id': msg.header.frame_id.lstrip('/'),
            'stamp_ns': stamp_ns(msg, 0), 'width': msg.width, 'height': msg.height,
            'distortion_model': msg.distortion_model,
            'K': list(msg.k), 'D': list(msg.d),
            'R': list(msg.r), 'P': list(msg.p)}


def nearest_image(images, stamps, cloud_stamp, tolerance_ns):
    index = bisect.bisect_left(stamps, cloud_stamp)
    candidates = [i for i in (index - 1, index) if 0 <= i < len(images)]
    if not candidates:
        return None
    best = min(candidates, key=lambda i: abs(stamps[i] - cloud_stamp))
    return images[best] if abs(stamps[best] - cloud_stamp) <= tolerance_ns else None


def export_segment(index, filename, args):
    scene = args.output / f'{args.scene_prefix}_{index:02d}'
    if scene.exists() and any(scene.iterdir()) and not args.overwrite:
        raise FileExistsError(f'{scene} exists and is not empty. Use --overwrite to replace it.')
    for subdir in ('pcd', 'image/front', 'label', 'calib/camera', 'metadata'):
        (scene / subdir).mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        # Remove stale outputs for this scene, but never touch other scenes.
        for pattern, folder in [('*.pcd', 'pcd'), ('*.jpg', 'image/front'),
                                ('*.json', 'label'), ('*.json', 'metadata'),
                                ('*.json', 'calib/camera')]:
            for old in (scene / folder).glob(pattern):
                old.unlink()
    images, clouds, infos, static_tf, dynamic_tf = [], [], [], [], []
    counts = {'lidar_messages': 0, 'image_messages': 0, 'camera_info_messages': 0}
    for topic, msg, bag_t in read_mcap(args.bag_dir / filename):
        if topic == CLOUD:
            counts['lidar_messages'] += 1
            clouds.append((stamp_ns(msg, bag_t), msg))
        elif topic == IMAGE:
            counts['image_messages'] += 1
            images.append((stamp_ns(msg, bag_t), msg))
        elif topic == INFO:
            counts['camera_info_messages'] += 1
            infos.append(camera_info_record(msg))
        elif topic in (TF_STATIC, TF):
            target = static_tf if topic == TF_STATIC else dynamic_tf
            target.extend(tf_record(t, topic == TF_STATIC) for t in msg.transforms)
    images.sort(key=lambda x: x[0])
    image_stamps = [ts for ts, _ in images]
    clouds.sort(key=lambda x: x[0])
    tolerance_ns = round(args.max_delta_ms * 1e6)
    frames, matched, unmatched, invalid = [], 0, 0, 0
    for ts, cloud in clouds:
        stem = f'{len(frames):06d}'
        try:
            points, fields = save_pcd(cloud, scene / 'pcd' / f'{stem}.pcd')
        except ValueError as error:
            invalid += 1
            print(f'  Skipping invalid cloud: {error}')
            continue
        selected = nearest_image(images, image_stamps, ts, tolerance_ns)
        image_stamp = None
        if selected is not None:
            image_stamp, image_msg = selected
            try:
                image = image_to_bgr(image_msg)
                if not cv2.imwrite(str(scene / 'image/front' / f'{stem}.jpg'), image):
                    raise OSError('cv2.imwrite failed')
                matched += 1
            except (ValueError, OSError) as error:
                print(f'  Image failed for {stem}: {error}')
                image_stamp = None
        if image_stamp is None:
            unmatched += 1
        # These empty labels are editable placeholders, not ground truth.
        (scene / 'label' / f'{stem}.json').write_text('[]\n')
        frames.append({'frame': stem, 'lidar_stamp_ns': ts,
                       'lidar_frame': cloud.header.frame_id.lstrip('/'),
                       'image_stamp_ns': image_stamp,
                       'image_delta_ms': ((image_stamp - ts) / 1e6 if image_stamp is not None else None),
                       'camera_image_available': image_stamp is not None,
                       'points': points, 'pcd_fields': fields})
    (scene / 'metadata' / 'frames.json').write_text(json.dumps(frames, indent=2))
    (scene / 'metadata' / 'camera_info.json').write_text(json.dumps(infos, indent=2))
    (scene / 'metadata' / 'tf_static.json').write_text(json.dumps(static_tf, indent=2))
    (scene / 'metadata' / 'tf_dynamic.json').write_text(json.dumps(dynamic_tf, indent=2))
    summary = {'segment_index': index, 'mcap_file': filename,
               **counts, 'exported_pcd': len(frames), 'matched_images': matched,
               'unmatched_lidar': unmatched, 'invalid_clouds': invalid,
               'max_delta_ms': args.max_delta_ms,
               'note': 'Calibration source data saved only. Verify LiDAR-camera extrinsics before creating front.json.'}
    (scene / 'metadata' / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'Segment {index:02d}: {len(frames)} PCDs, {matched} matched images, '
          f'{unmatched} without images, {invalid} invalid clouds -> {scene}')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bag-dir', required=True, type=Path,
                        help='Directory containing metadata.yaml and MCAP files')
    parser.add_argument('--output', required=True, type=Path,
                        help='SUSTechPOINTS scene root (usually repository/data)')
    parser.add_argument('--segments', nargs='+', type=int,
                        help='Optional subset, e.g. --segments 0 1 2; default: all segments')
    parser.add_argument('--scene-prefix', default='segment')
    parser.add_argument('--max-delta-ms', type=float, default=80,
                        help='Maximum absolute camera/LiDAR header timestamp difference')
    parser.add_argument('--overwrite', action='store_true',
                        help='Replace generated files in selected existing scenes')
    args = parser.parse_args()
    if args.max_delta_ms < 0:
        parser.error('--max-delta-ms must be nonnegative')
    metadata_path = args.bag_dir / 'metadata.yaml'
    if not metadata_path.is_file():
        parser.error(f'Not found: {metadata_path}')
    metadata = yaml.safe_load(metadata_path.read_text())['rosbag2_bagfile_information']
    if metadata['storage_identifier'] != 'mcap':
        parser.error('This script requires an MCAP bag')
    filenames = metadata['relative_file_paths']
    selected = args.segments if args.segments is not None else list(range(len(filenames)))
    if len(selected) != len(set(selected)):
        parser.error('Duplicate segment indices are not allowed')
    for i in selected:
        if not 0 <= i < len(filenames):
            parser.error(f'Segment {i} is outside 0..{len(filenames)-1}')
        if not (args.bag_dir / filenames[i]).is_file():
            parser.error(f'Missing segment: {args.bag_dir / filenames[i]}')
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for i in selected:
        print(f'Processing MCAP segment {i:02d}: {filenames[i]}')
        summaries.append(export_segment(i, filenames[i], args))
    print(f'Done. Exported {len(summaries)} scene(s).')


if __name__ == '__main__':
    main()
