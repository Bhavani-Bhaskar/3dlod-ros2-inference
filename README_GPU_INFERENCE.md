# GPU PointPillars inference for ROS 2

This package contains the ROS 2 GPU-capable inference code for the Hugging
Face/OpenPCDet PointPillars models used by 3DLOD. The source is intentionally
kept in the package so it can be committed to Git and built on another GPU
machine. It does not require a GPU to be present while the package is being
stored or inspected, but the inference node needs PyTorch and the model
dependencies at runtime.

## Included files

| File | Purpose |
|---|---|
| `three_d_lod/hf_pointpillars_node.py` | One-class `Pedestrian` inference node. It can load a local fine-tuned checkpoint or the public KITTI model when no checkpoint is supplied. |
| `three_d_lod/hf_pointpillars_pedestrian_tree_node.py` | Two-class `Pedestrian` + `Trees` inference node. It loads the two-class fine-tuned checkpoint and uses separate score thresholds. |
| `launch/hf_pointpillars_bag.launch.py` | One-class node + RViz2 + rosbag2/MCAP playback. |
| `launch/hf_pointpillars_pedestrian_tree_bag.launch.py` | Two-class node + RViz2 + rosbag2/MCAP playback. |
| `rviz/hf_pointpillars.rviz` | RViz display for one-class detections. |
| `rviz/hf_pointpillars_pedestrian_tree.rviz` | RViz display for pedestrian/tree detections. |

The launch files use installed ROS 2 console entry points instead of a
developer-specific absolute Python path. This allows the same source package
to be built on another machine.

## Runtime requirements

Install these in the same Python environment that will build and run the ROS 2
package:

- Ubuntu 24.04 under WSL 2 or native Ubuntu
- ROS 2 Jazzy
- NVIDIA Windows driver with WSL CUDA support
- A CUDA-enabled PyTorch build compatible with the installed driver
- `numpy`
- `torch_pointcloud` and its dependencies
- ROS 2 packages already declared in `package.xml`, including `sensor_msgs`,
  `visualization_msgs`, `rosbag2_py`, `rosbag2_transport`, and `rviz2`

The exact PyTorch wheel must be chosen for the target machine. Do not commit a
machine-specific virtual environment or CUDA libraries to Git. Verify the GPU
before running:

```bash
python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

If `CUDA available` is false, the package can still be built and the node can
run with `device:=cpu`, but PointPillars inference will be considerably slower.

## Build the package

Source ROS 2 first, activate the Python environment containing PyTorch, then
build this package:

```bash
cd ~/robot_ws
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate        # use your own environment path if different
colcon build --packages-select 3DLOD --symlink-install
source install/setup.bash
```

Check that both GPU-capable executables were installed:

```bash
ros2 pkg executables 3DLOD
```

The output should include:

```text
3DLOD hf_pointpillars_node
3DLOD hf_pointpillars_pedestrian_tree_node
```

## Run the pedestrian/tree detector on an MCAP recording

The two-class checkpoint must be the checkpoint produced by the two-class
training script. It must contain `model_state`, `model_hparams`, and the class
names `Pedestrian` and `Trees`.

```bash
cd ~/robot_ws
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
source install/setup.bash

ros2 launch 3DLOD hf_pointpillars_pedestrian_tree_bag.launch.py \
  checkpoint:=/absolute/path/to/best.pt.zip \
  bag_path:=/absolute/path/to/rosbag_directory \
  device:=cuda \
  pedestrian_threshold:=0.30 \
  tree_threshold:=0.45 \
  playback_rate:=1.0
```

For the previous 3DLOD layout, `bag_path` should point to the directory that
contains the MCAP files and metadata, not to an individual `.mcap` file.

The node subscribes to `/point_cloud_raw` and publishes a
`visualization_msgs/MarkerArray` on:

```text
/hf_pointpillars/pedestrian_tree_detections
```

RViz displays green pedestrian boxes and orange tree boxes. The markers are
published in the incoming point-cloud frame, so the RViz fixed frame should be
the same frame shown by the bag’s `PointCloud2` messages unless the bag
provides a valid TF transform.

## Run the one-class pedestrian detector

```bash
ros2 launch 3DLOD hf_pointpillars_bag.launch.py \
  checkpoint:=/absolute/path/to/pedestrian/best.pt.zip \
  bag_path:=/absolute/path/to/rosbag_directory \
  score_threshold:=0.05 \
  playback_rate:=1.0
```

The one-class node publishes markers on:

```text
/hf_pointpillars/detections
```

If `checkpoint` is empty, the node attempts to load the public
`pointpillars.kitti.openpcdet` model through `torch_pointcloud`. For project
results, pass the local fine-tuned checkpoint explicitly.

## Useful launch arguments

### Two-class launch

- `checkpoint`: local two-class checkpoint; required
- `bag_path`: rosbag2 directory containing MCAP data
- `input_topic`: default `/point_cloud_raw`
- `pedestrian_threshold`: default `0.30`
- `tree_threshold`: default `0.30`
- `device`: `auto`, `cuda`, or `cpu`; default `auto`
- `intensity_divisor`: default `255.0`; use `1.0` if the bag already stores normalized intensity
- `playback_rate`: default `0.5`
- `use_rviz`: `true` or `false`
- `start_bag_delay`: default `8.0` seconds

### One-class launch

- `checkpoint`: local pedestrian checkpoint, or empty for the public model
- `bag_path`: rosbag2 directory containing MCAP data
- `input_topic`: default `/point_cloud_raw`
- `score_threshold`: default `0.10`
- `device`: currently defaults to `auto` in the node
- `playback_rate`: default `0.5`
- `use_rviz`: `true` or `false`
- `start_bag_delay`: default `8.0` seconds

## Run only the node

The launch files are recommended because they start RViz and bag playback, but
the console entry points can also be run directly after a ROS 2 topic is
available:

```bash
ros2 run 3DLOD hf_pointpillars_pedestrian_tree_node --ros-args \
  -p checkpoint:=/absolute/path/to/best.pt.zip \
  -p device:=cuda \
  -p input_topic:=/point_cloud_raw
```

## Check the topics

In a second terminal, source the same ROS 2 workspace and inspect the graph:

```bash
ros2 topic list
ros2 topic info /point_cloud_raw
ros2 topic info /hf_pointpillars/pedestrian_tree_detections
```

If RViz reports that it cannot transform the markers, set RViz’s **Fixed
Frame** to the `frame_id` printed by:

```bash
ros2 topic echo /point_cloud_raw --once
```

The inference node intentionally publishes marker headers using the incoming
point-cloud header. It does not invent a transform. A TF warning therefore
usually means the RViz fixed frame does not match the cloud frame or the bag
does not contain the required `/tf` or `/tf_static` transform.

## Expected checkpoint formats

The local checkpoint loader expects a PyTorch dictionary containing:

```text
model_state
model_hparams
classes
```

The two-class node additionally requires both class names:

```text
Pedestrian, Trees
```

Do not use a one-class pedestrian checkpoint with the two-class node. It will
fail during startup with a clear class-mismatch error.

## Performance notes

The ROS node performs NumPy hard voxelization and then runs the neural network
on the selected device. `device:=cuda` moves the model and voxel tensors to the
GPU, but message deserialization and voxelization still consume CPU time. The
first frame can also be slower because CUDA initializes lazily. Watch the node
logs for `latency=...ms` and confirm that the startup line says `Ready on cuda`.

If the node says `Ready on cpu`, CUDA was not selected. If `device:=cuda` was
explicitly requested and CUDA is unavailable, the node exits instead of
silently pretending to run on the GPU.

## Git guidance

Commit the following source files:

```text
package.xml
setup.py
setup.cfg
three_d_lod/hf_pointpillars_node.py
three_d_lod/hf_pointpillars_pedestrian_tree_node.py
launch/hf_pointpillars_bag.launch.py
launch/hf_pointpillars_pedestrian_tree_bag.launch.py
rviz/hf_pointpillars.rviz
rviz/hf_pointpillars_pedestrian_tree.rviz
README_GPU_INFERENCE.md
```

Keep these out of Git unless the project explicitly uses Git LFS or another
artifact store:

- `.pt`, `.pt.zip`, and other model checkpoints
- MCAP recordings and prepared point-cloud frames
- virtual environments, CUDA libraries, `build/`, `install/`, and `log/`
- machine-specific absolute paths and credentials

