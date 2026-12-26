# 3DLOD ROS 2 inference

ROS 2 package for visualizing 3DLOD LiDAR PointPillars detections in RViz2.
The package contains three launch paths:

- `inference.launch.py`: the original project PointPillars prototype. This is
  the CPU-oriented launch path and loads a project `.pt` checkpoint.
- `hf_pointpillars_bag.launch.py`: Hugging Face/OpenPCDet PointPillars
  inference for the pedestrian class.
- `hf_pointpillars_pedestrian_tree_bag.launch.py`: the two-class Hugging Face
  model for `Pedestrian` and `Trees`.

The GPU nodes are included as portable source code. They can be stored and
built on a CPU-only computer, but GPU inference requires an NVIDIA-enabled
machine with CUDA-compatible PyTorch. All launch files require the user to
provide their own checkpoint and rosbag paths; no local machine paths are
embedded as defaults.

## What the package publishes

All nodes subscribe to a `sensor_msgs/PointCloud2` topic, defaulting to
`/point_cloud_raw`, and publish RViz `MarkerArray` box overlays:

| Launch file | Model/classes | Detection topic |
|---|---|---|
| `inference.launch.py` | Project model, usually Pedestrian | `/pointpillars/detections` |
| `hf_pointpillars_bag.launch.py` | Hugging Face Pedestrian | `/hf_pointpillars/detections` |
| `hf_pointpillars_pedestrian_tree_bag.launch.py` | Hugging Face Pedestrian + Trees | `/hf_pointpillars/pedestrian_tree_detections` |

The launch files also start RViz2 and play the supplied rosbag2 directory with
`/clock`, `/tf`, and `/tf_static` when those topics are available.

## Requirements

- Ubuntu 24.04, WSL 2 Ubuntu, or another ROS 2 Jazzy system
- ROS 2 Jazzy
- Python packages used by the selected model: `torch`, `numpy`, and the
  project’s `torch_pointcloud` dependency for the Hugging Face nodes
- A checkpoint compatible with the selected node
- A rosbag2 directory containing the MCAP recording and metadata

For GPU inference, install a CUDA-compatible PyTorch build and confirm:

```bash
python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

Detailed GPU setup and troubleshooting notes are in
[README_GPU_INFERENCE.md](README_GPU_INFERENCE.md).

## Build

From the ROS 2 workspace containing this package:

```bash
cd ~/robot_ws
source /opt/ros/jazzy/setup.bash

# Activate the Python environment that contains torch if you use one.
source .venv/bin/activate

colcon build --packages-select 3DLOD --symlink-install
source install/setup.bash
```

Verify the executables:

```bash
ros2 pkg executables 3DLOD
```

The GPU entries should include:

```text
3DLOD hf_pointpillars_node
3DLOD hf_pointpillars_pedestrian_tree_node
```

## 1. CPU/project-model launch

This launch uses `three_d_lod.inference_node`, which loads the compact project
PointPillars model on CPU. Pass a project checkpoint created by the CPU
training pipeline. The typical score threshold for this project model is low
because its raw scores are not calibrated like conventional probabilities.

```bash
ros2 launch 3DLOD inference.launch.py \
  checkpoint:=/absolute/path/to/checkpoints/best.pt \
  bag_path:=/absolute/path/to/Data \
  score_threshold:=0.002
```

The default input topic is `/point_cloud_raw`.

## 2. GPU/one-class pedestrian launch

Use this when the checkpoint contains a Hugging Face/OpenPCDet pedestrian
model. `device:=cuda` selects the NVIDIA GPU. Use `device:=cpu` for a slower
CPU smoke test, or `device:=auto` to select CUDA when available.

```bash
ros2 launch 3DLOD hf_pointpillars_bag.launch.py \
  checkpoint:=/absolute/path/to/pedestrian/best.pt.zip \
  bag_path:=/absolute/path/to/Data \
  device:=cuda \
  score_threshold:=0.05 \
  playback_rate:=1.0
```

The node publishes pedestrian boxes on `/hf_pointpillars/detections`.

## 3. GPU/two-class pedestrian and tree launch

Use this with the two-class checkpoint produced by the Pedestrian/Trees
training script. It requires both class names in the checkpoint:
`Pedestrian` and `Trees`.

```bash
ros2 launch 3DLOD hf_pointpillars_pedestrian_tree_bag.launch.py \
  checkpoint:=/absolute/path/to/pedestrian_tree/best.pt.zip \
  bag_path:=/absolute/path/to/Data \
  device:=cuda \
  pedestrian_threshold:=0.30 \
  tree_threshold:=0.45 \
  playback_rate:=1.0
```

The node publishes green pedestrian boxes and orange tree boxes on
`/hf_pointpillars/pedestrian_tree_detections`.

## Using the previously tested command style

The paths in this example are placeholders. Replace them with paths on the
machine where ROS 2 is running:

```bash
# Original project/CPU model
ros2 launch 3DLOD inference.launch.py \
  checkpoint:=/home/user/training/runs/20261125-090546-csv-pedestrian-finetune-cpu/checkpoints/best.pt \
  bag_path:=/home/user/robot_ws/bags/Data \
  score_threshold:=0.002

# Hugging Face pedestrian model
ros2 launch 3DLOD hf_pointpillars_bag.launch.py \
  checkpoint:=/home/user/training/runs/pretrained-finetune-gpu/epoch_012.pt.zip \
  bag_path:=/home/user/robot_ws/bags/Data \
  device:=cuda \
  score_threshold:=0.05

# Hugging Face pedestrian/tree model
ros2 launch 3DLOD hf_pointpillars_pedestrian_tree_bag.launch.py \
  checkpoint:=/home/user/training/runs/3-hf-ped-tree-gpu-finetune/best.pt.zip \
  bag_path:=/home/user/robot_ws/bags/Data \
  device:=cuda \
  pedestrian_threshold:=0.30 \
  tree_threshold:=0.45
```

The pedestrian/tree checkpoint should be run with
`hf_pointpillars_pedestrian_tree_bag.launch.py`, not the one-class launch, if
you want tree detections to be published.

## Troubleshooting

### No detections appear

Check that the bag publishes the expected point-cloud topic:

```bash
ros2 topic list
ros2 topic info /point_cloud_raw
```

If the topic has a different name, pass it to the GPU launch files with:

```bash
input_topic:=/your/point_cloud_topic
```

The CPU launch currently uses `/point_cloud_raw` as its configured input topic.

### RViz says it cannot transform the markers

The nodes publish markers using the incoming point-cloud `frame_id`. Set RViz’s
**Fixed Frame** to that frame, or make sure the bag contains the required TF
messages. Inspect the cloud header with:

```bash
ros2 topic echo /point_cloud_raw --once
```

### The node says `Ready on cpu`

The node selected CPU because `device:=cpu` was requested or CUDA was not
available. Check the PyTorch CUDA test above. A successful package build alone
does not prove that CUDA inference is available.

### The node exits with `No module named torch`

Install PyTorch in the same Python environment used to build and run the ROS 2
package, then rebuild after activating that environment:

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
colcon build --packages-select 3DLOD --symlink-install
source install/setup.bash
```

### Checkpoint class mismatch

Do not pass a one-class checkpoint to the two-class node. The two-class node
requires checkpoint metadata containing both `Pedestrian` and `Trees`.

## Repository hygiene

Do not commit MCAP recordings, prepared point-cloud frames, checkpoints,
virtual environments, or generated `build/`, `install/`, and `log/` folders.
The included `.gitignore` excludes these artifacts.
