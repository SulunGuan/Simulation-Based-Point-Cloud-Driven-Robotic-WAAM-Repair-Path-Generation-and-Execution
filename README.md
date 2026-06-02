# Simulation-Based Point Cloud Driven Robotic WAAM Repair Path Generation and Execution

This repository contains the custom Isaac Sim example code and project-owned assets needed for the WAAM repair path execution demo.

It intentionally does not include the full Isaac Sim installation, Isaac Sim caches, logs, or NVIDIA-provided assets.

## Contents

- `src/`: copied Isaac Sim user example source files.
- `assets/robot/`: robot USD and URDF export package, including STL meshes referenced by the URDF.
- `assets/workpieces/`: normal and damaged workpiece USD files.
- `config/rmpflow/`: RMPflow robot description and configuration files.
- `data/waam_paths/`: WAAM path JSON data.
- `point_cloud_project/`: Isaac point cloud recorder and repair path generation code, plus checked-in point cloud sample/output data.
- `project_assets/`: additional local USD, STEP, and helper files used by the simulation project.

## GitHub Setup

Install Git and Git LFS first:

```bash
sudo apt update
sudo apt install git git-lfs
```

Initialize and push this repository:

```bash
cd /home/gsl/isaacsim/waam_repair_project
git init
git lfs install
git add .
git commit -m "Initial WAAM Isaac Sim project"
git branch -M main
git remote add origin https://github.com/SulunGuan/Simulation-Based-Point-Cloud-Driven-Robotic-WAAM-Repair-Path-Generation-and-Execution.git
git push -u origin main
```

## Running In Isaac Sim

The source files use project-relative paths by default. If the files are run from this repository layout, no path changes are needed.

If you copy or symlink `src/my_hello_world.py` and `src/my_hello_world_extension.py` back into Isaac Sim's `user_examples` directory, set `WAAM_PROJECT_ROOT` to this repository root before launching Isaac Sim:

```bash
export WAAM_PROJECT_ROOT=/home/gsl/isaacsim/waam_repair_project
```

Then launch Isaac Sim and load the `My Hello World` example.

## Verification

After cloning, check that Git LFS files are present:

```bash
git lfs ls-files
```

Then verify in Isaac Sim that:

- `/World/UR10_Robot` loads from `assets/robot/test1.usd`.
- RMPflow initializes from `config/rmpflow`.
- The URDF can resolve the STL meshes in `assets/robot/UR10_movable.SLDASM/meshes`.
- Workpiece buttons load files from `assets/workpieces`.
- WAAM execution loads `data/waam_paths/volume_0_waam.json`.
- Point cloud processing scripts can be run from `point_cloud_project/isaac_pointcloud_recorder`.
