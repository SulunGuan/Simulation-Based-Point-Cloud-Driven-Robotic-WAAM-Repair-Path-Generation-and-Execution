#!/usr/bin/env python3

import os
import time
import json
import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy import ndimage


@dataclass
class HeightFieldRepairVolume:
    """Internal height-field repair volume used by the processing pipeline."""

    volume_id: int
    scar_id: int
    x_coords: np.ndarray
    y_coords: np.ndarray
    z_lower: np.ndarray
    z_upper: np.ndarray
    repair_mask: np.ndarray
    repair_depth: np.ndarray
    grid_resolution: float
    estimated_volume: float
    center: List[float]
    extent: List[float]
    point_count: int
    mesh: Optional[o3d.geometry.TriangleMesh] = None


@dataclass
class VoxelRepairVolume:
    """Internal voxel-based repair volume used by the processing pipeline."""

    volume_id: int
    scar_id: int
    x_coords: np.ndarray
    y_coords: np.ndarray
    z_coords: np.ndarray
    occupancy_grid: np.ndarray
    voxel_size: float
    estimated_volume: float
    center: List[float]
    extent: List[float]
    point_count: int
    mesh: Optional[o3d.geometry.TriangleMesh] = None


class PointCloudProcessor:
    def __init__(self, data_dir: str = "./saved_pointclouds"):
        self.data_dir = data_dir
        self.reference_path = os.path.join(data_dir, "reference_pointcloud.ply")
        self.current_path = os.path.join(data_dir, "current_pointcloud.ply")

        # -------------------------
        # Point cloud processing parameters
        # -------------------------
        self.voxel_size = 0.0009             # 1 mm, down-sampling voxel size
        self.diff_threshold = 0.0015        # 1.5 mm, difference threshold
        self.scar_min_points = 20           # minimum number of points for a valid defect region
        self.max_scar_center_distance = 2.5 # filter abnormal clusters too far from the origin

        # -------------------------
        # Voxel reconstruction parameters
        # -------------------------
        self.grid_resolution = 0.001       # height-field grid resolution, recommended 1-2 mm
        self.surface_search_radius = 0.004  # neighborhood radius for sampling reference/current surface height, 4 mm
        self.surface_fallback_radius = 0.010# nearest-neighbor fallback radius when no points are found in the neighborhood, 10 mm
        self.footprint_radius = 0.006       # defect footprint dilation radius, 6 mm
        self.region_padding = 0.006         # local padding around each defect region, 6 mm
        self.min_repair_depth = 0.0015      # depths smaller than this value are not treated as repair-required
        self.max_grid_points_per_region = 1_200_000

        # -------------------------
        # WAAM process/path parameters
        # -------------------------
        self.layer_height = 0.005           # 5 mm
        self.bead_width = 0.005             # 5 mm
        self.min_segment_length = 0.003     # ignore Zigzag segments shorter than 3 mm

        # -------------------------
        # Coordinate transformation parameters for exporting to Isaac Sim
        # Keep the coordinate transformation logic from your original third script:
        # x_transformed = x_original - 1.1
        # z_transformed = -z_original + 2.005
        # layers_list.reverse()
        # -------------------------
        self.export_x_offset = -1.1
        self.export_z_base = 2.005
        self.export_z_sign = -1.0
        self.reverse_layers_on_export = True

        # -------------------------
        # Intermediate runtime results
        # -------------------------
        self.reference_pcd = None
        self.current_pcd = None
        self.reference_processed = None
        self.current_processed = None
        self.aligned_pcd = None
        self.diff_pcd = None
        self.transformation = None

        # Timing statistics for registration evaluation
        self.icp_preprocessing_time = None
        self.icp_registration_time = None
        self.registration_stage_time = None

        # Timing statistics for defect clustering evaluation
        self.clustering_method = None
        self.clustering_input_points = None
        self.clustering_time = None
        self.defect_detection_stage_time = None
        self.clustering_noise_points = None

        # Timing statistics for voxel repair volume reconstruction evaluation
        self.volume_reconstruction_time = None
        self.volume_reconstruction_per_region_times = []
        self.volume_reconstruction_total_regions = None
        self.volume_reconstruction_success_count = None

        self.diff_from_current = None    # present in current, absent in reference
        self.diff_from_reference = None  # present in reference, absent in current; most important for repair

        self.scar_regions = []
        self.scar_clusters = []
        self.repair_volumes: List[VoxelRepairVolume] = []
        self.repair_meshes: List[o3d.geometry.TriangleMesh] = []
        self.waam_slices: Dict[int, List[dict]] = {}

        print("=" * 72)
        print("Point Cloud Processor - Voxel-Based Defect Volume Reconstruction + WAAM Zigzag Slicing")
        print(f"Data directory: {self.data_dir}")
        print(f"Input reference point cloud: {os.path.basename(self.reference_path)}")
        print(f"Input current point cloud: {os.path.basename(self.current_path)}")
        print("Main parameters:")
        print(f"  voxel_size: {self.voxel_size * 1000:.1f} mm")
        print(f"  diff_threshold: {self.diff_threshold * 1000:.1f} mm")
        print(f"  voxel reconstruction size: {self.grid_resolution * 1000:.1f} mm")
        print(f"  layer_height: {self.layer_height * 1000:.1f} mm")
        print(f"  bead_width: {self.bead_width * 1000:.1f} mm")
        print("=" * 72)

    # ------------------------------------------------------------------
    # 1. Point cloud loading and pre-processing
    # ------------------------------------------------------------------
    def load_pointclouds(self) -> bool:
        """Load the reference and current point clouds."""
        print("\n1. Loading point cloud files...")

        if not os.path.exists(self.reference_path):
            print(f"✗ Reference point cloud file does not exist: {self.reference_path}")
            return False

        if not os.path.exists(self.current_path):
            print(f"✗ Current point cloud file does not exist: {self.current_path}")
            return False

        try:
            self.reference_pcd = o3d.io.read_point_cloud(self.reference_path)
            self.current_pcd = o3d.io.read_point_cloud(self.current_path)

            if self.reference_pcd is None or len(self.reference_pcd.points) == 0:
                print("✗ Reference point cloud failed to load or is empty")
                return False

            if self.current_pcd is None or len(self.current_pcd.points) == 0:
                print("✗ Current point cloud failed to load or is empty")
                return False

            print(f"✓ Reference point cloud loaded: {len(self.reference_pcd.points):,} points")
            print(f"✓ Current point cloud loaded: {len(self.current_pcd.points):,} points")
            return True

        except Exception as e:
            print(f"✗ Failed to load point clouds: {e}")
            return False

    def preprocess(self, pcd: o3d.geometry.PointCloud, description: str = "") -> o3d.geometry.PointCloud:
        """Point cloud pre-processing: down-sampling and statistical outlier removal."""
        if pcd is None or len(pcd.points) == 0:
            return pcd

        original_count = len(pcd.points)

        try:
            down_pcd = pcd.voxel_down_sample(self.voxel_size)
            cl, ind = down_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            filtered_pcd = down_pcd.select_by_index(ind)

            filtered_count = len(filtered_pcd.points)
            reduction = (original_count - filtered_count) / max(original_count, 1) * 100.0

            print(f"  {description} pre-processing: {original_count:,} -> {filtered_count:,} points")
            print(f"    Reduction: {reduction:.1f}%")
            return filtered_pcd

        except Exception as e:
            print(f"  {description} pre-processing failed; returning the original point cloud: {e}")
            return pcd

    # ------------------------------------------------------------------
    # 2. ICP registration
    # ------------------------------------------------------------------
    def icp_registration(self) -> bool:
        """Register the current point cloud to the reference point cloud coordinate system."""
        print("\n2. Performing ICP point cloud registration...")

        if self.reference_pcd is None or self.current_pcd is None:
            print("✗ Point clouds are not loaded; registration cannot be performed")
            return False

        start_time = time.perf_counter()

        try:
            setup_start_time = time.perf_counter()

            self.reference_processed = self.preprocess(self.reference_pcd, "reference")
            self.current_processed = self.preprocess(self.current_pcd, "current")

            source_down = self.current_processed.voxel_down_sample(self.voxel_size * 2)
            target_down = self.reference_processed.voxel_down_sample(self.voxel_size * 2)

            if len(source_down.points) < 10 or len(target_down.points) < 10:
                print("✗ Too few point cloud points for ICP")
                return False

            source_down.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30)
            )
            target_down.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30)
            )

            threshold = 0.02
            trans_init = np.identity(4)

            self.icp_preprocessing_time = time.perf_counter() - setup_start_time
            icp_start_time = time.perf_counter()

            reg_p2p = o3d.pipelines.registration.registration_icp(
                source_down,
                target_down,
                threshold,
                trans_init,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
            )

            self.icp_registration_time = time.perf_counter() - icp_start_time

            self.transformation = reg_p2p.transformation
            self.aligned_pcd = copy.deepcopy(self.current_processed)
            self.aligned_pcd.transform(self.transformation)

            self.registration_stage_time = time.perf_counter() - start_time

            print("✓ ICP registration completed")
            print(f"  Registration fitness: {reg_p2p.fitness:.4f}")
            print(f"  RMSE: {reg_p2p.inlier_rmse:.6f} m")
            print(f"  Pre-processing and setup time: {self.icp_preprocessing_time:.3f} s")
            print(f"  ICP-only registration time: {self.icp_registration_time:.3f} s")
            print(f"  Total registration stage time: {self.registration_stage_time:.3f} s")

            if reg_p2p.fitness < 0.3:
                print("⚠ Warning: ICP fitness is low; subsequent defect detection may be unstable")

            return True

        except Exception as e:
            print(f"✗ ICP registration failed: {e}")
            return False

    # ------------------------------------------------------------------
    # 3. Bidirectional difference detection
    # ------------------------------------------------------------------
    def compute_bidirectional_differences(self) -> bool:
        """Compute bidirectional differences: current -> reference and reference -> current."""
        print("\n3. Computing bidirectional point cloud differences...")

        if self.reference_processed is None or self.aligned_pcd is None:
            print("✗ Point clouds are not aligned; differences cannot be computed")
            return False

        try:
            ref_points = np.asarray(self.reference_processed.points)
            cur_points = np.asarray(self.aligned_pcd.points)

            if len(ref_points) == 0 or len(cur_points) == 0:
                print("✗ Input point cloud is empty; differences cannot be computed")
                return False

            ref_tree = cKDTree(ref_points)
            cur_tree = cKDTree(cur_points)

            print(f"  Current point cloud -> reference point cloud: {len(cur_points):,} points")
            dist_cur_to_ref, _ = ref_tree.query(cur_points, k=1, workers=-1)
            current_mask = dist_cur_to_ref > self.diff_threshold
            self.diff_from_current = cur_points[current_mask]

            print(f"  Reference point cloud -> current point cloud: {len(ref_points):,} points")
            dist_ref_to_cur, _ = cur_tree.query(ref_points, k=1, workers=-1)
            reference_mask = dist_ref_to_cur > self.diff_threshold
            self.diff_from_reference = ref_points[reference_mask]

            all_diff_points = []
            if len(self.diff_from_current) > 0:
                all_diff_points.append(self.diff_from_current)
            if len(self.diff_from_reference) > 0:
                all_diff_points.append(self.diff_from_reference)

            self.diff_pcd = o3d.geometry.PointCloud()
            if all_diff_points:
                merged = np.vstack(all_diff_points)
                self.diff_pcd.points = o3d.utility.Vector3dVector(merged)
            else:
                merged = np.empty((0, 3))

            print(f"✓ Bidirectional difference detection completed")
            print(f"  Present in current, absent in reference: {len(self.diff_from_current):,} points")
            print(f"  Present in reference, absent in current: {len(self.diff_from_reference):,} points  <- main repair basis")
            print(f"  Total difference points: {len(merged):,} ")

            if len(self.diff_from_reference) < self.scar_min_points:
                print("⚠ Warning: few reference->current difference points; there may be no obvious defect, or the threshold may be too large")

            return True

        except Exception as e:
            print(f"✗ Bidirectional difference computation failed: {e}")
            return False

    # ------------------------------------------------------------------
    # 4. Defect region detection
    # ------------------------------------------------------------------
    def detect_scar_regions(self, use_reference_missing_only: bool = True) -> bool:
        """
        Detect defect regions using DBSCAN clustering.

        When use_reference_missing_only=True, only points that are present in the reference and absent in the current cloud are used,
        which better matches the meaning of the repair task.
        """
        print("\n4. Detecting scar/defect regions...")
        defect_detection_start_time = time.perf_counter()

        if use_reference_missing_only and self.diff_from_reference is not None and len(self.diff_from_reference) > 0:
            points_for_clustering = self.diff_from_reference
            print("  Clustering input: using only difference points present in reference and absent in current")
        elif self.diff_pcd is not None and len(self.diff_pcd.points) > 0:
            points_for_clustering = np.asarray(self.diff_pcd.points)
            print("  Clustering input: using all bidirectional difference points")
        else:
            print("  Difference points are empty; defects cannot be detected")
            return False

        if len(points_for_clustering) < self.scar_min_points:
            print(f"  Too few difference points: {len(points_for_clustering)} < {self.scar_min_points}")
            return False

        try:
            diff_pcd_for_cluster = o3d.geometry.PointCloud()
            diff_pcd_for_cluster.points = o3d.utility.Vector3dVector(points_for_clustering)

            eps = 0.01
            min_points = 10

            clustering_start_time = time.perf_counter()
            labels = np.array(
                diff_pcd_for_cluster.cluster_dbscan(
                    eps=eps,
                    min_points=min_points,
                    print_progress=False,
                )
            )
            self.clustering_time = time.perf_counter() - clustering_start_time
            self.clustering_method = "DBSCAN"
            self.clustering_input_points = int(len(points_for_clustering))
            self.clustering_noise_points = int(np.count_nonzero(labels == -1))

            num_clusters = labels.max() + 1 if labels.max() >= 0 else 0
            print(f"  DBSCAN found {num_clusters} clusters")
            print(f"  DBSCAN clustering time: {self.clustering_time:.6f} s")
            print(f"  Clustering input points: {self.clustering_input_points:,}")
            print(f"  DBSCAN noise points: {self.clustering_noise_points:,}")

            self.scar_regions = []
            self.scar_clusters = []
            filtered_out_count = 0

            for cluster_id in range(num_clusters):
                cluster_indices = np.where(labels == cluster_id)[0]
                cluster_points = points_for_clustering[cluster_indices]

                if len(cluster_points) < self.scar_min_points:
                    continue

                center = np.mean(cluster_points, axis=0)
                center_distance = np.linalg.norm(center)

                if center_distance > self.max_scar_center_distance:
                    print(
                        f"  ⚠ Ignoring cluster {cluster_id}: center distance "
                        f"{center_distance:.3f} m > {self.max_scar_center_distance:.3f} m"
                    )
                    filtered_out_count += 1
                    continue

                min_coords = np.min(cluster_points, axis=0)
                max_coords = np.max(cluster_points, axis=0)
                extent = max_coords - min_coords

                centered = cluster_points - center
                if len(cluster_points) >= 4:
                    covariance = np.cov(centered.T)
                    eigenvalues, eigenvectors = np.linalg.eig(covariance)
                    sorted_indices = np.argsort(eigenvalues)[::-1]
                    eigenvalues = np.real(eigenvalues[sorted_indices])
                    eigenvectors = np.real(eigenvectors[:, sorted_indices])
                    main_direction = eigenvectors[:, 0]
                    is_linear = self.check_if_linear(eigenvalues)
                else:
                    main_direction = np.array([1.0, 0.0, 0.0])
                    is_linear = False

                scar_region = {
                    "id": int(cluster_id),
                    "center": center.tolist(),
                    "center_distance": float(center_distance),
                    "min_coords": min_coords.tolist(),
                    "max_coords": max_coords.tolist(),
                    "extent": extent.tolist(),
                    "rough_bbox_volume": float(np.prod(np.maximum(extent, 1e-9))),
                    "main_direction": main_direction.tolist(),
                    "point_count": int(len(cluster_points)),
                    "is_linear": bool(is_linear),
                }

                self.scar_regions.append(scar_region)
                self.scar_clusters.append(cluster_points)

                print(f"  Defect region {cluster_id}:")
                print(f"    Point count: {len(cluster_points):,}")
                print(f"    Center: [{center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f}]")
                print(f"    Extent: [{extent[0]:.4f}, {extent[1]:.4f}, {extent[2]:.4f}] m")

            self.defect_detection_stage_time = time.perf_counter() - defect_detection_start_time

            print("\n  ✓ Defect detection completed")
            print(f"    Valid defect regions: {len(self.scar_regions)}")
            print(f"    Distant clusters filtered out: {filtered_out_count}")
            print(f"    Total defect detection stage time: {self.defect_detection_stage_time:.6f} s")

            return len(self.scar_regions) > 0

        except Exception as e:
            self.defect_detection_stage_time = time.perf_counter() - defect_detection_start_time
            print(f"✗ Scar/defect detection failed: {e}")
            print(f"  Defect detection stage time before failure: {self.defect_detection_stage_time:.6f} s")
            return False

    def check_if_linear(self, eigenvalues: np.ndarray) -> bool:
        """Determine whether a region is approximately linear based on PCA eigenvalues."""
        if len(eigenvalues) < 3:
            return False

        e = np.maximum(np.asarray(eigenvalues, dtype=float), 1e-12)
        ratio1 = e[0] / e[1]
        ratio2 = e[1] / e[2]
        return bool(ratio1 > 3.0 and ratio2 < 2.0)


    # ------------------------------------------------------------------
    # 5. Voxel-based repair volume reconstruction
    # ------------------------------------------------------------------
    def reconstruct_repair_volumes_voxel(self) -> bool:
        """Reconstruct repair volumes using a 3D voxel occupancy representation."""
        print("\n5. Reconstructing defect repair volumes using the voxel method...")
        reconstruction_start_time = time.perf_counter()

        self.volume_reconstruction_per_region_times = []
        self.volume_reconstruction_total_regions = len(self.scar_clusters) if self.scar_clusters else 0
        self.volume_reconstruction_success_count = 0

        if not self.scar_regions or not self.scar_clusters:
            self.volume_reconstruction_time = time.perf_counter() - reconstruction_start_time
            print("  No defect regions need reconstruction")
            print(f"  Voxel reconstruction time: {self.volume_reconstruction_time:.6f} s")
            return False

        if self.reference_processed is None or self.aligned_pcd is None:
            self.volume_reconstruction_time = time.perf_counter() - reconstruction_start_time
            print("✗ Point clouds are not ready; voxel reconstruction cannot be performed")
            print(f"  Voxel reconstruction time before failure: {self.volume_reconstruction_time:.6f} s")
            return False

        ref_points = np.asarray(self.reference_processed.points)
        cur_points = np.asarray(self.aligned_pcd.points)

        self.repair_volumes = []
        self.repair_meshes = []

        try:
            for scar_idx, cluster_points in enumerate(self.scar_clusters):
                print(f"\n  🔧 Reconstructing defect region {scar_idx} with voxel method...")
                region_start_time = time.perf_counter()

                volume = self.create_voxel_volume(
                    volume_id=len(self.repair_volumes),
                    scar_id=scar_idx,
                    scar_points=cluster_points,
                    ref_points=ref_points,
                    cur_points=cur_points,
                )

                region_time = time.perf_counter() - region_start_time
                self.volume_reconstruction_per_region_times.append({
                    "scar_id": int(scar_idx),
                    "time_s": float(region_time),
                    "input_points": int(len(cluster_points)),
                    "success": bool(volume is not None),
                })

                if volume is not None:
                    self.repair_volumes.append(volume)
                    if volume.mesh is not None:
                        self.repair_meshes.append(volume.mesh)

                    print("    ✓ Voxel volume completed")
                    print(f"      Grid size: {len(volume.x_coords)} x {len(volume.y_coords)} x {len(volume.z_coords)}")
                    print(f"      Occupied voxels: {np.count_nonzero(volume.occupancy_grid):,}")
                    print(f"      Estimated volume: {volume.estimated_volume:.9f} m³")
                    print(f"      Region reconstruction time: {region_time:.6f} s")
                else:
                    print(f"    ⚠ Defect region {scar_idx} voxel reconstruction failed")
                    print(f"      Region reconstruction time: {region_time:.6f} s")

            self.volume_reconstruction_time = time.perf_counter() - reconstruction_start_time
            self.volume_reconstruction_success_count = len(self.repair_volumes)

            print("\n  ✓ Voxel reconstruction completed")
            print(f"    Successfully reconstructed volumes: {len(self.repair_volumes)}")
            print(f"    Total voxel reconstruction time: {self.volume_reconstruction_time:.6f} s")

            return len(self.repair_volumes) > 0

        except Exception as e:
            self.volume_reconstruction_time = time.perf_counter() - reconstruction_start_time
            self.volume_reconstruction_success_count = len(self.repair_volumes)
            print(f"✗ Voxel reconstruction failed: {e}")
            print(f"  Voxel reconstruction time before failure: {self.volume_reconstruction_time:.6f} s")
            return False

    def create_voxel_volume(
        self,
        volume_id: int,
        scar_id: int,
        scar_points: np.ndarray,
        ref_points: np.ndarray,
        cur_points: np.ndarray,
    ) -> Optional[VoxelRepairVolume]:
        """
        Build a voxel-based repair volume for one defect region.

        The method first estimates the local upper/lower surfaces from the reference and
        current point clouds, and then explicitly voxelises the space between the two
        surfaces. Compared with the height-field method, the final repair volume is stored
        as a true 3D occupancy grid rather than only a 2D repair mask with height values.
        """
        try:
            if len(scar_points) < self.scar_min_points:
                print("    Insufficient points; skipping")
                return None

            voxel_size = float(self.grid_resolution)
            xy = scar_points[:, :2]
            min_xy = np.min(xy, axis=0) - self.region_padding
            max_xy = np.max(xy, axis=0) + self.region_padding

            x_coords = np.arange(min_xy[0], max_xy[0] + voxel_size * 0.5, voxel_size)
            y_coords = np.arange(min_xy[1], max_xy[1] + voxel_size * 0.5, voxel_size)

            if len(x_coords) < 2 or len(y_coords) < 2:
                print("    Local region is too small to build a voxel grid")
                return None

            total_xy_cells = len(x_coords) * len(y_coords)
            if total_xy_cells > self.max_grid_points_per_region:
                scale = np.sqrt(total_xy_cells / self.max_grid_points_per_region)
                old_size = voxel_size
                voxel_size = old_size * scale
                print(
                    f"    ⚠ XY grid is too large({total_xy_cells:,}), temporarily increasing voxel size: "
                    f"{old_size*1000:.2f}mm -> {voxel_size*1000:.2f}mm"
                )
                x_coords = np.arange(min_xy[0], max_xy[0] + voxel_size * 0.5, voxel_size)
                y_coords = np.arange(min_xy[1], max_xy[1] + voxel_size * 0.5, voxel_size)

            xx, yy = np.meshgrid(x_coords, y_coords, indexing="xy")
            grid_xy = np.column_stack([xx.ravel(), yy.ravel()])

            # XY footprint of the defect region.
            footprint_tree = cKDTree(xy)
            footprint_dist, _ = footprint_tree.query(grid_xy, k=1, workers=-1)
            footprint_mask = footprint_dist.reshape(len(y_coords), len(x_coords)) <= self.footprint_radius
            footprint_mask = ndimage.binary_closing(footprint_mask, structure=np.ones((3, 3)))
            footprint_mask = ndimage.binary_fill_holes(footprint_mask)

            # Local surface sampling. These two surfaces define the vertical repair interval.
            z_ref = self.sample_surface_z(
                ref_points,
                grid_xy,
                radius=self.surface_search_radius,
                fallback_radius=self.surface_fallback_radius,
                statistic="percentile90",
            ).reshape(len(y_coords), len(x_coords))

            z_cur = self.sample_surface_z(
                cur_points,
                grid_xy,
                radius=self.surface_search_radius,
                fallback_radius=self.surface_fallback_radius,
                statistic="percentile90",
            ).reshape(len(y_coords), len(x_coords))

            finite_mask = np.isfinite(z_ref) & np.isfinite(z_cur)
            repair_depth = np.abs(z_ref - z_cur)
            repair_mask_2d = footprint_mask & finite_mask & (repair_depth >= self.min_repair_depth)
            repair_mask_2d = ndimage.binary_opening(repair_mask_2d, structure=np.ones((2, 2)))
            repair_mask_2d = ndimage.binary_closing(repair_mask_2d, structure=np.ones((3, 3)))
            repair_mask_2d = ndimage.binary_fill_holes(repair_mask_2d)
            repair_mask_2d = repair_mask_2d & finite_mask & (repair_depth >= self.min_repair_depth)

            if np.count_nonzero(repair_mask_2d) < self.scar_min_points:
                print(f"    Too few valid voxel footprint cells: {np.count_nonzero(repair_mask_2d)}")
                return None

            z_lower = np.minimum(z_ref, z_cur)
            z_upper = np.maximum(z_ref, z_cur)
            z_min = float(np.nanmin(z_lower[repair_mask_2d]))
            z_max = float(np.nanmax(z_upper[repair_mask_2d]))

            if z_max <= z_min:
                print("    Invalid voxel Z range")
                return None

            z_coords = np.arange(z_min, z_max + voxel_size * 0.5, voxel_size)
            if len(z_coords) < 1:
                print("    Too few Z layers for voxel reconstruction")
                return None

            # Explicit 3D voxel occupancy grid: shape = (nz, ny, nx)
            occupancy_grid = np.zeros((len(z_coords), len(y_coords), len(x_coords)), dtype=bool)
            for k, z in enumerate(z_coords):
                occupancy_grid[k] = repair_mask_2d & (z_lower <= z) & (z <= z_upper)

            occupied_count = int(np.count_nonzero(occupancy_grid))
            if occupied_count < self.scar_min_points:
                print(f"    Too few occupied voxels: {occupied_count}")
                return None

            voxel_volume = voxel_size ** 3
            estimated_volume = float(occupied_count * voxel_volume)

            occupied_indices = np.argwhere(occupancy_grid)
            occupied_points = np.column_stack([
                x_coords[occupied_indices[:, 2]],
                y_coords[occupied_indices[:, 1]],
                z_coords[occupied_indices[:, 0]],
            ])

            center = np.mean(occupied_points, axis=0).tolist()
            min_coords = np.min(occupied_points, axis=0) - voxel_size * 0.5
            max_coords = np.max(occupied_points, axis=0) + voxel_size * 0.5
            extent = (max_coords - min_coords).tolist()

            mesh = self.create_mesh_from_voxel_grid(
                x_coords=x_coords,
                y_coords=y_coords,
                z_coords=z_coords,
                occupancy_grid=occupancy_grid,
                voxel_size=voxel_size,
                max_voxels=25_000,
            )

            volume = VoxelRepairVolume(
                volume_id=volume_id,
                scar_id=scar_id,
                x_coords=x_coords,
                y_coords=y_coords,
                z_coords=z_coords,
                occupancy_grid=occupancy_grid,
                voxel_size=voxel_size,
                estimated_volume=estimated_volume,
                center=center,
                extent=extent,
                point_count=int(len(scar_points)),
                mesh=mesh,
            )
            return volume

        except Exception as e:
            print(f"    ✗ Voxel volume creation failed: {e}")
            return None

    def create_mesh_from_voxel_grid(
        self,
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        z_coords: np.ndarray,
        occupancy_grid: np.ndarray,
        voxel_size: float,
        max_voxels: int = 25_000,
    ) -> Optional[o3d.geometry.TriangleMesh]:
        """Create a visualization mesh from occupied voxels."""
        try:
            occupied_indices = np.argwhere(occupancy_grid)
            if len(occupied_indices) == 0:
                return None

            if len(occupied_indices) > max_voxels:
                step = int(np.ceil(len(occupied_indices) / max_voxels))
                occupied_indices = occupied_indices[::step]
                print(f"    Too many voxel visualization cells; down-sampling display: step={step}")

            half = voxel_size * 0.5
            vertices = []
            triangles = []

            for z_idx, y_idx, x_idx in occupied_indices:
                x = float(x_coords[x_idx])
                y = float(y_coords[y_idx])
                z = float(z_coords[z_idx])
                x0, x1 = x - half, x + half
                y0, y1 = y - half, y + half
                z0, z1 = z - half, z + half

                base = len(vertices)
                vertices.extend([
                    [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                    [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
                ])

                triangles.extend([
                    [base + 0, base + 1, base + 2], [base + 0, base + 2, base + 3],
                    [base + 4, base + 6, base + 5], [base + 4, base + 7, base + 6],
                    [base + 0, base + 4, base + 5], [base + 0, base + 5, base + 1],
                    [base + 1, base + 5, base + 6], [base + 1, base + 6, base + 2],
                    [base + 2, base + 6, base + 7], [base + 2, base + 7, base + 3],
                    [base + 3, base + 7, base + 4], [base + 3, base + 4, base + 0],
                ])

            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64))
            mesh.triangles = o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int32))
            mesh.remove_duplicated_vertices()
            mesh.remove_duplicated_triangles()
            mesh.remove_degenerate_triangles()
            mesh.compute_vertex_normals()
            return mesh

        except Exception as e:
            print(f"    ⚠ Voxel mesh creation failed: {e}")
            return None

    def save_voxel_repair_volumes(self) -> bool:
        """Save voxel repair volume information and visualization mesh."""
        print("\n6. Saving voxel repair volumes...")

        try:
            if not self.repair_volumes:
                print("  No repair volumes need to be saved")
                return True

            volume_info = []

            for i, volume in enumerate(self.repair_volumes):
                if volume.mesh is not None:
                    mesh_path = os.path.join(self.data_dir, f"repair_volume_voxel_{i}.ply")
                    o3d.io.write_triangle_mesh(mesh_path, volume.mesh)
                    print(f"  ✓ Voxel repair volume mesh saved: {mesh_path}")

                npz_path = os.path.join(self.data_dir, f"repair_volume_voxel_{i}.npz")
                np.savez_compressed(
                    npz_path,
                    x_coords=volume.x_coords,
                    y_coords=volume.y_coords,
                    z_coords=volume.z_coords,
                    occupancy_grid=volume.occupancy_grid,
                    voxel_size=volume.voxel_size,
                )
                print(f"  ✓ Voxel arrays saved: {npz_path}")

                volume_info.append({
                    "id": int(i),
                    "scar_id": int(volume.scar_id),
                    "method": "voxel_volume_reconstruction",
                    "estimated_volume": float(volume.estimated_volume),
                    "center": volume.center,
                    "extent": volume.extent,
                    "point_count": int(volume.point_count),
                    "voxel_size": float(volume.voxel_size),
                    "occupied_voxels": int(np.count_nonzero(volume.occupancy_grid)),
                    "grid_shape": [int(v) for v in volume.occupancy_grid.shape],
                })

            json_path = os.path.join(self.data_dir, "repair_volumes_voxel_info.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "parameters": {
                        "voxel_size": self.grid_resolution,
                        "surface_search_radius": self.surface_search_radius,
                        "surface_fallback_radius": self.surface_fallback_radius,
                        "footprint_radius": self.footprint_radius,
                        "min_repair_depth": self.min_repair_depth,
                    },
                    "timing_statistics": {
                        "voxel_volume_reconstruction_time_s": (
                            float(self.volume_reconstruction_time)
                            if self.volume_reconstruction_time is not None else None
                        ),
                        "volume_reconstruction_total_regions": (
                            int(self.volume_reconstruction_total_regions)
                            if self.volume_reconstruction_total_regions is not None else None
                        ),
                        "volume_reconstruction_success_count": (
                            int(self.volume_reconstruction_success_count)
                            if self.volume_reconstruction_success_count is not None else None
                        ),
                        "per_region_reconstruction_times": self.volume_reconstruction_per_region_times,
                    },
                    "repair_volumes": volume_info,
                }, f, indent=2, ensure_ascii=False)

            print(f"✓ Voxel volume information saved: {json_path}")
            return True

        except Exception as e:
            print(f"✗ Failed to save voxel repair volumes: {e}")
            return False

    def slice_all_for_waam_voxel(
        self,
        layer_height: Optional[float] = None,
        bead_width: Optional[float] = None,
    ) -> Dict[int, List[dict]]:
        """Generate WAAM sliced paths for all voxel repair volumes."""
        print("\n8. Generating WAAM Zigzag slices based on the voxel volume...")

        if layer_height is None:
            layer_height = self.layer_height
        if bead_width is None:
            bead_width = self.bead_width

        if not self.repair_volumes:
            print("  No repair volumes need slicing")
            return {}

        all_slices = {}

        for volume in self.repair_volumes:
            print(f"\n  📊 Slicing voxel repair volume {volume.volume_id}...")
            slices = self.slice_voxel_volume(volume, layer_height, bead_width)

            if slices:
                all_slices[volume.volume_id] = slices
                total_path = sum(s["total_length"] for s in slices)
                print("    ✓ Slicing completed")
                print(f"      Number of layers: {len(slices)}")
                print(f"      Total path length: {total_path:.4f} m")
            else:
                print(f"    ⚠ Volume {volume.volume_id} generated no valid path")

        print("\n  ✓ All volume slicing completed")
        print(f"    Successful slices: {len(all_slices)}/{len(self.repair_volumes)}")
        return all_slices

    def slice_voxel_volume(
        self,
        volume: VoxelRepairVolume,
        layer_height: float,
        bead_width: float,
    ) -> List[dict]:
        """Slice a voxel volume layer by layer."""
        occupied_indices = np.argwhere(volume.occupancy_grid)
        if len(occupied_indices) == 0:
            return []

        occupied_z = volume.z_coords[occupied_indices[:, 0]]
        z_min = float(np.min(occupied_z) - volume.voxel_size * 0.5)
        z_max = float(np.max(occupied_z) + volume.voxel_size * 0.5)
        total_height = z_max - z_min

        if total_height <= 0:
            return []

        num_layers = max(1, int(np.ceil(total_height / layer_height)))
        print(f"    Original coordinate Z range: {z_min:.6f} ~ {z_max:.6f} m")
        print(f"    Total thickness: {total_height * 1000:.2f} mm")
        print(f"    Layer height: {layer_height * 1000:.2f} mm")
        print(f"    Number of layers: {num_layers}")

        slices = []
        for layer_idx in range(num_layers):
            layer_z_min = z_min + layer_idx * layer_height
            layer_z_max = min(layer_z_min + layer_height, z_max)
            z_layer = 0.5 * (layer_z_min + layer_z_max)

            z_mask = (volume.z_coords >= layer_z_min) & (volume.z_coords <= layer_z_max)
            if not np.any(z_mask):
                continue

            active_layer_mask = np.any(volume.occupancy_grid[z_mask, :, :], axis=0)
            if np.count_nonzero(active_layer_mask) == 0:
                continue

            active_layer_mask = ndimage.binary_closing(active_layer_mask, structure=np.ones((3, 3)))
            active_layer_mask = ndimage.binary_fill_holes(active_layer_mask)

            paths = self.generate_zigzag_paths_from_mask(
                x_coords=volume.x_coords,
                y_coords=volume.y_coords,
                active_mask=active_layer_mask,
                bead_width=bead_width,
                grid_resolution=volume.voxel_size,
            )

            if not paths:
                continue

            total_length = self.calculate_total_length(paths)
            slice_info = {
                "layer": int(layer_idx),
                "z_height": float(z_layer),
                "paths": paths,
                "total_length": float(total_length),
                "active_cells": int(np.count_nonzero(active_layer_mask)),
                "active_voxels": int(np.count_nonzero(volume.occupancy_grid[z_mask, :, :])),
            }
            slices.append(slice_info)

            if layer_idx % 5 == 0 or layer_idx == num_layers - 1:
                print(
                    f"    Layer {layer_idx:3d}: z={z_layer:.6f}, "
                    f"cells={np.count_nonzero(active_layer_mask):,}, "
                    f"segments={len(paths):,}, length={total_length:.4f} m"
                )

        return slices

    # ------------------------------------------------------------------
    # 5. Height-field repair volume reconstruction
    # ------------------------------------------------------------------
    def reconstruct_repair_volumes_heightfield(self) -> bool:
        """Reconstruct repair volumes using height fields from both reference and current surfaces."""
        print("\n5. Reconstructing defect repair volumes using the height-field method...")
        reconstruction_start_time = time.perf_counter()

        self.volume_reconstruction_per_region_times = []
        self.volume_reconstruction_total_regions = len(self.scar_clusters) if self.scar_clusters else 0
        self.volume_reconstruction_success_count = 0

        if not self.scar_regions or not self.scar_clusters:
            self.volume_reconstruction_time = time.perf_counter() - reconstruction_start_time
            print("  No defect regions need reconstruction")
            print(f"  Height-field reconstruction time: {self.volume_reconstruction_time:.6f} s")
            return False

        if self.reference_processed is None or self.aligned_pcd is None:
            self.volume_reconstruction_time = time.perf_counter() - reconstruction_start_time
            print("✗ Point clouds are not ready; height-field reconstruction cannot be performed")
            print(f"  Height-field reconstruction time before failure: {self.volume_reconstruction_time:.6f} s")
            return False

        ref_points = np.asarray(self.reference_processed.points)
        cur_points = np.asarray(self.aligned_pcd.points)

        self.repair_volumes = []
        self.repair_meshes = []

        try:
            for scar_idx, cluster_points in enumerate(self.scar_clusters):
                print(f"\n  🔧 Reconstructing defect region {scar_idx}...")
                region_start_time = time.perf_counter()

                volume = self.create_heightfield_volume(
                    volume_id=len(self.repair_volumes),
                    scar_id=scar_idx,
                    scar_points=cluster_points,
                    ref_points=ref_points,
                    cur_points=cur_points,
                )

                region_time = time.perf_counter() - region_start_time
                self.volume_reconstruction_per_region_times.append({
                    "scar_id": int(scar_idx),
                    "time_s": float(region_time),
                    "input_points": int(len(cluster_points)),
                    "success": bool(volume is not None),
                })

                if volume is not None:
                    self.repair_volumes.append(volume)
                    if volume.mesh is not None:
                        self.repair_meshes.append(volume.mesh)

                    print(f"    ✓ Height-field volume completed")
                    print(f"      Grid size: {len(volume.x_coords)} x {len(volume.y_coords)}")
                    print(f"      Valid fill cells: {np.count_nonzero(volume.repair_mask):,}")
                    print(f"      Estimated volume: {volume.estimated_volume:.9f} m³")
                    print(f"      Region reconstruction time: {region_time:.6f} s")
                else:
                    print(f"    ⚠ Defect region {scar_idx} height-field reconstruction failed")
                    print(f"      Region reconstruction time: {region_time:.6f} s")

            self.volume_reconstruction_time = time.perf_counter() - reconstruction_start_time
            self.volume_reconstruction_success_count = len(self.repair_volumes)

            print("\n  ✓ Height-field reconstruction completed")
            print(f"    Successfully reconstructed volumes: {len(self.repair_volumes)}")
            print(f"    Total height-field reconstruction time: {self.volume_reconstruction_time:.6f} s")

            return len(self.repair_volumes) > 0

        except Exception as e:
            self.volume_reconstruction_time = time.perf_counter() - reconstruction_start_time
            self.volume_reconstruction_success_count = len(self.repair_volumes)
            print(f"✗ Height-field reconstruction failed: {e}")
            print(f"  Height-field reconstruction time before failure: {self.volume_reconstruction_time:.6f} s")
            return False

    def create_heightfield_volume(
        self,
        volume_id: int,
        scar_id: int,
        scar_points: np.ndarray,
        ref_points: np.ndarray,
        cur_points: np.ndarray,
    ) -> Optional[HeightFieldRepairVolume]:
        """Build a local XY height field for one defect region."""
        try:
            if len(scar_points) < self.scar_min_points:
                print("    Insufficient points; skipping")
                return None

            xy = scar_points[:, :2]
            min_xy = np.min(xy, axis=0) - self.region_padding
            max_xy = np.max(xy, axis=0) + self.region_padding

            x_coords = np.arange(min_xy[0], max_xy[0] + self.grid_resolution * 0.5, self.grid_resolution)
            y_coords = np.arange(min_xy[1], max_xy[1] + self.grid_resolution * 0.5, self.grid_resolution)

            if len(x_coords) < 2 or len(y_coords) < 2:
                print("    Local region is too small to build a height field")
                return None

            total_grid_points = len(x_coords) * len(y_coords)
            if total_grid_points > self.max_grid_points_per_region:
                scale = np.sqrt(total_grid_points / self.max_grid_points_per_region)
                old_res = self.grid_resolution
                local_grid_resolution = old_res * scale
                print(
                    f"    ⚠ Grid is too large({total_grid_points:,}), temporarily increasing grid resolution: "
                    f"{old_res*1000:.2f}mm -> {local_grid_resolution*1000:.2f}mm"
                )
                x_coords = np.arange(min_xy[0], max_xy[0] + local_grid_resolution * 0.5, local_grid_resolution)
                y_coords = np.arange(min_xy[1], max_xy[1] + local_grid_resolution * 0.5, local_grid_resolution)
                grid_resolution = local_grid_resolution
            else:
                grid_resolution = self.grid_resolution

            xx, yy = np.meshgrid(x_coords, y_coords, indexing="xy")
            grid_xy = np.column_stack([xx.ravel(), yy.ravel()])

            # Footprint: compute the repair region only near the projection of defect points to avoid degenerating into a bounding rectangle
            footprint_tree = cKDTree(xy)
            footprint_dist, _ = footprint_tree.query(grid_xy, k=1, workers=-1)
            footprint_mask = footprint_dist.reshape(len(y_coords), len(x_coords)) <= self.footprint_radius

            # Apply a light morphological closing operation to fill small holes in the footprint
            footprint_mask = ndimage.binary_closing(footprint_mask, structure=np.ones((3, 3)))
            footprint_mask = ndimage.binary_fill_holes(footprint_mask)

            # Sample reference/current surface heights
            z_ref = self.sample_surface_z(
                ref_points,
                grid_xy,
                radius=self.surface_search_radius,
                fallback_radius=self.surface_fallback_radius,
                statistic="percentile90",
            ).reshape(len(y_coords), len(x_coords))

            z_cur = self.sample_surface_z(
                cur_points,
                grid_xy,
                radius=self.surface_search_radius,
                fallback_radius=self.surface_fallback_radius,
                statistic="percentile90",
            ).reshape(len(y_coords), len(x_coords))

            finite_mask = np.isfinite(z_ref) & np.isfinite(z_cur)

            # Note: the raw coordinates of Isaac ROS depth_pcl may be opposite to the world Z direction.
            # Therefore, abs(z_ref - z_cur) is used here to represent local defect thickness.
            repair_depth = np.abs(z_ref - z_cur)
            repair_mask = footprint_mask & finite_mask & (repair_depth >= self.min_repair_depth)

            # Remove isolated small regions and fill small holes
            repair_mask = ndimage.binary_opening(repair_mask, structure=np.ones((2, 2)))
            repair_mask = ndimage.binary_closing(repair_mask, structure=np.ones((3, 3)))
            repair_mask = ndimage.binary_fill_holes(repair_mask)
            repair_mask = repair_mask & finite_mask & (repair_depth >= self.min_repair_depth)

            valid_count = np.count_nonzero(repair_mask)
            if valid_count < self.scar_min_points:
                print(f"    Too few valid height-field cells: {valid_count}")
                return None

            z_lower = np.minimum(z_ref, z_cur)
            z_upper = np.maximum(z_ref, z_cur)

            cell_area = grid_resolution * grid_resolution
            estimated_volume = float(np.sum(repair_depth[repair_mask]) * cell_area)

            active_points = np.column_stack([
                xx[repair_mask],
                yy[repair_mask],
                0.5 * (z_lower[repair_mask] + z_upper[repair_mask]),
            ])
            center = np.mean(active_points, axis=0).tolist()
            min_coords = np.array([
                np.min(xx[repair_mask]),
                np.min(yy[repair_mask]),
                np.min(z_lower[repair_mask]),
            ])
            max_coords = np.array([
                np.max(xx[repair_mask]),
                np.max(yy[repair_mask]),
                np.max(z_upper[repair_mask]),
            ])
            extent = (max_coords - min_coords).tolist()

            mesh = self.create_mesh_from_heightfield(
                x_coords=x_coords,
                y_coords=y_coords,
                z_lower=z_lower,
                z_upper=z_upper,
                repair_mask=repair_mask,
                max_cells=25_000,
            )

            volume = HeightFieldRepairVolume(
                volume_id=volume_id,
                scar_id=scar_id,
                x_coords=x_coords,
                y_coords=y_coords,
                z_lower=z_lower,
                z_upper=z_upper,
                repair_mask=repair_mask,
                repair_depth=repair_depth,
                grid_resolution=grid_resolution,
                estimated_volume=estimated_volume,
                center=center,
                extent=extent,
                point_count=int(len(scar_points)),
                mesh=mesh,
            )
            return volume

        except Exception as e:
            print(f"    ✗ Height-field volume creation failed: {e}")
            return None

    def sample_surface_z(
        self,
        points: np.ndarray,
        query_xy: np.ndarray,
        radius: float,
        fallback_radius: float,
        statistic: str = "percentile90",
    ) -> np.ndarray:
        """
        Sample point cloud surface height at XY grid points.

        statistic:
        - percentile90: recommended; suppresses noise while remaining close to the visible surface
        - median: smoother
        - max: closer to the highest surface, but more sensitive to noise
        """
        if len(points) == 0 or len(query_xy) == 0:
            return np.full(len(query_xy), np.nan)

        tree2d = cKDTree(points[:, :2])
        neighbors = tree2d.query_ball_point(query_xy, r=radius, workers=-1)
        z_values = np.full(len(query_xy), np.nan, dtype=np.float64)

        for i, idxs in enumerate(neighbors):
            if len(idxs) == 0:
                continue

            z = points[idxs, 2]
            z = z[np.isfinite(z)]
            if len(z) == 0:
                continue

            if statistic == "max":
                z_values[i] = np.max(z)
            elif statistic == "median":
                z_values[i] = np.median(z)
            else:
                z_values[i] = np.percentile(z, 90)

        missing = ~np.isfinite(z_values)
        if np.any(missing):
            dist, idx = tree2d.query(query_xy[missing], k=1, workers=-1)
            can_fill = dist <= fallback_radius
            missing_indices = np.where(missing)[0]
            z_values[missing_indices[can_fill]] = points[idx[can_fill], 2]

        return z_values

    def create_mesh_from_heightfield(
        self,
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        z_lower: np.ndarray,
        z_upper: np.ndarray,
        repair_mask: np.ndarray,
        max_cells: int = 25_000,
    ) -> Optional[o3d.geometry.TriangleMesh]:
        """
        Approximate the height field as many small voxel columns for saving and visualization.
        WAAM path generation does not depend on this mesh.
        """
        try:
            active_indices = np.argwhere(repair_mask)
            if len(active_indices) == 0:
                return None

            if len(active_indices) > max_cells:
                step = int(np.ceil(len(active_indices) / max_cells))
                active_indices = active_indices[::step]
                print(f"    Too many mesh visualization cells; down-sampling display: step={step}")

            dx = np.median(np.diff(x_coords)) if len(x_coords) > 1 else self.grid_resolution
            dy = np.median(np.diff(y_coords)) if len(y_coords) > 1 else self.grid_resolution

            vertices = []
            triangles = []

            for row, col in active_indices:
                x = x_coords[col]
                y = y_coords[row]
                z0 = z_lower[row, col]
                z1 = z_upper[row, col]

                if not np.isfinite(z0) or not np.isfinite(z1) or abs(z1 - z0) < 1e-6:
                    continue

                x0, x1 = x - dx * 0.5, x + dx * 0.5
                y0, y1 = y - dy * 0.5, y + dy * 0.5
                zl, zu = min(z0, z1), max(z0, z1)

                base = len(vertices)
                vertices.extend([
                    [x0, y0, zl], [x1, y0, zl], [x1, y1, zl], [x0, y1, zl],
                    [x0, y0, zu], [x1, y0, zu], [x1, y1, zu], [x0, y1, zu],
                ])

                triangles.extend([
                    [base + 0, base + 1, base + 2], [base + 0, base + 2, base + 3],
                    [base + 4, base + 6, base + 5], [base + 4, base + 7, base + 6],
                    [base + 0, base + 4, base + 5], [base + 0, base + 5, base + 1],
                    [base + 1, base + 5, base + 6], [base + 1, base + 6, base + 2],
                    [base + 2, base + 6, base + 7], [base + 2, base + 7, base + 3],
                    [base + 3, base + 7, base + 4], [base + 3, base + 4, base + 0],
                ])

            if len(vertices) == 0:
                return None

            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64))
            mesh.triangles = o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int32))
            mesh.remove_duplicated_vertices()
            mesh.remove_duplicated_triangles()
            mesh.remove_degenerate_triangles()
            mesh.compute_vertex_normals()
            return mesh

        except Exception as e:
            print(f"    ⚠ Height-field mesh creation failed: {e}")
            return None

    # ------------------------------------------------------------------
    # 6. Save intermediate results
    # ------------------------------------------------------------------
    def save_repair_volumes(self) -> bool:
        """Save height-field repair volume information and visualization mesh."""
        print("\n6. Saving height-field repair volumes...")

        try:
            if not self.repair_volumes:
                print("  No repair volumes need to be saved")
                return True

            volume_info = []

            for i, volume in enumerate(self.repair_volumes):
                if volume.mesh is not None:
                    mesh_path = os.path.join(self.data_dir, f"repair_volume_heightfield_{i}.ply")
                    o3d.io.write_triangle_mesh(mesh_path, volume.mesh)
                    print(f"  ✓ Height-field repair volume mesh saved: {mesh_path}")

                npz_path = os.path.join(self.data_dir, f"repair_volume_heightfield_{i}.npz")
                np.savez_compressed(
                    npz_path,
                    x_coords=volume.x_coords,
                    y_coords=volume.y_coords,
                    z_lower=volume.z_lower,
                    z_upper=volume.z_upper,
                    repair_mask=volume.repair_mask,
                    repair_depth=volume.repair_depth,
                    grid_resolution=volume.grid_resolution,
                )
                print(f"  ✓ Height-field arrays saved: {npz_path}")

                volume_info.append({
                    "id": int(i),
                    "scar_id": int(volume.scar_id),
                    "method": "voxel_volume_reconstruction",
                    "estimated_volume": float(volume.estimated_volume),
                    "center": volume.center,
                    "extent": volume.extent,
                    "point_count": int(volume.point_count),
                    "grid_resolution": float(volume.grid_resolution),
                    "valid_cells": int(np.count_nonzero(volume.repair_mask)),
                })

            json_path = os.path.join(self.data_dir, "repair_volumes_heightfield_info.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "parameters": {
                        "grid_resolution": self.grid_resolution,
                        "surface_search_radius": self.surface_search_radius,
                        "surface_fallback_radius": self.surface_fallback_radius,
                        "footprint_radius": self.footprint_radius,
                        "min_repair_depth": self.min_repair_depth,
                    },
                    "timing_statistics": {
                        "voxel_volume_reconstruction_time_s": (
                            float(self.volume_reconstruction_time)
                            if self.volume_reconstruction_time is not None else None
                        ),
                        "volume_reconstruction_total_regions": (
                            int(self.volume_reconstruction_total_regions)
                            if self.volume_reconstruction_total_regions is not None else None
                        ),
                        "volume_reconstruction_success_count": (
                            int(self.volume_reconstruction_success_count)
                            if self.volume_reconstruction_success_count is not None else None
                        ),
                        "per_region_reconstruction_times": self.volume_reconstruction_per_region_times,
                    },
                    "repair_volumes": volume_info,
                }, f, indent=2, ensure_ascii=False)

            print(f"✓ Height-field volume information saved: {json_path}")
            return True

        except Exception as e:
            print(f"✗ Failed to save height-field repair volumes: {e}")
            return False

    def save_results(self) -> bool:
        """Save registered point clouds, difference point clouds, and defect information."""
        print("\n7. Save point cloud processing results...")

        try:
            if self.aligned_pcd is not None:
                aligned_path = os.path.join(self.data_dir, "aligned_pointcloud.ply")
                o3d.io.write_point_cloud(aligned_path, self.aligned_pcd)
                print(f"✓ Aligned point cloud saved: {aligned_path}")

            if self.diff_pcd is not None and len(self.diff_pcd.points) > 0:
                diff_path = os.path.join(self.data_dir, "difference_pointcloud.ply")
                o3d.io.write_point_cloud(diff_path, self.diff_pcd)
                print(f"✓ Merged difference point cloud saved: {diff_path}")

            if self.diff_from_current is not None and len(self.diff_from_current) > 0:
                p = o3d.geometry.PointCloud()
                p.points = o3d.utility.Vector3dVector(self.diff_from_current)
                path = os.path.join(self.data_dir, "diff_from_current.ply")
                o3d.io.write_point_cloud(path, p)
                print(f"✓ Difference point cloud present in current and absent in reference saved: {path}")

            if self.diff_from_reference is not None and len(self.diff_from_reference) > 0:
                p = o3d.geometry.PointCloud()
                p.points = o3d.utility.Vector3dVector(self.diff_from_reference)
                path = os.path.join(self.data_dir, "diff_from_reference.ply")
                o3d.io.write_point_cloud(path, p)
                print(f"✓ Difference point cloud present in reference and absent in current saved: {path}")

            scar_info_path = os.path.join(self.data_dir, "scar_info_voxel.json")
            with open(scar_info_path, "w", encoding="utf-8") as f:
                json.dump({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "parameters": {
                        "voxel_size": self.voxel_size,
                        "diff_threshold": self.diff_threshold,
                        "scar_min_points": self.scar_min_points,
                    },
                    "transformation_matrix": self.transformation.tolist() if self.transformation is not None else None,
                    "timing_statistics": {
                        "preprocessing_and_setup_time_s": float(self.icp_preprocessing_time) if self.icp_preprocessing_time is not None else None,
                        "icp_only_registration_time_s": float(self.icp_registration_time) if self.icp_registration_time is not None else None,
                        "total_registration_stage_time_s": float(self.registration_stage_time) if self.registration_stage_time is not None else None,
                        "dbscan_clustering_time_s": float(self.clustering_time) if self.clustering_time is not None else None,
                        "total_defect_detection_stage_time_s": float(self.defect_detection_stage_time) if self.defect_detection_stage_time is not None else None,
                        "voxel_volume_reconstruction_time_s": (
                            float(self.volume_reconstruction_time)
                            if self.volume_reconstruction_time is not None else None
                        ),
                    },
                    "clustering_statistics": {
                        "method": self.clustering_method,
                        "input_points": int(self.clustering_input_points) if self.clustering_input_points is not None else None,
                        "noise_points": int(self.clustering_noise_points) if self.clustering_noise_points is not None else None,
                    },
                    "volume_reconstruction_statistics": {
                        "method": "voxel_volume_reconstruction",
                        "total_regions": (
                            int(self.volume_reconstruction_total_regions)
                            if self.volume_reconstruction_total_regions is not None else None
                        ),
                        "success_count": (
                            int(self.volume_reconstruction_success_count)
                            if self.volume_reconstruction_success_count is not None else None
                        ),
                        "per_region_reconstruction_times": self.volume_reconstruction_per_region_times,
                    },
                    "scar_regions": self.scar_regions,
                    "diff_statistics": {
                        "points_from_current": int(len(self.diff_from_current)) if self.diff_from_current is not None else 0,
                        "points_from_reference": int(len(self.diff_from_reference)) if self.diff_from_reference is not None else 0,
                    },
                }, f, indent=2, ensure_ascii=False)

            print(f"✓ Defect information saved: {scar_info_path}")
            return True

        except Exception as e:
            print(f"✗ Failed to save processing results: {e}")
            return False

    # ------------------------------------------------------------------
    # 8. Height-field-based WAAM slicing
    # ------------------------------------------------------------------
    def slice_all_for_waam_heightfield(
        self,
        layer_height: Optional[float] = None,
        bead_width: Optional[float] = None,
    ) -> Dict[int, List[dict]]:
        """Generate WAAM sliced paths for all height-field repair volumes."""
        print("\n8. Generating WAAM Zigzag slices based on the height field...")

        if layer_height is None:
            layer_height = self.layer_height
        if bead_width is None:
            bead_width = self.bead_width

        if not self.repair_volumes:
            print("  No repair volumes need slicing")
            return {}

        all_slices = {}

        for volume in self.repair_volumes:
            print(f"\n  📊 Slicing repair volume {volume.volume_id}...")
            slices = self.slice_heightfield_volume(volume, layer_height, bead_width)

            if slices:
                all_slices[volume.volume_id] = slices
                total_path = sum(s["total_length"] for s in slices)
                print("    ✓ Slicing completed")
                print(f"      Number of layers: {len(slices)}")
                print(f"      Total path length: {total_path:.4f} m")
            else:
                print(f"    ⚠ Volume {volume.volume_id} generated no valid path")

        print("\n  ✓ All volume slicing completed")
        print(f"    Successful slices: {len(all_slices)}/{len(self.repair_volumes)}")
        return all_slices

    def slice_heightfield_volume(
        self,
        volume: HeightFieldRepairVolume,
        layer_height: float,
        bead_width: float,
    ) -> List[dict]:
        """Slice a single height-field volume layer by layer."""
        mask = volume.repair_mask
        if np.count_nonzero(mask) == 0:
            return []

        z_min = float(np.nanmin(volume.z_lower[mask]))
        z_max = float(np.nanmax(volume.z_upper[mask]))
        total_height = z_max - z_min

        if total_height <= 0:
            return []

        num_layers = max(1, int(np.ceil(total_height / layer_height)))
        print(f"    Original coordinate Z range: {z_min:.6f} ~ {z_max:.6f} m")
        print(f"    Total thickness: {total_height * 1000:.2f} mm")
        print(f"    Layer height: {layer_height * 1000:.2f} mm")
        print(f"    Number of layers: {num_layers}")

        slices = []
        for layer_idx in range(num_layers):
            z_layer = z_min + (layer_idx + 0.5) * layer_height
            z_layer = min(z_layer, z_max)

            active_layer_mask = (
                mask
                & np.isfinite(volume.z_lower)
                & np.isfinite(volume.z_upper)
                & (volume.z_lower <= z_layer)
                & (z_layer <= volume.z_upper)
            )

            if np.count_nonzero(active_layer_mask) == 0:
                continue

            active_layer_mask = ndimage.binary_closing(active_layer_mask, structure=np.ones((3, 3)))
            active_layer_mask = ndimage.binary_fill_holes(active_layer_mask)
            active_layer_mask = active_layer_mask & mask

            paths = self.generate_zigzag_paths_from_mask(
                x_coords=volume.x_coords,
                y_coords=volume.y_coords,
                active_mask=active_layer_mask,
                bead_width=bead_width,
                grid_resolution=volume.grid_resolution,
            )

            if not paths:
                continue

            total_length = self.calculate_total_length(paths)
            slice_info = {
                "layer": int(layer_idx),
                "z_height": float(z_layer),
                "paths": paths,
                "total_length": float(total_length),
                "active_cells": int(np.count_nonzero(active_layer_mask)),
            }
            slices.append(slice_info)

            if layer_idx % 5 == 0 or layer_idx == num_layers - 1:
                print(
                    f"    Layer {layer_idx:3d}: z={z_layer:.6f}, "
                    f"cells={np.count_nonzero(active_layer_mask):,}, "
                    f"segments={len(paths):,}, length={total_length:.4f} m"
                )

        return slices

    def generate_zigzag_paths_from_mask(
        self,
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        active_mask: np.ndarray,
        bead_width: float,
        grid_resolution: float,
    ) -> List[List[List[float]]]:
        """
        Generate Zigzag line segments inside the binary active region.

        Difference from the old version:
        - Old version: generated paths directly from the bounding rectangle of contour points
        - New version: generates line segments only inside the true defect region where active_mask=True
        """
        if active_mask is None or np.count_nonzero(active_mask) == 0:
            return []

        ny, nx = active_mask.shape
        row_step = max(1, int(round(bead_width / max(grid_resolution, 1e-9))))
        paths = []
        line_count = 0

        rows = list(range(0, ny, row_step))
        if rows[-1] != ny - 1:
            rows.append(ny - 1)

        for row in rows:
            row_mask = active_mask[row]
            if not np.any(row_mask):
                continue

            spans = self.find_true_spans(row_mask)
            if not spans:
                continue

            # Alternate Zigzag direction
            left_to_right = (line_count % 2 == 0)
            if not left_to_right:
                spans = spans[::-1]

            y = float(y_coords[row])
            for start_col, end_col in spans:
                x_start = float(x_coords[start_col])
                x_end = float(x_coords[end_col])

                if abs(x_end - x_start) < self.min_segment_length:
                    continue

                if left_to_right:
                    segment = [[x_start, y], [x_end, y]]
                else:
                    segment = [[x_end, y], [x_start, y]]

                paths.append(segment)

            line_count += 1

        # If horizontal scanning generates no paths, try vertical scanning as a fallback
        if not paths:
            paths = self.generate_vertical_fallback_paths(
                x_coords=x_coords,
                y_coords=y_coords,
                active_mask=active_mask,
                bead_width=bead_width,
                grid_resolution=grid_resolution,
            )

        return paths

    def find_true_spans(self, row_mask: np.ndarray) -> List[Tuple[int, int]]:
        """Find continuous True spans in one row of a Boolean array."""
        spans = []
        in_span = False
        start = 0

        for i, val in enumerate(row_mask):
            if val and not in_span:
                in_span = True
                start = i
            elif not val and in_span:
                end = i - 1
                spans.append((start, end))
                in_span = False

        if in_span:
            spans.append((start, len(row_mask) - 1))

        return spans

    def generate_vertical_fallback_paths(
        self,
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        active_mask: np.ndarray,
        bead_width: float,
        grid_resolution: float,
    ) -> List[List[List[float]]]:
        """Generate fallback paths along the Y direction when horizontal Zigzag fails."""
        ny, nx = active_mask.shape
        col_step = max(1, int(round(bead_width / max(grid_resolution, 1e-9))))
        paths = []
        line_count = 0

        cols = list(range(0, nx, col_step))
        if cols[-1] != nx - 1:
            cols.append(nx - 1)

        for col in cols:
            col_mask = active_mask[:, col]
            if not np.any(col_mask):
                continue

            spans = self.find_true_spans(col_mask)
            if not spans:
                continue

            bottom_to_top = (line_count % 2 == 0)
            if not bottom_to_top:
                spans = spans[::-1]

            x = float(x_coords[col])
            for start_row, end_row in spans:
                y_start = float(y_coords[start_row])
                y_end = float(y_coords[end_row])

                if abs(y_end - y_start) < self.min_segment_length:
                    continue

                if bottom_to_top:
                    segment = [[x, y_start], [x, y_end]]
                else:
                    segment = [[x, y_end], [x, y_start]]

                paths.append(segment)

            line_count += 1

        return paths

    def calculate_total_length(self, paths: List[List[List[float]]]) -> float:
        """Calculate the total path length."""
        total_length = 0.0
        for path in paths:
            if len(path) < 2:
                continue
            p1 = np.array(path[0], dtype=float)
            p2 = np.array(path[1], dtype=float)
            total_length += float(np.linalg.norm(p2 - p1))
        return total_length

    # ------------------------------------------------------------------
    # 9. Export WAAM JSON
    # ------------------------------------------------------------------
    def export_waam_slices_simple(
        self,
        all_slices: Dict[int, List[dict]],
        output_dir: Optional[str] = None,
        x_offset: Optional[float] = None,
        z_base: Optional[float] = None,
        z_sign: Optional[float] = None,
        reverse_layers_on_export: Optional[bool] = None,
    ) -> bool:
        """
        Export WAAM JSON that can be read by the Isaac Sim main program.

        By default, keep the coordinate transformation from your original third script:
        z_height_transformed = -z_height_original + 2.005
        x_transformed = x_original - 1.1
        layers_list.reverse()
        """
        print("\n9. Exporting WAAM JSON paths...")

        if output_dir is None:
            output_dir = os.path.join(self.data_dir, "waam_slices_simple")
        os.makedirs(output_dir, exist_ok=True)

        if x_offset is None:
            x_offset = self.export_x_offset
        if z_base is None:
            z_base = self.export_z_base
        if z_sign is None:
            z_sign = self.export_z_sign
        if reverse_layers_on_export is None:
            reverse_layers_on_export = self.reverse_layers_on_export

        try:
            if not all_slices:
                print("  No slicing data available for export")
                return False

            for volume_idx, slices in all_slices.items():
                volume_data = {
                    "volume_id": int(volume_idx),
                    "total_layers": int(len(slices)),
                    "layer_height": float(self.layer_height),
                    "bead_width": float(self.bead_width),
                    "fill_pattern": "voxel_clipped_zigzag",
                    "coordinate_transform": {
                        "x_transformed": "x_original + x_offset",
                        "x_offset": float(x_offset),
                        "y_transformed": "y_original",
                        "z_transformed": "z_sign * z_original + z_base",
                        "z_sign": float(z_sign),
                        "z_base": float(z_base),
                        "reverse_layers_on_export": bool(reverse_layers_on_export),
                    },
                    "layers": [],
                }

                layers_list = []

                for slice_data in slices:
                    z_height_original = float(slice_data["z_height"])
                    z_height_transformed = float(z_sign * z_height_original + z_base)

                    transformed_paths = []
                    for path in slice_data["paths"]:
                        transformed_path = []
                        for point in path:
                            x_original, y_original = float(point[0]), float(point[1])
                            x_transformed = x_original + x_offset
                            transformed_path.append([x_transformed, y_original])
                        transformed_paths.append(transformed_path)

                    layer_info = {
                        "layer_original": int(slice_data["layer"]),
                        "z_height_original": z_height_original,
                        "z_height": z_height_transformed,
                        "paths": transformed_paths,
                        "path_length": float(slice_data["total_length"]),
                        "active_cells": int(slice_data.get("active_cells", 0)),
                    }
                    layers_list.append(layer_info)

                if reverse_layers_on_export:
                    layers_list.reverse()

                for new_layer_idx, layer_info in enumerate(layers_list):
                    layer_info["layer"] = int(new_layer_idx)
                    volume_data["layers"].append(layer_info)

                output_path = os.path.join(output_dir, f"volume_{volume_idx}_waam.json")
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(volume_data, f, indent=2, ensure_ascii=False)

                if layers_list:
                    first_z = layers_list[0]["z_height"]
                    last_z = layers_list[-1]["z_height"]
                    total_path = sum(layer["path_length"] for layer in layers_list)
                    print(f"  ✓ Volume {volume_idx} WAAM data saved: {output_path}")
                    print(f"    Total layers: {len(layers_list)}")
                    print(f"    Exported Z: layer 0={first_z:.6f} m, last layer={last_z:.6f} m")
                    print(f"    Total path length: {total_path:.4f} m")

            print("✓ WAAM JSON export completed")
            print(f"  Output directory: {output_dir}")
            return True

        except Exception as e:
            print(f"✗ Failed to export WAAM JSON: {e}")
            return False

    # ------------------------------------------------------------------
    # 10. Visualization
    # ------------------------------------------------------------------
    def visualize_results_with_heightfield(self) -> None:
        """Visualize the reference point cloud, current point cloud, difference points, and height-field repair volumes."""
        print("\n10. Visualizing results...")

        try:
            geometries = []

            if self.reference_processed is not None:
                ref_vis = copy.deepcopy(self.reference_processed)
                ref_vis.paint_uniform_color([0.5, 0.5, 0.5])
                geometries.append(ref_vis)

            if self.aligned_pcd is not None:
                cur_vis = copy.deepcopy(self.aligned_pcd)
                cur_vis.paint_uniform_color([0.0, 0.8, 0.0])
                geometries.append(cur_vis)

            if self.diff_from_reference is not None and len(self.diff_from_reference) > 0:
                diff_ref = o3d.geometry.PointCloud()
                diff_ref.points = o3d.utility.Vector3dVector(self.diff_from_reference)
                diff_ref.paint_uniform_color([1.0, 1.0, 0.0])
                geometries.append(diff_ref)

            colors = [
                [1.0, 0.0, 0.0],
                [0.0, 0.3, 1.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
                [1.0, 0.5, 0.0],
            ]

            for i, volume in enumerate(self.repair_volumes):
                if volume.mesh is not None:
                    mesh_vis = copy.deepcopy(volume.mesh)
                    mesh_vis.paint_uniform_color(colors[i % len(colors)])
                    geometries.append(mesh_vis)

                center = volume.center
                sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.003)
                sphere.translate(center)
                sphere.paint_uniform_color([1.0, 0.0, 0.0])
                geometries.append(sphere)

            if not geometries:
                print("  No objects to visualize")
                return

            print("  Gray: complete reference workpiece")
            print("  Green: registered current damaged workpiece")
            print("  Yellow: missing points present in reference and absent in current")
            print("  Colored voxels: repair volume reconstructed by the height-field method")

            o3d.visualization.draw_geometries(
                geometries,
                window_name="Voxel defect reconstruction and WAAM path generation input",
                width=1100,
                height=800,
                left=50,
                top=50,
            )

            print("✓ Visualization completed")

        except Exception as e:
            print(f"✗ Visualization failed: {e}")

    # ------------------------------------------------------------------
    # 11. Full pipeline
    # ------------------------------------------------------------------
    def run_full_pipeline(
        self,
        visualize: bool = True,
        layer_height: Optional[float] = None,
        bead_width: Optional[float] = None,
    ) -> bool:
        """Run the full processing pipeline."""
        print("\nStarting the full point cloud processing pipeline...")
        print("-" * 72)

        if layer_height is not None:
            self.layer_height = layer_height
        if bead_width is not None:
            self.bead_width = bead_width

        # 1. Load point clouds
        if not self.load_pointclouds():
            return False

        # 2. ICP registration
        if not self.icp_registration():
            return False

        # 3. Bidirectional differences
        if not self.compute_bidirectional_differences():
            return False

        # 4. Defect detection
        if not self.detect_scar_regions(use_reference_missing_only=True):
            print("⚠ No valid defect region detected; pipeline stopped")
            self.save_results()
            return False

        # 5. Voxel volume reconstruction
        if not self.reconstruct_repair_volumes_voxel():
            print("⚠ Voxel repair volume reconstruction failed; pipeline stopped")
            self.save_results()
            return False

        # 6. Save volumes
        self.save_voxel_repair_volumes()

        # 7. Save point cloud processing results
        self.save_results()

        # 8. WAAM slicing
        self.waam_slices = self.slice_all_for_waam_voxel(
            layer_height=self.layer_height,
            bead_width=self.bead_width,
        )

        # 9. Export JSON
        if self.waam_slices:
            self.export_waam_slices_simple(self.waam_slices)
        else:
            print("⚠ No WAAM slices generated; JSON will not be exported")

        # 10. Visualization
        if visualize:
            self.visualize_results_with_heightfield()

        print("\n" + "=" * 72)
        print("Point cloud processing completed")

        if self.waam_slices:
            print("\nWAAM slicing statistics:")
            for volume_idx, slices in self.waam_slices.items():
                total_path = sum(s["total_length"] for s in slices)
                print(f"  Volume {volume_idx}: {len(slices)} layers, total path {total_path:.4f} m")

        print("=" * 72)
        return bool(self.waam_slices)


def main():
    processor = PointCloudProcessor("./saved_pointclouds")

    # The default layer_height and bead_width are the same as in the original code: both are 5 mm.
    # To increase path resolution, change them to 0.002 / 0.003, for example:
    # processor.run_full_pipeline(visualize=True, layer_height=0.002, bead_width=0.003)
    processor.run_full_pipeline(
        visualize=True,
        layer_height=0.005,
        bead_width=0.005,
    )


if __name__ == "__main__":
    main()
