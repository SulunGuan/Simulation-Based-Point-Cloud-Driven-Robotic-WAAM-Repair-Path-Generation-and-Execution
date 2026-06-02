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
    """内部使用的高度场修复体积。"""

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


class PointCloudProcessor:
    def __init__(self, data_dir: str = "./saved_pointclouds"):
        self.data_dir = data_dir
        self.reference_path = os.path.join(data_dir, "reference_pointcloud.ply")
        self.current_path = os.path.join(data_dir, "current_pointcloud.ply")

        # -------------------------
        # 点云处理参数
        # -------------------------
        self.voxel_size = 0.001             # 1 mm，下采样尺寸
        self.diff_threshold = 0.0015        # 1.5 mm，差异阈值
        self.scar_min_points = 20           # 有效疤痕最少点数
        self.max_scar_center_distance = 2.5 # 过滤离原点过远的异常聚类

        # -------------------------
        # 高度场重建参数
        # -------------------------
        self.grid_resolution = 0.0015       # 高度场网格分辨率，建议 1~2 mm
        self.surface_search_radius = 0.004  # 查找 reference/current 表面高度的邻域半径，4 mm
        self.surface_fallback_radius = 0.010# 邻域无点时，允许最近邻回退半径，10 mm
        self.footprint_radius = 0.006       # 缺损 footprint 膨胀半径，6 mm
        self.region_padding = 0.006         # 每个疤痕局部区域外扩，6 mm
        self.min_repair_depth = 0.0015      # 小于该深度不认为需要修复
        self.max_grid_points_per_region = 1_200_000

        # -------------------------
        # WAAM 工艺/路径参数
        # -------------------------
        self.layer_height = 0.005           # 5 mm
        self.bead_width = 0.005             # 5 mm
        self.min_segment_length = 0.003     # 小于 3 mm 的 Zigzag 段忽略

        # -------------------------
        # 导出到 Isaac Sim 的坐标变换参数
        # 保持你原第三段代码中的转换逻辑：
        # x_transformed = x_original - 1.1
        # z_transformed = -z_original + 2.005
        # layers_list.reverse()
        # -------------------------
        self.export_x_offset = -1.1
        self.export_z_base = 2.005
        self.export_z_sign = -1.0
        self.reverse_layers_on_export = True

        # -------------------------
        # 运行中间结果
        # -------------------------
        self.reference_pcd = None
        self.current_pcd = None
        self.reference_processed = None
        self.current_processed = None
        self.aligned_pcd = None
        self.diff_pcd = None
        self.transformation = None

        self.diff_from_current = None    # 当前有，参考无
        self.diff_from_reference = None  # 参考有，当前无，修复时最重要

        self.scar_regions = []
        self.scar_clusters = []
        self.repair_volumes: List[HeightFieldRepairVolume] = []
        self.repair_meshes: List[o3d.geometry.TriangleMesh] = []
        self.waam_slices: Dict[int, List[dict]] = {}

        print("=" * 72)
        print("Point Cloud Processor - 高度场法曲面缺损重建 + WAAM Zigzag 切片")
        print(f"数据目录: {self.data_dir}")
        print(f"输入参考点云: {os.path.basename(self.reference_path)}")
        print(f"输入当前点云: {os.path.basename(self.current_path)}")
        print("主要参数:")
        print(f"  voxel_size: {self.voxel_size * 1000:.1f} mm")
        print(f"  diff_threshold: {self.diff_threshold * 1000:.1f} mm")
        print(f"  grid_resolution: {self.grid_resolution * 1000:.1f} mm")
        print(f"  layer_height: {self.layer_height * 1000:.1f} mm")
        print(f"  bead_width: {self.bead_width * 1000:.1f} mm")
        print("=" * 72)

    # ------------------------------------------------------------------
    # 1. 点云加载与预处理
    # ------------------------------------------------------------------
    def load_pointclouds(self) -> bool:
        """加载 reference/current 点云。"""
        print("\n1. 加载点云文件...")

        if not os.path.exists(self.reference_path):
            print(f"✗ 参考点云文件不存在: {self.reference_path}")
            return False

        if not os.path.exists(self.current_path):
            print(f"✗ 当前点云文件不存在: {self.current_path}")
            return False

        try:
            self.reference_pcd = o3d.io.read_point_cloud(self.reference_path)
            self.current_pcd = o3d.io.read_point_cloud(self.current_path)

            if self.reference_pcd is None or len(self.reference_pcd.points) == 0:
                print("✗ 参考点云加载失败或为空")
                return False

            if self.current_pcd is None or len(self.current_pcd.points) == 0:
                print("✗ 当前点云加载失败或为空")
                return False

            print(f"✓ 参考点云已加载: {len(self.reference_pcd.points):,} 个点")
            print(f"✓ 当前点云已加载: {len(self.current_pcd.points):,} 个点")
            return True

        except Exception as e:
            print(f"✗ 加载点云失败: {e}")
            return False

    def preprocess(self, pcd: o3d.geometry.PointCloud, description: str = "") -> o3d.geometry.PointCloud:
        """点云预处理：下采样 + 统计离群点去除。"""
        if pcd is None or len(pcd.points) == 0:
            return pcd

        original_count = len(pcd.points)

        try:
            down_pcd = pcd.voxel_down_sample(self.voxel_size)
            cl, ind = down_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            filtered_pcd = down_pcd.select_by_index(ind)

            filtered_count = len(filtered_pcd.points)
            reduction = (original_count - filtered_count) / max(original_count, 1) * 100.0

            print(f"  {description}预处理: {original_count:,} -> {filtered_count:,} 个点")
            print(f"    减少: {reduction:.1f}%")
            return filtered_pcd

        except Exception as e:
            print(f"  {description}预处理失败，返回原点云: {e}")
            return pcd

    # ------------------------------------------------------------------
    # 2. ICP 配准
    # ------------------------------------------------------------------
    def icp_registration(self) -> bool:
        """将当前点云配准到参考点云坐标系。"""
        print("\n2. 执行 ICP 点云配准...")

        if self.reference_pcd is None or self.current_pcd is None:
            print("✗ 点云未加载，无法配准")
            return False

        start_time = time.time()

        try:
            self.reference_processed = self.preprocess(self.reference_pcd, "参考")
            self.current_processed = self.preprocess(self.current_pcd, "当前")

            source_down = self.current_processed.voxel_down_sample(self.voxel_size * 2)
            target_down = self.reference_processed.voxel_down_sample(self.voxel_size * 2)

            if len(source_down.points) < 10 or len(target_down.points) < 10:
                print("✗ 点云点数过少，无法 ICP")
                return False

            source_down.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30)
            )
            target_down.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30)
            )

            threshold = 0.02
            trans_init = np.identity(4)

            reg_p2p = o3d.pipelines.registration.registration_icp(
                source_down,
                target_down,
                threshold,
                trans_init,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
            )

            self.transformation = reg_p2p.transformation
            self.aligned_pcd = copy.deepcopy(self.current_processed)
            self.aligned_pcd.transform(self.transformation)

            process_time = time.time() - start_time

            print("✓ ICP 配准完成")
            print(f"  配准分数 fitness: {reg_p2p.fitness:.4f}")
            print(f"  RMSE: {reg_p2p.inlier_rmse:.6f} m")
            print(f"  处理时间: {process_time:.3f} s")

            if reg_p2p.fitness < 0.3:
                print("⚠ 警告: ICP fitness 较低，后续缺损检测可能不稳定")

            return True

        except Exception as e:
            print(f"✗ ICP 配准失败: {e}")
            return False

    # ------------------------------------------------------------------
    # 3. 双向差异检测
    # ------------------------------------------------------------------
    def compute_bidirectional_differences(self) -> bool:
        """计算 current -> reference 和 reference -> current 的双向差异。"""
        print("\n3. 计算双向点云差异...")

        if self.reference_processed is None or self.aligned_pcd is None:
            print("✗ 点云未对齐，无法计算差异")
            return False

        try:
            ref_points = np.asarray(self.reference_processed.points)
            cur_points = np.asarray(self.aligned_pcd.points)

            if len(ref_points) == 0 or len(cur_points) == 0:
                print("✗ 输入点云为空，无法计算差异")
                return False

            ref_tree = cKDTree(ref_points)
            cur_tree = cKDTree(cur_points)

            print(f"  当前点云 -> 参考点云: {len(cur_points):,} 个点")
            dist_cur_to_ref, _ = ref_tree.query(cur_points, k=1, workers=-1)
            current_mask = dist_cur_to_ref > self.diff_threshold
            self.diff_from_current = cur_points[current_mask]

            print(f"  参考点云 -> 当前点云: {len(ref_points):,} 个点")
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

            print(f"✓ 双向差异检测完成")
            print(f"  当前有、参考无: {len(self.diff_from_current):,} 个点")
            print(f"  参考有、当前无: {len(self.diff_from_reference):,} 个点  ← 修复主依据")
            print(f"  合计差异点: {len(merged):,} 个")

            if len(self.diff_from_reference) < self.scar_min_points:
                print("⚠ 警告: reference->current 差异点较少，可能没有明显缺损或阈值过大")

            return True

        except Exception as e:
            print(f"✗ 双向差异计算失败: {e}")
            return False

    # ------------------------------------------------------------------
    # 4. 疤痕区域检测
    # ------------------------------------------------------------------
    def detect_scar_regions(self, use_reference_missing_only: bool = True) -> bool:
        """
        DBSCAN 聚类检测缺损区域。

        use_reference_missing_only=True 时，只使用“参考有、当前无”的点，
        更符合修复任务含义。
        """
        print("\n4. 检测疤痕/缺损区域...")

        if use_reference_missing_only and self.diff_from_reference is not None and len(self.diff_from_reference) > 0:
            points_for_clustering = self.diff_from_reference
            print("  聚类输入: 仅使用 reference 有、current 无的差异点")
        elif self.diff_pcd is not None and len(self.diff_pcd.points) > 0:
            points_for_clustering = np.asarray(self.diff_pcd.points)
            print("  聚类输入: 使用全部双向差异点")
        else:
            print("  差异点为空，无法检测缺损")
            return False

        if len(points_for_clustering) < self.scar_min_points:
            print(f"  差异点太少: {len(points_for_clustering)} < {self.scar_min_points}")
            return False

        try:
            diff_pcd_for_cluster = o3d.geometry.PointCloud()
            diff_pcd_for_cluster.points = o3d.utility.Vector3dVector(points_for_clustering)

            eps = 0.01
            min_points = 10
            labels = np.array(
                diff_pcd_for_cluster.cluster_dbscan(
                    eps=eps,
                    min_points=min_points,
                    print_progress=False,
                )
            )

            num_clusters = labels.max() + 1 if labels.max() >= 0 else 0
            print(f"  DBSCAN 发现 {num_clusters} 个聚类")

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
                        f"  ⚠ 忽略聚类 {cluster_id}: 中心距离 "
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

                print(f"  缺损区域 {cluster_id}:")
                print(f"    点数: {len(cluster_points):,}")
                print(f"    中心: [{center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f}]")
                print(f"    尺寸: [{extent[0]:.4f}, {extent[1]:.4f}, {extent[2]:.4f}] m")

            print("\n  ✓ 缺损检测完成")
            print(f"    有效缺损区域: {len(self.scar_regions)}")
            print(f"    过滤掉远距离聚类: {filtered_out_count}")

            return len(self.scar_regions) > 0

        except Exception as e:
            print(f"✗ 疤痕/缺损检测失败: {e}")
            return False

    def check_if_linear(self, eigenvalues: np.ndarray) -> bool:
        """根据 PCA 特征值判断区域是否偏线性。"""
        if len(eigenvalues) < 3:
            return False

        e = np.maximum(np.asarray(eigenvalues, dtype=float), 1e-12)
        ratio1 = e[0] / e[1]
        ratio2 = e[1] / e[2]
        return bool(ratio1 > 3.0 and ratio2 < 2.0)

    # ------------------------------------------------------------------
    # 5. 高度场修复体积重建
    # ------------------------------------------------------------------
    def reconstruct_repair_volumes_heightfield(self) -> bool:
        """使用 reference/current 双表面高度场重建修复体积。"""
        print("\n5. 高度场法重建缺损修复体积...")

        if not self.scar_regions or not self.scar_clusters:
            print("  没有缺损区域需要重建")
            return False

        if self.reference_processed is None or self.aligned_pcd is None:
            print("✗ 点云未准备好，无法高度场重建")
            return False

        ref_points = np.asarray(self.reference_processed.points)
        cur_points = np.asarray(self.aligned_pcd.points)

        self.repair_volumes = []
        self.repair_meshes = []

        for scar_idx, cluster_points in enumerate(self.scar_clusters):
            print(f"\n  🔧 重建缺损区域 {scar_idx}...")
            volume = self.create_heightfield_volume(
                volume_id=len(self.repair_volumes),
                scar_id=scar_idx,
                scar_points=cluster_points,
                ref_points=ref_points,
                cur_points=cur_points,
            )

            if volume is not None:
                self.repair_volumes.append(volume)
                if volume.mesh is not None:
                    self.repair_meshes.append(volume.mesh)

                print(f"    ✓ 高度场体积完成")
                print(f"      网格尺寸: {len(volume.x_coords)} x {len(volume.y_coords)}")
                print(f"      有效填充单元: {np.count_nonzero(volume.repair_mask):,}")
                print(f"      估计体积: {volume.estimated_volume:.9f} m³")
            else:
                print(f"    ⚠ 缺损区域 {scar_idx} 高度场重建失败")

        print("\n  ✓ 高度场重建完成")
        print(f"    成功重建体积: {len(self.repair_volumes)}")

        return len(self.repair_volumes) > 0

    def create_heightfield_volume(
        self,
        volume_id: int,
        scar_id: int,
        scar_points: np.ndarray,
        ref_points: np.ndarray,
        cur_points: np.ndarray,
    ) -> Optional[HeightFieldRepairVolume]:
        """为一个缺损区域建立局部 XY 高度场。"""
        try:
            if len(scar_points) < self.scar_min_points:
                print("    点数不足，跳过")
                return None

            xy = scar_points[:, :2]
            min_xy = np.min(xy, axis=0) - self.region_padding
            max_xy = np.max(xy, axis=0) + self.region_padding

            x_coords = np.arange(min_xy[0], max_xy[0] + self.grid_resolution * 0.5, self.grid_resolution)
            y_coords = np.arange(min_xy[1], max_xy[1] + self.grid_resolution * 0.5, self.grid_resolution)

            if len(x_coords) < 2 or len(y_coords) < 2:
                print("    局部区域太小，无法建立高度场")
                return None

            total_grid_points = len(x_coords) * len(y_coords)
            if total_grid_points > self.max_grid_points_per_region:
                scale = np.sqrt(total_grid_points / self.max_grid_points_per_region)
                old_res = self.grid_resolution
                local_grid_resolution = old_res * scale
                print(
                    f"    ⚠ 网格过大({total_grid_points:,})，临时放大分辨率: "
                    f"{old_res*1000:.2f}mm -> {local_grid_resolution*1000:.2f}mm"
                )
                x_coords = np.arange(min_xy[0], max_xy[0] + local_grid_resolution * 0.5, local_grid_resolution)
                y_coords = np.arange(min_xy[1], max_xy[1] + local_grid_resolution * 0.5, local_grid_resolution)
                grid_resolution = local_grid_resolution
            else:
                grid_resolution = self.grid_resolution

            xx, yy = np.meshgrid(x_coords, y_coords, indexing="xy")
            grid_xy = np.column_stack([xx.ravel(), yy.ravel()])

            # footprint：只在缺损点投影附近计算修复区域，避免退化成外接矩形
            footprint_tree = cKDTree(xy)
            footprint_dist, _ = footprint_tree.query(grid_xy, k=1, workers=-1)
            footprint_mask = footprint_dist.reshape(len(y_coords), len(x_coords)) <= self.footprint_radius

            # 轻微形态学闭运算，填补 footprint 中的小孔
            footprint_mask = ndimage.binary_closing(footprint_mask, structure=np.ones((3, 3)))
            footprint_mask = ndimage.binary_fill_holes(footprint_mask)

            # 采样 reference/current 表面高度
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

            # 注意：Isaac ROS depth_pcl 的原始坐标可能与世界 Z 方向相反。
            # 因此这里用 abs(z_ref - z_cur) 表示局部缺损厚度。
            repair_depth = np.abs(z_ref - z_cur)
            repair_mask = footprint_mask & finite_mask & (repair_depth >= self.min_repair_depth)

            # 清理孤立小块，并填补小孔
            repair_mask = ndimage.binary_opening(repair_mask, structure=np.ones((2, 2)))
            repair_mask = ndimage.binary_closing(repair_mask, structure=np.ones((3, 3)))
            repair_mask = ndimage.binary_fill_holes(repair_mask)
            repair_mask = repair_mask & finite_mask & (repair_depth >= self.min_repair_depth)

            valid_count = np.count_nonzero(repair_mask)
            if valid_count < self.scar_min_points:
                print(f"    有效高度场单元过少: {valid_count}")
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
            print(f"    ✗ 高度场体积创建失败: {e}")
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
        在 XY 网格点上采样点云表面高度。

        statistic:
        - percentile90：推荐，用于抑制噪声，同时接近可见表面
        - median：更平滑
        - max：更贴近最高表面，但更容易受噪声影响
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
        将高度场近似成很多小体素柱，用于保存和可视化。
        WAAM 路径生成不依赖这个 mesh。
        """
        try:
            active_indices = np.argwhere(repair_mask)
            if len(active_indices) == 0:
                return None

            if len(active_indices) > max_cells:
                step = int(np.ceil(len(active_indices) / max_cells))
                active_indices = active_indices[::step]
                print(f"    mesh 可视化单元过多，降采样显示: step={step}")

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
            print(f"    ⚠ 高度场 mesh 创建失败: {e}")
            return None

    # ------------------------------------------------------------------
    # 6. 保存中间结果
    # ------------------------------------------------------------------
    def save_repair_volumes(self) -> bool:
        """保存高度场修复体积信息和可视化 mesh。"""
        print("\n6. 保存高度场修复体积...")

        try:
            if not self.repair_volumes:
                print("  没有修复体积需要保存")
                return True

            volume_info = []

            for i, volume in enumerate(self.repair_volumes):
                if volume.mesh is not None:
                    mesh_path = os.path.join(self.data_dir, f"repair_volume_heightfield_{i}.ply")
                    o3d.io.write_triangle_mesh(mesh_path, volume.mesh)
                    print(f"  ✓ 高度场修复体积 mesh 已保存: {mesh_path}")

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
                print(f"  ✓ 高度场数组已保存: {npz_path}")

                volume_info.append({
                    "id": int(i),
                    "scar_id": int(volume.scar_id),
                    "method": "heightfield_reference_current_surface_difference",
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
                    "repair_volumes": volume_info,
                }, f, indent=2, ensure_ascii=False)

            print(f"✓ 高度场体积信息已保存: {json_path}")
            return True

        except Exception as e:
            print(f"✗ 保存高度场修复体积失败: {e}")
            return False

    def save_results(self) -> bool:
        """保存配准点云、差异点云和缺损信息。"""
        print("\n7. 保存点云处理结果...")

        try:
            if self.aligned_pcd is not None:
                aligned_path = os.path.join(self.data_dir, "aligned_pointcloud.ply")
                o3d.io.write_point_cloud(aligned_path, self.aligned_pcd)
                print(f"✓ 对齐点云已保存: {aligned_path}")

            if self.diff_pcd is not None and len(self.diff_pcd.points) > 0:
                diff_path = os.path.join(self.data_dir, "difference_pointcloud.ply")
                o3d.io.write_point_cloud(diff_path, self.diff_pcd)
                print(f"✓ 合并差异点云已保存: {diff_path}")

            if self.diff_from_current is not None and len(self.diff_from_current) > 0:
                p = o3d.geometry.PointCloud()
                p.points = o3d.utility.Vector3dVector(self.diff_from_current)
                path = os.path.join(self.data_dir, "diff_from_current.ply")
                o3d.io.write_point_cloud(path, p)
                print(f"✓ 当前有参考无差异点云已保存: {path}")

            if self.diff_from_reference is not None and len(self.diff_from_reference) > 0:
                p = o3d.geometry.PointCloud()
                p.points = o3d.utility.Vector3dVector(self.diff_from_reference)
                path = os.path.join(self.data_dir, "diff_from_reference.ply")
                o3d.io.write_point_cloud(path, p)
                print(f"✓ 参考有当前无差异点云已保存: {path}")

            scar_info_path = os.path.join(self.data_dir, "scar_info_heightfield.json")
            with open(scar_info_path, "w", encoding="utf-8") as f:
                json.dump({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "parameters": {
                        "voxel_size": self.voxel_size,
                        "diff_threshold": self.diff_threshold,
                        "scar_min_points": self.scar_min_points,
                    },
                    "transformation_matrix": self.transformation.tolist() if self.transformation is not None else None,
                    "scar_regions": self.scar_regions,
                    "diff_statistics": {
                        "points_from_current": int(len(self.diff_from_current)) if self.diff_from_current is not None else 0,
                        "points_from_reference": int(len(self.diff_from_reference)) if self.diff_from_reference is not None else 0,
                    },
                }, f, indent=2, ensure_ascii=False)

            print(f"✓ 缺损信息已保存: {scar_info_path}")
            return True

        except Exception as e:
            print(f"✗ 保存处理结果失败: {e}")
            return False

    # ------------------------------------------------------------------
    # 8. 基于高度场的 WAAM 切片
    # ------------------------------------------------------------------
    def slice_all_for_waam_heightfield(
        self,
        layer_height: Optional[float] = None,
        bead_width: Optional[float] = None,
    ) -> Dict[int, List[dict]]:
        """对所有高度场修复体积生成 WAAM 切片路径。"""
        print("\n8. 基于高度场生成 WAAM Zigzag 切片...")

        if layer_height is None:
            layer_height = self.layer_height
        if bead_width is None:
            bead_width = self.bead_width

        if not self.repair_volumes:
            print("  没有修复体积需要切片")
            return {}

        all_slices = {}

        for volume in self.repair_volumes:
            print(f"\n  📊 切片修复体积 {volume.volume_id}...")
            slices = self.slice_heightfield_volume(volume, layer_height, bead_width)

            if slices:
                all_slices[volume.volume_id] = slices
                total_path = sum(s["total_length"] for s in slices)
                print("    ✓ 切片完成")
                print(f"      层数: {len(slices)}")
                print(f"      总路径长度: {total_path:.4f} m")
            else:
                print(f"    ⚠ 体积 {volume.volume_id} 未生成有效路径")

        print("\n  ✓ 所有体积切片完成")
        print(f"    成功切片: {len(all_slices)}/{len(self.repair_volumes)}")
        return all_slices

    def slice_heightfield_volume(
        self,
        volume: HeightFieldRepairVolume,
        layer_height: float,
        bead_width: float,
    ) -> List[dict]:
        """对单个高度场体积做逐层切片。"""
        mask = volume.repair_mask
        if np.count_nonzero(mask) == 0:
            return []

        z_min = float(np.nanmin(volume.z_lower[mask]))
        z_max = float(np.nanmax(volume.z_upper[mask]))
        total_height = z_max - z_min

        if total_height <= 0:
            return []

        num_layers = max(1, int(np.ceil(total_height / layer_height)))
        print(f"    原始坐标 Z 范围: {z_min:.6f} ~ {z_max:.6f} m")
        print(f"    总厚度: {total_height * 1000:.2f} mm")
        print(f"    层高: {layer_height * 1000:.2f} mm")
        print(f"    层数: {num_layers}")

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
                    f"    层 {layer_idx:3d}: z={z_layer:.6f}, "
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
        在二值有效区域内生成 Zigzag 线段。

        与旧版不同：
        - 旧版：用轮廓点外接矩形直接生成路径
        - 新版：只在 active_mask=True 的真实缺损区域内生成线段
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

            # Zigzag 方向交替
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

        # 如果水平扫描没有生成路径，尝试竖直扫描作为回退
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
        """找到一行布尔数组中连续 True 的区间。"""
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
        """水平 Zigzag 失败时，沿 Y 方向生成回退路径。"""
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
        """计算路径总长度。"""
        total_length = 0.0
        for path in paths:
            if len(path) < 2:
                continue
            p1 = np.array(path[0], dtype=float)
            p2 = np.array(path[1], dtype=float)
            total_length += float(np.linalg.norm(p2 - p1))
        return total_length

    # ------------------------------------------------------------------
    # 9. 导出 WAAM JSON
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
        导出 Isaac Sim 主程序可读取的 WAAM JSON。

        默认保持你原第三段代码中的坐标转换：
        z_height_transformed = -z_height_original + 2.005
        x_transformed = x_original - 1.1
        layers_list.reverse()
        """
        print("\n9. 导出 WAAM JSON 路径...")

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
                print("  没有切片数据可导出")
                return False

            for volume_idx, slices in all_slices.items():
                volume_data = {
                    "volume_id": int(volume_idx),
                    "total_layers": int(len(slices)),
                    "layer_height": float(self.layer_height),
                    "bead_width": float(self.bead_width),
                    "fill_pattern": "heightfield_clipped_zigzag",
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
                    print(f"  ✓ 体积 {volume_idx} WAAM 数据已保存: {output_path}")
                    print(f"    总层数: {len(layers_list)}")
                    print(f"    导出 Z: 第0层={first_z:.6f} m, 最后一层={last_z:.6f} m")
                    print(f"    总路径长度: {total_path:.4f} m")

            print("✓ WAAM JSON 导出完成")
            print(f"  输出目录: {output_dir}")
            return True

        except Exception as e:
            print(f"✗ 导出 WAAM JSON 失败: {e}")
            return False

    # ------------------------------------------------------------------
    # 10. 可视化
    # ------------------------------------------------------------------
    def visualize_results_with_heightfield(self) -> None:
        """可视化参考点云、当前点云、差异点和高度场修复体积。"""
        print("\n10. 可视化结果...")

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
                print("  没有可视化对象")
                return

            print("  灰色: reference 完整工件")
            print("  绿色: current 配准后受损工件")
            print("  黄色: reference 有、current 无的缺失点")
            print("  彩色体素: 高度场重建的修复体积")

            o3d.visualization.draw_geometries(
                geometries,
                window_name="高度场法缺损重建与 WAAM 路径生成输入",
                width=1100,
                height=800,
                left=50,
                top=50,
            )

            print("✓ 可视化完成")

        except Exception as e:
            print(f"✗ 可视化失败: {e}")

    # ------------------------------------------------------------------
    # 11. 完整流程
    # ------------------------------------------------------------------
    def run_full_pipeline(
        self,
        visualize: bool = True,
        layer_height: Optional[float] = None,
        bead_width: Optional[float] = None,
    ) -> bool:
        """运行完整处理流程。"""
        print("\n开始点云处理完整流程...")
        print("-" * 72)

        if layer_height is not None:
            self.layer_height = layer_height
        if bead_width is not None:
            self.bead_width = bead_width

        # 1. 加载点云
        if not self.load_pointclouds():
            return False

        # 2. ICP 配准
        if not self.icp_registration():
            return False

        # 3. 双向差异
        if not self.compute_bidirectional_differences():
            return False

        # 4. 缺损检测
        if not self.detect_scar_regions(use_reference_missing_only=True):
            print("⚠ 未检测到有效缺损区域，流程结束")
            self.save_results()
            return False

        # 5. 高度场体积重建
        if not self.reconstruct_repair_volumes_heightfield():
            print("⚠ 高度场修复体积重建失败，流程结束")
            self.save_results()
            return False

        # 6. 保存体积
        self.save_repair_volumes()

        # 7. 保存点云处理结果
        self.save_results()

        # 8. WAAM 切片
        self.waam_slices = self.slice_all_for_waam_heightfield(
            layer_height=self.layer_height,
            bead_width=self.bead_width,
        )

        # 9. 导出 JSON
        if self.waam_slices:
            self.export_waam_slices_simple(self.waam_slices)
        else:
            print("⚠ 未生成 WAAM 切片，不导出 JSON")

        # 10. 可视化
        if visualize:
            self.visualize_results_with_heightfield()

        print("\n" + "=" * 72)
        print("点云处理完成")

        if self.waam_slices:
            print("\nWAAM 切片统计:")
            for volume_idx, slices in self.waam_slices.items():
                total_path = sum(s["total_length"] for s in slices)
                print(f"  体积 {volume_idx}: {len(slices)} 层, 总路径 {total_path:.4f} m")

        print("=" * 72)
        return bool(self.waam_slices)


def main():
    processor = PointCloudProcessor("./saved_pointclouds")

    # 这里的 layer_height / bead_width 默认与原代码一致，都是 5 mm。
    # 如果你想提高路径精细度，可以改为 0.002 / 0.003，例如：
    # processor.run_full_pipeline(visualize=True, layer_height=0.002, bead_width=0.003)
    processor.run_full_pipeline(
        visualize=True,
        layer_height=0.005,
        bead_width=0.005,
    )


if __name__ == "__main__":
    main()
