#!/usr/bin/env python3
"""
最简化的Isaac Sim点云录制节点
功能：订阅点云、手动保存、可视化
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
import open3d as o3d
import numpy as np
import os
import time
import struct
import threading

class SimplePointCloudRecorder(Node):
    def __init__(self):
        super().__init__('simple_pcd_recorder')
        
        # 订阅话题
        self.sub = self.create_subscription(
            PointCloud2,
            '/depth_pcl',  # 默认话题
            self.callback,
            1
        )
        
        # 创建输出目录
        self.output_dir = './saved_pointclouds'
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 状态变量
        self.frame_count = 0
        self.pcd = None
        self.save_thread = None
        
        print("=" * 50)
        print("Recorder Module Start")
        print(f"Subscribe ROS2 Topic: /depth_pcl")
        print(f"Point Cloud Directory: {self.output_dir}")
        print("")
        print("Hint:")
        print("1. Press 's' to save reference point cloud")
        print("2. Press 'c' to save current point cloud")
        print("3. Press 'v' to visualize point cloud")
        print("4. Press 'q' to quit")
        print("=" * 50)
        
    def callback(self, msg):
        """点云回调函数"""
        self.frame_count += 1
        
        # 解析点云
        try:
            # Isaac Sim格式：只有x,y,z，每个点12字节
            data = msg.data
            if len(data) % 12 != 0:
                data = data[:-(len(data) % 12)]
            
            # 解析为numpy数组
            dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
            structured = np.frombuffer(data, dtype=dtype, count=len(data)//12)
            
            # 提取坐标
            points = np.zeros((len(structured), 3), dtype=np.float32)
            points[:, 0] = structured['x']
            points[:, 1] = structured['y']
            points[:, 2] = structured['z']
            
            # 移除无效点
            valid = np.isfinite(points).all(axis=1)
            points = points[valid]
            
            if len(points) == 0:
                return
                
            # 创建Open3D点云
            self.pcd = o3d.geometry.PointCloud()
            self.pcd.points = o3d.utility.Vector3dVector(points)
            
            # 每10帧打印一次信息
            if self.frame_count % 10 == 0:
                print(f"Find point cloud data #{self.frame_count}: {len(points):,} points")
                
        except Exception as e:
            print(f"解析错误: {e}")
    
    def save_reference_pointcloud(self):
        """保存点云到文件"""
        if self.pcd is None or len(self.pcd.points) == 0:
            print("没有可保存的点云")
            return False
            
        try:
            # 生成文件名
            filename = f"reference_pointcloud.ply"
            filepath = os.path.join(self.output_dir, filename)
            
            # 保存
            success = o3d.io.write_point_cloud(filepath, self.pcd)
            
            if success:
                print(f"✓ Point Cloud Saved: {filename} ({len(self.pcd.points):,} points)")
                return True
            else:
                print(f"✗ 保存失败: {filename}")
                return False
                
        except Exception as e:
            print(f"保存错误: {e}")
            return False
        
    def save_current_pointcloud(self):
        """保存点云到文件"""
        if self.pcd is None or len(self.pcd.points) == 0:
            print("没有可保存的点云")
            return False
            
        try:
            # 生成文件名
            filename = f"current_pointcloud.ply"
            filepath = os.path.join(self.output_dir, filename)
            
            # 保存
            success = o3d.io.write_point_cloud(filepath, self.pcd)
            
            if success:
                print(f"✓ Point Cloud Saved: {filename} ({len(self.pcd.points):,} points)")
                return True
            else:
                print(f"✗ 保存失败: {filename}")
                return False
                
        except Exception as e:
            print(f"保存错误: {e}")
            return False
        
    
    def visualize_pointcloud(self):
        """可视化点云"""
        if self.pcd is None or len(self.pcd.points) == 0:
            print("没有可以可视化的点云")
            return
            
        # 在新线程中可视化
        def visualize():
            try:
                vis = o3d.visualization.Visualizer()
                vis.create_window(
                    window_name=f"PointCloud Frame {self.frame_count}",
                    width=800,
                    height=600
                )
                vis.add_geometry(self.pcd)
                
                # 设置视角
                ctr = vis.get_view_control()
                ctr.set_front([0, 0, -1])
                ctr.set_up([0, -1, 0])
                ctr.set_zoom(0.5)
                
                # 设置显示选项
                opt = vis.get_render_option()
                opt.background_color = np.asarray([0.1, 0.1, 0.1])
                opt.point_size = 1.0
                
                vis.run()
                vis.destroy_window()
                
            except Exception as e:
                print(f"可视化错误: {e}")
        
        # 启动可视化线程
        if hasattr(self, 'vis_thread') and self.vis_thread and self.vis_thread.is_alive():
            print("已有可视化窗口在运行")
            return
            
        self.vis_thread = threading.Thread(target=visualize, daemon=True)
        self.vis_thread.start()
        print("✓ 点云可视化已启动")

def main():
    rclpy.init()
    node = SimplePointCloudRecorder()
    
    print("\nRecorder Module Start, Wating For Point Cloud Data...")
    print("Use Keyboard: s(save reference pointcloud)  c(save current point cloud)  v(visualize)  q(quit)")
    
    try:
        # 主循环
        while rclpy.ok():
            # 处理ROS消息
            rclpy.spin_once(node, timeout_sec=0.1)
            
            # 检查键盘输入
            try:
                import sys
                import select
                
                if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                    key = sys.stdin.read(1)
                    
                    if key == 's' or key == 'S':
                        node.save_reference_pointcloud()
                    elif key == 'v' or key == 'V':
                        node.visualize_pointcloud()
                    elif key == 'c' or key == 'C':
                        node.save_current_pointcloud()
                    elif key == 'q' or key == 'Q':
                        print("Quitting Recorder...")
                        break
                        
            except (ImportError, Exception):
                # 如果没有select模块，跳过键盘检测
                time.sleep(0.1)
                continue
                
    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"程序错误: {e}")
    finally:
        node.destroy_node()
        rclpy.shutdown()
        print("Recorder Quit")

if __name__ == '__main__':
    main()
