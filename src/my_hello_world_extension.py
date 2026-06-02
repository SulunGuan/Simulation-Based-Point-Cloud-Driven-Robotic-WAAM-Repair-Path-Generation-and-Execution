# Copyright (c) 2020-2024, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#

import os
from pathlib import Path
import omni.timeline
import omni.ui as ui
import omni.ext
import numpy as np
import omni.usd
import omni.physx as _physx
import omni.kit.commands
import omni.graph.core as og
from isaacsim.examples.browser import get_instance as get_browser_instance
from isaacsim.examples.interactive.base_sample import BaseSampleUITemplate
from isaacsim.examples.interactive.user_examples.my_hello_world import MyHelloWorld
from isaacsim.gui.components.ui_utils import btn_builder
from isaacsim.core.prims import XFormPrim
from isaacsim.sensors.camera import Camera
from pxr import UsdGeom, Gf
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.robot_motion.motion_generation import ArticulationMotionPolicy
from isaacsim.robot_motion.motion_generation.lula import RmpFlow
from isaacsim.core.api.objects import cuboid
from isaacsim.core.prims import SingleArticulation
import json
import time

PROJECT_ROOT = Path(os.environ.get("WAAM_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()


class MyHelloWorldExtension(omni.ext.IExt):
    
    def on_startup(self, ext_id: str):
        self.example_name = "My Hello World"
        self.category = "General"

        ui_kwargs = {
            "ext_id": ext_id,
            "file_path": os.path.abspath(__file__),
            "title": "Hello World Example",
            "doc_link": "https://docs.isaacsim.omniverse.nvidia.com/latest/core_api_tutorials/tutorial_core_hello_world.html",
            "overview": "This Example introduces the user on how to do cool stuff with Isaac Sim through scripting in asynchronous mode.",
            "sample": MyHelloWorld(),
        }

        ui_handle = MyHelloWorldUI(**ui_kwargs)

        # register the example with examples browser
        get_browser_instance().register_example(
            name=self.example_name,
            execute_entrypoint=ui_handle.build_window,
            ui_hook=ui_handle.build_ui,
            category=self.category,
        )

        return

    def on_shutdown(self):
        get_browser_instance().deregister_example(name=self.example_name, category=self.category)

        return
        

class MyHelloWorldUI(BaseSampleUITemplate):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decision_stack = ""
        self._timeline = omni.timeline.get_timeline_interface()
        self._physics_callback_id = None
        self._physics_step_count = 0
        self._on_init()
        
        # WAAM路径执行相关
        self.waam_data = None
        self.current_layer = 0
        self.current_segment = 0
        self.is_executing_waam = False
        self.segment_completed = False

    def on_timeline_event(self, event):
        """Callback for Timeline events (Play, Pause, Stop)"""
        pass

    def on_physics_step(self, step):
        """Callback for Physics Step."""
        pass

    def build_extra_frames(self):
        extra_stacks = self.get_extra_frames_handle()
        self.task_ui_elements = {}

        with extra_stacks:
            with ui.CollapsableFrame(
                title="Task Control",
                width=ui.Fraction(0.33),
                height=0,
                visible=True,
                collapsed=False,
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_ON,
            ):
                self.build_task_controls_ui()

        with extra_stacks:
            with ui.CollapsableFrame(
                title="Sensor",
                width=ui.Fraction(0.33),
                height=0,
                visible=True,
                collapsed=False,
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_ON,
            ):
                self.build_sensor_ui()

        with extra_stacks:
            with ui.CollapsableFrame(
                title="Ros2 OmniGraphs",
                width=ui.Fraction(0.33),
                height=0,
                visible=True,
                collapsed=False,
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_ON,
            ):
                self.build_odometry_ui()

        with extra_stacks:
            with ui.CollapsableFrame(
                title="Add Workpiece",
                width=ui.Fraction(0.33),
                height=0,
                visible=True,
                collapsed=False,
                horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_ON,
            ):
                self.build_workpiece_ui()

    def _run_button_clicked(self):
        """加载JSON并执行WAAM路径"""
        print("开始执行WAAM路径...")
        
        # 检查是否已经注册了物理回调
        if hasattr(self, '_physics_callback_id') and self._physics_callback_id is not None:
            print("警告: 物理回调已存在，先移除旧的")
            self._remove_physics_callback()
        
        # 1. 加载JSON文件
        json_path = str(PROJECT_ROOT / "data" / "waam_paths" / "volume_0_waam.json")
        try:
            with open(json_path, 'r') as f:
                self.waam_data = json.load(f)
            print(f"成功加载WAAM路径文件: {json_path}")
            print(f"总层数: {len(self.waam_data['layers'])}")
            
        except Exception as e:
            print(f"加载JSON文件失败: {e}")
            return
        
        # 2. 初始化机器人和RMPflow
        try:
            print("初始化机器人...")
            self.articulation = SingleArticulation("/World/UR10_Robot")
            self.articulation.initialize()
            print("机器人初始化成功")
        except Exception as e:
            print(f"机器人初始化失败: {e}")
            return
        
        try:
            print("初始化RMPflow...")
            self._rmpflow = RmpFlow(
                robot_description_path=str(PROJECT_ROOT / "config" / "rmpflow" / "robot_description_file.yaml"),
                urdf_path=str(PROJECT_ROOT / "assets" / "robot" / "UR10_movable.SLDASM" / "urdf" / "UR10_movable.SLDASM.urdf"),
                rmpflow_config_path=str(PROJECT_ROOT / "config" / "rmpflow" / "rmpflow_config_file.yaml"),
                end_effector_frame_name="tool_link",
                maximum_substep_size=0.00334
            )
            print("RMPflow初始化成功")
        except Exception as e:
            print(f"RMPflow初始化失败: {e}")
            return
        
        try:
            print("初始化ArticulationMotionPolicy...")
            self.articulation_rmpflow = ArticulationMotionPolicy(self.articulation, self._rmpflow)
            print("ArticulationMotionPolicy初始化成功")
        except Exception as e:
            print(f"ArticulationMotionPolicy初始化失败: {e}")
            return
        
        # 3. 重置执行状态
        self.current_layer = 0
        self.current_segment = 0
        self.is_executing_waam = True
        self.segment_completed = False
        self.must_pass_start = True  # 新增：必须经过起点
        self.has_passed_start = False  # 新增：是否已过起点
        
        # 4. 设置焊接速度
        self.welding_speed = 0.05  # 0.1 m/s = 100 mm/s
        print(f"设置焊接速度: {self.welding_speed} m/s")
        
        # 5. 开始执行第一个线段
        self._execute_next_segment_velocity_control()
        
        # 6. 添加物理回调
        self._world = self.get_world()
        self._physics_callback_id = self._world.add_physics_callback(
            "sending_actions", 
            callback_fn=self._on_every_frame_velocity_control
        )
        
        print("WAAM路径执行已启动（速度前瞻控制模式）")

    def _execute_next_segment_velocity_control(self):
        """执行下一个线段 - 速度控制模式"""
        if not self.waam_data or not self.is_executing_waam:
            return
        
        # 检查是否所有层都已完成
        if self.current_layer >= len(self.waam_data['layers']):
            print("所有WAAM路径执行完成！")
            self.is_executing_waam = False
            self._remove_physics_callback()
            return
        
        current_layer = self.waam_data['layers'][self.current_layer]
        
        # 检查当前层是否已完成
        if self.current_segment >= len(current_layer['paths']):
            # 当前层完成，移动到下一层
            print(f"第{self.current_layer+1}层完成")
            self.current_layer += 1
            self.current_segment = 0
            
            if self.current_layer < len(self.waam_data['layers']):
                print(f"开始执行第{self.current_layer+1}层")
                time.sleep(2.0)  # 层间停留
                self._execute_next_segment_velocity_control()
            else:
                print("所有WAAM路径执行完成！")
                self.is_executing_waam = False
                self._remove_physics_callback()
            return
        
        # 获取当前线段
        segment = current_layer['paths'][self.current_segment]
        z_height = current_layer['z_height']
        
        # 转换线段为3D点
        start_2d, end_2d = segment[0], segment[1]
        self.current_segment_start = np.array([start_2d[0], start_2d[1], z_height], dtype=np.float32)
        self.current_segment_end = np.array([end_2d[0], end_2d[1], z_height], dtype=np.float32)
        
        # 设置工具方向
        from isaacsim.core.utils.rotations import euler_angles_to_quat
        euler_angles = np.array([0, 0, 90], dtype=np.float32)
        self.tool_orientation = euler_angles_to_quat(euler_angles, degrees=True)
        
        # 计算线段方向和长度
        segment_vector = self.current_segment_end - self.current_segment_start
        self.segment_length = np.linalg.norm(segment_vector)
        
        if self.segment_length < 0.001:
            print(f"线段长度过短 ({self.segment_length:.3f}m)，跳过")
            self.segment_completed = True
            return
            
        self.segment_direction = segment_vector / self.segment_length
        
        # 计算目标速度矢量
        self.target_velocity = self.segment_direction * self.welding_speed
        
        # 计算预计到达时间
        estimated_time = self.segment_length / self.welding_speed
        self.segment_start_time = time.time()
        self.segment_estimated_end_time = time.time() + estimated_time
        
        # 重置状态
        self.must_pass_start = True  # 必须经过起点
        self.has_passed_start = False  # 是否已过起点
        self.has_passed_midpoint = False  # 是否已过中点
        self.start_check_completed = False  # 起点检查完成
        
        print(f"\n=== Executing: layer{self.current_layer+1}, line{self.current_segment+1} ===")
        print(f"Line start: {self.current_segment_start}")
        print(f"Line end: {self.current_segment_end}")
        print(f"Line length: {self.segment_length:.3f}m")
        print(f"Weilding speed: {self.welding_speed} m/s")
        print(f"Time estimate: {estimated_time:.1f}s")
        
        # 开始执行 - 先确保经过起点
        self.segment_completed = False
        
        # 设置初始目标为线段起点
        self._rmpflow.set_end_effector_target(
            target_position=self.current_segment_start,
            target_orientation=self.tool_orientation
        )
        


    def _on_every_frame_velocity_control(self, step_size):
        """物理回调 - 速度控制模式"""
        if (not self.is_executing_waam or 
            not hasattr(self, 'articulation') or 
            self.articulation is None or
            not hasattr(self, 'articulation_rmpflow') or
            self.articulation_rmpflow is None):
            return
        
        try:
            # 检查当前线段是否完成
            if hasattr(self, 'segment_completed') and self.segment_completed:
                # 当前线段已完成，执行下一个
                self.current_segment += 1
                self._execute_next_segment_velocity_control()
                self.segment_completed = False
                return
            
            # 获取当前位置
            current_pos = self._get_end_effector_position()
            if current_pos is None:
                # 获取RMPflow动作并应用到机器人
                actions = self.articulation_rmpflow.get_next_articulation_action()
                if actions is not None:
                    self.articulation.apply_action(actions)
                return
            
            # 阶段1: 必须经过起点
            if self.must_pass_start and not self.start_check_completed:
                distance_to_start = np.linalg.norm(current_pos - self.current_segment_start)
                
                if distance_to_start < 0.005:  # 5mm内认为到达起点
                    print(f"  ✓ Reach start point，start error: {distance_to_start - 0.005 :.5f}m")
                    self.has_passed_start = True
                    self.start_check_completed = True
                    self.must_pass_start = False
                    
                    # 开始沿线段运动
                    self._rmpflow.set_end_effector_target(
                        target_position=self.current_segment_end,
                        target_orientation=self.tool_orientation
                    )
                    print("Start weilding...")
                else:
                    # 显示到起点的距离
                    current_time = time.time()
                    if not hasattr(self, '_last_display_time'):
                        self._last_display_time = current_time
                    
                    if current_time - self._last_display_time > 0.3:
                        print(f"  Distance to start point: {distance_to_start:.3f}m")
                        self._last_display_time = current_time
                
                # 获取RMPflow动作并应用到机器人
                actions = self.articulation_rmpflow.get_next_articulation_action()
                if actions is not None:
                    self.articulation.apply_action(actions)
                return
            
            # 阶段2: 沿线段运动
            if hasattr(self, 'current_segment_end') and hasattr(self, 'segment_length') and self.segment_length > 0.001:
                # 计算到终点的距离
                distance_to_end = np.linalg.norm(current_pos - self.current_segment_end)
                
                # 计算当前位置在线段上的投影
                to_current = current_pos - self.current_segment_start
                projection_length = np.dot(to_current, self.segment_direction)
                projection_length = np.clip(projection_length, 0, self.segment_length)
                
                # 计算投影点
                projection_point = self.current_segment_start + self.segment_direction * projection_length
                
                # 计算前瞻点（提前一段距离）
                lookahead_distance = 0.05  # 5cm前瞻
                lookahead_length = min(projection_length + lookahead_distance, self.segment_length)
                lookahead_point = self.current_segment_start + self.segment_direction * lookahead_length
                
                # 设置前瞻点为当前目标
                self._rmpflow.set_end_effector_target(
                    target_position=lookahead_point,
                    target_orientation=self.tool_orientation
                )
                
                # 检查是否经过中点
                if not self.has_passed_midpoint and projection_length > self.segment_length * 0.5:
                    self.has_passed_midpoint = True
                    print(f"  ✓ Pass midpoint")
                
                # 显示实时信息
                current_time = time.time()
                if not hasattr(self, '_last_display_time'):
                    self._last_display_time = current_time
                
                if current_time - self._last_display_time > 0.3:
                    progress = (projection_length / self.segment_length) * 100
                    elapsed = current_time - self.segment_start_time
                    remaining = max(0, (self.segment_length - projection_length) / self.welding_speed)
                    
                    print(f"  progress: {progress:.0f}% | Distance to end: {distance_to_end:.3f}m | time: {elapsed:.1f}s | time remaining: {remaining:.1f}s")
                    self._last_display_time = current_time
                
                # 检查是否完成 (completion_threshold = 0.005)
                completion_threshold = 0.005  # 5mm
                if distance_to_end < completion_threshold or projection_length >= self.segment_length - completion_threshold:
                    print(f"  ✓ Line finish - End error: {distance_to_end - 0.005 :.5f}m")
                    self.segment_completed = True
                    if hasattr(self, '_last_display_time'):
                        delattr(self, '_last_display_time')
            
            # 获取RMPflow动作并应用到机器人
            actions = self.articulation_rmpflow.get_next_articulation_action()
            if actions is not None:
                self.articulation.apply_action(actions)
                
        except Exception as e:
            print(f"物理回调出错: {e}")
            return

    def _get_end_effector_position(self):
        """通过Prim路径获取末端执行器位置，并补偿偏移"""
        try:
            import omni.usd
            from pxr import UsdGeom, Usd
            
            tool_prim_path = "/World/UR10_Robot/link6/tool_link"
            stage = omni.usd.get_context().get_stage()
            
            if stage is None:
                return None
            
            tool_prim = stage.GetPrimAtPath(tool_prim_path)
            
            if not tool_prim or not tool_prim.IsValid():
                return None
            
            xformable = UsdGeom.Xformable(tool_prim)
            world_transform = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            position = world_transform.ExtractTranslation()
            
            # Prim获取的位置
            prim_position = np.array([position[0], position[1], position[2]], dtype=np.float32)
            
            # 补偿偏移：X减去600mm，Z减去1000mm
            compensation = np.array([-0.6, 0.0, -1.0], dtype=np.float32)  # 单位：米
            compensated_position = prim_position + compensation
            
            return compensated_position
            
        except Exception as e:
            return None

    def _on_init(self):
        self.articulation = None
        self._rmpflow = None
        self.articulation_rmpflow = None

    

    def build_task_controls_ui(self):
        with ui.VStack(spacing=5):

            dict = {
                "label": "Run",
                "type": "button",
                "text": "Run",
                "tooltip": "Run",
                "on_clicked_fn": self._run_button_clicked,
            }

            self.task_ui_elements["Run"] = btn_builder(**dict)
            self.task_ui_elements["Run"].enabled = True

    def build_sensor_ui(self):
        with ui.VStack(spacing=5):

            dict = {
                "label": "Add sensor1",
                "type": "button",
                "text": "Add sensor1",
                "tooltip": "Add sensor1",
                "on_clicked_fn": self._Add_Sensor_button_clicked,
            }

            self.task_ui_elements["Add sensor1"] = btn_builder(**dict)
            self.task_ui_elements["Add sensor1"].enabled = True

            '''ui.VStack(spacing=5)
            dict = {
                "label": "Add sensor2",
                "type": "button",
                "text": "Add sensor2",
                "tooltip": "Add sensor2",
                "on_clicked_fn": self._Add_Sensor2_button_clicked,
            }

            self.task_ui_elements["Add sensor2"] = btn_builder(**dict)
            self.task_ui_elements["Add sensor2"].enabled = True'''


    def build_odometry_ui(self):
        with ui.VStack(spacing=5):

            dict_odom = {
                "label": "Add odometry",
                "type": "button",
                "text": "Add odometry",
                "tooltip": "Add odometry",
                "on_clicked_fn": self._Add_odometry_button_clicked,
            }

            self.task_ui_elements["Add odometry"] = btn_builder(**dict_odom)
            self.task_ui_elements["Add odometry"].enabled = True

            ui.VStack(spacing=5)
            dict_tf = {
                "label": "Add tf",
                "type": "button",
                "text": "Add tf",
                "tooltip": "Add tf",
                "on_clicked_fn": self._Add_tf_button_clicked,
            }

            self.task_ui_elements["Add tf"] = btn_builder(**dict_tf)
            self.task_ui_elements["Add tf"].enabled = True

            ui.VStack(spacing=5)
            dict_camera = {
                "label": "sensor1 ros bridge",
                "type": "button",
                "text": "sensor1 ros bridge",
                "tooltip": "sensor1 ros bridge",
                "on_clicked_fn": self._Add_camera1_button_clicked,
            }

            self.task_ui_elements["Add tf"] = btn_builder(**dict_camera)
            self.task_ui_elements["Add tf"].enabled = True

            '''ui.VStack(spacing=5)
            dict_camera = {
                "label": "sensor2 ros bridge",
                "type": "button",
                "text": "sensor2 ros bridge",
                "tooltip": "sensor2 ros bridge",
                "on_clicked_fn": self._Add_camera2_button_clicked,
            }

            self.task_ui_elements["Add tf"] = btn_builder(**dict_camera)
            self.task_ui_elements["Add tf"].enabled = True'''


    def build_workpiece_ui(self):
        with ui.VStack(spacing=5):

            dict_workpiece = {
                "label": "Add Workpiece",
                "type": "button",
                "text": "Add Workpiece",
                "tooltip": "Add Workpiece",
                "on_clicked_fn": self._Add_workpiece_button_clicked,
            }

            self.task_ui_elements["Add Workpiece"] = btn_builder(**dict_workpiece)
            self.task_ui_elements["Add Workpiece"].enabled = True

            ui.VStack(spacing=5)
            dict_damaged_workpiece = {
                "label": "Add Damaged Workpiece",
                "type": "button",
                "text": "Add Dmaged Workpiece",
                "tooltip": "Add Dmaged Workpiece",
                "on_clicked_fn": self._Add_dameged_workpiece_button_clicked,
            }

            self.task_ui_elements["Add Dmaged Workpiece"] = btn_builder(**dict_damaged_workpiece)
            self.task_ui_elements["Add Dmaged Workpiece"].enabled = True


    def _Add_workpiece_button_clicked(self):
        
        workpiece_usd = str(PROJECT_ROOT / "assets" / "workpieces" / "workpiece11.usd")
        
        self._import_usd_to_position(workpiece_usd, "/World/Workpiece")
        pass

    def _Add_dameged_workpiece_button_clicked(self):
        workpiece_usd = str(PROJECT_ROOT / "assets" / "workpieces" / "workpiece11_damaged.usd")
        
        self._import_usd_to_position(workpiece_usd, "/World/Workpiece")
        pass
        

    def _import_usd_to_position(self, usd_path, prim_path):
        stage = omni.usd.get_context().get_stage()
            
        workpiece_prim_path = prim_path
            
        existing_prim = stage.GetPrimAtPath(workpiece_prim_path)
        if existing_prim and existing_prim.IsValid():
                omni.kit.commands.execute("DeletePrims", paths=[workpiece_prim_path])
            
        workpiece_prim = stage.DefinePrim(workpiece_prim_path, "Xform")
            
        if not workpiece_prim or not workpiece_prim.IsValid():
                print("❌ 无法定义Workpiece Prim")
                return
            
        xform = UsdGeom.Xformable(workpiece_prim)
        translate_op = xform.AddTranslateOp()
        translate_op.Set(Gf.Vec3f(-0.5, 0, 1.025))

        workpiece_prim.GetReferences().AddReference(assetPath=usd_path)


    def _Add_odometry_button_clicked(self):
        my_robot_chassis_path = "/World/UR10_Robot/base_link"
        my_robot_root_path = "/World/UR10_Robot"
        self.create_ros2_odometry_graph(my_robot_chassis_path, my_robot_root_path)
        
    def _Add_tf_button_clicked(self):
        my_tf_parent_prim_path = "/World/UR10_Robot/base_link"
        my_tf_child_prim_path = "/World/Camera_01_xform/camera"
        self.create_tf_ros2_graph(my_tf_parent_prim_path, my_tf_child_prim_path)
        pass

    def _Add_camera1_button_clicked(self):
        my_camera = "/World/Camera_01_xform/camera"
        self.create_camera1_ros2_graph(my_camera)

    def _Add_camera2_button_clicked(self):
        my_camera = "/World/Camera_02_xform/camera"
        self.create_camera2_ros2_graph(my_camera)

    def _Add_Sensor_button_clicked(self):
        stage = omni.usd.get_context().get_stage()

        xform_path = "/World/Camera_01_xform"
        camera_prim_path = "/World/Camera_01_xform/camera"

        existing_prim = stage.GetPrimAtPath(camera_prim_path)
        if existing_prim and existing_prim.IsValid():
            omni.kit.commands.execute("DeletePrims", paths=[camera_prim_path])

        xform_prim = UsdGeom.Xform.Define(stage, "/World/Camera_01_xform")

        xform_wrapper = XFormPrim(xform_path)



        xform_wrapper.set_world_poses(
        positions=np.array([[-0.5, 0.0, 3]]),  # 位置
        orientations=None  # 可以用四元数设置方向，这里先用默认
    )
        

        
        camera = Camera(
        prim_path=camera_prim_path
    )
        

        correction_rotation = np.array([[0.5, -0.5, 0.5, 0.5]])
        camera.initialize()
        camera.set_focal_length(240)  # 焦距
        camera.set_horizontal_aperture(150)  # 水平孔径
        camera.set_world_pose(
            orientation = correction_rotation[0]
        )
        camera._resolution(1920, 1080)

    
    '''def _Add_Sensor2_button_clicked(self):
        stage = omni.usd.get_context().get_stage()

        xform_path = "/World/Camera_02_xform"
        camera_prim_path = "/World/Camera_02_xform/camera"

        existing_prim = stage.GetPrimAtPath(camera_prim_path)
        if existing_prim and existing_prim.IsValid():
            omni.kit.commands.execute("DeletePrims", paths=[camera_prim_path])

        xform_prim = UsdGeom.Xform.Define(stage, "/World/Camera_02_xform")

        xform_wrapper = XFormPrim(xform_path)

        from scipy.spatial.transform import Rotation as R
    
        # 当前竖直向下
        current_quat = [0.5, -0.5, 0.5, 0.5]
        rot_current = R.from_quat(current_quat)
        
        # 绕X轴-30度
        rot_x = R.from_euler('y', -26, degrees=True)
        
        # 组合旋转
        rot_final = rot_x * rot_current
        final_quaternion = rot_final.as_quat()

        xform_wrapper.set_world_poses(
        positions=np.array([[-0.5, 1.0, 3]]),  # 位置
        orientations=np.array([final_quaternion])
    )
        

        
        camera = Camera(
        prim_path=camera_prim_path
    )
    

        
        camera.initialize()
        camera.set_focal_length(240)  # 焦距
        camera.set_horizontal_aperture(150)  # 水平孔径
        camera._resolution(1920, 1080)'''
    
    
    def create_ros2_odometry_graph(self, chassis_prim_path: str, robot_root_prim_path: str):
        """
        为指定机器人创建ROS2里程计发布OmniGraph
        
        参数:
            robot_prim_path: 机器人底盘Prim的路径（例如: /World/Franka/base_link）
        """
        try:

        
            # 创建Action Graph用于发布里程计
            og.Controller.edit(
                {
                    "graph_path": "/Graph/Odometry",  # Graph路径
                    "evaluator_name": "execution",  # 执行器名称
                },
                {
                    og.Controller.Keys.CREATE_NODES: [
                        # 节点1: 仿真步进触发器（每帧执行一次）
                        ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                        # 节点2: 读取仿真时间
                        ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                        # 节点3: ROS2上下文
                        ("ROS2Context", "isaacsim.ros2.bridge.ROS2Context"),
                        # 节点4: 计算里程计
                        ("ComputeOdometry", "isaacsim.core.nodes.IsaacComputeOdometry"),
                        # 节点5: 发布里程计消息
                        ("PublishOdometry", "isaacsim.ros2.bridge.ROS2PublishOdometry"),
                        ("TFRobot", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
                        ("TFWorld2Odom","isaacsim.ros2.bridge.ROS2PublishRawTransformTree"), 
                        ("TFOdom2Robot", "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"),
                    ],
                    og.Controller.Keys.CONNECT: [
                        # 连接执行流
                        ("OnPlaybackTick.outputs:tick", "ComputeOdometry.inputs:execIn"),
                        ("OnPlaybackTick.outputs:tick", "TFRobot.inputs:execIn"),
                        ("OnPlaybackTick.outputs:tick", "TFWorld2Odom.inputs:execIn"),
                        ("OnPlaybackTick.outputs:tick", "TFOdom2Robot.inputs:execIn"),
                        
                        # 连接ROS2上下文
                        ("ROS2Context.outputs:context", "PublishOdometry.inputs:context"),
                        ("ROS2Context.outputs:context", "TFRobot.inputs:context"),
                        ("ROS2Context.outputs:context", "TFWorld2Odom.inputs:context"),
                        ("ROS2Context.outputs:context", "TFOdom2Robot.inputs:context"),
                        
                        # 连接仿真时间
                        ("ReadSimTime.outputs:simulationTime", "PublishOdometry.inputs:timeStamp"),
                        ("ReadSimTime.outputs:simulationTime", "TFRobot.inputs:timeStamp"),
                        ("ReadSimTime.outputs:simulationTime", "TFWorld2Odom.inputs:timeStamp"),
                        ("ReadSimTime.outputs:simulationTime", "TFOdom2Robot.inputs:timeStamp"),
                        
                        # 连接里程计数据
                        ("ComputeOdometry.outputs:execOut","PublishOdometry.inputs:execIn"),
                        ("ComputeOdometry.outputs:linearVelocity", "PublishOdometry.inputs:linearVelocity"),
                        ("ComputeOdometry.outputs:angularVelocity", "PublishOdometry.inputs:angularVelocity"),
                        ("ComputeOdometry.outputs:orientation", "PublishOdometry.inputs:orientation"),
                        ("ComputeOdometry.outputs:position", "PublishOdometry.inputs:position"),
                        ("ComputeOdometry.outputs:orientation", "TFOdom2Robot.inputs:timeStamp"),
                        ("ComputeOdometry.outputs:position", "TFOdom2Robot.inputs:translation"),

                    ],
                    og.Controller.Keys.SET_VALUES: [
                        # 设置ROS2 Domain ID
                        ("ROS2Context.inputs:domain_id", 0),
                        
                        # 设置里程计计算的底盘Prim
                        ("ComputeOdometry.inputs:chassisPrim", chassis_prim_path),
                        
                        # 设置里程计消息的Frame ID
                        ("PublishOdometry.inputs:odomFrameId", "odom"),
                        ("PublishOdometry.inputs:chassisFrameId", "base_link"),
                        
                        # 设置TF树的机器人根Prim
                        ("TFRobot.inputs:targetPrims", [robot_root_prim_path]),
                        
                        # 设置World → Odom 变换
                        ("TFWorld2Odom.inputs:parentFrameId", "world"),
                        ("TFWorld2Odom.inputs:childFrameId", "odom"),
                        # 设置World到Odom的固定变换（通常是单位矩阵）
                        ("TFWorld2Odom.inputs:translation", [0.0, 0.0, 0.0]),  # 位置
                        ("TFWorld2Odom.inputs:rotation", [0.0, 0.0, 0.0, 1.0]),  # 四元数 (w, x, y, z)
                        
                        # 设置Odom → Robot 变换
                        ("TFOdom2Robot.inputs:parentFrameId", "odom"),
                        ("TFOdom2Robot.inputs:childFrameId", "base_link"),
                        
                    
                    ],
                },
            )
            
            print(f"[SUCCESS] ROS2 Odometry Graph创建成功")
            print(f"[INFO]  - 机器人底盘Prim: {chassis_prim_path}")
            print(f"[INFO]  - 发布坐标系: odom -> base_link")
            print(f"[INFO]  - ROS2 Topic: /odom")
            return True
            
        except Exception as e:
            print(f"[ERROR] 创建ROS2 Odometry Graph失败: {e}")
            import traceback
            traceback.print_exc()
            return False



    def create_camera1_ros2_graph(self,ros_camera_prim_path: str):
        try:
            og.Controller.edit(
                {
                    "graph_path": "/Graph/camera1",  # Graph路径
                    "evaluator_name": "execution",  # 执行器名称
                },
                {
                    og.Controller.Keys.CREATE_NODES: [
                        # 节点1: 仿真步进触发器（每帧执行一次）
                        ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                        # 节点2: 读取仿真时间
                        ("RunOnce", "isaacsim.core.nodes.OgnIsaacRunOneSimulationFrame"),
                        #
                        ("RenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                        ("ROS2Context", "isaacsim.ros2.bridge.ROS2Context"),
                        ("CameraInfoHelper", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
                        ("CameraHelper", "isaacsim.ros2.bridge.ROS2CameraHelper"),

                    ],
                    og.Controller.Keys.CONNECT: [
                        # 连接执行流
                        ("OnPlaybackTick.outputs:tick", "RunOnce.inputs:execIn"),
                        
                        ("RunOnce.outputs:step","RenderProduct.inputs:execIn"),
                        
                        # 连接ROS2上下文
                        ("ROS2Context.outputs:context", "CameraInfoHelper.inputs:context"),
                        ("ROS2Context.outputs:context", "CameraHelper.inputs:context"),
                        
                        
                        
                        # 
                        ("RenderProduct.outputs:execOut","CameraInfoHelper.inputs:execIn"),
                        ("RenderProduct.outputs:execOut", "CameraHelper.inputs:execIn"),
                        ("RenderProduct.outputs:renderProductPath", "CameraInfoHelper.inputs:renderProductPath"),
                        ("RenderProduct.outputs:renderProductPath", "CameraHelper.inputs:renderProductPath"),
                        

                    ],
                    og.Controller.Keys.SET_VALUES: [
                        #设置ROS2 Domain ID
                        ("ROS2Context.inputs:domain_id", 0),
                        #
                        ("RenderProduct.inputs:cameraPrim", ros_camera_prim_path),
                        
                        #
                        ("CameraHelper.inputs:topicName", "depth_pcl"),
                        ("CameraInfoHelper.inputs:topicName", "camera/camera_info1"),
                        
                        # 
                        ("CameraHelper.inputs:frameId", "sim_camera"),
                        ("CameraInfoHelper.inputs:frameId", "sim_camera"),
                        
                        ("CameraHelper.inputs:type", "depth_pcl"),  
                        
                        
                    
                    ],
                },
            )


            print(f"[INFO]  - 相机Prim: {ros_camera_prim_path}")
            print(f"[INFO]  - 发布话题: /camera/image_raw (sensor_msgs/Image)")
            print(f"[INFO]  - 发布话题: /camera/camera_info (sensor_msgs/CameraInfo)")
            return True
            
        except Exception as e:
            print(f"[ERROR] 创建ROS2 Camera Graph失败: {e}")
            import traceback
            traceback.print_exc()
            return False
        
    
    '''def create_camera2_ros2_graph(self,ros_camera_prim_path: str):
        try:
            og.Controller.edit(
                {
                    "graph_path": "/Graph/camera2",  # Graph路径
                    "evaluator_name": "execution",  # 执行器名称
                },
                {
                    og.Controller.Keys.CREATE_NODES: [
                        # 节点1: 仿真步进触发器（每帧执行一次）
                        ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                        # 节点2: 读取仿真时间
                        ("RunOnce", "isaacsim.core.nodes.OgnIsaacRunOneSimulationFrame"),
                        #
                        ("RenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                        ("ROS2Context", "isaacsim.ros2.bridge.ROS2Context"),
                        ("CameraInfoHelper", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
                        ("CameraHelper", "isaacsim.ros2.bridge.ROS2CameraHelper"),

                    ],
                    og.Controller.Keys.CONNECT: [
                        # 连接执行流
                        ("OnPlaybackTick.outputs:tick", "RunOnce.inputs:execIn"),
                        
                        ("RunOnce.outputs:step","RenderProduct.inputs:execIn"),
                        
                        # 连接ROS2上下文
                        ("ROS2Context.outputs:context", "CameraInfoHelper.inputs:context"),
                        ("ROS2Context.outputs:context", "CameraHelper.inputs:context"),
                        
                        
                        
                        # 
                        ("RenderProduct.outputs:execOut","CameraInfoHelper.inputs:execIn"),
                        ("RenderProduct.outputs:execOut", "CameraHelper.inputs:execIn"),
                        ("RenderProduct.outputs:renderProductPath", "CameraInfoHelper.inputs:renderProductPath"),
                        ("RenderProduct.outputs:renderProductPath", "CameraHelper.inputs:renderProductPath"),
                        

                    ],
                    og.Controller.Keys.SET_VALUES: [
                        #设置ROS2 Domain ID
                        ("ROS2Context.inputs:domain_id", 0),
                        #
                        ("RenderProduct.inputs:cameraPrim", ros_camera_prim_path),
                        
                        #
                        ("CameraHelper.inputs:topicName", "depth_pcl2"),
                        ("CameraInfoHelper.inputs:topicName", "camera/camera_info2"),
                        
                        # 
                        ("CameraHelper.inputs:frameId", "sim_camera"),
                        ("CameraInfoHelper.inputs:frameId", "sim_camera"),
                        
                        ("CameraHelper.inputs:type", "depth_pcl"),  
                        
                        
                    
                    ],
                },
            )


            print(f"[INFO]  - 相机Prim: {ros_camera_prim_path}")
            print(f"[INFO]  - 发布话题: /camera/image_raw (sensor_msgs/Image)")
            print(f"[INFO]  - 发布话题: /camera/camera_info (sensor_msgs/CameraInfo)")
            return True
            
        except Exception as e:
            print(f"[ERROR] 创建ROS2 Camera Graph失败: {e}")
            import traceback
            traceback.print_exc()
            return False'''
        
    
    def create_tf_ros2_graph(self,tf_parent_prim_path: str, tf_child_prim_path: str):
        try:
            og.Controller.edit(
                {
                    "graph_path": "/Graph/tf",  # Graph路径
                    "evaluator_name": "execution",  # 执行器名称
                },
                {
                    og.Controller.Keys.CREATE_NODES: [
                        # 节点1: 仿真步进触发器（每帧执行一次）
                        ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                        # 节点2: 读取仿真时间
                        ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                        # 节点3: ROS2上下文
                        ("ROS2Context", "isaacsim.ros2.bridge.ROS2Context"),
                        ("PublisherTF", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),

                    ],
                    og.Controller.Keys.CONNECT: [
                        # 连接执行流
                        ("OnPlaybackTick.outputs:tick", "PublisherTF.inputs:execIn"),
                        
                        ("ReadSimTime.outputs:simulationTime", "PublisherTF.inputs:timeStamp"),
                        
                        # 连接ROS2上下文
                        ("ROS2Context.outputs:context", "PublisherTF.inputs:context"),
                        
                        

                    ],
                    og.Controller.Keys.SET_VALUES: [
                        #设置ROS2 Domain ID
                        ("ROS2Context.inputs:domain_id", 0),
                        
                        #
                        ("PublisherTF.inputs:parentPrim", tf_parent_prim_path),
                        ("PublisherTF.inputs:targetPrims", tf_child_prim_path),
                        
                    
                    ],
                },
            )

            return True
            
        except Exception as e:
            print(f"[ERROR] 创建ROS2 TF Graph失败: {e}")
            import traceback
            traceback.print_exc()
            return False
