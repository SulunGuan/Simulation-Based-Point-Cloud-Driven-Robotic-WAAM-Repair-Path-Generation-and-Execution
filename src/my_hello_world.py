# Copyright (c) 2020-2024, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#

from isaacsim.examples.interactive.base_sample import BaseSample
import os
from pathlib import Path
import numpy as np
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.core.api import World
import omni.usd
from pxr import UsdGeom, Gf
from omni.isaac.core.utils.prims import create_prim, define_prim
from pxr import UsdPhysics


# Note: checkout the required tutorials at https://docs.omniverse.nvidia.com/app_isaacsim/app_isaacsim/overview.html

PROJECT_ROOT = Path(os.environ.get("WAAM_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()


class MyHelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()
        return

    def setup_scene(self):
        world_instance = World.instance()
        world_instance.scene.add_default_ground_plane()
        
        box_height = 1.0  
        box_width = 2.0   
        box_depth = 1.0   

        box = DynamicCuboid(
            prim_path="/World/MyBox",
            name="my_Box",
            position=np.array([0, 0, 0.5]),  
            scale=np.array([box_width, box_depth, box_height]),
            color=np.array([0, 0.7, 1.0])
        )
        world_instance.scene.add(box)

        robot_usd_path = str(PROJECT_ROOT / "assets" / "robot" / "test1.usd")

        robot_z_position = box_height

        self.load_robot_usd_on_box(robot_usd_path, robot_z_position)

        return
    
    def load_robot_usd_on_box(self, robot_usd_path: str, z_position: float):
        """在指定高度加载机器人USD文件"""
        try:
            # 获取当前舞台
            stage = omni.usd.get_context().get_stage()
            
            
            # 定义机器人要放置的路径
            robot_prim_path = "/World/UR10_Robot"
            
            # 如果已存在同名prim，先删除
            existing_prim = stage.GetPrimAtPath(robot_prim_path)
            if existing_prim and existing_prim.IsValid():
                omni.kit.commands.execute("DeletePrims", paths=[robot_prim_path])
            
            # 定义机器人Prim
            robot_prim = stage.DefinePrim(robot_prim_path, "Xform")
            
            if not robot_prim or not robot_prim.IsValid():
                print("❌ 无法定义机器人Prim")
                return
            
            # 设置机器人初始位置（在方体上方）
            xform = UsdGeom.Xformable(robot_prim)
            translate_op = xform.AddTranslateOp()
            translate_op.Set(Gf.Vec3f(0.6, 0, z_position))

            robot_prim.GetReferences().AddReference(assetPath=robot_usd_path)

            print(f"✅ 机器人USD已加载到位置 (0.6, 0, {z_position})")

        except Exception as e:
            print(f"❌ 加载机器人USD失败: {e}")
            import traceback
            traceback.print_exc()

    async def setup_post_load(self):

        stage = omni.usd.get_context().get_stage()
        
        rigid_body_api = UsdPhysics.RigidBodyAPI.Get(stage, "/World/MyBox")

        rigid_body_api.GetRigidBodyEnabledAttr().Set(False)

        return

    async def setup_pre_reset(self):
        return

    async def setup_post_reset(self):
        return

    def world_cleanup(self):
        return
