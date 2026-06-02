import os
# 强制使用指定的 NVIDIA GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '1'  # 使用GPU 1


# 可选：设置其他相关环境变量确保使用NVIDIA
os.environ['__GLX_VENDOR_LIBRARY_NAME'] = 'nvidia'
os.environ['__VK_LAYER_NV_optimus'] = 'NVIDIA_only'

from omni.isaac.kit import SimulationApp
# 后续代码不变...

import os
from isaacsim import SimulationApp

# 1. 启动 Isaac Sim 应用
# 注意：headless=False 表示打开图形界面，headless=True 表示无界面模式（用于服务器）
simulation_app = SimulationApp({"headless": False})

# 2. 导入必要的模块（必须在 SimulationApp 初始化之后）
import omni.kit.commands
from omni.isaac.urdf import UrdfImporter

# 3. 设置你的 URDF 文件绝对路径
urdf_path = os.path.abspath("/home/gsl/UR10_movable.SLDASM/urdf/UR10_movable.SLDASM.urdf")  # 请修改为你的实际路径

# 4. 创建导入器并加载模型
importer = UrdfImporter()
importer.import_urdf(urdf_path)

# 5. 启动仿真循环（保持应用运行），更新500帧
frame_count = 0
max_frames = 500
try:
    while simulation_app.is_running() and frame_count < max_frames:
        simulation_app.update()  # 更新一帧
        frame_count += 1
        print(f"当前帧数: {frame_count}")
finally:
    # 6. 关闭应用
    print(f"已运行 {frame_count} 帧，正在关闭...")
    simulation_app.close()