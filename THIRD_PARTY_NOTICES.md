# 第三方来源

| 内容 | 来源、许可和改动 |
| --- | --- |
| PiPER 机械臂模型 | 来自 AgileX Robotics 的 [agx_arm_sim 固定版本](https://github.com/agilexrobotics/agx_arm_sim/tree/f8cd8b147c75d59e14f90fb0646770eefa268ed0/mujoco/agilex_arm/agilex_piper)，上游 README 声明 MIT。本项目在运行时读取用户下载的 `piper.xml` 与 `assets/`。 |
| `table_tasks/assets/shirt_flex.json` | 原始几何为 Newton 的 [`unisex_shirt.usd`](https://github.com/newton-physics/newton/blob/main/newton/examples/assets/unisex_shirt.usd)，原始文件 SHA-256 为 `9eb7f161154ce8d3f00253650e78a97d022ebe99b5017656ee965a536d5e64c5`。项目代码提取平面投影、缩放并生成二维网格。附 [Apache-2.0 许可副本](table_tasks/assets/newton-license.txt)。 |
| MuJoCo、NumPy、OpenCV | 独立安装的 Python 运行依赖，保留各软件包附带的许可。 |

PiPER 是 AgileX Robotics 的产品名，用于说明实验所用机械臂模型。
