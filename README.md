# PiPER 仿真训练与推理

用两台 PiPER 在 MuJoCo 中协作叠一件柔性 T 恤，把示教、训练、动作回放和验收串在一起。

![MuJoCo 中的两台 PiPER 机械臂完成折叠，粉色 T 恤留在深色折衣板上](docs/media/dual-fold-result.jpg)

[查看演示](https://lx745-745.github.io/piper-sim-lab/) · [快速开始](#快速开始) · [流程与输出](docs/workflow.md) · [验证结果](#验证结果) · [第三方来源](THIRD_PARTY_NOTICES.md)

两臂先夹住两边并一起抬布，再交替将两侧向内折，最后松夹、撤离。一次归档回放中，布料最终宽度为 **50.16 mm**，两臂共同抬布 **1.60 秒**。

## 快速开始

准备 Python 3.11 或以上，在仓库根目录运行。这个 CPU 示例用程序生成的合成轨迹检查读取、训练和策略导出，可离线使用已安装的 NumPy。

```bash
python -m pip install numpy==2.3.5
python table_tasks/make_smoke_dataset.py .validation/smoke/dataset.tar
python table_tasks/fit_policy.py .validation/smoke/dataset.tar .validation/smoke/policy --allow-synthetic
```

终端结果应包含 `training_episodes: 4`、`action_steps: 4`、`action_size: 14` 及 `synthetic_fixture: true`。输出目录下生成 `dataset_manifest.json`、`training.json` 和 `policy.npz`。再次执行时使用新的输出路径。

在 Bash 中也可运行 `bash setup.sh` 创建独立环境并安装 NumPy。合成轨迹用于验证数据格式和代码路径。真实示教、模型评估与仿真前提见[复现指南](docs/workflow.md)。

## 训练和推理流程

1. **录制与筛选。** 两路腕部图像与 14 维状态、14 维动作按同一控制步记录。逐轮验证可物理回放后收录，训练、验证和测试按布局种子分开。
2. **拟合策略。** Vision-BC 从起始腕部图像提取布料中心，用最小二乘拟合两臂的控制序列。
3. **执行与验收。** 仿真按动作更新，逐步检查共同抬布、两侧折入、双臂间接触和落稳。全景和腕部视角用于回看失误。

## 验证结果

| 检查 | 输入 | 实际结果 |
| --- | --- | --- |
| 合成数据快速开始 | 4 条训练轨迹 | 在 Windows 独立 Python 环境完成读入、拟合与导出。生成 4 步 × 14 维策略。 |
| 本次真实归档复训 | 11 条通过校验的示教轨迹，6,149 帧，其中 6 条用于训练 | CPU 导出 559 步 × 14 维策略。策略文件的 SHA-256 与历史存档一致。 |
| 历史仿真推理 | 固定折衣板、同款铺平 T 恤，每轴起始位置变化 ±4 mm | 验证 2/3，独立测试 4/4。独立测试未记录到双臂碰撞接触，折后宽度约 50–61 mm。 |

![归档推理末帧的全景和两路腕部相机，屏幕记录布宽及共同抬布时长](docs/media/dual-fold-three-view.jpg)

截图来自归档仿真。验证中有一轮左侧收边不足。夹持用临时约束布料顶点近似，本次验收范围为离线复训与导出。

## 项目与许可

本候选包含单臂及双臂柔性折衣场景、Vision-BC 数据校验和拟合脚本。AgileX Robotics 提供 PiPER 仿真模型，MuJoCo 提供物理仿真，Newton 提供柔性布料所用网格的来源。

项目自有代码以 [MIT 许可证](LICENSE) 发布。第三方内容保留各自许可，见[第三方说明](THIRD_PARTY_NOTICES.md)。
