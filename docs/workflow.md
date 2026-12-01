# PiPER 折衣复现指南

## 运行入口

| 文件 | 用途 |
| --- | --- |
| `table_tasks/make_smoke_dataset.py` | 生成独立 CPU 快速开始所需的合成归档。 |
| `table_tasks/fit_policy.py` | 校验轨迹并仅使用训练组拟合策略。 |
| `table_tasks/fetch_robot.py` | 下载固定版本的 AgileX PiPER 模型到本地忽略目录。 |
| `table_tasks/vm_task.py` | 运行物理探针、采集示教或提供本地标准输入输出的仿真控制接口。 |

## 从用户自己的示教开始

真实归档在根目录提供 `manifest.json`，按 `train/`、`validation/`、`test/` 分区，其中文件路径、初始种子、帧数和 SHA-256 在清单登记。轨迹在 MuJoCo 中录像并回放，成功状态随清单保存。

双臂轨迹中，每步将两张 256 × 256 的腕部 RGB 图并排保存为 `256 × 512 × 3`，配对保存关节与夹爪观测及目标。状态和动作各 14 维，控制周期为 0.05 秒。策略从两路起始图像中的布料中心得出初始特征，拟合一整轮的控制序列。

在仓库根目录输入自己的示教归档。执行前准备好 NumPy，命令的第二个参数应指向一个尚未使用的目录。

```bash
python table_tasks/fit_policy.py path/to/dataset.tar .validation/dual-refit
```

`training.json` 给出训练轨迹数、动作步数、动作维度与拟合误差。对历史真实训练档案，本次执行的独立复训检查得到 6 条参与训练、559 × 14 的策略输出，其 SHA-256 与历史产物一致。原始轨迹及历史权重由项目维护者保管。

## 本地仿真前提

物理仿真需要 MuJoCo、OpenCV、固定版本的 PiPER 模型和能正常工作的图形环境。安装完整依赖及获取模型时需要正常访问包索引和 AgileX 模型仓库。先运行无需图形渲染的单场景探针。

```bash
python -m pip install -r requirements.txt
python table_tasks/fetch_robot.py
python table_tasks/vm_task.py fold_dual probe --seed 100
```

如已有兼容模型，可将环境变量 `PIPER_ROBOT_DIR` 设为包含 `piper.xml` 和 `assets/` 的目录。检查探针的退出码及 JSON 中的成功和阶段结果。

准备好图形环境后，可用 `python table_tasks/vm_task.py fold_dual collect example_run` 生成示教目录。该命令将对候选种子执行示教并回放筛选。要对采集结果运行离线拟合，应将所得目录内的清单与分区打成 TAR，确保 `manifest.json` 直接位于归档根目录。仿真的 `serve` 接口接受逐行 JSON 的重置和步进动作，输出状态与指标，用于连接本地策略脚本。候选包内提供该仿真接口与离线拟合脚本。

验收依次检查两臂共同抬布、两侧布边折入、松夹后落稳，以及双臂间的接触。归档录像提供全景和两路腕部视角，结果对同款铺平 T 恤与指定起始布局有效。此次本地验收执行了离线验证和复训，物理仿真记录来自归档。
