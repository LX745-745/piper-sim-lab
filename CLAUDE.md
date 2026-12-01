# PiPER Sim Lab 维护说明

- 运行入口和输入输出见[折衣复现指南](docs/workflow.md)。
- `table_tasks/make_smoke_dataset.py` 与 `fit_policy.py` 可在只有 NumPy 的 CPU 环境检查。
- `vm_task.py` 依赖 MuJoCo 模型和 OpenCV。探针返回状态结果，录像需要能渲染的环境。
- 修改数据格式时，同时更新清单、尺寸校验、划分验证和合成样例。
- 对外说明时保留合成示例、归档复训和仿真推理的各自结果与适用条件。
- 增补第三方内容须保留来源和许可。公开材料使用筛查过的截图、相对链接和可区分的替代文本。
