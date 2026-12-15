# ROS 2 推理配置

在工作区根目录 `/home/scl/work/lerobot_infer` 操作。仓库只提供 [t4_control.yaml](../src/lerobot_infer/config/t4_control.yaml)。首次使用先[构建工作区并启动设备](../src/lerobot_infer/README.md#1-环境与构建)。

## 1 修改配置

**默认允许实机控制。** 首次联调请先把 `control_enabled` 改为 `false`。修改前按 `e` 停止下发，再退出旧推理节点。保存 YAML 后重新启动即可，无需重新编译。运行中的节点不会自动读取修改。

表 1 常用配置

| 字段 | 当前值 | 配置说明 |
| --- | --- | --- |
| `control_enabled` | `true` | `false` 仅预测，`true` 时按小写 `s` 会向机械臂和夹爪发送目标 |
| `checkpoint_path` | 20261214 训练的 030000 模型 | 换模型时填入 `pretrained_model` 的绝对路径 |
| `gripper_motor_id` | 1 | 现场夹爪为 ID 1，驱动标记为左侧 |
| `replan_steps` | 10 | 最早每 10 个控制周期请求新预测，必须大于 0 且小于执行步数 |
| `max_execution_steps` | 32 | 从观测时刻起最多执行约 1.07 秒。30 步为 1 秒，上限 50 步 |
| `inference_timeout_s` | 3.0 | 单次推理等待上限，单位秒。轨迹到期仍会停止下发 |
| `velocity_scale` | 0.25 | 七轴速度上限倍率，范围为大于 0 且不超过 1 |
| `record_enabled` | `true` | 开启录制，默认保存在启动目录的 `outputs/` |

保留所有字段。完整说明见[配置参数表](../src/lerobot_infer/README.md#5-配置参数)。

## 2 启动与核对

终端一。启动参数只有必填的 `config`，不支持命令行覆盖 YAML 字段。

```bash
# 加载推理工作区
source install/setup.bash

# 加载配置并待机
ros2 launch lerobot_infer \
  lerobot_infer.launch.py \
  config:="$PWD/src/lerobot_infer/config/t4_control.yaml"
```

等待 `Model ready (50 × 8)`，检查配置路径、模型和控制开关。仅预测必须显示 `control_enabled=False`。实机控制显示 `control_enabled=True`，确认现场清空、急停可用、姿态和夹爪开度适合任务后再开始。

终端二。同样从工作区根目录执行。

```bash
# 加载键盘工作区
source install/setup.bash

# 启动键盘
ros2 run infer_karboard \
  infer_karboard
```

按小写 `s` 开始，`e` 停止发布新目标。驱动可能继续执行已收到的目标。退出键盘不会停止推理。机械臂反馈断流后，等待连续稳定 0.5 秒的提示，确认现场后重新按 `s`。
