# lerobot_infer 推理

## 目录

- [1 概述](#sec-1)
- [2 构建](#sec-2)
- [3 启动](#sec-3)
- [附录](#appendix)
  - [表格名录](#table-index)

<a id="sec-1"></a>

## 1 概述

`lerobot_infer` 用关节、夹爪和腕相机观测预测动作。默认使用关节空间 ACT，推理节点不向驱动发送运动指令。

<a id="sec-2"></a>

## 2 构建

从 x86_64 主机的工作区根目录按[统一构建步骤](../../README.md#sec-2)准备 ROS 2 Humble 镜像。镜像已包含本包及其依赖，以下命令也在工作区根目录执行。

<a id="sec-3"></a>

## 3 启动

先在 Jetson 上启动 [RM75、Dex1 和相机驱动](https://github.com/karmueo/robot_control/blob/ce74819a02b829d36c3fcaf4b75a2d54efb82340/src/robot_control_bringup/launch/rm75_dex1.launch.py)，使用 `rm75_dex1.launch.py` 并设置 `enable_usb_camera:=true`。两端同步时钟，使用 Fast DDS 和 `ROS_DOMAIN_ID=42`。按[推理节点订阅项](lerobot_infer/node.py)确认以下反馈连续。

<a id="table-1"></a>

表 1 ACT 所需的设备话题

| **话题** | **消息类型** | **参考频率** |
| --- | --- | --- |
| `/joint_states` | `sensor_msgs/msg/JointState` | 约 200 Hz |
| `/motion_control/left_gripper_state` | `rm_ros_interfaces/msg/Dex1Opening` | 约 50 Hz |
| `/usb_camera/wrist/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | 约 30 Hz，1920 × 1080 JPEG |

默认使用左夹爪（ID 1），[反馈](../rm_ros_interfaces/msg/Dex1Opening.msg)中 `left_feedback_epoch` 应非零。右夹爪（ID 0）对应 `/motion_control/right_gripper_state`。收不到数据时检查驱动、域编号和网卡白名单。

退出其他推理、控制和遥操程序。通过 `.env` 的 `INFER_CONFIG` 选择 [ACT 配置](config/act_joints.yaml) 或 [DP 配置](config/dp_tcp.yaml)，容器工作目录为 `/ws`。

<a id="infer-config"></a>

**推理配置迁移**

每个策略使用一个 YAML 文件。复制对应模板，将旧字段的值填入下表所列的分组。点号表示 YAML 嵌套层次，文件中用缩进表达。旧版扁平推理配置及混用格式会被拒绝。ROS 参数名、控制配置和 TCP 标定文件格式保持不变。

| 分组 | 旧字段 → 新组内字段（未标箭头的字段同名） |
| --- | --- |
| `policy` | `policy_type` → `type`、`action_space` |
| `policy.diffusion` | `dp_optimize` → `optimize`、`dp_num_inference_steps` → `num_inference_steps` |
| `model` | `backend` |
| `model.torch` | `checkpoint_path`、`torch_precision` → `precision` |
| `model.tensorrt` | `export_path`、`trt_precision` → `precision` |
| `runtime` | `worker_python`、`device`、`model_warmup_steps` → `warmup_steps`、`cuda_keepalive` |
| `observation` | `image_topic`、`robot_tcp_calibration`、`gripper_motor_id` |
| `action` | `arm_action_source` → `arm_source`、`gripper_action_source` → `gripper_source`、`action_offset_steps` → `offset_steps` |
| `execution` | `execution_mode` → `mode`、`prediction_steps`、`trajectory_fps`、`control_frequency`、`max_execution_steps` |
| `timeout` | `inference_timeout_s` → `inference_s`、`model_startup_timeout_s` → `model_startup_s` |
| `diagnostics.recording` | `record_enabled` → `enabled`、`record_dir` → `directory` |
| `diagnostics.profiling` | `profiling_enabled` → `enabled` |

请从已有配置删除 `execution.replan_steps`。ACT 和 DP 都在模型空闲且有新同步观测时立即提交推理。模型忙时保留最新观测及所需历史，每次最多一个在途请求。轨迹独立按 30 Hz 发布，时间戳模式在新轨迹首个动作生效前继续采样仍有效的旧轨迹，FIFO 模式跳过请求提交时已排队的重叠动作。

ACT 可省略 `policy.diffusion` 和 `observation.robot_tcp_calibration`。DP 必须填写 TCP 标定路径，省略优化开关和去噪步数时分别使用 `false` 和 `50`。其余字段均须保留，包括未启用后端的路径和精度。

<a id="table-2"></a>

表 2 ACT 预测配置

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `model.torch.checkpoint_path` | 加载 PyTorch 权重 | 输入目录 | 必填，指向 `outputs/train` 下含 `config.json` 和 `model.safetensors` 的 `pretrained_model` 目录 |
| `diagnostics.recording.enabled` | 保存会话数据 | 行为控制项 | 必填，布尔值，`predict` 服务通过 `--record` 为本次测试开启录制，组合启动仍按 YAML 执行 |

```bash
# ACT 和 DP 共用此命令，完成 100 次预测，不启动控制节点
docker compose run \
  --rm \
  predict
```

等待 `Recording finalized` 和容器正常退出，记下会话目录。此模式没有键盘控制服务。

<a id="table-3"></a>

表 3 一次性容器参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--rm` | 退出后删除容器 | 行为控制项 | 默认保留容器 |
| `服务名` | 选择运行环境 | 输入值 | 必填，`predict` 或 `infer` 共享主机网络，`test` 隔离网络 |
| `命令及参数…` | 覆盖服务命令 | 输入值 | 省略时使用 [Compose](../../compose.yaml) 的 `command` |

<a id="analyze"></a>

将末行替换为本次会话在容器内的实际路径。

```bash
# 检查本次预测的请求数、轨迹间断和停止原因
docker compose run \
  --rm \
  -T \
  predict \
  ros2 run \
  lerobot_infer \
  analyze_inference \
  /ws/outputs/records/infer_record_YYYYMMDD_HHMMSS_XXXXXX
```

[诊断报告](lerobot_infer/analyze_inference.py)应显示 `"requests": 100`、`"gaps": 0`，且 `stops` 仅含 `stopped`。通过后再启动组合服务。

<a id="table-4"></a>

表 4 会话分析

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `包名` | 定位 ROS 包 | 输入值 | 必填，lerobot_infer |
| `可执行文件` | 选择分析入口 | 输入值 | 必填，analyze_inference |
| `path` | 指定会话或基准缓存 | 输入目录 | 必填，默认模式读取会话 diagnostics |
| `--benchmark` | 分析历史基准缓存 | 行为控制项 | 默认关闭，须与 --config-dir 同用 |
| `--config-dir` | 指定 t0.yaml 到 t5.yaml 所在目录 | 输入目录 | 默认未设置，仅用于基准模式 |
| `-h, --help` | 显示帮助并退出 | 行为控制项 | 默认不显示 |

需要连续推理时，按[组合启动步骤](../../README.md#sec-4)运行。推理节点提供 `/lerobot_infer/set_session` 服务，通过 `/lerobot_infer/status` 和 `/lerobot_infer/predicted_action` 向控制节点发布状态和动作。键盘服务由控制节点提供。

可选的 [DP 配置](config/dp_tcp.yaml)使用回合首帧相对 TCP 位姿。需另备 DP 权重、`T_end_tcp.local.yaml` 标定和 [Robotic_Arm SDK](lerobot_infer/tcp.py)。组合启动时将 `config` 和 `control_config` 分别指向推理包和[控制包](../lerobot_control/config/dp_tcp.yaml)的 `config/dp_tcp.yaml`，先保持只读。

<a id="appendix"></a>

## 附录

<a id="table-index"></a>

### 表格名录

- [表 1 ACT 所需的设备话题](#table-1)
- [表 2 ACT 预测配置](#table-2)
- [表 3 一次性容器参数](#table-3)
- [表 4 会话分析](#table-4)
