# LeRobot ROS 2 推理

`lerobot_infer` 订阅观测并发布预测。[lerobot_control](../lerobot_control/README.md) 接管键盘操作服务、限速和驱动指令。[lerobot_interfaces](../lerobot_interfaces/msg) 定义跨节点消息。两种模型的控制模板默认仅预测。

## 目录

- [1 环境与构建](#sec-1)
- [2 启动设备](#sec-2)
- [3 配置推理](#sec-3)
  - [3.1 ACT推理配置](#sec-3-1)
  - [3.2 DP TCP相对位姿推理配置](#sec-3-2)
- [4 启动推理](#sec-4)
  - [4.1 启动仅预测节点](#sec-4-1)
    - [4.1.1 启动 ACT 关节推理](#sec-4-1-1)
    - [4.1.2 启动 DP TCP 相对位姿推理](#sec-4-1-2)
  - [4.2 通过键盘开始推理](#sec-4-2)
  - [4.3 通过服务启停推理](#sec-4-3)
  - [4.4 检查预测](#sec-4-4)
    - [4.4.1 检查 ACT 关节角](#sec-4-4-1)
    - [4.4.2 检查 DP TCP 目标位姿](#sec-4-4-2)
    - [4.4.3 检查夹爪开度和发布频率](#sec-4-4-3)
  - [4.5 实机控制](#sec-4-5)
- [5 轨迹调度与限速](#sec-5)
- [6 异常处理](#sec-6)
- [7 录制与离线回放](#sec-7)
  - [7.1 用原始 JPEG 复现预测](#sec-7-1)
  - [7.2 转换数据集并回放](#sec-7-2)
- [8 测试与验证](#sec-8)
  - [8.1 模拟驱动](#sec-8-1)
  - [8.2 Jetson 后端对比](#sec-8-2)
  - [8.3 定长预测与日志分析](#sec-8-3)
  - [8.4 逐请求离线计时](#sec-8-4)
- [9 ROS 服务与话题](#sec-9)
- [附录](#appendix)
  - [表格名录](#table-index)

本指南适用于 ROS 2 Humble、Bash、RM75、Dex1（ID 1）和右腕相机。先在仅预测模式检查关节角和夹爪开度，再按需启用实机控制。各终端从 `/home/scl/work/lerobot_infer` 开始，使用相同的 `ROS_DOMAIN_ID`。已有录制且只需离线回放时，直接看[第 7 节](#sec-7)。

<a id="sec-1"></a>

## 1 环境与构建

准备已构建的 `robot_control` 工作区、含 `Dex1Opening` 的新版接口和驱动，以及可读取模型的 LeRobot Python 3.12 环境。本机已安装接口和驱动到 `install/devices`，其他环境请加载对应的新版驱动工作区。[包依赖](package.xml) · [驱动接口](../../../robot_control/src/unitree_gripper/README.md)

```bash
# 加载 ROS 2 Humble
source \
  /opt/ros/humble/setup.bash

# 加载本机接口和设备驱动
source \
  install/devices/setup.bash
```

<details>
<summary>环境参数</summary>

<a id="table-1"></a>

表 1 `source` 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 脚本路径 | 在当前 Bash 会话加载环境 | 输入文件 | 必填，使用可读的 `setup.bash` |
| 脚本参数 | 设置脚本的位置参数 | 输入值 | 可省略，这些环境脚本无需传入 |
| `ROS_DOMAIN_ID` | 让各终端发现同一组节点 | 环境变量 | 未设置时使用 ROS 2 默认域，显式指定时各终端使用同一有效域编号 |

</details>

```bash
# 构建推理节点和键盘
colcon build \
  --packages-up-to lerobot_control infer_karboard
```

<details>
<summary>构建和测试的通用选项</summary>

<a id="table-2"></a>

表 2 `colcon build` 参数及 `colcon test` 共用选项

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `-h`、`--help` | 显示该子命令的帮助，含当前安装的扩展选项 | 标准输出 | 默认关闭 |
| `--packages-select` | 选择指定包 | 输入值 | 未设置时不按此项筛选，包名列表 |
| `--packages-skip` | 跳过指定包 | 输入值 | 未设置，包名列表 |
| `--packages-select-regex` | 按名称匹配包 | 输入值 | 未设置，正则列表 |
| `--packages-skip-regex` | 跳过名称匹配的包 | 输入值 | 未设置，正则列表 |
| `--packages-up-to` | 选择包及递归依赖 | 输入值 | 未设置，包名列表 |
| `--packages-up-to-regex` | 选择匹配的包及递归依赖 | 输入值 | 未设置，正则列表 |
| `--packages-above` | 选择包及递归依赖它们的包 | 输入值 | 未设置，包名列表 |
| `--packages-above-and-dependencies` | 同时纳入上述包的递归依赖 | 输入值 | 未设置，包名列表 |
| `--packages-above-depth` | 按深度限制反向依赖 | 输入值 | 未设置，深度整数后接包名 |
| `--packages-select-by-dep` | 选择依赖指定包的包 | 输入值 | 未设置，包名列表 |
| `--packages-skip-by-dep` | 跳过依赖指定包的包 | 输入值 | 未设置，包名列表 |
| `--packages-skip-up-to` | 跳过指定包及其递归依赖 | 输入值 | 未设置，包名列表 |
| `--packages-skip-build-finished` | 跳过已完成构建的包 | 行为控制项 | 默认关闭 |
| `--packages-select-build-failed` | 选择上次构建失败的包 | 行为控制项 | 默认关闭 |
| `--packages-select-test-failures` | 选择上次有失败用例的包 | 行为控制项 | 默认关闭 |
| `--packages-skip-test-passed` | 跳过上次测试通过的包 | 行为控制项 | 默认关闭 |
| `--packages-start` | 顺序执行时从指定包开始 | 输入值 | 未设置，包名 |
| `--packages-end` | 顺序执行时在指定包结束 | 输入值 | 未设置，包名 |
| `--packages-ignore` | 从发现结果忽略指定包 | 输入值 | 未设置，包名列表 |
| `--packages-ignore-regex` | 从发现结果忽略匹配的包 | 输入值 | 未设置，正则列表 |
| `--base-paths` | 指定递归扫描的根目录 | 输入目录 | 默认 `.`，目录列表 |
| `--paths` | 指定非递归扫描的包目录 | 输入目录 | 与递归发现扩展同装时默认未设置，支持目录和通配模式 |
| `--metas` | 加载包元数据 | 输入文件或目录 | 默认 `./colcon.meta`，支持路径列表 |
| `--ignore-user-meta` | 跳过用户级包元数据 | 行为控制项 | 默认关闭 |
| `--allow-overriding` | 声明允许覆盖底层工作区中的包 | 输入值 | 默认空列表，包名列表 |
| `--executor` | 选择调度方式 | 行为控制项 | 本机默认 `parallel`，可选 `sequential` |
| `--parallel-workers` | 限制并行处理的包数 | 行为控制项 | 默认按可用 CPU 数计算，非负整数，`0` 表示不限 |
| `--event-handlers` | 启用或禁用输出等事件处理器 | 行为控制项 | 省略时采用已安装扩展的默认设置，格式为处理器名后接 `+` 或 `-` |
| `--build-base` | 指定构建目录 | 输入兼输出目录 | 默认 `build` |
| `--install-base` | 指定安装目录 | 构建输出目录、测试输入目录 | 默认 `install` |
| `--test-result-base` | 指定测试结果基目录 | 输出目录 | 默认跟随 `--build-base` |
| `--merge-install` | 使用共享安装前缀，测试时须与构建一致 | 行为控制项 | 默认按包隔离 |
| `--symlink-install` | 构建时尽可能使用符号链接 | 行为控制项 | 默认关闭，仅构建 |
| `--continue-on-error` | 构建出错后继续处理其余可构建的包 | 行为控制项 | 默认关闭，仅构建 |

接口包使用 `ament_cmake`，其他包使用 `ament_python`。本机选项见 [构建入口](../../../../../../usr/lib/python3/dist-packages/colcon_core/verb/build.py)、[包选择扩展](../../../../../../usr/lib/python3/dist-packages/colcon_package_selection/)和[执行器](../../../../../../usr/lib/python3/dist-packages/colcon_core/executor/__init__.py)。

</details>

<a id="sec-2"></a>

## 2 启动设备

终端一。已运行同一组驱动时跳过。确认串口与相机可访问，夹爪初始化区域已清空。核对 [RM75 配置](../../../robot_control/src/rm_driver/config/rm_75_config.yaml) 中的控制器地址 `arm_ip` 和接收反馈的主机地址 `udp_ip`。更换相机 USB 端口后核对 `video_device`。推理需要 1920 × 1080 JPEG。

```bash
# 加载组合启动包和相机
source \
  ../robot_control/install/setup.bash

# 加载新版接口和驱动
source \
  install/setup.bash
```

```bash
# 启动 RM75、Dex1 和腕部相机
ros2 launch \
  robot_control_bringup \
  rm75_dex1.launch.py \
  enable_usb_camera:=true
```

如需自定义配置，在启动命令末尾添加 `arm_config:=绝对路径` 或 `camera_config:=绝对路径`。推理节点无需设置网络地址。

<details>
<summary>设备、相机和 ros2 launch 参数</summary>

<a id="table-3"></a>

表 3 `rm75_dex1.launch.py` 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `arm_config` | 指定 RM75 的 IP、UDP 和七轴配置 | 输入文件 | `rm_driver` 的 `config/rm_75_config.yaml`，YAML |
| `gripper_config_file` | 指定 Dex1-1 串口和控制配置 | 输入文件 | `unitree_gripper` 的 `config/gripper.yaml`，YAML |
| `gripper_network_interface` | 兼容旧启动命令，串口选择由 YAML 决定 | 输入值 | 默认空字符串，已弃用 |
| `enable_usb_camera` | 启用 USB 相机 | 行为控制项 | 默认 `false`，支持 `true`、`false` |
| `camera_config` | 指定相机 YAML | 输入文件 | 默认空，读取已安装 `usb_camera` 包的 `config/usb_camera.yaml` |
| `arm_ip` | RM75 控制器地址 | 机械臂 YAML 输入值 | 本机 YAML 为 `10.6.6.50`，按实际 IPv4 地址填写 |
| `udp_ip` | 接收反馈的主机地址 | 机械臂 YAML 输入值 | 本机配置为 `10.6.6.183`，按实际 IPv4 地址填写 |

<a id="table-4"></a>

表 4 相机 YAML 配置（启用腕相机时生效）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `video_device` | 覆盖相机设备路径 | 输入值 | 默认见相机 YAML，支持 V4L2 主视频设备路径 |
| `width` | 覆盖相机宽度 | 输入值 | 默认取 YAML 的 `1920`，整数，推理要求 1920 |
| `height` | 覆盖相机高度 | 输入值 | 默认取 YAML 的 `1080`，整数，推理要求 1080 |
| `fps` | 覆盖相机帧率 | 输入值 | 默认取 YAML 的 `30`，整数 |
| `frame_id` | 覆盖相机光学坐标系名 | 输入值 | 默认取 YAML 的 `usb_camera_optical_frame`，字符串 |
| `publish_reliability` | 覆盖相机发布可靠性 | 行为控制项 | 默认取 YAML 的 `reliable`，支持 `reliable`、`best_effort` |

见[默认相机配置](../../../robot_control/src/usb_camera/config/usb_camera.yaml)、[组合启动文件](../../../robot_control/src/robot_control_bringup/launch/rm75_dex1.launch.py)和[相机启动文件](../../../robot_control/src/usb_camera/launch/usb_camera.launch.py)。

<a id="table-5"></a>

表 5 `ros2 launch` 通用参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 包名或启动文件路径 | 定位启动入口 | 输入值或文件 | 必填，已安装的 ROS 包名或现有启动文件路径 |
| 启动文件名 | 从指定包查找启动文件 | 输入值 | 给包名时必填，直接传文件路径时省略 |
| 启动参数 | 覆盖启动文件中的配置 | 输入值 | 可省略，格式为 `名称:=值`，同名参数以最后一个为准 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |
| `-n`、`--noninteractive` | 使用非交互模式 | 行为控制项 | 标准输入为终端时默认关闭 |
| `-d`、`--debug` | 输出调试信息 | 行为控制项 | 默认关闭 |
| `-p`、`--print`、`--print-description` | 打印启动描述 | 标准输出 | 默认关闭，与 `--show-args` 互斥 |
| `-s`、`--show-args`、`--show-arguments` | 打印启动文件参数 | 标准输出 | 默认关闭，与 `--print` 互斥 |
| `-a`、`--show-all-subprocesses-output` | 显示所有子进程输出 | 行为控制项 | 默认按启动配置处理 |
| `--launch-prefix` | 指定进程命令前缀 | 输入值 | 未设置，含空格时将前缀整体加引号 |
| `--launch-prefix-filter` | 限定应用前缀的可执行文件 | 输入值 | 未设置，正则字符串 |

见 [ROS 2 Humble 启动入口](../../../../../../opt/ros/humble/lib/python3.10/site-packages/ros2launch/command/launch.py)。

</details>

<a id="sec-3"></a>

## 3 配置推理

启动时用 `config:=` 指定完整的 YAML。切换配置前按 `e` 停止发布目标，退出旧节点后再启动。**不要同时运行多个推理节点或遥操程序。**

除表中注明可省略的字段外，其余字段均必填。见[配置校验](lerobot_infer/config.py)和[模型加载](lerobot_infer/model.py)。

<a id="sec-3-1"></a>

### 3.1 ACT推理配置

编辑 [act_joints.yaml](config/act_joints.yaml)。实机参数单独填写在[控制 YAML](../lerobot_control/config/act_joints.yaml)。

<a id="table-6"></a>

表 6 ACT 推理参数

| **配置项** | **参数作用** | **输入/输出** | **模板值与取值要求** |
| --- | --- | --- | --- |
| `policy_type` | 策略类型 | 输入值 | `act`（默认），可省略 |
| `action_space` | 动作空间 | 输入值 | `joint`（默认），可省略 |
| `backend` | 推理后端 | 输入值 | `torch`，另可选 `tensorrt`，仅限单帧七维 FIFO |
| `worker_python` | 模型进程解释器 | 输入文件 | `…/venv-dp/bin/python`，须可执行并安装对应的 LeRobot 依赖 |
| `device` | 推理设备 | 输入值 | `cuda:0`，支持 `cuda`、`cuda:编号`，PyTorch 仅预测且使用 FP32 时可选 `cpu` |
| `checkpoint_path` | PyTorch 检查点 | 输入目录 | `…/checkpoints/best/pretrained_model`，使用 PyTorch 时须填写，观测帧数从模型的 `config.json` 读取 |
| `torch_precision` | PyTorch 精度 | 输入值 | `fp32`，仅在 CUDA 上使用 PyTorch 时可选 `fp16` |
| `export_path` | TensorRT 导出包 | 输入目录 | `""`，使用 TensorRT 时须填写 |
| `trt_precision` | TensorRT 精度 | 输入值 | `fp32`，另可选 `fp16`，仅 TensorRT 生效 |
| `model_warmup_steps` | 预热次数 | 输入值 | `5`，非负整数，`0` 跳过预热 |
| `cuda_keepalive` | CUDA 保活 | 行为控制项 | `true`，可设为 `false` 关闭 |
| `arm_action_source` | 机械臂动作标签 | 输入值 | `command`，固定为关节指令 |
| `gripper_action_source` | 夹爪动作标签 | 输入值 | `future_state`，另可选 `command` 或 `unspecified`，八维时间戳模式禁用后者 |
| `action_offset_steps` | 首个动作相对观测的偏移 | 输入值 | `1`，固定为下一帧 |
| `gripper_motor_id` | 夹爪电机编号 | 输入值 | `1` 为左侧，`0` 为右侧 |
| `execution_mode` | 轨迹调度 | 输入值 | `timestamp`，仅 PyTorch 支持时间戳调度，另可选 `fifo` |
| `prediction_steps` | 每次预测步数 | 输入值 | `50`，固定值 |
| `trajectory_fps` | 轨迹采样频率 | 输入值 | `30`，单位为 Hz，固定值 |
| `control_frequency` | 预测发布频率 | 输入值 | `30`，单位为 Hz，固定值 |
| `replan_steps` | 时间戳模式最短重规划间隔 | 输入值 | `16`，正整数，单位为步，须小于 `max_execution_steps` |
| `max_execution_steps` | 单段轨迹最多执行步数 | 输入值 | `50`，整数，不超过 `prediction_steps` |
| `inference_timeout_s` | 单次推理超时 | 输入值 | `3.0`，正数，单位为秒，不延长轨迹有效期 |
| `model_startup_timeout_s` | 模型启动超时 | 输入值 | `120.0`，正数，单位为秒 |
| `record_enabled` | 录制会话 | 行为控制项 | `true`，可设为 `false` 关闭 |
| `record_dir` | 录制父目录 | 输出目录 | `outputs/records`，相对路径以启动目录为基准 |
| `profiling_enabled` | 统计分段耗时 | 行为控制项 | `true`，可设为 `false` 关闭 |

<a id="sec-3-2"></a>

### 3.2 DP TCP相对位姿推理配置

编辑 [dp_tcp.yaml](config/dp_tcp.yaml)。**默认仅预测。请在[控制 YAML](../lerobot_control/config/dp_tcp.yaml)中保持 `control_enabled: false`，先验证模型和延迟。**

模板使用 `outputs/checkpoints/last/pretrained_model` 下的 50 步 DDPM 双参考系模型。节点始终提供回合首帧坐标系下的双帧七维状态。LeRobot 预处理器增加相对当前帧的特征，配对的后处理器将动作还原到回合首帧坐标系。旧版无位姿处理器的单参考系模型仍可使用。更换权重时请核对训练数据的坐标系、动作标签和标定。

<a id="table-7"></a>

表 7 DP TCP 相对位姿推理参数

| **配置项** | **参数作用** | **输入/输出** | **模板值与取值要求** |
| --- | --- | --- | --- |
| `policy_type` | 策略类型 | 输入值 | `diffusion`，仅支持此值 |
| `action_space` | 动作空间 | 输入值 | `episode_start_tcp`，相对回合起始 TCP 位姿 |
| `robot_tcp_calibration` | 末端到抓取中心的标定 | 输入文件 | `…/umi_teleop/config/T_end_tcp.local.yaml`，须与示教时的标定一致，ROS 环境需安装 `Robotic_Arm` |
| `backend` | 推理后端 | 输入值 | `torch`，仅支持 PyTorch |
| `worker_python` | 模型进程解释器 | 输入文件 | `…/venv-dp/bin/python`，须可执行并安装对应的 LeRobot 依赖 |
| `device` | 推理设备 | 输入值 | `cuda:0`，支持 `cuda`、`cuda:编号`，PyTorch 仅预测且使用 FP32 时可选 `cpu` |
| `checkpoint_path` | PyTorch 检查点 | 输入目录 | `…/checkpoints/last/pretrained_model`，双帧、七维 DP 模型，预测 8 步 |
| `torch_precision` | PyTorch 精度 | 输入值 | `fp32`，仅在 CUDA 上使用 PyTorch 时可选 `fp16` |
| `dp_optimize` | 启用 DP 的 U-Net 优化、并行 JPEG 解码与 uint8 上传 | 行为控制项 | `true`，可省略，默认 `false`，仅 CUDA 可开启 |
| `dp_num_inference_steps` | DDPM 去噪次数 | 输入值 | 模板为 `20`，省略时为 `50`。取正整数，不得超过检查点训练步数（50 或 100） |
| `export_path` | TensorRT 导出包 | 输入目录 | `""`，留空 |
| `trt_precision` | TensorRT 精度 | 输入值 | `fp32`，PyTorch 不使用，另可填 `fp16` |
| `model_warmup_steps` | 预热次数 | 输入值 | `2`，非负整数，`0` 跳过预热 |
| `cuda_keepalive` | CUDA 保活 | 行为控制项 | `true`，可设为 `false` 关闭 |
| `arm_action_source` | 机械臂动作标签 | 输入值 | `future_state`，固定为未来实测位姿 |
| `gripper_action_source` | 夹爪动作标签 | 输入值 | `future_state`，固定为未来实测开度 |
| `action_offset_steps` | 首个动作相对观测的偏移 | 输入值 | `1`，固定为下一帧 |
| `gripper_motor_id` | 夹爪电机编号 | 输入值 | `1` 为左侧，`0` 为右侧 |
| `execution_mode` | 轨迹调度 | 输入值 | `timestamp` 按观测时间插值，`fifo` 按队列顺序执行，两者均支持实机 |
| `prediction_steps` | 每次预测步数 | 输入值 | `8`，固定值 |
| `trajectory_fps` | 轨迹采样频率 | 输入值 | `30`，单位为 Hz，固定值 |
| `control_frequency` | 预测发布频率 | 输入值 | `30`，单位为 Hz，固定值 |
| `replan_steps` | 时间戳模式最短重规划间隔 | 输入值 | `4`，正整数，单位为步，须小于 `max_execution_steps` |
| `max_execution_steps` | 单段轨迹最多执行步数 | 输入值 | `8`，整数，不超过 `prediction_steps` |
| `inference_timeout_s` | 单次推理超时 | 输入值 | `30.0`，正数，单位为秒，不延长轨迹有效期 |
| `model_startup_timeout_s` | 模型启动超时 | 输入值 | `120.0`，正数，单位为秒 |
| `record_enabled` | 录制会话 | 行为控制项 | `true`，可设为 `false` 关闭 |
| `record_dir` | 录制父目录 | 输出目录 | `outputs/records`，相对路径以启动目录为基准 |
| `profiling_enabled` | 统计分段耗时 | 行为控制项 | `true`，可设为 `false` 关闭 |

#### Orin 上复测 DP 延迟

启用 `dp_optimize` 时，从模型就绪开始，节点在后台预取相机 JPEG，待机也会占用部分 CPU。最多保留三帧，使用 JPEG 完整内容匹配。预取赶不上时，推理仍使用请求中的原始帧。诊断中的 `jpeg_ms` 仅统计提交后等待解码的时间，`rgb_ms` 包含双帧组装。ACT 不走这条路径。

先在工作区根目录做离线测试。示例需要本机已有的原始录制及离线运动学 SDK。每个窗口的前后帧间隔约 33 ms，当前帧到达 20 ms 后提交。输出依次为 P50、P95 和最大值。往返延迟不含这 20 ms、ROS 轮询及逆解。

```bash
preview="$PWD/src/lerobot_infer/config/dp_tcp.yaml"
source install/setup.bash
PYTHONPATH="$PWD/src/lerobot_infer" HF_HUB_OFFLINE=1 outputs/venv-dp/bin/python \
  src/lerobot_infer/test/benchmark_dp.py --timing --config "$preview" \
  --sdk-path "$HOME/.local/lib/python3.10/site-packages" \
  --session outputs/records/infer_record_20261216_095126_m509ogjo --episodes 2 3 7 12
```

MAXN 下 GPU 仍会动态调频。`cuda_keepalive` 不锁频。需要对照时，在独立终端运行[临时稳频工具](scripts/jetson_gpu_clock.py)，再重复上述离线测试。仅该工具需要管理员权限。它会将整机 GPU 频率下限临时提高到当前上限，功耗和温度会增加。不会更改 CPU、内存、风扇或功耗模式。

```bash
sudo /usr/bin/python3 -I src/lerobot_infer/scripts/jetson_gpu_clock.py --seconds 600
```

工具打印原始下限。按 Ctrl+C 或到期后自动恢复，若其他进程更改过下限则不覆盖。强制杀死进程可能跳过恢复，请核对 `/sys/class/devfreq/17000000.gpu/min_freq`。用仅预测的 `timestamp` 节点验证时，检查从相机时间戳到接收预测的总延迟。8 步、30 Hz 下，首块须在约 133 ms 内被调度器接收。未稳定达标前保持 `control_enabled: false`。

<a id="13-启动推理并检查预测"></a>

<a id="sec-4"></a>

## 4 启动推理

<a id="sec-4-1"></a>

### 4.1 启动仅预测节点

使用键盘时，按[第 3 节](#sec-3)选择推理 YAML 和同名的[控制 YAML](../lerobot_control/README.md)。**先确认控制 YAML 中的 `control_enabled: false`。**终端二用于启动节点，终端三用于键盘操作，终端四用于服务调用和预测检查。每个终端首次使用时执行一次以下命令。

```bash
# 加载推理工作区
source \
  install/setup.bash
```

仅需单独调试推理节点时，使用下面的启动命令。此时不启动控制节点，也不使用键盘。另开终端调用会话服务，开始和停止使用同一非零 ID，下次启动换新 ID。

```bash
ros2 launch lerobot_infer lerobot_infer.launch.py config:="$PWD/src/lerobot_infer/config/act_joints.yaml"
# 另一个终端加载工作区后执行
ros2 service call /lerobot_infer/set_session lerobot_interfaces/srv/SetSession '{session_id: 1, start: true}'
ros2 service call /lerobot_infer/set_session lerobot_interfaces/srv/SetSession '{session_id: 1, start: false}'
```

使用键盘时跳过上面的单节点命令，在终端二执行下面对应模型的组合启动命令。核对日志中的配置路径、模型路径和 `control_enabled=False`。模型就绪且关节、右腕图像和夹爪反馈同步后，通过[键盘](#sec-4-2)或[服务](#sec-4-3)开始推理，再[检查预测](#sec-4-4)。

<a id="sec-4-1-1"></a>

#### 4.1.1 启动 ACT 关节推理

```bash
# 加载 ACT 模型并等待开始请求
ros2 launch \
  lerobot_control \
  lerobot_control.launch.py \
  config:="$PWD/src/lerobot_infer/config/act_joints.yaml" \
  control_config:="$PWD/src/lerobot_control/config/act_joints.yaml"
```

[ACT 模板](config/act_joints.yaml)指定的双帧八维模型就绪时显示 `Model ready (50 × 8), n_obs_steps=2`。

<a id="table-8"></a>

表 8 [组合启动参数](../lerobot_control/launch/lerobot_control.launch.py)

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `config` | 加载完整推理配置 | 输入文件 | 必填，无默认值，单层 YAML 映射。不支持命令行覆盖 YAML 字段 |
| `control_config` | 加载独立控制配置 | 输入文件 | 组合启动时必填，单节点启动时不传 |

<a id="sec-4-1-2"></a>

#### 4.1.2 启动 DP TCP 相对位姿推理

```bash
# 加载 DP TCP 相对位姿模型并等待开始请求
ros2 launch \
  lerobot_control \
  lerobot_control.launch.py \
  config:="$PWD/src/lerobot_infer/config/dp_tcp.yaml" \
  control_config:="$PWD/src/lerobot_control/config/dp_tcp.yaml"
```

[DP 模板](config/dp_tcp.yaml)指定的双帧七维模型就绪时显示 `Model ready (8 × 7), n_obs_steps=2`。预览时请确认配置为 `control_enabled: false`。

推理配置可选择 `execution_mode: fifo`。FIFO 不检查首段 133 ms 覆盖要求，也不按观测时间丢弃过期动作。默认每段 8 步，剩 4 步时请求下一段，跳过请求时已排队的重叠步。队列耗尽时暂停发布，超过控制节点的断流时限后本轮结束。推理慢时动作可能滞后或间断，单次推理仍受 `inference_timeout_s` 限制。

<a id="sec-4-2"></a>

### 4.2 通过键盘开始推理

终端三。键盘已运行时直接复用。按 `s` 开始推理，按 `e` 停止发布目标。退出键盘不会停止推理。

```bash
# 启动推理键盘
ros2 run \
  infer_karboard \
  infer_karboard
```

<details>
<summary>键盘启动参数</summary>

<a id="table-9"></a>

表 9 [ros2 run 参数](../../../../../../opt/ros/humble/lib/python3.10/site-packages/ros2run/command/run.py)

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 包名 | 定位键盘包 | 输入值 | 必填，`infer_karboard` |
| 可执行名 | 选择键盘入口 | 输入值 | 必填，`infer_karboard` |
| `--prefix` | 指定执行前缀 | 输入值 | 默认无，含空格时加引号 |
| `argv` | 转发给可执行程序 | 输入值 | 默认空，键盘无需业务参数 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

</details>

<a id="table-10"></a>

表 10 [键盘按键](../infer_karboard/infer_karboard/node.py)（小写，无需回车）

| **按键** | **作用** |
| --- | --- |
| `s` | 从最新观测开始推理 |
| `e` | 停止发布新目标，驱动可能继续执行已收到的目标 |
| `b` | 锁定推理。实机模式请求机械臂停止，不向夹爪发送制动指令 |
| `c` | 解除锁定并待机。实机需先收到成功回执且位姿操作结束 |
| `i` | 实机待机时保存当前七轴初始位姿 |
| `h` / `H` | 先打开夹爪，确认开度达到 98% 后再回到初始位姿 |
| Ctrl+C | 退出键盘 |

<a id="sec-4-3"></a>

### 4.3 通过服务启停推理

终端四。已按 `s` 时跳过本节。**实机模式下调用开始服务也会下发运动目标。**

```bash
# 请求开始推理
ros2 service call \
  /lerobot_infer/start_inference \
  std_srvs/srv/Trigger \
  '{}'
```

收到 `success: true` 后先[检查预测](#sec-4-4)。若服务返回失败，根据响应中的 `message` 检查模型和输入后再调用。

<details>
<summary>服务调用参数</summary>

<a id="table-11"></a>

表 11 `ros2 service call` 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 服务名 | 选择服务 | 输入值 | 必填，使用下文服务表中的全名 |
| 服务类型 | 指定请求和响应类型 | 输入值 | 必填，格式为 `包名/srv/类型` |
| 请求值 | 填充请求字段 | 输入值 | 默认 `{}`，YAML 映射 |
| `-r`、`--rate` | 按频率重复请求 | 行为控制项 | 默认调用一次，单位 Hz，正数 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

见 [ROS 2 Humble 服务调用入口](../../../../../../opt/ros/humble/lib/python3.10/site-packages/ros2service/verb/call.py)。

</details>

```bash
# 完成预测检查后，停止发布目标
ros2 service call \
  /lerobot_infer/stop_inference \
  std_srvs/srv/Trigger \
  '{}'
```

<a id="sec-4-4"></a>

### 4.4 检查预测

在终端四执行对应模型的检查命令。`--once` 收到一条消息后退出。若一直没有输出，检查终端二是否已开始推理或出现[异常](#sec-6)。话题定义见[第 9 节](#sec-9)。

<a id="sec-4-4-1"></a>

#### 4.4.1 检查 ACT 关节角

```bash
# 查看一条关节角预测
ros2 topic echo \
  /lerobot_infer/predicted_joint_states \
  --once
```

确认 `name` 依次为 `joint1` 到 `joint7`，`position` 包含对应的 7 个关节角（rad）。与 `/joint_states` 中同名关节的实测角度对照。

<details>
<summary>话题查看选项</summary>

<a id="table-12"></a>

表 12 `ros2 topic echo` 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 话题名 | 选择要订阅的话题 | 输入值 | 必填，ROS 话题名 |
| 消息类型 | 指定消息类型 | 输入值 | 默认自动发现，具体类型见[发布的话题](#table-26) |
| `--qos-profile` | 设置订阅 QoS 预设 | 行为控制项 | 默认以 `sensor_data` 为基础，支持 `unknown`、`system_default`、`sensor_data`、`services_default`、`parameters`、`parameter_events`、`action_status_default` |
| `--qos-depth` | 覆盖订阅队列深度 | 行为控制项 | 默认随预设，整数 |
| `--qos-history` | 覆盖历史策略 | 行为控制项 | 默认随预设，支持 `keep_last`、`keep_all`、`system_default`、`unknown` |
| `--qos-reliability` | 覆盖可靠性 | 行为控制项 | 默认自动匹配发布端，显式设置其他 QoS 项后随预设，支持 `reliable`、`best_effort`、`system_default`、`unknown` |
| `--qos-durability` | 覆盖持久性 | 行为控制项 | 默认自动匹配发布端，显式设置其他 QoS 项后随预设，支持 `transient_local`、`volatile`、`system_default`、`unknown` |
| `--csv` | 以 CSV 输出字段 | 标准输出 | 默认关闭 |
| `--field` | 只显示指定字段 | 输入值 | 默认显示全部，用点号指定子字段 |
| `-f`、`--full-length` | 显示完整数组、字节和字符串 | 行为控制项 | 默认按截断长度显示 |
| `-l`、`--truncate-length` | 设置截断长度 | 行为控制项 | 默认 128，非负整数 |
| `--no-arr` | 隐藏数组字段 | 行为控制项 | 默认关闭 |
| `--no-str` | 隐藏字符串字段 | 行为控制项 | 默认关闭 |
| `--flow-style` | 使用 YAML 行内集合格式 | 行为控制项 | 默认关闭，使用 CSV 时无效 |
| `--lost-messages` | 兼容旧命令 | 行为控制项 | 默认关闭，已弃用 |
| `--no-lost-messages` | 关闭丢消息提示 | 行为控制项 | 默认关闭 |
| `--raw` | 显示原始二进制消息 | 标准输出 | 默认关闭 |
| `--filter` | 筛选要显示的消息 | 输入值 | 默认未设置，使用以 `m` 表示消息的 Python 表达式 |
| `--once` | 收到首条符合条件的消息后退出 | 行为控制项 | 默认持续订阅 |
| `--no-daemon` | 直接创建 ROS 节点 | 行为控制项 | 默认可用时使用 ROS 2 daemon |
| `--spin-time` | 设置直接节点的发现等待时间 | 行为控制项 | 默认 0.5 秒，浮点数 |
| `-s`、`--use-sim-time` | 启用仿真时间 | 行为控制项 | 默认关闭 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

见 [ROS 2 Humble 话题查看入口](../../../../../../opt/ros/humble/lib/python3.10/site-packages/ros2topic/verb/echo.py)。

</details>

<a id="sec-4-4-2"></a>

#### 4.4.2 检查 DP TCP 目标位姿

```bash
# 查看一条 TCP 位姿预测
ros2 topic echo \
  /lerobot_infer/predicted_tcp_pose \
  --once
```

确认 `header.frame_id` 为 `base_link`。`pose.position` 是抓取中心在基座坐标系下的位置（m），`pose.orientation` 是姿态四元数（`x, y, z, w`）。需要核对逆解关节角时，使用[关节角检查命令](#sec-4-4-1)。

<a id="sec-4-4-3"></a>

#### 4.4.3 检查夹爪开度和发布频率

两份模板的模型均预测夹爪开度。使用七维 ACT 模型时跳过开度检查。

```bash
# 查看一条夹爪开度预测
ros2 topic echo \
  /lerobot_infer/predicted_gripper_opening \
  --once
```

确认 `data` 在 0 到 1 之间。两种模型都发布关节目标，可用同一话题检查发布频率。按 Ctrl+C 结束观察。

```bash
# 查看关节目标的发布频率和间隔
ros2 topic hz \
  /lerobot_infer/predicted_joint_states
```

<details>
<summary>话题频率统计参数</summary>

<a id="table-13"></a>

表 13 [ros2 topic hz 参数](../../../../../../opt/ros/humble/lib/python3.10/site-packages/ros2topic/verb/hz.py)

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 话题名 | 订阅并统计消息间隔 | 输入值 | 必填，ROS 话题名 |
| `-w`、`--window` | 统计窗口 | 输入值 | 默认 10000 条，正整数 |
| `--filter` | 筛选消息 | 输入值 | 默认全部，使用变量 `m` 的 Python 表达式 |
| `--wall-time` | 使用墙上时钟 | 行为控制项 | 默认关闭 |
| `--spin-time` | 等待发现 | 输入值 | 默认 0.5 秒，浮点数 |
| `-s`、`--use-sim-time` | 使用仿真时间 | 行为控制项 | 默认关闭 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

</details>

<a id="14-真机控制与操作服务"></a>

<a id="sec-4-5"></a>

### 4.5 实机控制

以下操作适用于 ACT。**当前 DP 模板的推理延迟超过[重规划间隔](#sec-3-2)，请保持仅预测。**

1. 在仅预测模式下核对首个预测目标与实测关节角、夹爪开度。按 `e` 或调用[停止服务](#sec-4-3)结束预测，在终端二按 Ctrl+C 退出旧节点。
2. 确认工作区已清空、硬件急停可用、初始姿态和开度适合任务。将 [ACT 控制配置](../lerobot_control/config/act_joints.yaml)中的 `control_enabled` 改为 `true` 并保存。
3. 在终端二重新执行 [ACT 启动命令](#sec-4-1-1)。核对 `control_enabled=True`，等待模型就绪和实机控制待机提示，确认驱动已订阅对应指令话题。
4. **按 `s` 或调用开始服务将驱动机械臂和夹爪。** 确认可以运动后再开始推理。

```bash
# 在 CANFD 实机控制模式下查看指令发布频率
ros2 topic hz \
  /rm_driver/movej_canfd_cmd
```

<a id="sec-5"></a>

## 5 轨迹调度与限速

[时间戳调度](lerobot_infer/trajectory.py)从最新观测的下一拍开始，每 1/30 秒取一个目标，按当前时间插值。一次只处理一个请求。等待新预测期间，当前轨迹的有效期保持不变。

收到有效的新预测后，节点直接替换当前轨迹，按当前时间采样关节目标和夹爪开度。夹爪开度限制在 0 到 1。[关节限速](lerobot_infer/arm_controller.py)取实际控制间隔与 1/30 秒中的较小值。

<a id="sec-6"></a>

## 6 异常处理

- **启动失败**。检查 YAML 路径、字段名和类型。组合启动需要 `config` 和 `control_config`。旧 YAML 需按[迁移说明](../lerobot_control/README.md)拆分。
- **首块余量不足**。出现 `Prediction startup coverage` 时会在首次下发前用新观测重试一次。成功后自动继续，按 `e` 可取消。
- **轨迹耗尽**。`Prediction execution horizon exhausted` 表示新轨迹未及时接续，本轮已结束。检查诊断记录中的观测年龄和推理耗时。50 步约 1.67 秒，首块至少要剩约 833 ms。
- **机械臂反馈中断**。实机控制期间，关节反馈间隔或年龄超过 50 ms、关节越限或机械臂指令订阅端丢失时，停止下发并清空轨迹。驱动可能继续执行已接收目标。反馈正常时无法可靠检测单向指令丢失。
- **恢复待机**。观测和驱动反馈均连续稳定 0.5 秒后，控制节点提示恢复。所选夹爪重连会重新计时。确认现场后重新按 `s`，从当前实测姿态开始。提前按键不会排队，不会自动恢复。
- **推理请求无响应**。普通停止后仍等待在途请求到原定期限，丢弃旧结果。超过 `inference_timeout_s` 仍无响应时，节点结束本轮，在后台回收旧 Worker，再重新加载模型并按配置预热。模型就绪后手动按 `s`。重新加载失败时保持停用，检查日志后重启推理节点。
- **推理停止未确认**。控制节点禁止下发，急停锁定无法解除。恢复通信后重试 `e`，确认推理停止。
- **驱动停止回执超时**。先在控制器上核对状态，再重启控制节点。

见[控制与反馈检查](../lerobot_control/lerobot_control/node.py)和[轨迹调度与限速](#sec-5)。

<a id="sec-7"></a>

## 7 录制与离线回放

在推理 YAML 中设置 `record_enabled: true`。推理诊断的 `tick` 保存限速前预测，独立录制组件按回合 ID 和帧序号关联 `published` 事件。实机 `raw/` 只使用已下发指令，未下发时只保存诊断。会话默认保存在启动目录的 `outputs/records/infer_record_YYYYMMDD_HHMMSS_<唯一后缀>/`，可用 `record_dir` 更换父目录。记下日志 `Recording directory` 后的绝对路径。

停止、急停、回位、故障或退出后，等待 `Recording finalized`。录制失败不影响推理，请检查节点日志。[录制逻辑](lerobot_infer/action_recording.py) · [写盘进程](lerobot_infer/recording.py)

```bash
# 将示例替换为本次录制的绝对路径
SESSION=/home/scl/work/lerobot_infer/outputs/records/infer_record_YYYYMMDD_HHMMSS_XXXXXX
```

<details>
<summary>录制环境与会话变量</summary>

<a id="table-14"></a>

表 14 Bash 会话参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `HANDUMI_ROOT` | 定位录制工具 | 输入环境变量 | 可省略，默认 `/home/scl/work/handumi-sw` |
| `HANDUMI_PYTHON` | 录制进程解释器 | 输入环境变量 | 可省略，默认 `$HANDUMI_ROOT/.venv/bin/python` |
| `SESSION` | 保存录制会话路径 | 输入目录 | 无默认值，使用已封口的会话根目录 |

</details>

<a id="sec-7-1"></a>

### 7.1 用原始 JPEG 复现预测

仅需 `diagnostics/`，仅预测模式也可用。多帧请求的 `history` 保存各历史帧的时间戳、状态和 JPEG 文件名。缺少历史时输出 `offline_error`，不会拼接稀疏请求。

```bash
# 进入 LeRobot 工作区
cd \
  /home/scl/work/lerobot
```

<details>
<summary>切换目录参数</summary>

<a id="table-15"></a>

表 15 `cd` 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 目录 | 更换当前目录 | 输入目录 | 可用绝对或相对路径，`-` 返回上次目录，省略时进入主目录 |
| `-L`、`-P` | 选择路径解析方式 | 行为控制项 | Bash 通常按逻辑路径 `-L` 解析，`-P` 使用物理路径 |
| `-e` | 无法确定新目录时返回失败 | 行为控制项 | 默认关闭，配合 `-P` 使用 |

</details>

```bash
# 使用原始 JPEG 逐请求回放
PYTHONPATH=../lerobot_infer/src/lerobot_infer ../lerobot_infer/outputs/venv-dp/bin/python -m lerobot_infer.compare_recording \
  "$SESSION" \
  > "$SESSION/replay.jsonl"
```

DP 录制在请求中保存 `measured_positions`、`actual_tcp`、`start_tcp`、相对状态和随机种子。仅使用原始 JPEG 回放，可查看逐请求的最大位置误差（m）、旋转测地角（rad）、夹爪绝对误差和耗时。ACT 回放给出关节最大误差（rad）、夹爪开度误差和耗时。历史十步预测与新版预测按共同前缀比较。[报告字段](lerobot_infer/compare_recording.py)

<details>
<summary>离线回放参数</summary>

<a id="table-16"></a>

表 16 `compare_recording` 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `session` | 定位模型设置、图像和请求日志 | 输入目录 | 必填，会话根目录 |
| `--dataset` | 改用转换后的图像和状态 | 输入目录 | 省略时使用原始 JPEG，指定时须为对应的 LeRobot 数据集 |
| `--checkpoint-path` | 替换模型 | 输入目录 | 默认沿用录制模型。替换时维度须一致，录制帧数须覆盖所需历史 |
| `--device` | 选择推理设备 | 输入值 | 默认沿用录制设备，CUDA 或 PyTorch 的 `cpu` |
| `PYTHONPATH` | 定位回放模块 | 输入环境变量 | 可省略于模块已安装的环境；源码运行时指向 `src/lerobot_infer` |
| `>` | 保存逐请求 JSONL | 输出文件 | 默认标准输出；重定向会创建或覆盖文件 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

</details>

<a id="sec-7-2"></a>

### 7.2 转换数据集并回放

本节的 `--dataset` 回放适用于 ACT。TCP 实机录制在 `raw/` 中用实测关节角和限速后下发的关节角分别计算 `actual_tcp` 和 `target_tcp`。诊断日志的 `tick.target_tcp` 保留限速前的模型目标。转换后的关节数据缺少原始推理回合的起点，请按第 7.1 节回放 DP。仅在会话含 `raw/` 且需要验证训练数据时执行。实机录制会对齐 30 FPS 图像、关节角、夹爪开度和已发目标。对齐失败、JPEG 损坏或图像间隔超过 50 ms 时分段，每段至少两帧。转换期间 `raw/` 被锁定，诊断录制仍可继续。

```bash
# 进入转换工作区
cd \
  /home/scl/work/handumi-sw
```

```bash
# 加载 HandUMI 转换工具
source \
  ros2/install/setup.bash
```

```bash
# 将会话中的原始回合转换到同级的 LeRobot 数据集目录
ros2 run \
  umi_record \
  convert \
  "$SESSION"
```

每段 N 帧生成 N−1 条样本。30 FPS 的原始 JPEG 字节随采样写入 LeRobot 图像列。动作标签使用下一采样点的已发关节目标和实测夹爪开度。[转换入口](../../../handumi-sw/ros2/src/umi_record/scripts/convert) · [转换参数](../../../handumi-sw/ros2/src/umi_record/scripts/convert_record.py)

<details>
<summary>录制转换参数</summary>

<a id="table-17"></a>

表 17 `ros2 run umi_record convert` 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 包名 | 定位转换包 | 输入值 | 必填，`umi_record` |
| 可执行名 | 选择转换入口 | 输入值 | 必填，`convert` |
| `--prefix` | 设置运行前缀 | 输入值 | 默认无，带空格时加引号 |
| `source` | 推理录制会话或原始数据集 | 输入目录 | 必填，已封口的会话目录或原始数据目录 |
| `--output` | 保存 LeRobot 数据集 | 输出目录 | 默认在源目录同级创建 `lerobot_<源目录名>`，目标须尚不存在 |
| `--action-source` | 七轴动作标签，夹爪使用下一拍实测开度 | 输入值 | 默认 `command`，可选 `future_state` |
| `--workers` | 并行准备回合 | 输入值 | 默认 2，正整数 |
| `HANDUMI_PYTHON` | 选择转换解释器 | 输入文件 | 默认当前目录的 `.venv/bin/python` |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

</details>

沿用同一终端的 `SESSION` 和默认输出目录。指定过 `--output` 时，将下方 `--dataset` 的值换成实际目录。

```bash
# 进入 LeRobot 工作区
cd \
  /home/scl/work/lerobot

# 对比同次会话的 LeRobot 观测
PYTHONPATH=../lerobot_infer/src/lerobot_infer ../lerobot_infer/outputs/venv-dp/bin/python -m lerobot_infer.compare_recording \
  "$SESSION" \
  --dataset "${SESSION%/*}/lerobot_${SESSION##*/}" \
  > "$SESSION/replay_dataset.jsonl"
```

数据集回放按时间戳匹配同一回合的观测，跳过回合外、末帧或缺少历史的请求。详见[回放参数](#table-16)。

<a id="sec-8"></a>

## 8 测试与验证

<a id="sec-8-1"></a>

### 8.1 模拟驱动

在推理工作区根目录另开终端。测试使用独立 ROS 域和模拟驱动。见[集成测试](../lerobot_control/test/test_ros_integration.py)。

```bash
# 加载测试终端的推理工作区
source \
  install/setup.bash
```

```bash
# 运行该包的集成测试
colcon test \
  --packages-select lerobot_infer lerobot_control \
  --python-testing pytest
```

<details>
<summary>集成测试参数</summary>

<a id="table-18"></a>

表 18 `colcon test` 专用参数（共用选项见表 2）

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--python-testing` | 选择 Python 测试框架 | 行为控制项 | 默认根据包的 `tests_require` 判断，本机支持 `pytest`、`setuppy_test` |
| `--pytest-args` | 向 pytest 转发参数 | 输入值 | 默认未设置，参数列表 |
| `--pytest-with-coverage` | 生成 pytest 覆盖率报告 | 行为控制项 | 默认关闭，需安装 pytest-cov |
| `--unittest-args` | 向 setuptools 测试转发参数 | 输入值 | 默认未设置，参数列表 |
| `--retest-until-fail` | 通过后最多重跑指定次数 | 行为控制项 | 默认 0，非负整数，pytest 需安装 pytest-repeat，与 `--retest-until-pass` 互斥 |
| `--retest-until-pass` | 失败后最多重跑指定次数 | 行为控制项 | 默认 0，非负整数，pytest 需安装 pytest-rerunfailures，与 `--retest-until-fail` 互斥 |
| `--abort-on-error` | 某个包的测试任务报错时停止 | 行为控制项 | 默认关闭，用例失败单独统计 |
| `--return-code-on-test-failure` | 有失败用例时返回非零状态 | 行为控制项 | 默认关闭 |

见 [colcon 测试入口](../../../../../../usr/lib/python3/dist-packages/colcon_core/verb/test.py)和 [Python 测试选项](../../../../../../usr/lib/python3/dist-packages/colcon_core/task/python/test/)。

</details>

```bash
# 查看测试汇总和失败详情
colcon test-result \
  --verbose
```

确认汇总中的错误和失败用例数均为 0。

<details>
<summary>测试结果参数</summary>

<a id="table-19"></a>

表 19 `colcon test-result` 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--test-result-base` | 指定结果目录 | 输入目录 | 默认 `build`，必须存在 |
| `--all` | 列出包括通过项在内的结果 | 行为控制项 | 默认关闭 |
| `--result-files-only` | 仅打印结果文件路径 | 标准输出 | 默认关闭 |
| `--verbose` | 显示错误与失败详情 | 标准输出 | 默认关闭 |
| `--delete` | 确认后删除结果文件 | 行为控制项 | 默认关闭 |
| `--delete-yes` | 直接删除结果文件 | 行为控制项 | 默认关闭 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

见 [colcon 结果入口](../../../../../../usr/lib/python3/dist-packages/colcon_test_result/verb/test_result.py)。

</details>

```bash
# 在 CUDA 环境中用模板权重对比原生 LeRobot 和优化推理，无需启动 ROS
LEROBOT_DP_CONFIG="$PWD/src/lerobot_infer/config/dp_tcp.yaml" HF_HUB_OFFLINE=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$PWD/src/lerobot_infer" \
  outputs/venv-dp/bin/python -m pytest -q src/lerobot_infer/test/test_policy_checkpoint.py

# 在含 PyArrow 的解释器中补测回放
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$PWD/src/lerobot_infer" /home/scl/work/lerobot_infer/outputs/venv-dp/bin/python -m pytest \
  -q \
  src/lerobot_infer/test/test_compare_recording.py
```

<details>
<summary>回放测试参数</summary>

<a id="table-20"></a>

表 20 回放测试参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `PYTEST_DISABLE_PLUGIN_AUTOLOAD` | 禁用外部插件自动加载 | 输入环境变量 | 默认未设置，示例为 1 |
| `PYTHONPATH` | 定位源码 | 输入环境变量 | 默认由环境决定，示例指向推理包源码 |
| `-q`、`--quiet` | 精简输出 | 行为控制项 | 默认关闭 |
| 测试路径 | 指定回放测试文件 | 输入文件 | 省略时由 pytest 自动发现 |

</details>

<a id="sec-8-2"></a>

### 8.2 Jetson 后端对比

在 Jetson 的推理工作区根目录执行。以下为 ACT 示例，使用合成输入，请替换模型路径。测试录制帧时可加 `--dataset /数据集目录`，状态维度须与检查点一致。仅测试 PyTorch 时省略 `--export-path`。

```bash
# 用相同输入比较 PyTorch 和两个 TensorRT 引擎
PYTHONPATH="$PWD/src/lerobot_infer" /home/scl/work/lerobot_infer/outputs/venv-dp/bin/python src/lerobot_infer/test/smoke_backends.py \
  --checkpoint-path /模型目录/pretrained_model \
  --export-path /对应的单帧七维导出包 \
  --frames=4
```

输出包含各后端耗时和 TensorRT 相对 PyTorch 的最大关节角误差。ACT PyTorch 输出为 50 × 7 或 50 × 8，DP 测试时将 `--checkpoint-path` 和 `--export-path` 换成 `--config src/lerobot_infer/config/dp_tcp.yaml`。单帧七维模型与 TensorRT 对比前 10 步，FP32 误差超过 0.1° 时判失败。多帧或八维模型跳过 TensorRT。见[测试脚本](test/smoke_backends.py)。

<details>
<summary>后端对比参数</summary>

<a id="table-21"></a>

表 21 `smoke_backends.py` 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `PYTHONPATH` | 让解释器及子进程找到工作区源码 | 输入环境变量 | 命令设为 `$PWD/src/lerobot_infer`，须能导入 `lerobot_infer` |
| `--dataset` | 指定本地 LeRobot 数据集 | 输入目录 | 省略时使用合成图像和零关节角。录制数据须含 `observation.images.right_wrist` 和 `observation.state` |
| `--frames` | 指定取帧数 | 输入值 | 默认 1，正整数 |
| `--device` | 指定推理设备 | 输入值 | 默认 `cuda:0`，支持 CUDA 设备。`cpu` 只跑 PyTorch |
| `--checkpoint-path` | 指定 ACT PyTorch 检查点 | 输入目录 | 与 `--config` 二选一，支持模型目录、含 `pretrained_model` 或 `last/pretrained_model` 的目录 |
| `--config` | 按仅预测 YAML 测试指定后端 | 输入文件 | 与 `--checkpoint-path` 二选一，设备和导出包由 YAML 指定 |
| `--export-path` | 指定 TensorRT 模型包 | 输入目录 | 可选，仅对比单帧七维模型 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

</details>

<a id="sec-8-3"></a>

### 8.3 定长预测与日志分析

按[第 3 节](#sec-3)指定模型，设置 `record_enabled: true`。**先退出已有推理节点**，[定长预测脚本](test/predict_only.py)会自行创建节点。

```bash
# 加载推理工作区
source \
  install/setup.bash
```

```bash
# 指定完整的仅预测配置
CONFIG="$PWD/src/lerobot_infer/config/act_joints.yaml"

# 使用已启动设备的实时观测
python3 src/lerobot_infer/test/predict_only.py \
  --config "$CONFIG" \
  --live
```

回放时先按[第 7 节](#sec-7)设置会话目录，将 `--live` 换成 `--replay "$SESSION"`。单帧模型在请求之间保持最近观测。多帧模型要求同一回合的连续帧，间隔超过 50 ms 时改用逐请求离线计时。

<details>
<summary>定长预测参数</summary>

<a id="table-22"></a>

表 22 `predict_only.py` 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--config` | 读取完整配置 | 输入文件 | 必填，示例变量 `CONFIG` 指向 YAML |
| `--live` | 订阅当前域的实时观测 | 行为控制项 | 与 `--replay` 必选其一，不启动驱动 |
| `--replay` | 在本机 ROS 域 108 回放 | 输入目录 | 与 `--live` 互斥，要求夹爪 ID 1，数据耗尽后不循环 |
| `--requests` | 指定有效预测次数 | 输入值 | 正整数，实时默认 100，回放默认 30 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

</details>

将 `SESSION` 更新为脚本输出的新录制目录。

```bash
# 汇总预测耗时、轨迹空档和停止原因
ros2 run \
  lerobot_infer \
  analyze_inference \
  "$SESSION"
```

检查 `roundtrip_ms`、`gaps` 和 `stops`。无控制周期记录时 `gaps` 为 `null`。[统计逻辑](lerobot_infer/analyze_inference.py)

<details>
<summary>统计分析参数</summary>

<a id="table-23"></a>

表 23 `analyze_inference` 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `path` | 指定分析对象 | 输入目录 | 必填，通常为录制会话。历史对比时为基准测试缓存目录 |
| `--benchmark` | 对比历史测试结果 | 行为控制项 | 默认关闭，必须与 `--config-dir` 同用，需 T0、T1、T5 及 validation_T1、validation_T5 的 JSONL 文件 |
| `--config-dir` | 指定历史测试配置 | 输入目录 | 默认未设置，对比时需另备 `t0.yaml` 至 `t5.yaml` 六份仅预测配置 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

</details>

<a id="sec-8-4"></a>

### 8.4 逐请求离线计时

适用于八维 PyTorch 模型。沿用上一节的 `CONFIG` 和 `SESSION`。窗口之间允许有间隔，每个请求内的历史必须完整。[计时脚本](test/benchmark_act.py)要求输出文件尚不存在。

```bash
# 保存每次推理的预测和耗时
PYTHONPATH="$PWD/src/lerobot_infer" /home/scl/work/lerobot_infer/outputs/venv-dp/bin/python src/lerobot_infer/test/benchmark_act.py \
  --config "$CONFIG" \
  --session "$SESSION" \
  --output outputs/act_timing.jsonl
```

<details>
<summary>离线计时参数</summary>

<a id="table-24"></a>

表 24 `benchmark_act.py` 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `PYTHONPATH` | 定位推理包 | 输入环境变量 | 默认沿用环境，源码运行时指向 `src/lerobot_infer` |
| `--config` | 选择模型和运行配置 | 输入文件 | 必填，仅预测 YAML |
| `--session` | 读取录制窗口 | 输入目录 | 与 `--dataset` 必选其一，需 `diagnostics/` |
| `--dataset` | 按检查点验证集选帧 | 输入目录 | 与 `--session` 互斥，需每个 Parquet 分片只含一个回合及对应 JPEG |
| `--stride` | 设置数据集预测起点间隔 | 输入值 | 默认 5，整数 1 到 50，不改变窗口内帧间隔 |
| `--idle-s` | 预热后到首次请求的等待秒数 | 输入值 | 默认 0，非负有限数 |
| `--output` | 新建计时报告 | 输出文件 | 必填，JSONL 路径，父目录须存在 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

</details>

<a id="sec-9"></a>

## 9 ROS 服务与话题

下面七个操作服务由[控制节点](../lerobot_control/lerobot_control/node.py)提供，保留原名称。推理节点另提供内部会话服务 `/lerobot_infer/set_session`。单独调试默认使用 `DIRECT`。组合启动由控制节点先准备再提交，详见[回合协议](../lerobot_control/README.md#动作与回合)。

<a id="table-25"></a>

表 25 提供的服务

| **ROS 2 服务** | **描述** | **类型** |
| --- | --- | --- |
| `/lerobot_infer/start_inference` | 检查模型、观测及所需驱动后开始推理。 | `std_srvs/srv/Trigger` |
| `/lerobot_infer/stop_inference` | 停止推理和后续下发，取消尚未提交的回位。已经提交时返回失败，运动可能继续。 | `std_srvs/srv/Trigger` |
| `/lerobot_infer/emergency_stop` | 立即锁定并请求停止推理，真机模式同时请求驱动停止轨迹。任一侧未确认则返回失败。 | `std_srvs/srv/Trigger` |
| `/lerobot_infer/clear_emergency_stop` | 确认推理停止、位姿操作结束且真机驱动已确认停止后解锁。需手动重新开始。 | `std_srvs/srv/Trigger` |
| `/lerobot_infer/set_initial_pose` | 真机待机且有新鲜反馈时，将当前七轴关节角存入控制器。 | `std_srvs/srv/Trigger` |
| `/lerobot_infer/return_home` | 真机有新鲜关节反馈且无急停或其他位姿操作时，停止推理。发送夹爪全开目标，收到开度至少 98% 的新反馈后再回位。模型未就绪、夹爪不可用或 3 秒内未确认张开时不回位。带夹爪的策略只打开所选夹爪。 | `std_srvs/srv/Trigger` |
| `/lerobot_infer/set_gripper_open` | 真机夹爪可用时，`{data: true}` 打开，`{data: false}` 闭合。带夹爪的策略运行时由模型控制夹爪。 | `std_srvs/srv/SetBool` |

<a id="table-26"></a>

表 26 发布的话题

| **话题** | **消息类型** | **用途** |
| --- | --- | --- |
| `/lerobot_infer/predicted_action` | `lerobot_interfaces/msg/PredictedAction` | 控制节点使用的完整预测帧，含回合、序号、有效期、七轴关节角和可选夹爪目标。 |
| `/lerobot_infer/status` | `lerobot_interfaces/msg/InferenceStatus` | 模型就绪、回合运行状态及夹爪选择。 |
| `/lerobot_control/published_action` | `lerobot_interfaces/msg/PublishedAction` | 控制节点发布到驱动的实际指令，用于录制。 |
| `/lerobot_infer/predicted_joint_states` | `sensor_msgs/msg/JointState` | 推理期间发布七轴预测关节角，单位 rad。 |
| `/lerobot_infer/predicted_tcp_pose` | `geometry_msgs/msg/PoseStamped` | TCP 模型的抓取中心目标，坐标系 `base_link`，单位 m，四元数 xyzw。 |
| `/lerobot_infer/predicted_gripper_opening` | `std_msgs/msg/Float32` | 发布带夹爪策略的预测开度，范围 0 到 1。 |
| `/lerobot_infer/feedback_notice` | `std_msgs/msg/String` | 向键盘终端发送反馈中断和恢复待机提示。 |
| `/rm_driver/movej_cmd` | `rm_ros_interfaces/msg/Movej` | 真机。`movej` 模式发送限速后的七轴目标关节角（rad），由驱动立即规划并以非阻塞模式执行。 |
| `/rm_driver/movej_canfd_cmd` | `rm_ros_interfaces/msg/Jointpos` | 真机。`canfd` 模式透传限速后的七轴目标关节角（rad），使用低跟随。 |
| `/motion_control/gripper_target` | `rm_ros_interfaces/msg/Dex1Opening` | 七维模式的夹爪目标，带在线侧反馈代次。 |
| `/motion_control/left_gripper_command` | `rm_ros_interfaces/msg/Dex1Opening` | 带夹爪策略默认目标，带 ID 1 的反馈代次。 |
| `/motion_control/right_gripper_command` | `rm_ros_interfaces/msg/Dex1Opening` | 带夹爪策略的右侧夹爪目标，带右侧反馈代次。 |
| `/rm_driver/move_stop_cmd` | `std_msgs/msg/Empty` | 真机轨迹停止请求。 |

<a id="table-27"></a>

表 27 订阅的话题

| **话题** | **消息类型** | **用途** |
| --- | --- | --- |
| `/joint_states` | `sensor_msgs/msg/JointState` | 机械臂七轴实测关节角，单位 rad，用作推理输入。 |
| `/usb_camera/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | 腕部相机的 1920 × 1080 JPEG，用作推理输入。 |
| `/motion_control/gripper_feedback` | `rm_ros_interfaces/msg/Dex1Opening` | 七维模式的实测平均开度及各侧反馈代次。 |
| `/motion_control/left_gripper_state` | `rm_ros_interfaces/msg/Dex1Opening` | 带夹爪策略推理与录制默认使用的 ID 1 实测开度。 |
| `/motion_control/right_gripper_state` | `rm_ros_interfaces/msg/Dex1Opening` | 选用 ID 0 时的实测开度。按[反馈接收时间](lerobot_infer/node.py)与相机帧对齐。 |
| `/rm_driver/move_stop_result` | `std_msgs/msg/Bool` | 真机。驱动返回轨迹停止结果，成功为 true，失败为 false。 |
| `/motion_control/gripper_command` | `std_msgs/msg/Float32` | 七维真机录制时观察已发夹爪目标。 |

<a id="appendix"></a>

## 附录

<a id="table-index"></a>

### 表格名录

- [表 1 `source` 参数](#table-1)
- [表 2 `colcon build` 参数及 `colcon test` 共用选项](#table-2)
- [表 3 `rm75_dex1.launch.py` 参数](#table-3)
- [表 4 相机 YAML 配置（启用腕相机时生效）](#table-4)
- [表 5 `ros2 launch` 通用参数](#table-5)
- [表 6 ACT 推理参数](#table-6)
- [表 7 DP TCP 相对位姿推理参数](#table-7)
- [表 8 推理启动参数](#table-8)
- [表 9 ros2 run 参数](#table-9)
- [表 10 键盘按键（小写，无需回车）](#table-10)
- [表 11 `ros2 service call` 参数](#table-11)
- [表 12 `ros2 topic echo` 参数](#table-12)
- [表 13 ros2 topic hz 参数](#table-13)
- [表 14 Bash 会话参数](#table-14)
- [表 15 `cd` 参数](#table-15)
- [表 16 `compare_recording` 参数](#table-16)
- [表 17 `ros2 run umi_record convert` 参数](#table-17)
- [表 18 `colcon test` 专用参数（共用选项见表 2）](#table-18)
- [表 19 `colcon test-result` 参数](#table-19)
- [表 20 回放测试参数](#table-20)
- [表 21 `smoke_backends.py` 参数](#table-21)
- [表 22 `predict_only.py` 参数](#table-22)
- [表 23 `analyze_inference` 参数](#table-23)
- [表 24 `benchmark_act.py` 参数](#table-24)
- [表 25 提供的服务](#table-25)
- [表 26 发布的话题](#table-26)
- [表 27 订阅的话题](#table-27)
