# LeRobot ROS 2 推理

本指南适用于 `lerobot_infer` 0.1.0、ROS 2 Humble 和 RM75 七轴机械臂。ROS 节点使用系统 Python，ACT 子进程使用 LeRobot 的 Python 3.12 虚拟环境。先构建 `robot_control`，准备可读的 ACT 检查点或 TensorRT 模型包，并确保当前用户可访问相机和 Dex1-1 串口。除设备终端外，下文均从 `lerobot_infer` 工作区根目录执行。设备和推理终端使用同一个 ROS 域。见 [包依赖](package.xml)、[节点](lerobot_infer/node.py)和[模型输入要求](lerobot_infer/model.py)。

## 1.1 构建工作区

```bash
# 加载 ROS 2 Humble 环境
source \
  /opt/ros/humble/setup.bash
# 加载已构建的机器人控制工作区
source \
  /home/scl/work/robot_control/install/setup.bash
```

表 1 `source` 参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 脚本路径 | 在当前 Bash 会话加载环境 | 输入文件 | 必填，使用可读的 `setup.bash` |
| 脚本参数 | 设置脚本的位置参数 | 输入值 | 可省略，这些环境脚本无需传入 |

```bash
# 构建推理包
colcon build \
  --packages-select lerobot_infer
```

构建成功后，后续终端可加载 `install/setup.bash`。

<details>
<summary>构建和测试的通用选项</summary>

表 2 `colcon build` 参数及 `colcon test` 共用选项

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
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

构建任务为 `ament_python`。本机选项见 [构建入口](../../../../../../usr/lib/python3/dist-packages/colcon_core/verb/build.py)、[包选择扩展](../../../../../../usr/lib/python3/dist-packages/colcon_package_selection/)和[执行器](../../../../../../usr/lib/python3/dist-packages/colcon_core/executor/__init__.py)。

</details>

## 1.2 启动设备

在设备终端进入 `/home/scl/work/robot_control`。默认相机 YAML 使用相对此目录的路径。更换相机 USB 端口后，在 YAML 中核对 `video_device`，或用 `camera_config` 指向已配置的文件。推理需要 1920 × 1080 的腕部 JPEG 和七轴关节反馈。见[相机配置](../../../robot_control/src/usb_camera/config/usb_camera.yaml)和[模型输入要求](lerobot_infer/model.py)。

```bash
# 加载机器人控制工作区
source \
  install/setup.bash
# 启动机械臂、夹爪和腕部相机
ros2 launch \
  robot_control_bringup \
  rm75_dex1.launch.py \
  enable_usb_camera:=true
```

表 3 `rm75_dex1.launch.py` 参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `arm_config` | 指定 RM75 的 IP、UDP 和七轴配置 | 输入文件 | `rm_driver` 的 `config/rm_75_config.yaml`，YAML |
| `gripper_config_file` | 指定 Dex1-1 串口和控制配置 | 输入文件 | `unitree_gripper` 的 `config/gripper.yaml`，YAML |
| `gripper_network_interface` | 兼容旧启动命令，串口选择由 YAML 决定 | 输入值 | 默认空字符串，已弃用 |
| `enable_usb_camera` | 启用 USB 相机 | 行为控制项 | 默认 `false`，支持 `true`、`false` |
| `camera_config` | 指定 USB 相机配置 | 输入文件 | `src/usb_camera/config/usb_camera.yaml`，YAML |
| `video_device` | 覆盖相机设备路径 | 输入值 | 默认取 YAML 的 V4L2 设备路径 |
| `width` | 覆盖相机宽度 | 输入值 | 默认取 YAML 的 `1920`，整数，推理要求 1920 |
| `height` | 覆盖相机高度 | 输入值 | 默认取 YAML 的 `1080`，整数，推理要求 1080 |
| `fps` | 覆盖相机帧率 | 输入值 | 默认取 YAML 的 `30`，整数 |
| `frame_id` | 覆盖相机光学坐标系名 | 输入值 | 默认取 YAML 的 `usb_camera_optical_frame`，字符串 |
| `publish_reliability` | 覆盖相机发布可靠性 | 行为控制项 | 默认取 YAML 的 `reliable`，支持 `reliable`、`best_effort` |

相机覆盖项在启用 USB 相机时生效。见[组合启动文件](../../../robot_control/src/robot_control_bringup/launch/rm75_dex1.launch.py)和[相机启动文件](../../../robot_control/src/usb_camera/launch/usb_camera.launch.py)。

<details>
<summary>ROS 2 启动命令通用选项</summary>

表 4 `ros2 launch` 通用参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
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

## 1.3 启动推理并检查预测

### 1.3.1 启动 PyTorch 节点

在推理终端加载工作区。首次联调使用 `control_enabled:=false`。

```bash
# 加载硬件控制工作区
source ../robot_control/install/setup.bash
# 加载推理工作区
source install/setup.bash
# 启动 PyTorch 仅预测模式
ros2 launch \
  lerobot_infer \
  lerobot_infer.launch.py
```

表 5 `lerobot_infer.launch.py` 参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `backend` | 选择推理后端 | 行为控制项 | 默认 `torch`，支持 `torch`、`tensorrt` |
| `checkpoint_path` | 指定 PyTorch 检查点 | 输入目录 | 默认使用下述训练的 `checkpoints`。可传含 `last/pretrained_model` 的目录、含 `pretrained_model` 的步数目录或模型目录 |
| `export_path` | 指定 TensorRT 完整模型包 | 输入目录 | 默认使用下述训练的 `030000` 导出目录。模型包须含 `manifest.json`、处理器文件和所选引擎 |
| `trt_precision` | 选择 TensorRT 引擎精度 | 行为控制项 | 默认 `fp32`，支持 `fp32`、`fp16` |
| `worker_python` | 指定 LeRobot 子进程解释器 | 输入文件 | 默认 `/home/scl/work/lerobot/.venv/bin/python`，须可执行 |
| `device` | 选择推理设备 | 输入值 | 默认 `cuda:0`，支持 `cuda` 或 `cuda:<非负设备编号>`。仅 PyTorch 仅预测模式支持 `cpu` |
| `control_enabled` | 允许控制真机 | 行为控制项 | 默认 `true`，设为 `false` 时仅发布预测 |
| `velocity_scale` | 限制目标关节角的每步变化量，并换算为 MoveJ 整数速度百分比（最低 1%） | 行为控制项 | 默认 `0.25`，大于 0 且不超过 1 |
| `inference_timeout_s` | 限制单次推理等待时间 | 行为控制项 | 默认 1 秒，有限正数，CPU 调试可用 `60.0` |
| `model_startup_timeout_s` | 限制子进程模型加载等待时间 | 行为控制项 | 默认 120 秒，有限正数 |
| `emergency_ack_timeout_s` | 限制真机轨迹停止回执的等待时间 | 行为控制项 | 默认 2 秒，有限正数 |

默认训练名为 `act_rm75b_joints_20261207_144605_597387410`。检查点在 `/home/scl/work/lerobot/outputs/train/<训练名>/checkpoints`，默认模型解析到 `last/pretrained_model`。导出包在 `/home/scl/work/lerobot/outputs/export/<训练名>/030000`。路径中的 `<训练名>` 需替换为实际值。见[启动文件](launch/lerobot_infer.launch.py)、[默认配置](lerobot_infer/config.py)和[节点校验](lerobot_infer/node.py)。

以下列出推理节点启动后注册的业务接口。仅预测和真机模式均提供表 6 的服务，位姿和夹爪服务需启用真机控制才能执行。话题按启用条件列在表 7 和表 8。见[节点接口定义](lerobot_infer/node.py#L103)。

**表 6　提供的服务**

| ROS 2 服务 | 描述 | 类型 |
| --- | --- | --- |
| `/lerobot_infer/start_inference` | 检查模型和观测后开始推理。真机模式还检查驱动连接。 | `std_srvs/srv/Trigger` |
| `/lerobot_infer/stop_inference` | 停止推理发布。机械臂可能继续执行驱动已接受的目标。 | `std_srvs/srv/Trigger` |
| `/lerobot_infer/emergency_stop` | 停止并锁定推理。真机模式发布轨迹停止指令并等待驱动回执。 | `std_srvs/srv/Trigger` |
| `/lerobot_infer/clear_emergency_stop` | 解除推理锁定并回到待机，需再次调用开始服务。 | `std_srvs/srv/Trigger` |
| `/lerobot_infer/set_initial_pose` | 真机待机且有新鲜反馈时，将当前七轴关节角存入控制器。 | `std_srvs/srv/Trigger` |
| `/lerobot_infer/return_home` | 真机有新鲜反馈且无急停或其他位姿操作时，停止推理并由控制器回位。 | `std_srvs/srv/Trigger` |
| `/lerobot_infer/set_gripper_open` | 真机夹爪可用时，`{data: true}` 打开，`{data: false}` 闭合。 | `std_srvs/srv/SetBool` |

**表 7　发布的话题**

<table>
  <thead>
    <tr><th>ROS 2 话题</th><th>描述</th><th>类型</th></tr>
  </thead>
  <tbody>
    <tr><th colspan="3" align="center">仅预测和真机模式</th></tr>
    <tr><td><code>/lerobot_infer/predicted_joint_states</code></td><td>推理期间发布七轴预测关节角，单位 rad。</td><td><code>sensor_msgs/msg/JointState</code></td></tr>
    <tr><th colspan="3" align="center">真机模式（<code>control_enabled:=true</code>）</th></tr>
    <tr><td><code>/rm_driver/movej_cmd</code></td><td>发送限速后的七轴目标关节角（rad），由驱动立即规划并以非阻塞模式执行。</td><td><code>rm_ros_interfaces/msg/Movej</code></td></tr>
    <tr><td><code>/motion_control/gripper_command</code></td><td>发送夹爪目标开度，1.0 为全开，0.0 为全闭。</td><td><code>std_msgs/msg/Float32</code></td></tr>
    <tr><td><code>/rm_driver/move_stop_cmd</code></td><td>请求机械臂驱动停止当前轨迹。</td><td><code>std_msgs/msg/Empty</code></td></tr>
  </tbody>
</table>

**表 8　订阅的话题**

<table>
  <thead>
    <tr><th>ROS 2 话题</th><th>描述</th><th>类型</th></tr>
  </thead>
  <tbody>
    <tr><th colspan="3" align="center">仅预测和真机模式</th></tr>
    <tr><td><code>/joint_states</code></td><td>机械臂七轴实测关节角，单位 rad，用作推理输入。</td><td><code>sensor_msgs/msg/JointState</code></td></tr>
    <tr><td><code>/usb_camera/image_raw/compressed</code></td><td>腕部相机的 1920 × 1080 JPEG，用作推理输入。</td><td><code>sensor_msgs/msg/CompressedImage</code></td></tr>
    <tr><th colspan="3" align="center">真机模式（<code>control_enabled:=true</code>）</th></tr>
    <tr><td><code>/rm_driver/move_stop_result</code></td><td>驱动返回轨迹停止结果，成功为 true，失败为 false。</td><td><code>std_msgs/msg/Bool</code></td></tr>
  </tbody>
</table>

### 1.3.2 请求推理并查看输出

在另一个终端从推理工作区根目录执行。开始服务需要模型就绪以及新鲜、同步的 `/joint_states` 和 `/usb_camera/image_raw/compressed`。真机模式还需 RM75 驱动订阅控制话题。见[开始服务实现](lerobot_infer/node.py)。

```bash
# 加载服务调用终端的推理工作区
source \
  install/setup.bash
# 请求开始推理
ros2 service call \
  /lerobot_infer/start_inference \
  std_srvs/srv/Trigger \
  '{}'
```

收到 `success: true` 后查看预测。若服务返回失败，根据响应中的 `message` 检查模型和输入后再调用。

表 9 `ros2 service call` 参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 服务名 | 选择服务 | 输入值 | 必填，使用表 6 的服务全名 |
| 服务类型 | 指定请求和响应类型 | 输入值 | 必填，格式为 `包名/srv/类型` |
| 请求值 | 填充请求字段 | 输入值 | 默认 `{}`，YAML 映射 |
| `-r`、`--rate` | 按频率重复请求 | 行为控制项 | 默认调用一次，单位 Hz，正数 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

见 [ROS 2 Humble 服务调用入口](../../../../../../opt/ros/humble/lib/python3.10/site-packages/ros2service/verb/call.py)。

```bash
# 查看预测关节角
ros2 topic echo \
  /lerobot_infer/predicted_joint_states
```

消息按 `joint1` 到 `joint7` 排列，`position` 单位为弧度。每块以 30 Hz 发布 10 步，块间等待新一轮推理。确认关节轴序和预测动作后再启用真机控制。见[预测发布](lerobot_infer/node.py)和[关节配置](lerobot_infer/config.py)。

<details>
<summary>话题查看选项</summary>

表 10 `ros2 topic echo` 参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 话题名 | 选择要订阅的话题 | 输入值 | 必填，ROS 话题名 |
| 消息类型 | 指定消息类型 | 输入值 | 默认自动发现，此处为 `sensor_msgs/msg/JointState` |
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

### 1.3.3 改用 TensorRT

在准备好兼容的 CUDA 设备及对应精度引擎后，结束原推理进程，在已加载工作区的推理终端启动。参数见表 5。

```bash
# 启动 TensorRT FP16 仅预测模式
ros2 launch \
  lerobot_infer \
  lerobot_infer.launch.py \
  backend:=tensorrt \
  trt_precision:=fp16 \
  control_enabled:=false
```

按 1.3.2 重新请求推理并检查输出。

## 1.4 真机控制与操作服务

确认预测后，可将启动参数改为 `control_enabled:=true` 并重启推理节点。节点启动后先待机，收到开始请求并检查输入和驱动连接后才发送动作。

真机模式收到紧急停止请求后会锁定推理并发送轨迹停止指令。收到成功回执且位姿操作结束后，可调用解除服务回到待机。驱动只返回布尔值，回执超时后节点保持锁定。请先在控制器上核对机械臂状态，再重启推理节点。仅预测模式的停止和解除只影响本地推理。见[服务实现](lerobot_infer/node.py)。

服务名称、类型和用途见表 6。

## 1.5 测试

### 1.5.1 模拟驱动

构建后在工作区根目录加载环境。测试使用独立 ROS 域和模拟驱动。见[集成测试](test/test_ros_integration.py)。

```bash
# 加载测试终端的推理工作区
source \
  install/setup.bash
# 运行该包的集成测试
colcon test \
  --packages-select lerobot_infer \
  --python-testing pytest
```

表 11 `colcon test` 专用参数（共用选项见表 2）

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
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

```bash
# 查看测试汇总和失败详情
colcon test-result \
  --verbose
```

确认汇总中的错误和失败用例数均为 0。

表 12 `colcon test-result` 参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--test-result-base` | 指定结果目录 | 输入目录 | 默认 `build`，必须存在 |
| `--all` | 列出包括通过项在内的结果 | 行为控制项 | 默认关闭 |
| `--result-files-only` | 仅打印结果文件路径 | 标准输出 | 默认关闭 |
| `--verbose` | 显示错误与失败详情 | 标准输出 | 默认关闭 |
| `--delete` | 确认后删除结果文件 | 行为控制项 | 默认关闭 |
| `--delete-yes` | 直接删除结果文件 | 行为控制项 | 默认关闭 |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |

见 [colcon 结果入口](../../../../../../usr/lib/python3/dist-packages/colcon_test_result/verb/test_result.py)。

### 1.5.2 Jetson 后端对比

在 Jetson 的推理工作区根目录执行。准备同一训练对应的检查点和含 FP32、FP16 引擎的导出包。将示例数据集路径换成可读的本地录制数据目录。测试独立于 ROS。

```bash
# 用相同录制帧比较 PyTorch 和两个 TensorRT 引擎
PYTHONPATH="$PWD/src/lerobot_infer" /home/scl/work/lerobot/.venv/bin/python src/lerobot_infer/test/smoke_backends.py \
  --dataset=/home/scl/work/handumi-sw/outputs/umi-joints-passed \
  --frames=4
```

输出包含各后端耗时和 TensorRT 相对 PyTorch 的最大关节角误差。脚本检查每帧输出为有限的 10 × 7 数组，FP32 误差超过 0.1° 时判失败。见[测试脚本](test/smoke_backends.py)。

表 13 `smoke_backends.py` 参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `PYTHONPATH` | 让解释器及子进程找到工作区源码 | 输入环境变量 | 命令设为 `$PWD/src/lerobot_infer`，须能导入 `lerobot_infer` |
| `--dataset` | 指定本地 LeRobot 数据集 | 输入目录 | 省略时使用合成图像和零关节角。录制数据须含 `observation.images.right_wrist` 和 `observation.state` |
| `--frames` | 指定取帧数 | 输入值 | 默认 1，正整数 |
| `--device` | 指定推理设备 | 输入值 | 默认 `cuda:0`，支持 CUDA 设备。`cpu` 只跑 PyTorch |
| `--checkpoint-path` | 指定 PyTorch 检查点 | 输入目录 | 默认值和路径格式见表 5 的 `checkpoint_path` |
| `--export-path` | 指定 TensorRT 模型包 | 输入目录 | 默认值和路径格式见表 5 的 `export_path` |
| `-h`、`--help` | 显示帮助 | 标准输出 | 默认关闭 |
