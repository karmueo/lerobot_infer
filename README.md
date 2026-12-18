# LeRobot ROS 2 推理与实机控制

## 目录

- [1 概述](#sec-1)
- [2 构建](#sec-2)
- [3 启动推理](#sec-3)
- [4 启动 LeRobot 实机控制](#sec-4)
- [5 启动键盘控制](#sec-5)
- [附录](#appendix)
  - [表格名录](#table-index)

<a id="sec-1"></a>

## 1 概述

x86_64 主机在 ROS 2 Humble 容器中运行推理、控制和键盘。Jetson 负责 RM75、Dex1 和相机驱动。先用实机反馈验证 ACT 预测，再通过键盘控制回合。默认关闭实机下发。所有命令均在 x86_64 主机的项目根目录执行。

<a id="table-1"></a>

表 1 ROS 2 包及依赖

| **包** | **职责** | **依赖关系** |
| --- | --- | --- |
| [rm_ros_interfaces](src/rm_ros_interfaces/CMakeLists.txt) | 定义 Dex1 开度和 RM 关节指令消息 | 推理和控制节点用它与外部驱动通信 |
| [lerobot_interfaces](src/lerobot_interfaces/CMakeLists.txt) | 定义推理状态、预测动作、已发布动作和会话服务 | 推理与控制节点共用 |
| [lerobot_infer](src/lerobot_infer/README.md) | 读取观测，运行模型，发布状态和预测 | 依赖两个接口包、设备反馈和模型权重 |
| [lerobot_control](src/lerobot_control/README.md) | 管理回合、限速和实机下发 | 依赖两个接口包和推理包，组合启动时同时启动推理节点 |
| [infer_karboard](src/infer_karboard/README.md) | 读取按键，显示反馈 | 通过标准 ROS 服务调用控制节点 |

<a id="sec-2"></a>

## 2 构建

准备 Docker Engine、支持 `gpus: all` 的 Compose、NVIDIA Container Toolkit 和兼容 CUDA 13.0 的驱动。确保当前用户可读 `outputs/train`、可写 `outputs/records`。若主机有线地址不同于 `10.6.6.179`，构建前先更新 [Fast DDS 白名单](docker/fastdds.xml)。

```bash
# 创建依赖和录制目录
mkdir \
  -p \
  .deps \
  outputs/records
```

<a id="table-2"></a>

表 2 工作区目录

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `-p, --parents` | 递归创建缺失的父目录 | 行为控制项 | 默认不创建父目录，启用后允许目录已存在 |
| `目录…` | 指定一个或多个目录 | 输出目录 | 必填，示例为相对路径 |

首次使用时，在工作区根目录运行 `cp -n .env.example .env`，已有 `.env` 可对照[示例](.env.example)补充变量。按宿主机用户、依赖来源和模型设置 [Compose 变量](compose.yaml)。[离线构建](Dockerfile)备齐缓存后可直接跳到镜像构建命令。

<a id="table-3"></a>

表 3 Compose 环境变量

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `RUNTIME` | 选择依赖来源 | 行为控制项 | 未设置时为 online，offline 需缓存 Humble 基础镜像、`.deps/runtime` 下的 python、infer、record 和 `.deps/rm-sdk` |
| `HOST_UID` | 容器用户 ID | 输入值 | 默认 1000，填写宿主机用户编号 |
| `HOST_GID` | 容器主组 ID | 输入值 | 默认 1000，填写宿主机主组编号 |
| `INFER_CONFIG` | `infer` 和 `predict` 共用的推理配置 | 输入文件 | 默认 `src/lerobot_infer/config/act_joints.yaml` |
| `CONTROL_CONFIG` | `infer` 的控制配置 | 输入文件 | 默认 `src/lerobot_control/config/act_joints.yaml` |

两项配置均填写相对于项目根目录（`compose.yaml` 所在目录）的路径。Compose 自动添加容器内的 `/ws/` 前缀。已有 `.env` 若只填写了文件名，请补全相对路径。使用其他目录时，确保该目录已挂载到容器内对应位置。

Shell 环境变量优先于 `.env`。配置变量未设置或为空时使用表中默认值。更换配置路径后重新执行 `docker compose up infer` 或 `docker compose run --rm predict`，无需重新构建镜像。

以下命令仅预览启动参数，不启动容器。临时指定的路径只对当前命令生效。

```bash
docker compose config infer
INFER_CONFIG=src/lerobot_infer/config/dp_tcp.yaml docker compose config predict
INFER_CONFIG=src/lerobot_infer/config/dp_tcp.yaml \
CONTROL_CONFIG=src/lerobot_control/config/dp_tcp.yaml \
docker compose config infer
```

两种构建都将 Robotic_Arm 1.1.6 安装到 ROS Python 3.10 环境。在线构建自动下载。离线构建前，在联网机器的空缓存目录中执行以下命令，将生成的整个 `.deps/rm-sdk` 目录复制到离线工作区。已有对应版本缓存可跳过。

```bash
python3 -m pip install --target .deps/rm-sdk --no-compile --no-deps --only-binary=:all: Robotic_Arm==1.1.6
```

**仅在线构建需要导入源码。** 准备 Git、`python3-vcstool` 和仓库读取权限。若 `.deps/lerobot` 已是[清单](lerobot.repos)指定的提交，可跳过导入。重新导入前先保存本地修改。

```bash
# 按清单检出 LeRobot，跳过 Git LFS 大文件
GIT_LFS_SKIP_SMUDGE=1 vcs import \
  --shallow \
  --input lerobot.repos \
  .deps
```

<a id="table-4"></a>

表 4 依赖导入

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `GIT_LFS_SKIP_SMUDGE` | 跳过 LFS 文件下载 | 环境变量 | 默认沿用 Git LFS 配置，`1` 仅本次跳过 |
| `--shallow` | 浅克隆 | 行为控制项 | 默认保留历史 |
| `--input` | 指定清单 | 输入文件 | 默认标准输入，支持路径或 URL |
| `path` | 指定检出位置 | 输出目录 | 默认当前目录，须已存在 |
| `--recursive` | 同时检出子模块 | 行为控制项 | 默认关闭 |
| `--retry` | 设置网络失败重试次数 | 输入值 | 默认 2，整数 |
| `--skip-existing` | 保留已有检出 | 行为控制项 | 默认关闭，同源仓库仍可抓取更新 |
| `--force` | 删除与清单冲突的目录 | 行为控制项 | 默认关闭，会丢失本地文件 |
| `-w, --workers` | 设置并发数 | 输入值 | 默认 CPU 数，无法获取时为 4，正整数 |
| `--repos` | 列出涉及的仓库 | 标准输出 | 默认关闭 |
| `--debug` | 输出调试信息 | 标准输出 | 默认关闭 |
| `-h, --help` | 显示帮助并退出 | 标准输出 | 默认关闭 |

```bash
# 构建三个服务共用的镜像
docker compose build \
  infer
```

<a id="table-5"></a>

表 5 镜像构建

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `服务名` | 选择构建目标 | 输入值 | 默认构建所有可构建服务，本项目为 infer |

修改源码或 DDS 白名单后重新构建。两份配置目录由 [Compose](compose.yaml) 挂载，修改 YAML 后重启对应服务即可。

<a id="sec-3"></a>

## 3 启动推理

先在 Jetson 上启动 [RM75、Dex1 和相机驱动](https://github.com/karmueo/robot_control/blob/ce74819a02b829d36c3fcaf4b75a2d54efb82340/src/robot_control_bringup/launch/rm75_dex1.launch.py)，使用 `rm75_dex1.launch.py` 并设置 `enable_usb_camera:=true`。两端同步时钟，使用 Fast DDS 和 `ROS_DOMAIN_ID=42`。按[推理节点订阅项](src/lerobot_infer/lerobot_infer/node.py)确认以下反馈连续。

<a id="table-6"></a>

表 6 ACT 所需的设备话题

| **话题** | **消息类型** | **参考频率** |
| --- | --- | --- |
| `/joint_states` | `sensor_msgs/msg/JointState` | 约 200 Hz |
| `/motion_control/left_gripper_state` | `rm_ros_interfaces/msg/Dex1Opening` | 约 50 Hz |
| `/usb_camera/wrist/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | 约 30 Hz，1920 × 1080 JPEG |

默认使用左夹爪（ID 1），[反馈](src/rm_ros_interfaces/msg/Dex1Opening.msg)中 `left_feedback_epoch` 应非零。右夹爪（ID 0）对应 `/motion_control/right_gripper_state`。收不到数据时检查驱动、域编号和网卡白名单。

退出其他推理、控制和遥操程序。用 `.env` 的 `INFER_CONFIG` 选择 [ACT 配置](src/lerobot_infer/config/act_joints.yaml) 或 [DP 配置](src/lerobot_infer/config/dp_tcp.yaml)。DP 还需在推理配置目录放置与示教一致的 `T_end_tcp.local.yaml`。容器工作目录为 `/ws`。

推理 YAML 仅支持分层格式。已有自定义文件请按[推理配置迁移说明](src/lerobot_infer/README.md#infer-config)更新。控制 YAML 和启动参数保持原格式。

<a id="table-7"></a>

表 7 ACT 预测配置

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

<a id="table-8"></a>

表 8 一次性容器参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--rm` | 退出后删除容器 | 行为控制项 | 默认保留容器 |
| `服务名` | 选择运行环境 | 输入值 | 必填，`predict` 或 `infer` 共享主机网络，`test` 隔离网络 |
| `命令及参数…` | 覆盖服务命令 | 输入值 | 省略时使用 [Compose](compose.yaml) 的 `command` |

按[会话分析步骤](src/lerobot_infer/README.md#analyze)检查本次记录。确认完成 100 次请求、没有轨迹间断且正常停止，再进入组合启动。

<a id="sec-4"></a>

## 4 启动 LeRobot 实机控制

[控制节点](src/lerobot_control/lerobot_control/node.py)订阅 `/lerobot_infer/status` 和 `/lerobot_infer/predicted_action`，调用 `/lerobot_infer/set_session` 管理回合。开启实机控制后还需核对以下驱动接口。

<a id="table-9"></a>

表 9 实机驱动接口

| **用途** | **控制节点接收或调用** | **控制节点发布** |
| --- | --- | --- |
| 机械臂 | `/joint_states` | `/rm_driver/movej_canfd_cmd`，选用 `movej` 时为 `/rm_driver/movej_cmd` |
| 默认左夹爪 | `/motion_control/left_gripper_state` | `/motion_control/left_gripper_command` |
| 轨迹停止 | `/rm_driver/move_stop_result` | `/rm_driver/move_stop_cmd` |
| 保存初始位姿、回位 | `/robot_control/set_initial_pose`、`/robot_control/return_home`（Trigger 服务） | 无 |

默认使用[组合启动文件](src/lerobot_control/launch/lerobot_control.launch.py)，同时启动推理和控制节点。先用 `docker compose config infer` 核对两份配置路径，确认实际选用的控制文件中 `control_enabled: false`。下文以 [ACT 控制模板](src/lerobot_control/config/act_joints.yaml)为例。

```bash
# 在终端一启动只读会话，等待键盘指令
docker compose up \
  infer
```

保持终端一运行，确认日志显示 `control_enabled=False` 和 `Model ready`。

<a id="table-10"></a>

表 10 组合启动参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `服务名` | 选择组合服务 | 输入值 | 省略时启动所有默认服务，这里指定 `infer` |

在第二个终端按[第 5 节](#sec-5)启动键盘，按 `s` 开始只读预测，核对反馈连续性和预测偏差。只需预览时，按第 5 节退出即可。

**只在现场确认允许运动后执行。** 先按 `e` 确认停止，退出键盘并在终端一按 `Ctrl+C` 停止只读组合服务。确认没有其他推理、控制或遥操程序运行。

1. 保持模型控制关闭，核对围栏、初始姿态、允许的关节和开度变化、速度及急停条件。按现场已验证的流程分别检查夹爪和机械臂小动作及反馈。异常时停止验收。
2. 再次确认限速、闭环时长和停止条件。将 [ACT 控制模板](src/lerobot_control/config/act_joints.yaml)复制到同目录的 `act_joints.local.yaml`，仅在副本中设置现场确认的 `velocity_scale` 和 `control_enabled: true`。实机模式不支持 CPU 推理。

```bash
# 在终端一用本地控制副本启动短时闭环，等待开始指令
INFER_CONFIG=src/lerobot_infer/config/act_joints.yaml \
CONTROL_CONFIG=src/lerobot_control/config/act_joints.local.yaml \
docker compose run --rm infer
```

确认 `control_enabled=True`、`Model ready` 和反馈正常后再打开键盘。**此时按 `s` 会驱动设备。** 本次命令不会修改 `.env`。建议仅在本次命令中指定启用运动的控制副本。

<a id="table-11"></a>

表 11 Compose 传给组合启动文件的参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `包名` | 定位 ROS 包 | 输入值 | 必填，`lerobot_control` |
| `启动文件` | 启动两个节点 | 输入文件 | 必填，`lerobot_control.launch.py` |
| `config` | 指定完整推理配置 | 输入文件 | 由 `INFER_CONFIG` 生成容器内 YAML 路径 |
| `control_config` | 指定完整控制配置 | 输入文件 | 由 `CONTROL_CONFIG` 生成容器内 YAML 路径 |

<a id="table-12"></a>

表 12 控制副本配置

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `control_enabled` | 允许实机下发 | 行为控制项 | 必填，模板 `false`，仅实机副本设为 `true` |
| `arm_command_mode` | 选择关节指令 | 输入值 | 必填，模板 `canfd`，也支持 `movej` |
| `velocity_limit_mode` | 选择限速方式 | 输入值 | 必填，模板 `uniform` 等比例缩放或 `per_joint` 逐轴裁剪 |
| `velocity_scale` | 限制额定关节速度倍率 | 输入值 | 必填，范围 (0, 1]，ACT 模板 0.8、DP 模板 0.25 |
| `emergency_ack_timeout_s` | 等待驱动停止回执 | 输入值 | 必填，有限正数，模板 2.0 秒 |
| `prediction_timeout_s` | 限制首帧后动作间隔 | 输入值 | 必填，有限正数，模板 0.25 秒 |

<a id="sec-5"></a>

## 5 启动键盘控制

在 x86 主机的第二个交互终端执行，保留终端一运行。这里用 `predict` 的容器环境运行键盘程序，覆盖默认预测命令。不要加 `-T`。

```bash
# 连接同一 ROS 域中的控制节点
docker compose run \
  --rm \
  predict \
  ros2 run \
  infer_karboard \
  infer_karboard
```

<a id="table-13"></a>

表 13 键盘启动参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `包名` | 定位 ROS 包 | 输入值 | 必填，`infer_karboard` |
| `可执行文件` | 选择键盘客户端 | 输入值 | 必填，`infer_karboard` |
| `无` | 客户端无需额外参数 | 标准输入 | 交互终端按键 |

[键盘客户端](src/infer_karboard/README.md#sec-3)订阅 `/lerobot_infer/feedback_notice`。下列服务均由控制节点提供，完整名称以 `/lerobot_infer/` 开头。

<a id="table-14"></a>

表 14 键盘操作与服务

| **按键** | **服务名** | **操作** |
| --- | --- | --- |
| `s` | `start_inference` | 开始推理。反馈中断后，等待恢复待机提示再手动开始 |
| `e` | `stop_inference` | 停止推理和后续下发，已提交的回位可能继续执行 |
| `b` | `emergency_stop` | 锁定并请求停止，实机模式同时请求驱动停止轨迹，须核对回执 |
| `c` | `clear_emergency_stop` | 确认停止后解除锁定，推理不会自动恢复 |
| `i` | `set_initial_pose` | 实机待机时保存当前关节角为初始位姿 |
| `h` / `H` | `return_home` | 实机模式下停止推理并打开夹爪，3 秒内确认开度至少 98% 后才回位 |

按键无需回车。**`Ctrl+C` 只退出键盘，推理可能仍在运行。** 先按 `e` 确认停止并核对设备反馈，再退出键盘。启用录制时，等终端一显示 `Recording finalized` 后再按 `Ctrl+C` 关闭组合服务。停止推理不会自动回位。

反馈中断或急停未确认时，按[停止与恢复说明](src/lerobot_control/README.md#sec-3)处理。

<a id="appendix"></a>

## 附录

<a id="table-index"></a>

### 表格名录

- [表 1 ROS 2 包及依赖](#table-1)
- [表 2 工作区目录](#table-2)
- [表 3 Compose 环境变量](#table-3)
- [表 4 依赖导入](#table-4)
- [表 5 镜像构建](#table-5)
- [表 6 ACT 所需的设备话题](#table-6)
- [表 7 ACT 预测配置](#table-7)
- [表 8 一次性容器参数](#table-8)
- [表 9 实机驱动接口](#table-9)
- [表 10 组合启动参数](#table-10)
- [表 11 Compose 传给组合启动文件的参数](#table-11)
- [表 12 控制副本配置](#table-12)
- [表 13 键盘启动参数](#table-13)
- [表 14 键盘操作与服务](#table-14)
