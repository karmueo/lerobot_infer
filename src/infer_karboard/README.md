# infer_karboard

本指南适用于 `infer_karboard` 0.1.0 和 ROS 2 Humble。在 Bash 交互终端中按键，调用 `lerobot_infer` 的推理、急停和位姿服务。键盘包依赖 `rclpy`、`std_msgs` 和 `std_srvs`。以下命令均从工作区根目录执行。见[包依赖](package.xml)和[推理包使用指南](../lerobot_infer/README.md)。

## 1.1 构建键盘包

```bash
# 加载 ROS 2 Humble 环境
source \
  /opt/ros/humble/setup.bash
```

表 1 `source` 参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 脚本路径 | 在当前 Bash 会话加载环境 | 输入文件 | 必填，使用可读的 `setup.bash` |
| 脚本参数 | 设置被加载脚本的位置参数 | 输入值 | 可省略，本指南中的环境脚本无需传参 |

```bash
# 构建键盘控制包
colcon build \
  --packages-select infer_karboard
```

表 2 `colcon build` 参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--packages-select` | 构建指定的包 | 输入值 | 省略时不按包名筛选，接受包名列表 |
| `--build-base` | 指定构建目录 | 输入兼输出目录 | 默认 `build` |
| `--install-base` | 指定安装目录 | 输出目录 | 默认 `install`，修改后需加载该目录下的 `setup.bash` |
| `--merge-install` | 为各包使用同一安装前缀 | 行为控制项 | 默认按包隔离 |
| `--symlink-install` | 构建时尽可能使用符号链接 | 行为控制项 | 默认关闭 |
| `--test-result-base` | 指定测试结果的基目录 | 输出目录 | 默认跟随 `--build-base` |
| `--continue-on-error` | 构建出错后继续处理其余可构建的包 | 行为控制项 | 默认关闭 |
| `-h`、`--help` | 显示子命令帮助和当前安装的扩展选项 | 标准输出 | 默认关闭 |

包发现、包筛选和执行器的其他选项见[推理包的构建参数表](../lerobot_infer/README.md#1-环境与构建)。

## 1.2 启动推理服务

先按[推理包指南](../lerobot_infer/README.md#4-启动推理)准备依赖、模型和设备。在推理终端加载工作区后启动推理节点。首次联调请按[配置指南](../../ros2/README.md)将 `control_enabled` 改为 `false`。默认值为 `true`，按 `s` 会实际控制机械臂和夹爪。环境脚本参数见表 1。

```bash
# 加载工作区环境
source \
  install/setup.bash
```

```bash
# 启动推理节点及其服务
ros2 launch \
  lerobot_infer \
  lerobot_infer.launch.py \
  config:="$PWD/src/lerobot_infer/config/t4_control.yaml"
```

表 3 `ros2 launch` 参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 包名或启动文件路径 | 定位启动入口 | 输入值或文件 | 必填，此处为 `lerobot_infer` |
| 启动文件名 | 在指定包中查找启动文件 | 输入值 | 使用包名时必填，此处为 `lerobot_infer.launch.py` |
| `config` | 选择完整 YAML 配置 | 输入文件 | 必填，无默认值。其他推理参数只在文件中设置 |

通用启动选项见[设备启动指南](../lerobot_infer/README.md#2-启动设备)，模型、设备和超时设置见[配置参数](../lerobot_infer/README.md#5-配置参数)。

## 1.3 启动键盘节点并操作

另开一个 Bash 终端，使用与推理终端相同的 `ROS_DOMAIN_ID`。环境脚本参数见表 1。

```bash
# 加载工作区环境
source \
  install/setup.bash
```

```bash
# 启动键盘节点
ros2 run \
  infer_karboard \
  infer_karboard
```

表 4 `ros2 run` 参数和运行环境

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 包名 | 定位已安装的 ROS 2 包 | 输入值 | 必填，此处为 `infer_karboard` |
| 可执行文件名 | 选择包内要运行的程序 | 输入值 | 必填，此处为 `infer_karboard` |
| 可执行文件参数 | 将余下的参数转交给节点 | 输入值 | 可省略。键盘节点无自定义命令行参数，可接受标准 `--ros-args` |
| `--prefix` | 在可执行文件前附加命令 | 输入值 | 未设置。含空格时将整个前缀加引号，并放在位置参数之前 |
| `-h`、`--help` | 显示子命令帮助 | 标准输出 | 默认关闭 |
| `ROS_DOMAIN_ID` | 设置发现推理服务所用的 ROS 域 | 环境变量 | 未设置时使用 ROS 2 默认域。显式设置时使用与推理终端相同的整数 |
| 标准输入 | 接收终端按键 | 交互终端 | 必须连接交互终端 |

节点启动后会显示中文按键清单。保持该终端获得焦点，按下小写键即发送请求，无需回车。每条命令结束后，终端会显示执行结果并重新打印按键清单。若提示服务未就绪，等服务就绪后重新按键。按 `Ctrl+C` 退出键盘节点。见[可执行入口](setup.py)和[键盘节点](infer_karboard/node.py)。

键盘会显示 `/lerobot_infer/feedback_notice` 上的中断和恢复提示。若 T4 控制期间机械臂反馈中断，等到终端提示反馈连续稳定 0.5 秒，再确认现场并按小写 `s` 重新开始。中断期间按键不会预约启动。

表 5 按键与 ROS 2 服务

| 按键 | ROS 2 服务 | 操作 | 类型 |
| --- | --- | --- | --- |
| `s` | `/lerobot_infer/start_inference` | 检查模型和观测后开始推理 | `std_srvs/srv/Trigger` |
| `e` | `/lerobot_infer/stop_inference` | 停止发布推理结果。机械臂可能继续执行驱动已接受的目标 | `std_srvs/srv/Trigger` |
| `b` | `/lerobot_infer/emergency_stop` | 停止并锁定推理。真机模式向 `/rm_driver/move_stop_cmd` 发布轨迹停止指令并等待驱动回执 | `std_srvs/srv/Trigger` |
| `c` | `/lerobot_infer/clear_emergency_stop` | 解除推理锁定并回到待机。真机模式需已收到成功的轨迹停止回执。解除后按 `s` 重新开始推理 | `std_srvs/srv/Trigger` |
| `i` | `/lerobot_infer/set_initial_pose` | 在真机待机且关节反馈有效时，将当前位置保存为初始位姿 | `std_srvs/srv/Trigger` |
| `h` | `/lerobot_infer/return_home` | 停止推理，机械臂回位成功且夹爪反馈仍新鲜时发送全开指令。八维模型只打开 `gripper_motor_id` 指定的夹爪 | `std_srvs/srv/Trigger` |

服务的执行条件和返回值见[推理节点的服务实现](../lerobot_infer/lerobot_infer/node.py)。
