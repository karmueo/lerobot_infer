# LeRobot ROS 2 推理

推理节点使用 ROS Humble 的系统 Python，ACT 子进程使用 LeRobot 项目的 Python 3.12 虚拟环境。先安装并构建 `robot_control` 工作区。

## 构建与启动

从 `lerobot_infer` 工作区根目录构建。

```bash
source /opt/ros/humble/setup.bash
source /home/scl/work/robot_control/install/setup.bash
colcon build --packages-select lerobot_infer
```

在设备终端进入 `robot_control` 工作区，使用默认的相机参数启动。

```bash
cd /home/scl/work/robot_control
source install/setup.bash
ros2 launch robot_control_bringup rm75_dex1.launch.py enable_usb_camera:=true
```

在推理终端进入 `lerobot_infer` 工作区。先用仅预测模式确认关节轴序和动作。

```bash
source install/setup.bash
ros2 launch lerobot_infer lerobot_infer.launch.py control_enabled:=false
```

默认加载配置中的 `checkpoints/last/pretrained_model`，使用 `cuda:0`。省略 `control_enabled:=false` 时允许真机控制，节点仍会等待开始服务。预测关节角以弧度发布到 `/lerobot_infer/predicted_joint_states`。每块以 30 Hz 发布 10 步，块间等待新一轮推理。

```bash
ros2 service call /lerobot_infer/start_inference std_srvs/srv/Trigger '{}'
ros2 topic echo /lerobot_infer/predicted_joint_states
```

| 启动参数 | 用法 |
| --- | --- |
| `checkpoint_path` | PyTorch 本地检查点目录，可传 `checkpoints`、步数目录或 `pretrained_model`。 |
| `backend` | 默认 `torch`。设为 `tensorrt` 加载 TensorRT。 |
| `export_path` | TensorRT 完整模型包目录，包含 `manifest.json`。默认使用指定训练的 `030000` 导出包。 |
| `trt_precision` | 默认为 `fp32`，也可显式选择 `fp16`。 |
| `worker_python` | 默认为 `/home/scl/work/lerobot/.venv/bin/python`。 |
| `device` | 默认 `cuda:0`。PyTorch 仅预测模式也可设为 `cpu`。 |
| `inference_timeout_s` | 默认 1 秒。CPU 调试时可提高，例如 `inference_timeout_s:=60.0`。 |
| `velocity_scale` | RM75 额定关节速度比例，默认为 `0.25`。 |

```bash
ros2 launch lerobot_infer lerobot_infer.launch.py backend:=tensorrt trt_precision:=fp16 control_enabled:=false
```

## 操作服务

| `/lerobot_infer/` 下的服务 | 类型 | 行为 |
| --- | --- | --- |
| `start_inference` | `std_srvs/srv/Trigger` | 检查模型、观测及驱动连接，开始推理。 |
| `stop_inference` | `std_srvs/srv/Trigger` | 停止推理发布。机械臂可能继续执行驱动已接受的目标。 |
| `emergency_stop` | `std_srvs/srv/Trigger` | 停止推理并锁定。真机模式请求控制器急停，返回驱动确认结果。 |
| `clear_emergency_stop` | `std_srvs/srv/Trigger` | 解除急停后回到待机，需再次调用开始服务。 |
| `set_initial_pose` | `std_srvs/srv/Trigger` | 待机时将当前七轴关节角存入机械臂控制器。 |
| `return_home` | `std_srvs/srv/Trigger` | 停止推理，由控制器执行回位并确认到达。 |
| `set_gripper_open` | `std_srvs/srv/SetBool` | `{data: true}` 打开，`{data: false}` 闭合。 |

真机联调请通过本包服务操作急停及解除。驱动确认话题只有布尔值，无法区分不同请求。若确认超时，节点保留锁定，需在控制器上核对急停状态后再重启节点。仅预测模式的急停和解除只影响本地推理。

## 测试

构建并加载工作区后，可运行隔离 ROS 域的模拟驱动测试。

```bash
colcon test --packages-select lerobot_infer --python-testing pytest
colcon test-result --verbose
```

在 Jetson 上使用相同录制帧对比原始检查点和两个 TensorRT 引擎。此测试通过模型子进程执行，独立于 ROS。

```bash
PYTHONPATH="$PWD/src/lerobot_infer" \
  /home/scl/work/lerobot/.venv/bin/python src/lerobot_infer/test/smoke_backends.py \
  --dataset=/home/scl/work/handumi-sw/outputs/umi-joints-passed \
  --frames=4
```
