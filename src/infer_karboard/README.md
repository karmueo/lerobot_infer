# infer_karboard 键盘控制

## 目录

- [1 概述](#sec-1)
- [2 构建](#sec-2)
- [3 启动](#sec-3)
- [附录](#appendix)
  - [表格名录](#table-index)

<a id="sec-1"></a>

## 1 概述

`infer_karboard` 通过 ROS 2 服务控制推理回合，并显示反馈提示。

<a id="sec-2"></a>

## 2 构建

从 x86_64 主机的工作区根目录按[统一构建步骤](../../README.md#sec-2)准备 ROS 2 Humble 镜像。镜像已包含本包及其依赖，以下命令也在工作区根目录执行。

<a id="sec-3"></a>

## 3 启动

先按[组合启动步骤](../../README.md#sec-4)启动两个节点。确认 `Model ready` 和 `control_enabled` 的实际值。**开启实机控制时，按 `s` 会驱动设备，按 `h` 会打开夹爪并尝试回位。**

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

<a id="table-1"></a>

表 1 一次性容器参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--rm` | 退出后删除容器 | 行为控制项 | 默认保留容器 |
| `服务名` | 选择运行环境 | 输入值 | 必填，`predict` 或 `infer` 共享主机网络，`test` 隔离网络 |
| `命令及参数…` | 覆盖服务命令 | 输入值 | 省略时使用 [Compose](../../compose.yaml) 的 `command` |

<a id="table-2"></a>

表 2 键盘启动参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `包名` | 定位 ROS 包 | 输入值 | 必填，`infer_karboard` |
| `可执行文件` | 选择键盘客户端 | 输入值 | 必填，`infer_karboard` |
| `无` | 客户端无需额外参数 | 标准输入 | 交互终端按键 |

[键盘节点](infer_karboard/node.py)订阅 `/lerobot_infer/feedback_notice`（`std_msgs/msg/String`），调用 [lerobot_control](../lerobot_control/README.md#sec-3) 提供的六个 `std_srvs/srv/Trigger` 服务。下表服务名统一加前缀 `/lerobot_infer/`。

<a id="table-3"></a>

表 3 键盘操作与服务

| **按键** | **服务名** | **操作** |
| --- | --- | --- |
| `s` | `start_inference` | 开始推理。反馈中断后，等待恢复待机提示再手动开始 |
| `e` | `stop_inference` | 停止推理和后续下发，已提交的回位可能继续执行 |
| `b` | `emergency_stop` | 锁定并请求停止，实机模式同时请求驱动停止轨迹，须核对回执 |
| `c` | `clear_emergency_stop` | 确认停止后解除锁定，推理不会自动恢复 |
| `i` | `set_initial_pose` | 实机待机时保存当前关节角为初始位姿 |
| `h` / `H` | `return_home` | 实机模式下停止推理并打开夹爪，3 秒内确认开度至少 98% 后才回位 |

按键无需回车。**`Ctrl+C` 只退出键盘，推理可能仍在运行。** 先按 `e` 确认停止并核对设备反馈，再退出键盘。启用录制时，等终端一显示 `Recording finalized` 后再按 `Ctrl+C` 关闭组合服务。停止推理不会自动回位。

反馈中断后，等反馈连续稳定 0.5 秒并提示恢复待机，再手动开始。急停未确认时按[控制节点说明](../lerobot_control/README.md#sec-3)处理。

<a id="appendix"></a>

## 附录

<a id="table-index"></a>

### 表格名录

- [表 1 一次性容器参数](#table-1)
- [表 2 键盘启动参数](#table-2)
- [表 3 键盘操作与服务](#table-3)
