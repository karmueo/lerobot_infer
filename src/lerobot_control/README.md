# lerobot_control 实机控制

## 目录

- [1 概述](#sec-1)
- [2 构建](#sec-2)
- [3 启动](#sec-3)
- [附录](#appendix)
  - [表格名录](#table-index)

<a id="sec-1"></a>

## 1 概述

`lerobot_control` 管理推理回合。默认只接收预测，开启实机控制后才向 RM75 和 Dex1 发送指令。

<a id="sec-2"></a>

## 2 构建

从 x86_64 主机的工作区根目录按[统一构建步骤](../../README.md#sec-2)准备 ROS 2 Humble 镜像。镜像已包含本包及其依赖，以下命令也在工作区根目录执行。

<a id="sec-3"></a>

## 3 启动

先完成[只读预测检查](../lerobot_infer/README.md#sec-3)。

[控制节点](../lerobot_control/lerobot_control/node.py)订阅 `/lerobot_infer/status` 和 `/lerobot_infer/predicted_action`，调用 `/lerobot_infer/set_session` 管理回合。开启实机控制后还需核对以下驱动接口。

<a id="table-1"></a>

表 1 实机驱动接口

| **用途** | **控制节点接收或调用** | **控制节点发布** |
| --- | --- | --- |
| 机械臂 | `/joint_states` | `/rm_driver/movej_canfd_cmd`，选用 `movej` 时为 `/rm_driver/movej_cmd` |
| 默认左夹爪 | `/motion_control/left_gripper_state` | `/motion_control/left_gripper_command` |
| 轨迹停止 | `/rm_driver/move_stop_result` | `/rm_driver/move_stop_cmd` |
| 保存初始位姿、回位 | `/robot_control/set_initial_pose`、`/robot_control/return_home`（Trigger 服务） | 无 |

右夹爪将话题中的 `left` 换为 `right`。聚合接口为 `/motion_control/gripper_feedback` 和 `/motion_control/gripper_target`。控制节点向[键盘](../infer_karboard/README.md#sec-3)提供六个 Trigger 服务，另提供 `/lerobot_infer/set_gripper_open`（`std_srvs/srv/SetBool`）。

默认使用 [ACT 组合启动文件](../lerobot_control/launch/lerobot_control.launch.py)，同时启动推理和控制节点。先确认[控制模板](../lerobot_control/config/act_joints.yaml)中 `control_enabled: false`。

```bash
# 在终端一启动只读会话，等待键盘指令
docker compose up \
  infer
```

保持终端一运行，确认日志显示 `control_enabled=False` 和 `Model ready`。

<a id="table-2"></a>

表 2 组合启动参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `服务名` | 选择组合服务 | 输入值 | 省略时启动所有默认服务，这里指定 `infer` |

在第二个终端[启动键盘](../infer_karboard/README.md#sec-3)，按 `s` 开始只读预测，按 `e` 停止。核对预测偏差和反馈连续性。

**实机动作验收**

按[根目录实机流程](../../README.md#sec-4)先验收受限小动作，再用独立控制副本进行短时闭环。以下字段均须保留，取值见[配置校验](lerobot_control/config.py)和 [ACT 模板](config/act_joints.yaml)。

<a id="table-3"></a>

表 3 控制副本配置

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `control_enabled` | 允许实机下发 | 行为控制项 | 必填，模板 `false`，仅实机副本设为 `true` |
| `arm_command_mode` | 选择关节指令 | 输入值 | 必填，模板 `canfd`，也支持 `movej` |
| `velocity_limit_mode` | 选择限速方式 | 输入值 | 必填，模板 `uniform` 等比例缩放或 `per_joint` 逐轴裁剪 |
| `velocity_scale` | 限制额定关节速度倍率 | 输入值 | 必填，范围 (0, 1]，ACT 模板 0.8、DP 模板 0.25 |
| `emergency_ack_timeout_s` | 等待驱动停止回执 | 输入值 | 必填，有限正数，模板 2.0 秒 |
| `prediction_timeout_s` | 限制首帧后动作间隔 | 输入值 | 必填，有限正数，模板 0.25 秒 |

**停止与恢复**

- `e` 停止推理和后续下发，已发出的夹爪指令无法撤回，已提交的回位可能继续执行。
- `b` 锁定并请求停止。推理停止未确认时，通信恢复后用 `e` 重试。驱动回执超时后先核对控制器状态，再重启控制节点。
- `c` 需确认推理已停、位姿操作结束，实机模式还需驱动成功回执。解锁不会自动恢复运动。
- 反馈中断后，等观测和驱动反馈连续稳定 0.5 秒，再手动按 `s`。

<a id="appendix"></a>

## 附录

<a id="table-index"></a>

### 表格名录

- [表 1 实机驱动接口](#table-1)
- [表 2 组合启动参数](#table-2)
- [表 3 控制副本配置](#table-3)
