# LeRobot 实机控制

`lerobot_control` 管理推理回合和 RM75、Dex1 指令。它订阅 `/lerobot_infer/predicted_action`，每条消息最多处理一次。推理节点和控制节点可分别运行，键盘和外部脚本继续调用 `/lerobot_infer/*` 下的七个操作服务。

## 构建和启动

本次升级修改了 `SetSession` 和 `InferenceStatus`。请在工作区根目录一起构建接口及两个节点，重新加载环境并重启两端。设备驱动和模型环境见[推理指南](../lerobot_infer/README.md#sec-1)。

```bash
source /opt/ros/humble/setup.bash
source install/devices/setup.bash
colcon build --packages-up-to lerobot_control infer_karboard
source install/setup.bash
PROFILE=act_joints  # DP 用 dp_tcp
ros2 launch lerobot_control lerobot_control.launch.py \
  config:="$PWD/src/lerobot_infer/config/$PROFILE.yaml" \
  control_config:="$PWD/src/lerobot_control/config/$PROFILE.yaml"
```

在同一 ROS 域的另一个终端执行 `source install/setup.bash` 和 `ros2 run infer_karboard infer_karboard`。按 `s` 开始，按 `e` 停止。两个模板均默认仅预测。单独运行 `ros2 run lerobot_control lerobot_control` 时也默认仅预测，需另行启动推理节点。

## 实机配置

从旧 YAML 迁移时，将下表前五项移到独立的控制 YAML，并补上最后一项。模板见 [ACT](config/act_joints.yaml) 和 [DP](config/dp_tcp.yaml)。组合启动要求两份完整配置，修改后重启生效。推理 YAML 保留模型、动作空间、标定、观测夹爪 ID、调度、超时和录制设置。

| 参数 | 模板值 | 作用 |
| --- | --- | --- |
| `control_enabled` | `false` | 关闭时不创建驱动指令发布者。开启后按 `s` 或调用开始服务会驱动设备 |
| `arm_command_mode` | `canfd` | 低跟随透传，也可选 `movej` 逐点规划 |
| `velocity_limit_mode` | `uniform` | 七轴等比例缩放，也可选 `per_joint` 逐轴裁剪 |
| `velocity_scale` | ACT 0.8、DP 0.25 | 额定关节速度倍率，范围 (0, 1] |
| `emergency_ack_timeout_s` | 2.0 | 等待驱动轨迹停止回执的秒数 |
| `prediction_timeout_s` | 0.25 | 收到首帧后允许的最大有效动作间隔，单位秒 |

## 动作与回合

- 控制节点为每次启动分配非零回合 ID。`PREPARE` 确认推理就绪，最多保留 2 秒，期间不消耗动作。控制节点确认回合和驱动状态后，先允许接收本回合的动作，再发送 `COMMIT`。首帧可能早于启动服务的回复到达。FIFO 首个可用动作序号必须为 1，否则取消本轮。CPU 推理仅支持预览。
- [组合动作](../lerobot_interfaces/msg/PredictedAction.msg)按 joint1 到 joint7 排列，单位 rad。开度范围 0 到 1。七维 ACT 仅发布机械臂指令，八维 ACT 和七维 DP 控制所选夹爪。夹爪 ID 1 为左侧，0 为右侧。实机指令使用控制节点收到的最新反馈代次。
- 动作时间戳和回合内序号都必须递增。单帧有效期最多 50 ms，时间戳调度还受原轨迹截止时间限制。过期、乱序、重复或其他回合的帧不会续期。首帧等待包含一次重试，最长为两次推理超时加 0.25 秒。
- 实机下发前统一校验关节和夹爪，先限速再分别发布到驱动话题。两条驱动话题无法保证同时送达。`/lerobot_control/published_action` 表示本节点已发送指令，执行结果需查看实测反馈。
- 反馈中断、设备重连、动作无效、断流和停止都会取消本轮下发。启动、运行和恢复期间都会检查反馈。关节反馈中断或所选夹爪重连会重新计时。等观测和驱动反馈均连续稳定 0.5 秒，再手动按 `s`。不会自动恢复或重复最后一帧。

## 启停和异常处理

[控制状态](lerobot_control/session.py)由单线程执行器更新。只有提交启动和运行期间能下发当前回合的预测。停止、回位和急停会立即关闭这条通路，迟到的服务响应不会重新打开它。

- 按 `h` 先确认推理停止，再打开夹爪。3 秒内收到同一代次、开度至少 98% 的新反馈才向驱动请求回位。
- 按 `e` 取消尚未提交的回位，同时停止后续预测和下发。已发送的夹爪目标无法撤回。回位已提交时服务返回失败并提示可能仍在运动。
- 按 `b` 立即锁定，向推理节点请求停止。实机模式同时请求驱动停止轨迹。任一侧未确认都会报告失败并保持锁定。仅预测模式也要确认推理停止。
- 按 `c` 需确认推理已停止、没有未结束的位姿请求，且实机模式已收到驱动成功回执。推理通信恢复后可按 `e` 重试停止。驱动回执没有请求 ID，若超时，请先核对控制器状态再重启控制节点。解锁不会自动恢复运动。

详见[操作键](../infer_karboard/README.md)和[服务与驱动话题](../lerobot_infer/README.md#sec-9)。
