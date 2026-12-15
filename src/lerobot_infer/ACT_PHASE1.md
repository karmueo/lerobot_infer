# ACT 第一阶段测试

从推理工作区根目录执行，按 [README](README.md) 构建并加载工作区。ROS 环境需要含 `Dex1Opening` 的新版 `rm_ros_interfaces`。设备驱动单独运行。

## 选择配置

**运行以下命令前，先按[配置指南](../../ros2/README.md)将 `control_enabled` 改成 `false`，保存并重启节点。** 实机操作见 [README 第 4.2 节](README.md#42-实机控制)。

```bash
ros2 launch lerobot_infer lerobot_infer.launch.py \
  config:="$PWD/src/lerobot_infer/config/t4_control.yaml"
```

启动后核对 `control_enabled=False`，按 [README 第 4.3 节](README.md#43-键盘操作)请求开始。下表为历史对比策略，当前仅提供 T4 控制配置。

本机只有一只 Dex1，电机 ID 为 1。六组预设均从 `/motion_control/left_gripper_state` 读取第八维实测开度，要求左侧反馈代次有效且右侧代次为零。驱动需支持该独立话题。模型的右腕图像键和训练数据字段名不决定串口电机 ID。

| 预设 | 增量变更 |
| --- | --- |
| T0 | FP32，FIFO 前十步，不预热 |
| T1 | 在模型就绪前预热 5 次 |
| T2 | 按观测时间调度，最多使用前 32 步 |
| T3 | 七轴同一时刻的预测用 100 ms 平滑过渡 |
| T4 | 统一缩放七轴增量，空闲时启用 CUDA 保活 |
| T5 | 仅 ACT 前向使用 FP16 自动混合精度 |

## 时间轴和限速

- 训练标签为下一拍关节指令和下一拍夹爪实测开度。对应 `arm_action_source=command`、`gripper_action_source=future_state`、`action_offset_steps=1`。八维时间戳模式必须声明夹爪标签。夹爪只做时间采样和开度裁剪，不叠加关节融合、前馈或状态机。
- `prediction_steps=50` 是 PyTorch 模型预测长度。TensorRT 仍走七维十步 FIFO。模型、相机及控制周期按 30 Hz 设计，频率参数只允许 30。单个请求在途，时间戳模式每 `replan_steps=10` 个控制周期尝试用最新图像重新预测，推理超时为 3 秒。
- 在每次开始时固定 ROS 到单调时钟的时间差。第 i 点的目标时刻为观测时刻加 (i+1)/30 秒。按当前时刻线性插值，超出 `max_execution_steps=32` 步的范围不外推。时钟映射偏移超过 50 ms、失去同步、无有效重叠、越限、超时或轨迹耗尽时停止本轮发布并清空轨迹。
- 时间戳模式开始执行前，首块至少要剩余半个执行窗口，当前约为 533 ms。若首块仍有效但余量不足，日志会显示 `ACT startup coverage` 并标记为 `discarded`。此时尚未发布目标，节点将用更新的观测自动重试一次，成功后直接开始下发，无需再次按键。若重试余量仍不足，本轮停止。已过期、越限或不完整的预测直接报错。执行中出现 `ACT execution horizon exhausted` 会停止发布，不会自动重启。
- 融合在有效重叠内使用 smoothstep 权重。更新时同一时刻预测的最大单轴差超过 `max_update_delta_rad=0.20` 时丢弃新块，立即尝试重算。这个值是实验阈值。旧块到期时间保持不变。多次拒绝可能触发停止，日志标记为 `discarded`。
- `velocity_limit_mode=per_joint` 逐轴裁剪，`uniform` 按最大超限比统一缩小增量。速度倍率沿用 0.25，按实际时间间隔和 1/30 秒的较小值计算。模拟限速使用最新反馈初始化，之后基于上次模拟结果更新。
- 打开 `profiling_enabled` 后使用 CUDA Event 分段计时。`cuda_first_event_submit_ms` 记录 CPU 提交首个事件所需的墙钟时间，可看到 CUDA 事件之间的计时未覆盖的唤醒等待。后处理器可能已完成回传，解读下载耗时时要同时查看后处理。显存为当前模型进程的 PyTorch 峰值分配量。

## 测试与报告

已加载 ROS 接口的终端可运行定长测试。以下两条命令选一执行。回放模式在本机域 108 发布到独立的观测话题，按原始请求时间差正向播放。请求之间以 30 Hz 保持最近的图像和状态，仅用于检验推理链路。耗尽后不循环。实时模式只订阅当前域已有的设备观测，不启动驱动。

```bash
export PYTHONPATH="$PWD/src/lerobot_infer:$PYTHONPATH"
python3 src/lerobot_infer/test/predict_only.py --config src/lerobot_infer/config/t4_control.yaml --replay outputs/infer_record_20261214_090542
python3 src/lerobot_infer/test/predict_only.py --config src/lerobot_infer/config/t4_control.yaml --live
```

两种模式均要求 `control_enabled: false` 和 `record_enabled: true`，录制回放要求 ID 1。请将示例目录替换为本机已有的会话或数据集。实时测试默认采集 100 次有效请求，短录制回放默认 30 次。可使用 `ros2 run lerobot_infer analyze_inference <录制目录>` 分析单次运行。历史日志没有 tick 时，空档统计返回 null。新日志按 `generation` 和 `request_id` 关联。tick 的 raw、target、command 依次表示采样值、融合值、限速后的七轴结果，simulated 为 true 表示未下发。idle 区分首次等待和中途空档。异常提前停止应结合 stops 检查。

同步统计只使用已接纳的请求。`max_camera_joint_ms` 和 `max_camera_gripper_ms` 分别表示图像与关节时间戳、夹爪反馈接收时间的最大绝对差。`measured_opening` 为这些请求的实测开度范围，`predicted_opening` 为各控制周期的预测开度分位数。`target_vs_measured_max_axis_rad` 统计每个周期限速前目标与最新关节实测值的最大单轴差。仅预测时机械臂不会跟随目标，该差值不能用作跟踪误差。

在独立的 LeRobot Python 环境中使用同一份仅预测配置进行离线计时。替换示例会话路径，输出文件须尚不存在。

```bash
export PYTHONPATH="$PWD/src/lerobot_infer"
../lerobot/.venv/bin/python src/lerobot_infer/test/benchmark_act.py \
  --config src/lerobot_infer/config/t4_control.yaml \
  --session outputs/infer_record_20261214_184351_km1uvge5 \
  --output outputs/act_timing.jsonl
```

历史六组对比分析需要另行提供完整的历史配置目录。测量结果见[第一期验证记录](ACT_PHASE1_RESULTS.md)。
