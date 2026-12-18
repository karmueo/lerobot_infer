"""验证控制模板、组合启动参数和无效配置的拒绝行为。"""

from pathlib import Path
import runpy

from launch import LaunchContext
import pytest
import yaml

from lerobot_control.config import PARAMETERS, load_config

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("name,scale", [("act_joints", 0.8), ("dp_tcp", 0.25)])
def test_profiles_and_combined_launch(tmp_path, monkeypatch, name, scale):
    """核对 ACT 和 DP 模板的控制开关与限速，仅构造启动描述，不启动节点。"""
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path))
    config = ROOT / "config" / f"{name}.yaml"
    params = load_config(config)
    assert params.keys() == PARAMETERS.keys()
    assert params["control_enabled"] is True
    assert params["velocity_scale"] == scale
    launch = runpy.run_path(str(ROOT / "launch/lerobot_control.launch.py"))
    context = LaunchContext(argv=[])
    context.launch_configurations.update(config=str(ROOT.parent / "lerobot_infer/config" / config.name),
                                         control_config=str(config))
    assert len(launch["_launch"](context)) == 3
    with pytest.raises(ValueError):
        launch["_launch"](LaunchContext(argv=["control_enabled:=true"]))


@pytest.mark.parametrize("bad", [
    dict(velocity_scale=1.01), dict(arm_command_mode="invalid"), dict(velocity_limit_mode="bad"),
    dict(prediction_timeout_s=0), dict(emergency_ack_timeout_s=float("nan")),
    dict(control_enabled="true"), dict(replan_steps=4),
])
def test_reject_invalid_control_parameters(tmp_path, bad):
    """验证无效参数会触发包含配置文件名的异常。"""
    path = tmp_path / "control.yaml"
    path.write_text(yaml.safe_dump(dict(PARAMETERS, **bad)))
    with pytest.raises(ValueError, match="control.yaml"):
        load_config(path)
