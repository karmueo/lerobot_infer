"""验证推理参数、分层配置结构和调度限制。"""

from pathlib import Path

import pytest
import yaml

from lerobot_infer.config import PARAMETERS, load_config, validate_execution
from lerobot_infer.trajectory import ActionSchedule


@pytest.mark.parametrize("group,key", [
    ("policy", "type"), ("policy", "action_space"), ("observation", "image_topic"),
])
def test_required_fields(control_yaml, group, key):
    """确保旧配置的隐式默认值不会掩盖新模板中的缺项。"""
    params = yaml.safe_load(control_yaml.read_text())
    del params[group][key]
    control_yaml.write_text(yaml.safe_dump(params))
    with pytest.raises(ValueError, match=f"{group}.{key}"):
        load_config(control_yaml)


def test_flat_config_rejected(control_yaml):
    """验证完整的旧版扁平推理参数不能用作新配置。"""
    params = load_config(control_yaml)
    assert params["image_topic"] == "/usb_camera/wrist/image_raw/compressed"
    assert params["policy_type"] == "act" and params["action_space"] == "joint"
    control_yaml.write_text(yaml.safe_dump(params))
    with pytest.raises(ValueError, match="Unknown parameter"):
        load_config(control_yaml)


@pytest.mark.parametrize("backend,key", [("torch", "checkpoint_path"), ("tensorrt", "export_path")])
def test_model_must_be_selected(backend, key, control_yaml):
    """检查对应后端必须提供模型路径。"""
    current = yaml.safe_load(control_yaml.read_text())
    current["model"]["backend"] = backend
    current["execution"]["mode"] = "fifo"
    current["model"][backend][key] = ""
    control_yaml.write_text(yaml.safe_dump(current))
    with pytest.raises(ValueError, match=key):
        load_config(control_yaml)
    current["model"][backend][key] = "explicit-model"
    control_yaml.write_text(yaml.safe_dump(current))
    assert load_config(control_yaml)[key] == "explicit-model"


def test_control_boundary(control_yaml):
    """验证推理配置不能覆盖控制节点参数。"""
    params = load_config(control_yaml)
    assert params.keys() == PARAMETERS.keys()
    assert "velocity_scale" not in params
    validate_execution(dict(params, device="cpu", torch_precision="fp32"))
    control_yaml.write_text(control_yaml.read_text() + "control_enabled: true\n")
    with pytest.raises(ValueError, match="control_enabled"):
        load_config(control_yaml)


@pytest.mark.parametrize("group,key,value", [
    ("execution", "replan_steps", 4), ("execution", "max_execution_steps", 0),
    ("execution", "max_execution_steps", 51), ("runtime", "device", "bad"),
    ("observation", "image_topic", " "), ("model", "device", "cuda"),
    ("model", "torch", []), ("policy", "n_obs_steps", 2),
    ("timeout", "inference_s", float("nan")),
])
def test_invalid_config(control_yaml, group, key, value):
    """拒绝类型、取值或所在分组错误的参数。"""
    params = yaml.safe_load(control_yaml.read_text())
    params[group][key] = value
    control_yaml.write_text(yaml.safe_dump(params))
    with pytest.raises(ValueError) as error:
        load_config(control_yaml)
    assert f"{group}.{key}" in str(error.value) and str(control_yaml) in str(error.value)


@pytest.mark.parametrize("profile", ["act_joints", "dp_tcp"])
@pytest.mark.parametrize("mode,minimum", [("timestamp", 2), ("fifo", 1)])
def test_execution_step_bounds(tmp_path, profile, mode, minimum):
    """验证两种策略从 YAML 加载时按调度模式限制执行步数，保留预测步数上限。"""
    template = Path(__file__).parents[1] / "config" / f"{profile}.yaml"
    config = yaml.safe_load(template.read_text())
    execution = config["execution"]
    execution["mode"] = mode
    maximum = execution["prediction_steps"]
    path = tmp_path / template.name
    for steps in (minimum - 1, maximum + 1):
        execution["max_execution_steps"] = steps
        path.write_text(yaml.safe_dump(config))
        with pytest.raises(ValueError, match=r"execution\.max_execution_steps"):
            load_config(path)
    for steps in (minimum, maximum):
        execution["max_execution_steps"] = steps
        path.write_text(yaml.safe_dump(config))
        assert load_config(path)["max_execution_steps"] == steps


@pytest.mark.parametrize("data,field", [
    ("policy: {}\npolicy: {}", "policy"),
    ("model: {torch: {}, torch: {}}", "model.torch"),
    ("model: {torch: {precision: fp32, precision: fp16}}", "model.torch.precision"),
    ("diagnostics: {recording: {enabled: yes}}", "diagnostics.recording.enabled"),
    ("model: {torch: {export_path: x}}", "model.torch.export_path"),
    ("policy: {type: act}\nbackend: torch", "backend"),
])
def test_nested_errors(tmp_path, data, field):
    """验证重复键、非标准布尔值与混用格式的报错包含字段路径。"""
    path = tmp_path / "bad.yaml"
    path.write_text(data)
    with pytest.raises(ValueError) as error:
        load_config(path)
    assert field in str(error.value) and str(path) in str(error.value)


@pytest.mark.parametrize("data", [None, "", "[]", "{}", "a: [", "backend: torch\n"])
def test_missing_or_malformed_config(tmp_path, data):
    """拒绝缺失、不完整或格式错误的文件。"""
    path = tmp_path / "missing.yaml"
    if data is not None:
        path.write_text(data)
    with pytest.raises(ValueError, match="missing.yaml"):
        load_config(path)


def test_changes_take_effect_without_rebuild(tmp_path, monkeypatch, control_yaml):
    """验证切换工作目录后每次读取都能应用新的执行步数。"""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    path = Path("custom.yaml")
    params = yaml.safe_load(control_yaml.read_text())
    for horizon in (21, 30):
        params["execution"]["max_execution_steps"] = horizon
        path.write_text(yaml.safe_dump(params))
        schedule = ActionSchedule(load_config(path))
        schedule.accept(1, 0, [[0.0] * 8] * 50, 0, 0.1)
        assert schedule.trajectory.end == pytest.approx(horizon / 30)
        assert load_config("~/custom.yaml")["max_execution_steps"] == horizon
