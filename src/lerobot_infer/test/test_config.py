"""验证推理参数、旧版配置兼容性和调度限制。"""

from pathlib import Path

import pytest
import yaml

from lerobot_infer.config import PARAMETERS, load_config, validate_execution
from lerobot_infer.trajectory import ActionSchedule


def test_wrist_topic_and_legacy_default(control_yaml):
    """验证双相机模板使用腕相机，旧配置保留单相机话题，拒绝空话题。"""
    params = yaml.safe_load(control_yaml.read_text())
    assert params.pop("image_topic") == "/usb_camera/wrist/image_raw/compressed"
    control_yaml.write_text(yaml.safe_dump(params))
    assert load_config(control_yaml)["image_topic"] == "/usb_camera/image_raw/compressed"
    control_yaml.write_text(yaml.safe_dump(dict(params, image_topic=" ")))
    with pytest.raises(ValueError, match="image_topic"):
        load_config(control_yaml)


@pytest.mark.parametrize("backend,key", [("torch", "checkpoint_path"), ("tensorrt", "export_path")])
def test_model_must_be_selected(backend, key, control_yaml):
    params = dict(PARAMETERS, backend=backend)
    with pytest.raises(ValueError, match=key):
        validate_execution(params)
    current = dict(load_config(control_yaml), backend=backend, execution_mode="fifo")
    current[key] = ""
    control_yaml.write_text(yaml.safe_dump(current))
    with pytest.raises(ValueError, match=key):
        load_config(control_yaml)
    current[key] = "explicit-model"
    validate_execution(current)


def test_control_boundary(tmp_path, control_yaml):
    params = load_config(control_yaml)
    assert params.keys() == PARAMETERS.keys()
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(dict(params, control_enabled=True)))
    with pytest.raises(ValueError, match="control_enabled"):
        load_config(path)
    assert "velocity_scale" not in params
    validate_execution(dict(params, device="cpu", torch_precision="fp32"))


@pytest.mark.parametrize("change", [
    "control_enabled: true", "experiment: T4", "control_enabled: 'false'",
    "control_enabled: yes", "replan_steps: true", "replan_steps: 51",
    "max_execution_steps: 51", "velocity_scale: .nan", "device: bad", "n_obs_steps: 2",
])
def test_invalid_config(tmp_path, change, control_yaml):
    path = tmp_path / "bad.yaml"
    data = control_yaml.read_text()
    key = change.split(":")[0]
    if change != "control_enabled: true":
        data = "\n".join(line for line in data.splitlines() if not line.startswith(key + ":"))
    path.write_text(data + "\n" + change)
    with pytest.raises(ValueError, match="bad.yaml"):
        load_config(path)


@pytest.mark.parametrize("data", [None, "", "[]", "{}", "a: [", "backend: torch\n"])
def test_missing_or_malformed_config(tmp_path, data):
    path = tmp_path / "missing.yaml"
    if data is not None:
        path.write_text(data)
    with pytest.raises(ValueError, match="missing.yaml"):
        load_config(path)


def test_changes_take_effect_without_rebuild(tmp_path, monkeypatch, control_yaml):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    path = Path("custom.yaml")
    params = load_config(control_yaml)
    params["replan_steps"] = 10  # Keep both test horizons valid regardless of the live profile.
    for horizon in (21, 30):
        params["max_execution_steps"] = horizon
        path.write_text(yaml.safe_dump(params))
        schedule = ActionSchedule(load_config(path))
        schedule.accept(1, 0, [[0.0] * 8] * 50, 0, 0.1)
        assert schedule.trajectory.end == pytest.approx(horizon / 30)
        assert load_config("~/custom.yaml") == params
