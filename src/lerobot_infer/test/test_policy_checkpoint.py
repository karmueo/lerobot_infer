"""Optional real-weight regression. Set LEROBOT_DP_CONFIG to a prediction-only YAML."""

from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pytest

from lerobot_infer.config import checkpoint_dir, IMAGE_KEY, load_config
from lerobot_infer.model import ModelSettings, create_model


@pytest.mark.skipif(
    not os.environ.get("LEROBOT_DP_CONFIG"), reason="Requires local LeRobot and DP checkpoint"
)
@pytest.mark.parametrize("original", [True, False])
def test_dp_matches_lerobot(original):
    import torch
    from lerobot.export.package import load_policy, load_processors
    from lerobot.processor.relative_pose_processor import to_relative_pose

    from lerobot_infer.tcp import EpisodeStartTCPActionSpace, _rotation, _transform, load_tool

    params = load_config(os.environ["LEROBOT_DP_CONFIG"], prediction_only=True)
    settings = ModelSettings.from_params(params)
    root = checkpoint_dir(Path(settings.checkpoint_path).expanduser())
    if original:
        steps = json.loads((root / "config.json").read_text())["num_train_timesteps"]
        settings = replace(settings, dp_optimize=False, dp_num_inference_steps=steps)
    model = create_model(settings)
    assert model.capabilities["uses_gripper"] and model.steps == 8 and model.state_dim == 7
    assert Path(model.model_path) == root.resolve()

    inverse_tool = np.linalg.inv(load_tool(params["robot_tcp_calibration"]))

    class Solver:
        def forward(self, joints):
            return _transform(joints[:3], _rotation(joints[3:6])) @ inverse_tool

    # 三个不同姿态验证固定起点与相邻帧输入，使用合成法兰位姿避免依赖 ROS 解释器中的 SDK。
    space = EpisodeStartTCPActionSpace(params["robot_tcp_calibration"], Solver())
    states = [
        [0.2, 0.1, -0.1, 0.3, 0.2, 1.2, 0.8],
        [0.21, 0.1, -0.1, 0.4, 0.2, 1.2, 0.75],
        [0.21, 0.11, -0.1, 0.4, 0.2, 1.19, 0.72],
    ]
    observed = [space.observation([*s[:6], 0, s[-1]])["positions"] for s in states]
    raw = torch.tensor([states], dtype=torch.float64)
    expected = to_relative_pose(raw, raw[:, 0], [0], [0])
    np.testing.assert_allclose(observed, expected[0].numpy(), atol=1e-10)

    rgb = np.zeros((2, 1080, 1920, 3), dtype=np.uint8)
    rgb[0, :, :, 0], rgb[1, :, :, 2] = 35, 122
    assert model.policy.diffusion.num_inference_steps == settings.dp_num_inference_steps
    if settings.dp_optimize:
        from lerobot_infer.dp_cuda import CudaGraphUNet

        unet = model.policy.diffusion.unet
        assert isinstance(unet, CudaGraphUNet)
        assert all(p.dtype == torch.float16 for p in unet.parameters())
        model.warmup(1)
        assert unet.graph is not None
        del unet
    model.prepare_request({"seed": 17})
    actual = model.predict_rgb(observed[-2:], rgb)
    assert np.asarray(actual).shape == (8, 7)
    assert np.isfinite(actual).all()
    del model

    native = load_policy(root, settings.device)
    pre, post = load_processors(root, native.config, settings.device)
    native.diffusion.num_inference_steps = settings.dp_num_inference_steps
    torch.manual_seed(17)
    native.reset()
    with torch.inference_mode():
        inputs = pre(
            {
                "observation.state": expected[:, -2:].float().to(settings.device),
                IMAGE_KEY: torch.from_numpy(rgb)
                .permute(0, 3, 1, 2)
                .float()
                .div(255)
                .unsqueeze(0)
                .to(settings.device),
            }
        )
        assert inputs[IMAGE_KEY].shape == (1, 2, 3, 180, 320)
        reference = post(native.predict_action_chunk(inputs))[0].cpu().numpy()
    if settings.dp_optimize:
        # 同一初始噪声和去噪次数下，限制半精度引起的物理量偏差。
        from lerobot_infer.tcp import _rotvec

        delta = np.asarray(actual) - reference
        assert np.max(np.linalg.norm(delta[:, :3], axis=1)) < 0.001
        assert np.max(np.abs(delta[:, 6])) < 0.005
        for a, b in zip(actual, reference):
            assert np.linalg.norm(_rotvec(_rotation(a[3:6]).T @ _rotation(b[3:6]))) < 0.005
    else:
        np.testing.assert_allclose(actual, reference, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("kernel,stride,padding", [(1, 1, 0), (3, 2, 1), (5, 1, 2)])
def test_linear_conv_equivalence(kernel, stride, padding):
    torch = pytest.importorskip("torch")
    from lerobot_infer.dp_cuda import LinearConv1d

    conv = torch.nn.Conv1d(7, 13, kernel, stride, padding)
    x = torch.randn(1, 16, 7).transpose(1, 2)
    torch.testing.assert_close(LinearConv1d(conv)(x), conv(x))
    with pytest.raises(ValueError, match="Unsupported"):
        LinearConv1d(torch.nn.Conv1d(4, 4, 3, groups=2))
