"""ACT model adapter. Imported only by the LeRobot interpreter."""

from dataclasses import dataclass
from pathlib import Path

from .config import ACTION_STEPS, CHUNK_SIZE, IMAGE_KEY, IMAGE_SHAPE, checkpoint_dir


@dataclass(frozen=True)
class ModelSettings:
    backend: str
    checkpoint_path: str
    export_path: str
    trt_precision: str
    device: str


class ActModel:
    def __init__(self, settings: ModelSettings):
        import cv2
        import numpy as np
        import torch
        from lerobot.export.package import load_manifest, load_policy, load_processors, processor_assets
        from lerobot.policies.act.configuration_act import ACTConfig

        self.cv2, self.np, self.torch = cv2, np, torch
        self.policy = self.exported = None
        device = torch.device(settings.device)
        if settings.backend == "tensorrt":
            from lerobot.export.backends import TensorRTSession
            from lerobot.export.runtime import ExportedACT

            root = Path(settings.export_path).expanduser()
            manifest = load_manifest(root)
            if (
                manifest.get("policy_type") != "act"
                or manifest.get("image_features") != [IMAGE_KEY]
                or manifest.get("action_slice") != [0, ACTION_STEPS]
                or any(manifest.get(key) != 7 for key in
                       ("raw_state_dim", "raw_action_dim", "model_state_dim", "model_action_dim"))
            ):
                raise ValueError("Export is incompatible with RM75 ACT observations and actions")
            engine = manifest["stages"]["policy"]["engines"].get(settings.trt_precision)
            if engine is None:
                raise ValueError(f"Export has no {settings.trt_precision} TensorRT engine")
            assets = {f"assets/{name}" for name in processor_assets(root / "assets")}
            if not (assets | {engine["path"]}).issubset(manifest["files"]):
                raise ValueError("Manifest does not cover the selected engine and processor assets")
            self._check_cuda(device)
            session = TensorRTSession(root, manifest, settings.device, settings.trt_precision)
            self.exported = ExportedACT(root, session, settings.device, manifest)
            config = self.exported.config
        elif settings.backend == "torch":
            self._check_cuda(device)
            root = checkpoint_dir(Path(settings.checkpoint_path).expanduser())
            self.policy = load_policy(root, settings.device)
            config = self.policy.config
            self.pre, self.post = load_processors(root, config, settings.device)
        else:
            raise ValueError(f"Unknown inference backend: {settings.backend}")

        if (
            not isinstance(config, ACTConfig)
            or config.n_obs_steps != 1
            or config.n_action_steps != ACTION_STEPS
            or config.chunk_size != CHUNK_SIZE
            or config.temporal_ensemble_coeff is not None
            or config.robot_state_feature.shape != (7,)
            or config.action_feature.shape != (7,)
            or list(config.image_features) != [IMAGE_KEY]
            or config.image_features[IMAGE_KEY].shape != IMAGE_SHAPE
        ):
            raise ValueError("Expected single-frame RM75 ACT with a right-wrist image and seven joints")

    def _check_cuda(self, device):
        if device.type == "cuda" and (
            not self.torch.cuda.is_available()
            or (device.index is not None and device.index >= self.torch.cuda.device_count())
        ):
            raise RuntimeError(f"CUDA device unavailable: {device}")

    def predict(self, positions, jpeg):
        cv2, np, torch = self.cv2, self.np, self.torch
        state = np.asarray(positions, dtype=np.float32)
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError("Expected seven finite positions")
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (IMAGE_SHAPE[1], IMAGE_SHAPE[2], 3):
            raise ValueError("Expected a decodable 1920x1080 JPEG")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        raw = {
            "observation.state": torch.from_numpy(state).unsqueeze(0),
            IMAGE_KEY: torch.from_numpy(rgb).permute(2, 0, 1).to(torch.float32).div_(255).unsqueeze(0),
        }
        with torch.inference_mode():
            if self.exported is not None:
                actions = self.exported.predict(raw)[0]
            else:
                actions = self.post(self.policy.predict_action_chunk(self.pre(raw)))[:, :ACTION_STEPS]
            actions = actions.cpu().numpy()
        if actions.shape != (1, ACTION_STEPS, 7) or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite ACT actions with shape (1, {ACTION_STEPS}, 7), got {actions.shape}")
        return actions[0].tolist()
