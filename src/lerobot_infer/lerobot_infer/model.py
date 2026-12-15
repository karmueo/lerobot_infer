"""ACT model adapter. Imported only by the LeRobot interpreter."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .config import ACTION_STEPS, CHUNK_SIZE, IMAGE_KEY, IMAGE_SHAPE, JOINT_COUNT, STATE_DIMS, checkpoint_dir


@dataclass(frozen=True)
class ModelSettings:
    backend: str
    checkpoint_path: str
    export_path: str
    trt_precision: str
    device: str
    torch_precision: str = "fp32"
    model_warmup_steps: int = 0
    profiling_enabled: bool = False
    cuda_keepalive: bool = False


class ActModel:
    def __init__(self, settings: ModelSettings):
        import cv2
        import numpy as np
        import torch
        from lerobot.export.package import load_manifest, load_policy, load_processors, processor_assets
        from lerobot.policies.act.configuration_act import ACTConfig

        self.cv2, self.np, self.torch = cv2, np, torch
        self.policy = self.exported = None
        self.device = device = torch.device(settings.device)
        self.profile = settings.profiling_enabled
        self.timings = {}
        self.fp16 = settings.torch_precision == "fp16"
        if settings.torch_precision not in ("fp16", "fp32") or (
            self.fp16 and (device.type != "cuda" or settings.backend != "torch")
        ):
            raise ValueError("Torch FP16 requires the CUDA PyTorch backend")
        if settings.model_warmup_steps < 0:
            raise ValueError("Warmup count must be nonnegative")
        if device.type == "cuda":
            self._select_cuda(device)
        self.steps = CHUNK_SIZE if settings.backend == "torch" else ACTION_STEPS
        if settings.backend == "tensorrt":
            from lerobot.export.backends import TensorRTSession
            from lerobot.export.runtime import ExportedACT

            root = Path(settings.export_path).expanduser()
            manifest = load_manifest(root)
            if (
                manifest.get("policy_type") != "act"
                or manifest.get("image_features") != [IMAGE_KEY]
                or manifest.get("action_slice") != [0, ACTION_STEPS]
                or any(manifest.get(key) != JOINT_COUNT for key in
                       ("raw_state_dim", "raw_action_dim", "model_state_dim", "model_action_dim"))
            ):
                raise ValueError("Export is incompatible with RM75 ACT observations and actions")
            engine = manifest["stages"]["policy"]["engines"].get(settings.trt_precision)
            if engine is None:
                raise ValueError(f"Export has no {settings.trt_precision} TensorRT engine")
            assets = {f"assets/{name}" for name in processor_assets(root / "assets")}
            if not (assets | {engine["path"]}).issubset(manifest["files"]):
                raise ValueError("Manifest does not cover the selected engine and processor assets")
            session = TensorRTSession(root, manifest, settings.device, settings.trt_precision)
            self.exported = ExportedACT(root, session, settings.device, manifest)
            config = self.exported.config
        elif settings.backend == "torch":
            root = checkpoint_dir(Path(settings.checkpoint_path).expanduser())
            self.policy = load_policy(root, settings.device)
            config = self.policy.config
            self.pre, self.post = load_processors(root, config, settings.device)
        else:
            raise ValueError(f"Unknown inference backend: {settings.backend}")

        self.model_path = str(root.resolve())
        if (
            not isinstance(config, ACTConfig)
            or config.n_obs_steps != 1
            or config.n_action_steps != ACTION_STEPS
            or config.chunk_size != CHUNK_SIZE
            or config.temporal_ensemble_coeff is not None
            or list(config.image_features) != [IMAGE_KEY]
            or config.image_features[IMAGE_KEY].shape != IMAGE_SHAPE
        ):
            raise ValueError("Expected single-frame RM75 ACT with a 1920x1080 right-wrist image")

        state_shape = getattr(config.robot_state_feature, "shape", ())
        action_shape = getattr(config.action_feature, "shape", ())
        state_dims = STATE_DIMS if settings.backend == "torch" else (JOINT_COUNT,)
        if len(state_shape) != 1 or state_shape[0] not in state_dims or action_shape != state_shape:
            raise ValueError(
                f"Expected matching RM75 ACT state and action vectors with dimension {state_dims}, "
                f"got {state_shape} and {action_shape}"
            )
        self.state_dim = state_shape[0]

    def warmup(self, count):
        if count:
            image = self.np.zeros((*IMAGE_SHAPE[1:], 3), dtype=self.np.uint8)
            ok, jpeg = self.cv2.imencode(".jpg", image)
            if not ok:
                raise RuntimeError("Could not encode warmup observation")
            for _ in range(count):
                self.predict([0.0] * self.state_dim, jpeg.tobytes())

    def _select_cuda(self, device):
        cuda = self.torch.cuda
        if not cuda.is_available() or (device.index is not None and device.index >= cuda.device_count()):
            raise RuntimeError(f"CUDA device unavailable: {device}")
        if device.index is not None:
            cuda.set_device(device)

    def predict(self, positions, jpeg):
        cv2, np = self.cv2, self.np
        started = perf_counter()
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (IMAGE_SHAPE[1], IMAGE_SHAPE[2], 3):
            raise ValueError("Expected a decodable 1920x1080 JPEG")
        decoded = perf_counter()
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        converted = perf_counter()
        result = self.predict_rgb(positions, rgb)
        if self.profile:
            self.timings.update(jpeg_ms=(decoded - started) * 1000, rgb_ms=(converted - decoded) * 1000)
        return result

    def predict_rgb(self, state, rgb):
        """Run inference on a decoded HWC uint8 RGB frame."""
        np, torch = self.np, self.torch
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.state_dim,) or not np.isfinite(state).all():
            raise ValueError(f"Expected {self.state_dim} finite state values")
        if self.state_dim > JOINT_COUNT and not 0.0 <= state[-1] <= 1.0:
            raise ValueError("Expected right gripper opening in [0, 1]")
        if rgb.shape != (*IMAGE_SHAPE[1:], 3) or rgb.dtype != np.uint8:
            raise ValueError("Unexpected decoded observation shape or pixel type")
        started = perf_counter()
        raw = {
            "observation.state": torch.from_numpy(state).unsqueeze(0),
            IMAGE_KEY: torch.from_numpy(rgb).permute(2, 0, 1).to(torch.float32).div_(255).unsqueeze(0),
        }
        self.timings = {}
        cuda = self.device.type == "cuda"
        marks = []

        def mark():
            if self.profile:
                if cuda:
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    marks.append(event)
                else:
                    marks.append(perf_counter())

        if self.profile:
            self.timings["tensor_ms"] = (perf_counter() - started) * 1000
        with torch.inference_mode():
            before_mark = perf_counter()
            mark()
            if self.profile and cuda:
                # CUDA events alone miss the host wait while the GPU wakes up.
                self.timings["cuda_first_event_submit_ms"] = (perf_counter() - before_mark) * 1000
            if self.exported is not None:
                actions = self.exported.predict(raw)[0]
                stages = ["export_ms"]
            else:
                # Keep normalization and unnormalization in FP32 for both precisions.
                inputs = {k: v.to(self.device) for k, v in raw.items()}
                mark()
                batch = self.pre(inputs)
                mark()
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.fp16):
                    chunk = self.policy.predict_action_chunk(batch)
                mark()
                actions = self.post(chunk.float())
                stages = ["upload_ms", "pre_ms", "forward_ms", "post_ms"]
            mark()
            actions = actions.cpu().numpy()
            mark()
        if self.profile:
            if cuda:
                marks[-1].synchronize()
                self.timings["peak_allocated_mb"] = torch.cuda.max_memory_allocated(self.device) / 2**20
            for name, a, b in zip([*stages, "download_ms"], marks, marks[1:]):
                self.timings[name] = a.elapsed_time(b) if cuda else (b - a) * 1000
        expected = (1, self.steps, self.state_dim)
        if actions.shape != expected or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite ACT actions with shape {expected}, got {actions.shape}")
        return actions[0].tolist()
