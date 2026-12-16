"""LeRobot policy adapters. Heavy dependencies are loaded in the worker only."""

from dataclasses import dataclass, fields
from pathlib import Path
from time import perf_counter

from .config import (
    ACTION_STEPS, CHUNK_SIZE, DP_ACTION_STEPS, IMAGE_KEY, IMAGE_SHAPE, JOINT_COUNT, STATE_DIMS, checkpoint_dir,
    validate_dp_options,
)


def _act_window_features(features):
    # ACT 前向只读取 observation.state 和腕部图像，但多帧检查会遍历所有声明的特征。
    auxiliary = {"observation.actual_tcp", "observation.target_tcp", "observation.tcp_valid"}
    required = {"observation.state", IMAGE_KEY}
    unsupported = [
        key for key in features.keys() - required
        if key not in auxiliary or features[key].type != features["observation.state"].type
    ]
    if unsupported:
        raise ValueError(f"Unsupported ACT observations: {sorted(unsupported)}")
    return {key: feature for key, feature in features.items() if key in required}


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
    policy_type: str = "act"
    action_space: str = "joint"
    dp_optimize: bool = False
    dp_num_inference_steps: int = 50

    @classmethod
    def from_params(cls, params):
        """Keep only worker settings. Older recordings may omit optional fields."""
        return cls(**{f.name: params[f.name] for f in fields(cls) if f.name in params})

    @property
    def adapter(self):
        """Resolve the adapter class without importing PyTorch in the ROS process."""
        if self.policy_type not in POLICIES:
            raise ValueError(f"Unsupported LeRobot policy: {self.policy_type}")
        return POLICIES[self.policy_type]


class PolicyAdapter:
    """Shared JPEG window and PyTorch pipeline. Subclasses define checkpoint semantics."""

    decoder = None
    required_obs_steps = None  # ACT 的窗口长度由检查点指定。
    requires_seed = False

    @classmethod
    def accepts_obs_steps(cls, steps):
        if type(steps) is not int or steps < 1:
            return False
        return cls.required_obs_steps is None or steps == cls.required_obs_steps

    def _load_torch(self, settings):
        from lerobot.export.package import load_policy, load_processors, read_json

        if not settings.checkpoint_path.strip():
            raise ValueError("checkpoint_path cannot be empty")
        root = checkpoint_dir(Path(settings.checkpoint_path).expanduser())
        raw = read_json(root / "config.json")
        if raw.get("type") != settings.policy_type:
            raise ValueError(f"Checkpoint type {raw.get('type')} does not match {settings.policy_type}")
        steps = raw.get("n_obs_steps", 1)
        if not self.accepts_obs_steps(steps):
            raise ValueError(f"Invalid n_obs_steps for {self.policy_type}: {steps}")
        self.policy = load_policy(root, settings.device)
        self.pre, self.post = load_processors(root, self.policy.config, settings.device)
        return root, self.policy.config

    def _load_export(self, settings):
        raise ValueError(f"Unsupported {settings.policy_type} backend: {settings.backend}")

    def _configure(self, config, settings):
        raise NotImplementedError

    def reset(self):
        if self.policy is not None:
            self.policy.reset()

    def prepare_request(self, request):
        """Adapters can use request-specific options, e.g. a diffusion seed."""

    @property
    def capabilities(self):
        return {
            "policy_type": self.policy_type, "action_space": self.action_space, "model_path": self.model_path,
            "state_dim": self.state_dim, "action_dim": self.action_dim, "steps": self.steps,
            "n_obs_steps": self.n_obs_steps, "uses_gripper": self.uses_gripper, "image_keys": [IMAGE_KEY],
        }

    def __init__(self, settings: ModelSettings):
        import cv2
        import numpy as np
        import torch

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
        if (settings.policy_type, settings.action_space) != (self.policy_type, self.action_space):
            raise ValueError("Policy and action space do not match this adapter")
        if settings.backend == "torch":
            root, config = self._load_torch(settings)
        else:
            root, config = self._load_export(settings)
        self.model_path = str(root.resolve())
        if list(config.image_features) != [IMAGE_KEY] or config.image_features[IMAGE_KEY].shape != IMAGE_SHAPE:
            raise ValueError("Expected a 1920x1080 right-wrist image")
        self.n_obs_steps = config.n_obs_steps
        self._configure(config, settings)

    def warmup(self, count):
        if count:
            image = self.np.zeros((*IMAGE_SHAPE[1:], 3), dtype=self.np.uint8)
            ok, jpeg = self.cv2.imencode(".jpg", image)
            if not ok:
                raise RuntimeError("Could not encode warmup observation")
            state, data = [0.0] * self.state_dim, jpeg.tobytes()
            if self.n_obs_steps > 1:
                state, data = [state] * self.n_obs_steps, [data] * self.n_obs_steps
            for _ in range(count):
                self.predict(state, data)

    def _select_cuda(self, device):
        cuda = self.torch.cuda
        if not cuda.is_available() or (device.index is not None and device.index >= cuda.device_count()):
            raise RuntimeError(f"CUDA device unavailable: {device}")
        if device.index is not None:
            cuda.set_device(device)

    def predict(self, positions, jpeg):
        cv2, np = self.cv2, self.np
        started = perf_counter()
        frames = [jpeg] if self.n_obs_steps == 1 else jpeg
        if not isinstance(frames, (list, tuple)) or len(frames) != self.n_obs_steps:
            raise ValueError(f"Expected {self.n_obs_steps} JPEG frames")
        # 逐帧写入连续 RGB 窗口，避免在张量转换时仍持有全部 BGR 图像。
        shape = (*IMAGE_SHAPE[1:], 3)
        rgb = np.empty((self.n_obs_steps, *shape), dtype=np.uint8)
        decode_time = 0.0
        for index, frame in enumerate(frames):
            if not isinstance(frame, bytes) or not frame:
                raise ValueError("Expected nonempty JPEG bytes")
            # 回合首帧会向左补齐。只复用当前窗口中内容完全相同的相邻图像。
            if index and frame == frames[index - 1]:
                rgb[index] = rgb[index - 1]
                continue
            before_decode = perf_counter()
            image = cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR)
            decode_time += perf_counter() - before_decode
            if image is None or image.shape != shape:
                raise ValueError("Expected a decodable 1920x1080 JPEG")
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB, dst=rgb[index])
            del image
        rgb_time = perf_counter() - started - decode_time
        result = self.predict_rgb(positions, rgb[0] if self.n_obs_steps == 1 else rgb)
        if self.profile:
            self.timings.update(jpeg_ms=decode_time * 1000, rgb_ms=rgb_time * 1000)
        return result

    def predict_rgb(self, state, rgb):
        """单帧使用 HWC，多帧使用从旧到新的 THWC，始终显式传入完整窗口。"""
        np, torch = self.np, self.torch
        state = np.asarray(state, dtype=np.float32)
        prefix = () if self.n_obs_steps == 1 else (self.n_obs_steps,)
        if state.shape != (*prefix, self.state_dim) or not np.isfinite(state).all():
            raise ValueError(f"Expected finite states with shape {(*prefix, self.state_dim)}")
        if self.uses_gripper and ((state[..., -1] < 0) | (state[..., -1] > 1)).any():
            raise ValueError("Expected right gripper opening in [0, 1]")
        if rgb.shape != (*prefix, *IMAGE_SHAPE[1:], 3) or rgb.dtype != np.uint8:
            raise ValueError("Unexpected decoded observation shape or pixel type")
        started = perf_counter()
        image = torch.from_numpy(rgb).movedim(-1, -3).unsqueeze(0)
        if self.decoder is None:
            image = image.to(torch.float32).div_(255)
        raw = {"observation.state": torch.from_numpy(state).unsqueeze(0), IMAGE_KEY: image}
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
                if self.decoder is not None:
                    # 只上传 uint8。用设备端除数保留 FP32 除法的舍入方式。
                    inputs[IMAGE_KEY] = inputs[IMAGE_KEY].float().div_(self.pixel_scale)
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
        expected = (1, self.steps, self.action_dim)
        if actions.shape != expected or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite {self.policy_type} actions with shape {expected}, got {actions.shape}")
        return actions[0].tolist()


class ActModel(PolicyAdapter):
    policy_type = "act"
    action_space = "joint"

    @property
    def uses_gripper(self):
        return self.state_dim == JOINT_COUNT + 1

    def _load_export(self, settings):
        from lerobot.export.package import load_manifest, processor_assets, read_json

        if settings.backend != "tensorrt":
            raise ValueError(f"Unknown inference backend: {settings.backend}")
        from lerobot.export.backends import TensorRTSession
        from lerobot.export.runtime import ExportedACT

        if not settings.export_path.strip():
            raise ValueError("export_path cannot be empty")
        root = Path(settings.export_path).expanduser()
        manifest = load_manifest(root)
        if read_json(root / "assets/config.json").get("n_obs_steps", 1) != 1:
            raise ValueError("TensorRT requires n_obs_steps=1")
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
        return root, config

    def _configure(self, config, settings):
        from lerobot.policies.act.configuration_act import ACTConfig

        if (
            not isinstance(config, ACTConfig)
            or config.n_action_steps != ACTION_STEPS
            or config.chunk_size != CHUNK_SIZE
            or config.temporal_ensemble_coeff is not None
        ):
            raise ValueError("Expected RM75 ACT with a 1920x1080 right-wrist image")

        state_shape = getattr(config.robot_state_feature, "shape", ())
        action_shape = getattr(config.action_feature, "shape", ())
        state_dims = STATE_DIMS if settings.backend == "torch" else (JOINT_COUNT,)
        if len(state_shape) != 1 or state_shape[0] not in state_dims or action_shape != state_shape:
            raise ValueError(
                f"Expected matching RM75 ACT state and action vectors with dimension {state_dims}, "
                f"got {state_shape} and {action_shape}"
            )
        self.steps = CHUNK_SIZE if settings.backend == "torch" else ACTION_STEPS
        self.state_dim = self.action_dim = state_shape[0]
        if self.policy is not None and self.n_obs_steps > 1:
            # 处理器按原始检查点加载，队列则只跟踪在线提供的观测。
            config.input_features = _act_window_features(config.input_features)
            self.policy.reset()


class DiffusionModel(PolicyAdapter):
    policy_type = "diffusion"
    action_space = "episode_start_tcp"
    uses_gripper = True
    required_obs_steps = 2
    requires_seed = True

    def _configure(self, config, settings):
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

        if (
            not isinstance(config, DiffusionConfig)
            or set(config.input_features) != {"observation.state", IMAGE_KEY}
            or set(config.output_features) != {"action"}
            or config.robot_state_feature.shape != (7,)
            or config.action_feature.shape != (7,)
            or config.serial_observation
            or not self.accepts_obs_steps(config.n_obs_steps)
            or config.horizon != 16
            or config.n_action_steps != DP_ACTION_STEPS
            or config.noise_scheduler_type != "DDPM"
            or config.num_train_timesteps not in (50, 100)
            or config.num_inference_steps not in (None, config.num_train_timesteps)
        ):
            raise ValueError("Expected two-frame RM75 TCP diffusion, 7D, horizon 16, 8 actions, DDPM 50 or 100")
        self._validate_processors(config)
        validate_dp_options(settings.dp_optimize, settings.dp_num_inference_steps, settings.device,
                            train_steps=config.num_train_timesteps)
        diffusion = self.policy.diffusion
        diffusion.num_inference_steps = settings.dp_num_inference_steps
        if settings.dp_optimize:
            from .dp_cuda import CudaGraphUNet
            from .dp_images import FrameDecoder

            self.decoder = FrameDecoder()
            self.pixel_scale = self.torch.tensor([255.0], device=self.device)
            diffusion.unet = CudaGraphUNet(diffusion.unet).eval()
        self.state_dim = self.action_dim = 7
        # predict_action_chunk 已切出 t+1 至 t+8，不再按观测长度偏移。
        self.steps = config.n_action_steps

    def predict(self, positions, jpeg):
        if self.decoder is None:
            return super().predict(positions, jpeg)
        started = perf_counter()
        frames = self.decoder.pair(jpeg)
        decoded = perf_counter()
        rgb = self.np.stack(frames)
        packed = perf_counter()
        result = self.predict_rgb(positions, rgb)
        if self.profile:
            self.timings.update(jpeg_ms=(decoded - started) * 1000, rgb_ms=(packed - decoded) * 1000)
        return result

    def _validate_processors(self, config):
        from lerobot.processor import (
            AbsolutePoseProcessorStep, DiffusionObservationProcessorStep, RelativePoseProcessorStep,
        )

        relative = [s for s in self.pre.steps if isinstance(s, RelativePoseProcessorStep)]
        absolute = [s for s in self.post.steps if isinstance(s, AbsolutePoseProcessorStep)]
        if (any(isinstance(s, AbsolutePoseProcessorStep) for s in self.pre.steps)
                or any(isinstance(s, RelativePoseProcessorStep) for s in self.post.steps)):
            raise ValueError("Misplaced TCP pose processor")
        self._validate_pose_pair(config, relative, absolute)
        processors = [step for step in self.pre.steps if isinstance(step, DiffusionObservationProcessorStep)]
        if len(processors) != 1:
            raise ValueError("Expected one diffusion observation processor")
        processor = processors[0]
        if (
            config.resize_mode != "letterbox"
            or tuple(config.resize_shape or ()) != (180, 320)
            or tuple(processor.resize_shape or ()) != tuple(config.resize_shape)
            or processor.serial_observation
            or processor.n_obs_steps != config.n_obs_steps
            or list(processor.image_keys) != [IMAGE_KEY]
        ):
            raise ValueError("Expected two-frame right-wrist letterbox processor (180, 320)")

    @staticmethod
    def _validate_pose_pair(config, relative, absolute):
        # 双参考系模型在内部增加相对当前帧的特征，后处理必须用同一锚点还原到回合坐标系。
        if not config.use_relative_pose:
            if relative or absolute:
                raise ValueError("Unexpected pose processors for single-reference TCP")
            return
        if len(relative) != 1 or len(absolute) != 1:
            raise ValueError("Expected one matched TCP pose processor pair")
        pre, post = relative[0], absolute[0]
        if (post.relative_step is not pre or pre.serial_observation or pre.n_obs_steps != config.n_obs_steps
                or list(config.relative_pose_state_starts) != [0]
                or config.relative_pose_action_starts not in (None, [0], (0,))
                or any(not step.enabled or step.format_version != 2 or step.state_pose_starts != [0]
                       or step.resolved_action_pose_starts != [0] for step in (pre, post))):
            raise ValueError("Incompatible dual-reference TCP pose processors")

    def prepare_request(self, request):
        self.reset()
        if "seed" in request:
            self.torch.manual_seed(request["seed"])


POLICIES = {cls.policy_type: cls for cls in (ActModel, DiffusionModel)}


def create_model(settings):
    adapter = settings.adapter
    return adapter(settings)
