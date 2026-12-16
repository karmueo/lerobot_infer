"""Fixed-shape, batch-one diffusion inference. Imported only by the CUDA worker."""

import torch
from torch import nn
from torch.nn import functional as F


class LinearConv1d(nn.Module):
    """Apply short, ungrouped convolutions as windowed matrix products."""

    def __init__(self, conv):
        super().__init__()
        if (conv.groups != 1 or conv.dilation != (1,) or conv.padding_mode != "zeros"
                or isinstance(conv.padding, str)):
            raise ValueError(f"Unsupported diffusion convolution: {conv}")
        self.padding = conv.padding[0]
        self.kernel = conv.kernel_size[0]
        self.stride = conv.stride[0]
        self.weight = conv.weight
        self.bias = conv.bias

    def forward(self, x):
        if self.padding:
            x = F.pad(x, (self.padding, self.padding))
        # [B,C,T,K] → [B,T,C*K]，展平顺序与原卷积核 [O,C,K] 一致。
        windows = x.unfold(-1, self.kernel, self.stride).transpose(1, 2).flatten(2)
        y = F.linear(windows, self.weight.flatten(1), self.bias)
        return y.transpose(1, 2).contiguous()


class CudaGraphUNet(nn.Module):
    """Capture one denoising step. Noise sampling and the scheduler stay outside the graph."""

    def __init__(self, unet):
        super().__init__()
        self.unet = unet.half()
        for name, layer in list(unet.named_modules()):
            if isinstance(layer, nn.Conv1d):
                unet.set_submodule(name, LinearConv1d(layer))
        self.graph = None

    def _capture(self, inputs):
        # 独立流预热，避免在默认流上捕获。只在图内启用 U-Net 混合精度。
        stream = torch.cuda.Stream(device=inputs[0].device)
        current = torch.cuda.current_stream(inputs[0].device)
        stream.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.float16):
            self.inputs = tuple(x.clone() for x in inputs)
            for _ in range(3):
                self.unet(*self.inputs)
            with torch.cuda.graph(graph, stream=stream):
                self.output = self.unet(*self.inputs)
        current.wait_stream(stream)
        self.graph = graph

    def forward(self, x, timestep, global_cond):
        inputs = (x, timestep, global_cond)
        if self.graph is None:
            self._capture(inputs)
        for dst, src in zip(self.inputs, inputs):
            if src.shape != dst.shape or src.dtype != dst.dtype or src.device != dst.device:
                raise ValueError("Diffusion CUDA graph input shape, dtype or device changed")
            dst.copy_(src)
        self.graph.replay()
        return self.output
