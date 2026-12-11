"""Keep frozen text matrices in eight bits and rematerialize them for BF16 operations."""
import torch
from torch import nn
from torch.nn import functional as F


def unpack(codes, scales, dtype):
    return (codes.to(torch.float32) * scales[:, None]).to(dtype)


class FrozenLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, codes, scales, bias):
        ctx.save_for_backward(codes, scales)
        return F.linear(x, unpack(codes, scales, x.dtype), bias)

    @staticmethod
    def backward(ctx, grad):
        codes, scales = ctx.saved_tensors
        return grad.matmul(unpack(codes, scales, grad.dtype)), None, None, None


class FrozenLinear(nn.Module):
    def __init__(self, original):
        super().__init__()
        if original.weight.requires_grad or original.bias is not None and original.bias.requires_grad:
            raise ValueError("Only frozen projections can be packed")
        self.in_features = original.in_features
        self.out_features = original.out_features
        weight = original.weight.detach()
        scales = weight.abs().amax(1).float() / 127
        scales.masked_fill_(scales == 0, 1.)
        codes = torch.empty_like(weight, dtype=torch.int8)
        # Bound conversion workspace on very wide feedforward projections.
        for start in range(0, len(weight), 256):
            part = slice(start, start+256)
            codes[part] = (weight[part].float() / scales[part, None]).round().clamp(-127, 127)
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", original.bias.detach() if original.bias is not None else None)

    def forward(self, x):
        return FrozenLinearFunction.apply(x, self.codes, self.scales, self.bias)


def load_model(device, adapter, packed):
    from radial.vision_chat import VisionChat
    if not packed:
        return VisionChat(device, adapter)
    chat = VisionChat("cpu", adapter)
    layers = chat.model.model.language_model.layers
    projections = [(name, m) for name, m in layers.named_modules()
                   if isinstance(m, nn.Linear) and not m.weight.requires_grad]
    if len(projections) != 7 * len(layers):
        raise ValueError("Expected four attention and three MLP base matrices per block")
    for name, module in projections:
        parent_name, attr = name.rsplit(".", 1)
        setattr(layers.get_submodule(parent_name), attr, FrozenLinear(module))
    del projections
    chat.device = torch.device(device)
    chat.tiles = chat.tiles.to(device)
    chat.model.to(device)
    # Both references share the same physical spelling codes in the original decoder.
    chat.model.lm_head.shape_codes = chat.model.get_input_embeddings().codes
    return chat


def resident_bytes(chat):
    storages = {}
    for tensor in (*chat.model.parameters(), *chat.model.buffers(), chat.tiles):
        s = tensor.untyped_storage()
        storages[(str(tensor.device), s.data_ptr())] = s.nbytes()
    return sum(storages.values())
