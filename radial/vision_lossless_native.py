"""Keep the native linear autograd graph while storing its saved matrix in packed form."""
import torch
from torch import nn
from torch.nn import functional as F

from radial.vision_lossless import ExactLinear, decode, load_exact


class NativeExactLinear(nn.Module):
    def __init__(self, packed):
        super().__init__()
        self.packed = packed

    def unpack_weight(self):
        layer = self.packed
        return decode(layer.buffers_for_weight(), (layer.out_features, layer.in_features))

    def forward(self, x):
        weight = self.unpack_weight()
        if not torch.is_grad_enabled() or not x.requires_grad:
            return F.linear(x, weight, self.packed.bias)
        address = weight.untyped_storage().data_ptr()

        def pack(saved):
            if saved.untyped_storage().data_ptr() != address:
                return saved.detach()
            return (saved.shape, saved.stride(), saved.storage_offset())

        def unpack(record):
            if isinstance(record, torch.Tensor):
                return record
            shape, stride, offset = record
            return self.unpack_weight().as_strided(shape, stride, offset)

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            return F.linear(x, weight, self.packed.bias)


def load_native(device, adapter, verify=False):
    chat = load_exact(device, adapter, verify)
    layers = chat.model.model.language_model.layers
    for name, module in list(layers.named_modules()):
        if isinstance(module, ExactLinear):
            parent, leaf = name.rsplit(".", 1)
            setattr(layers.get_submodule(parent), leaf, NativeExactLinear(module))
    return chat
