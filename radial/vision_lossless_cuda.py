"""Decode an exponent palette into the BF16 buffer consumed directly by cuBLAS."""
import torch
import triton
import triton.language as tl


@triton.jit
def _unpack(signal, pairs, table, output, n:tl.constexpr, block:tl.constexpr):
    i = tl.program_id(0)*block+tl.arange(0,block)
    s = tl.load(signal+i,mask=i<n,other=0).to(tl.uint16)
    pair = tl.load(pairs+i//2,mask=i<n,other=0).to(tl.uint16)
    code = (pair >> ((i%2)*4)) & 15
    exp = tl.load(table+code).to(tl.uint16)
    value = ((s&128)<<8) | (exp<<7) | (s&127)
    tl.store(output+i,value.to(tl.int16,bitcast=True),mask=i<n)


def restore(payload, pairs, table, indices, outside):
    n = payload.numel()
    output = torch.empty(n,device=payload.device,dtype=torch.int16)
    _unpack[(triton.cdiv(n,512),)](payload,pairs,table,output,n,512)
    if indices.numel():
        output[indices] = outside
    return output.view(torch.bfloat16)
