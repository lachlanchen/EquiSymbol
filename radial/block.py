"""Causal block from the Radial-ILM v3 research release."""
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(self,d,heads):
        super().__init__(); self.ln=nn.LayerNorm(d); self.qkv=nn.Linear(d,3*d); self.proj=nn.Linear(d,d); self.ln2=nn.LayerNorm(d); self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d)); self.heads=heads
    def forward(self,x):
        b,t,d=x.shape; q,k,v=self.qkv(self.ln(x)).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0); x=x+self.proj(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,d)); return x+self.ff(self.ln2(x))
