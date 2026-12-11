"""Apply the trained residual only in conversations containing image tensors."""
from contextvars import ContextVar
from functools import wraps
from radial.long_vision import LongVisionChat

class VisualResidualChat(LongVisionChat):
    def __init__(self,device,parent,checkpoint):
        super().__init__(device,parent,checkpoint)
        # The scope persists while the HF cache consumes subsequent text tokens.
        visual=ContextVar("visual_residual",default=None)
        model=self.model
        original_generate=model.generate
        @wraps(original_generate)
        def generate(*args,**kwargs):
            token=visual.set(kwargs.get("pixel_values") is not None)
            try:return original_generate(*args,**kwargs)
            finally:visual.reset(token)
        model.generate=generate

        original_forward=model.forward
        @wraps(original_forward)
        def forward(*args,**kwargs):
            if visual.get() is not None:
                return original_forward(*args,**kwargs)
            token=visual.set(kwargs.get("pixel_values") is not None)
            try:return original_forward(*args,**kwargs)
            finally:visual.reset(token)
        model.forward=forward

        def conditional(native,base):
            @wraps(native)
            def call(x):
                return native(x) if visual.get() else base(x)
            return call

        for layer in model.model.language_model.layers:
            for m in (layer.self_attn.q_proj,layer.self_attn.v_proj,layer.self_attn.o_proj,layer.mlp.down_proj):
                if hasattr(m,"original"):
                    m.forward=conditional(m.forward,m.original.forward)
        emb=model.get_input_embeddings()
        emb.forward=conditional(emb.forward,emb.original.forward)
        head=model.lm_head

        def text_logits(x):
            if head.capture:
                head.last_ink=head.motor(x.float()).unflatten(-1,(16,32))
                frame=head.last_ink[0,-1].detach().sigmoid().mul(255).round().byte().cpu().numpy()
                head.frames.append(frame)
            return head.original(x)
        head.forward=conditional(head.forward,text_logits)
