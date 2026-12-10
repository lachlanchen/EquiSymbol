from types import SimpleNamespace
import torch
import torch.nn.functional as F
from transformers import Qwen3VLConfig,Qwen3VLForConditionalGeneration
from radial.vision_batch import backward_group, Example, subgroups
from radial.vision_chat import PicturedReadout


def test_masking_and_optical_gradients_on_independent_images_and_text():
    config=Qwen3VLConfig(
        text_config=dict(vocab_size=128,hidden_size=32,intermediate_size=48,num_hidden_layers=2,
            num_attention_heads=2,num_key_value_heads=1,head_dim=16,
            rope_scaling={"rope_type":"default","mrope_section":[4,2,2]},tie_word_embeddings=False),
        vision_config=dict(depth=1,hidden_size=32,intermediate_size=48,num_heads=2,
            out_hidden_size=32,patch_size=2,temporal_patch_size=2,spatial_merge_size=2,
            num_position_embeddings=16,deepstack_visual_indexes=[]),
        vision_start_token_id=122,vision_end_token_id=123,image_token_id=124,video_token_id=125)
    torch.manual_seed(42)
    model=Qwen3VLForConditionalGeneration(config).eval()
    model.lm_head=PicturedReadout(model.lm_head,torch.randn(128,32))
    tiles=torch.randint(0,256,(128,16,32),dtype=torch.uint8)
    tiles[0]=0
    chat=SimpleNamespace(model=model,tiles=tiles,processor=SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0)))
    rows=[]
    for tokens,targets,image in [([22,122,124,123,18],[31,30,0],True),([9,0,17],[0],False),([2,122,124,123],[1,14],True)]:
        ids=torch.tensor([tokens])
        inputs={"input_ids":ids}
        if image:
            inputs.update(pixel_values=torch.randn(4,24),image_grid_thw=torch.tensor([[1,2,2]]))
        row=Example(inputs,torch.tensor(targets),torch.tensor(tokens+targets[:-1]),len(tokens)-1)
        rows.append(row)
    singles=sum(backward_group(chat,[r]) for r in rows)
    baseline={k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    actual=backward_group(chat,rows)
    assert abs(actual-singles)<2e-5
    for k,p in model.named_parameters():
        if k in baseline:
            torch.testing.assert_close(baseline[k],p.grad,rtol=3e-4,atol=2e-5)
    assert baseline["lm_head.motor.0.weight"].abs().sum()>0
    assert len(list(subgroups(rows)))==1
