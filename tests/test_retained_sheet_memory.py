import torch
import pytest
from test_retained_sheet_teacher import tiny
from equisymbol.visual_dialogue import (
    prompt,
    open_sheet,
    session,
    retained_sheet as page,
    site_estimator,
)


@torch.inference_mode()
def test_gather():
    net, root, target = tiny()
    complete = page.prepare(net, root, "full")
    all_kept = page.prepare(net, root, "grid")
    for l0, l1 in zip(complete.keys.layers, all_kept.keys.layers, strict=True):
        assert torch.equal(l0.keys, l1.keys)
        assert torch.equal(l0.values, l1.values)
    q = page.prepare(net, root, "grid", budget=5)
    assert q.n == len(root.ids) - 7
    full = session.input_step(net.model, target)
    first = root.ids.index(prompt.IMAGE_ID)
    idx, pos = page.reduced_prefix(full["position_ids"], first, 12, q.plan.keep)
    torch.testing.assert_close(pos[1:], full["position_ids"][1:, :, idx])
    assert pos[0, 0].tolist() == list(range(len(target.ids) - 7))
    step = q.continuation(net, target)
    assert torch.equal(step["position_ids"], pos[:, :, q.n :])
    assert step["attention_mask"].shape[1] == len(target.ids) - 7
    keep = torch.tensor(q.plan.keep)
    body = net.model
    (emb,), deep = body.get_image_features(full["pixel_values"], full["image_grid_thw"])
    ids = full["input_ids"][:, idx]
    vectors = body.get_input_embeddings()(ids)
    mask = ids == prompt.IMAGE_ID
    vectors[mask] = emb[keep]
    reference = body.language_model(
        inputs_embeds=vectors,
        position_ids=pos,
        visual_pos_masks=mask,
        deepstack_visual_embeds=[x[keep] for x in deep],
        use_cache=False,
    )
    for _ in range(2):
        part = body(**step, past_key_values=session._expand(q.keys, 1), use_cache=True)
        torch.testing.assert_close(
            part.last_hidden_state,
            reference.last_hidden_state[:, q.n :],
            rtol=5e-5,
            atol=5e-6,
        )
    assert q.keys.get_seq_length() == q.n
    assert (
        open_sheet.storage(q).bytes * all_kept.n
        == open_sheet.storage(all_kept).bytes * q.n
    )
    with pytest.raises(ValueError):
        q.continuation(
            net,
            prompt.Prompt(
                target.ids, (prompt.Plane(root.planes[0].values, root.planes[0].grid),)
            ),
        )
    with pytest.raises(ValueError):
        q.continuation(net, root)
    with pytest.raises(ValueError):
        page.prepare(net, target, "response")
    assert complete.n == all_kept.n


@torch.inference_mode()
def test_estimated_before_question():
    net, root, target = tiny()
    predictor = site_estimator.Estimator(64, 5).eval()
    with pytest.raises(ValueError):
        page.prepare(net, root, "response", budget=6)
    mem = page.prepare(net, root, "response", budget=6, estimator=predictor)
    assert mem.plan.choice.keep == mem.plan.keep
    assert len(mem.plan.keep) == 6
    step = mem.continuation(net, target)
    assert torch.equal(
        step["position_ids"][1:],
        session.input_step(net.model, target)["position_ids"][1:, :, len(root.ids) :],
    )
    p = prompt.Prompt(root.ids + root.ids + (6, 1), root.planes + root.planes)
    step = mem.continuation(net, p)
    assert step["pixel_values"].shape == root.planes[0].values.shape
    out = net.model(
        **step, past_key_values=session._expand(mem.keys, 1), use_cache=True
    )
    assert out.past_key_values.get_seq_length() == len(p.ids) - 6


def test_positions():
    x = torch.arange(4 * 20).view(4, 1, 20)
    indices, new = page.reduced_prefix(x, 4, 10, (3, 5))
    assert indices.tolist() == [0, 1, 2, 3, 7, 9, 14, 15, 16, 17, 18, 19]
    assert new[0, 0].tolist() == list(range(12))
    assert new[2, 0].tolist() == [40 + i for i in indices.tolist()]
    with pytest.raises(ValueError):
        page.reduced_prefix(x[:3], 2, 12, (1, 2))
