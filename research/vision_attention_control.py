"""Matched attention-only update, serialized behind the two registered training deliveries."""
import fcntl
import gc
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from radial.vision_chat import VisionChat
from research.chat_assets import checksum
from research.train_vision_chat import PUBLIC, correctness, evaluate, load_image, records
from research.vision_data import WORK, atom
from research.vision_energy import cumulative, snapshot
from research.vision_owner import PROJECT_LOCK
from research.vision_printed_language import evaluate_pictures


class AttentionControl(VisionChat):
    def __init__(self, device):
        super().__init__(device)
        # Preserve exactly the original attention initialization. Release both shape
        # branches before measuring training, including the optical vocabulary.
        self.model.model.language_model.embed_tokens = self.model.get_input_embeddings().original
        self.model.lm_head = self.model.lm_head.original
        self.model.lm_head.frames = []
        del self.tiles
        self.last_pixel_loss = float("nan")
        self.last_raster_counts = (0, 0, 0)
        if sum(p.numel() for p in self.trainable().values()) != 458752:
            raise RuntimeError("Unexpected conventional adapter architecture")

    def loss(self, prompt, image, answer):
        inputs = self.inputs(prompt, image)
        ids = inputs["input_ids"]
        if ids.shape[-1] > 1536:
            return None
        tokenizer = self.processor.tokenizer
        words = (tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id])[:384]
        target = torch.tensor([words], device=self.device)
        inputs["input_ids"] = torch.cat([ids, target[:, :-1]], dim=1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        logits = self.model(**inputs, use_cache=False, logits_to_keep=target.shape[1]).logits
        return torch.nn.functional.cross_entropy(logits[0].float(), target[0]), len(words)


def run():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one CUDA device")
    training_path = WORK / "train.jsonl"
    split = json.loads((PUBLIC / "data.json").read_text())
    training_hash = checksum(training_path)
    if training_hash != split["train"]["sha256"] or checksum(WORK / "test.jsonl") != split["test"]["sha256"]:
        raise ValueError("Registered data changed")
    deliveries = [training_hash] + [checksum(path) for path in (WORK / "queue").glob("*.jsonl")]
    if any(not (PUBLIC / "rounds" / key / "result.json").exists() for key in deliveries):
        raise ValueError("Prior deliveries are still active")
    event = PUBLIC / "attention-control"
    work = WORK / "attention-control"
    event.mkdir(parents=True, exist_ok=True)
    work.mkdir(exist_ok=True)
    if (event / "result.json").exists():
        return
    protocol = Path("research/vision-attention-control.md")
    bindings = dict(protocol=checksum(protocol), training=training_hash, test=split["test"]["sha256"],
                    assets=checksum(PUBLIC/"assets.json"), code=checksum(Path(__file__)),
                    model_code=checksum(Path("radial/vision_chat.py")), primary_fit=checksum(PUBLIC/"rounds"/training_hash/"result.json"))
    torch.manual_seed(20261211)
    torch.set_num_threads(2)
    chat = AttentionControl("cuda")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    params = chat.trainable()
    optimizer = torch.optim.AdamW(params.values(), lr=4e-5, weight_decay=.01)
    rows = records(training_path)
    checkpoint = work / "state.pt"
    pos = steps = targets = skipped = 0
    seconds = previous_mj = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["bindings"] != bindings:
            raise ValueError("Conventional comparison checkpoint inputs changed")
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(state["weights"][k])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        pos, steps, targets, skipped, seconds, previous_mj = (
            state[k] for k in ("pos","steps","targets","skipped","seconds","board_mj"))
    start = time.monotonic()
    meter = snapshot()
    while pos < len(rows):
        batch = rows[pos:pos+4]
        optimizer.zero_grad(set_to_none=True)
        count = 0
        for row in batch:
            result = chat.loss(row["prompt"], load_image(row), row["answer"])
            if result is None:
                skipped += 1
                continue
            loss, tokens = result
            loss.backward()
            targets += tokens
            count += 1
        if count:
            for p in params.values():
                if p.grad is not None:
                    p.grad.div_(count)
            torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
            optimizer.param_groups[0]["lr"] = 4e-5 * min((steps+1)/32, 1.)
            optimizer.step()
            steps += 1
        pos += len(batch)
        if steps % 100 == 0 or pos == len(rows):
            progress = dict(pos=pos, steps=steps, targets=targets, skipped=skipped,
                            seconds=seconds+time.monotonic()-start, board_mj=cumulative(previous_mj,meter))
            temp = checkpoint.with_suffix(".tmp")
            torch.save(dict(**progress, bindings=bindings, optimizer=optimizer.state_dict(),
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                            weights={k:p.detach().cpu() for k,p in params.items()}), temp)
            temp.replace(checkpoint)
            atom(work/"progress.json", progress)
            print(json.dumps(progress), flush=True)
    trained = work / "attention.safetensors"
    save_file({k:p.detach().cpu().contiguous() for k,p in params.items()}, str(trained))
    # End energy/time window before the held evaluation. Retain training peak.
    duration = seconds + time.monotonic() - start
    mj = cumulative(previous_mj, meter)
    peak = torch.cuda.max_memory_allocated()
    held = records(WORK / "test.jsonl")
    evaluation = evaluate(chat,held,True)
    for row in evaluation["rows"]:
        row.pop("pixel_bce"); row.pop("raster_counts")
    for domain in evaluation["domains"].values():
        domain.pop("next_shape_iou"); domain.pop("visible_tokens")
    atom(event / "test.json", evaluation)
    evaluate_pictures(chat,held,event/"printed.json",correctness)
    primary = json.loads((PUBLIC/"rounds"/training_hash/"result.json").read_text())
    if (primary["rows"],primary["steps"],primary["targets"],primary["skipped"]) != (pos,steps,targets,skipped):
        raise ValueError("Unmatched training exposure")
    atom(event / "result.json", dict(bindings=bindings,rows=pos,steps=steps,skipped=skipped,targets=targets,
         trainable_parameters=sum(p.numel() for p in params.values()),parameters=sum(p.numel() for p in chat.model.parameters()),
         gpu=torch.cuda.get_device_name(),training_seconds=duration,peak_allocated=peak,training_board_kwh=mj/3.6e9 if mj is not None else None,
         files={name:checksum(event/name) for name in ("test.json","printed.json")},weights=checksum(trained)))


if __name__=="__main__":
    with PROJECT_LOCK.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
