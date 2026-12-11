"""Socket-activated local chat with the currently accepted multimodal checkpoint."""
import asyncio
import base64
import binascii
import hashlib
import io
import os
import json
import subprocess
import sys
from contextlib import ExitStack, asynccontextmanager, contextmanager
from pathlib import Path
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Literal
from PIL import Image, ImageOps, UnidentifiedImageError
import uvicorn


class CheckpointUnavailable(RuntimeError):
    """The selected, published weights cannot be authenticated."""


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=12000)
    image: str | None = Field(default=None,max_length=8_400_000)


class ChatRequest(BaseModel):
    messages: list[Turn] = Field(min_length=1,max_length=31)
    max_tokens: int = Field(default=160, ge=1, le=512)
    symbol_probabilities: bool = False
    reader: Literal["native", "general", "bilingual_entry", "formation_entry", "training_preview", "latest_preview", "published_long_vision", "human_dialogue_preview", "visual_residual_preview", "adaptive_bridge"] = "native"


def materialize(turns):
    messages, images = [], []
    for i,r in enumerate(turns):
        if r.role != ("user" if i%2==0 else "assistant") or (r.role=="assistant" and r.image):
            raise ValueError("Alternate user and assistant turns; attach images to user turns.")
        content=[]
        if r.image:
            if len(images)>=4:
                raise ValueError("This conversation already contains four images.")
            data=base64.b64decode(r.image,validate=True)
            with Image.open(io.BytesIO(data)) as im:
                if im.width*im.height>16_000_000:
                    raise ValueError("The image exceeds 16 megapixels.")
                images.append(ImageOps.exif_transpose(im).convert("RGB"))
            content.append({"type":"image"})
        if not r.text.strip() and not r.image:
            raise ValueError("Type a message or attach an image.")
        content.append({"type":"text","text":r.text})
        messages.append({"role":r.role,"content":content})
    if messages[-1]["role"]!="user":
        raise ValueError("The final turn must be a user turn.")
    return messages,images


def generate_reply(chat, turns, images, request, weight, device):
    from radial.vision_symbol_trace import align, record_decisions
    with record_decisions(chat.model.lm_head, request.symbol_probabilities) as trace:
        output = chat.generate(turns, images, request.max_tokens, pixels=weight is not None)
    if request.symbol_probabilities:
        output["symbol_probabilities"] = align(trace, output["ids"])
    effective = output.get("evidence", {}).get("adapter", weight)
    if request.reader == "adaptive_bridge":
        output["conditioning"] = "adaptive_visual_strength" if images else "stock_text"
        output["strength_model_sha256"] = chat.strength_digest
        if hasattr(chat, "choice_digest"):
            output["choice_sha256"] = chat.choice_digest
            if output["reading_mode"] == "character_formation":
                output["conditioning"] = "character_formation"
                effective = chat.specialist_digest
    if request.reader == "visual_residual_preview":
        output["conditioning"] = "image_residual" if images else "stock_text"
    return dict(**output, base="Qwen3-VL-2B-Instruct", adapter_sha256=effective, device=device)


def character_weights(release, parent_assets):
    promotion = Path("evidence/character-reader-practice/promotion.json")
    if not promotion.is_file():
        return "natural-formation.safetensors", parent_assets["specialist"]
    receipt = json.loads(promotion.read_bytes())
    scored = promotion.with_name("result.json").read_bytes()
    audit = json.loads(promotion.with_name("audit.json").read_bytes())
    if (receipt["previous"] != hashlib.sha256(release.read_bytes()).hexdigest()
        or receipt["result"] != hashlib.sha256(scored).hexdigest() or receipt["result"] != audit["result"]):
        raise ValueError("Character training result differs from the approved release")
    decision = json.loads(scored)
    assets = decision["assets"]
    if decision["qualified"] is not True or assets != dict(parent_assets, specialist=receipt["weights"]):
        raise ValueError("Character training result does not qualify")
    return "paired-character.safetensors", assets["specialist"]


@contextmanager
def selected_adapter(request):
    from radial.vision_chat import PROMOTED
    from radial.vision_device import adapter_snapshot
    from radial.vision_evidence_serving import configuration
    if request.reader == "adaptive_bridge":
        root = Path("evidence/learned-visual-strength-v1")
        try:
            qualified = json.loads((root/"result.json").read_bytes())["qualified"]
            freeze = json.loads((root/"held-freeze.json").read_bytes())
        except (ValueError, OSError, KeyError, TypeError) as err:
            raise CheckpointUnavailable("Visual strength results could not be loaded.") from err
        with adapter_snapshot(PROMOTED.parent/"controls/vision-bridge.safetensors") as (weight, source), \
             adapter_snapshot(PROMOTED.parent/"controls/learned-visual-strength.json") as (gate, gate_source):
            if qualified is not True or not source or not gate_source or weight != freeze.get("bridge") or gate != freeze.get("gate"):
                raise CheckpointUnavailable("Visual model files could not be authenticated.")
            release = Path("evidence/character-chat-v2/result.json")
            if release.is_file():
                with ExitStack() as handles:
                    try:
                        result = json.loads(release.read_bytes())
                        passed = result["qualified"]
                        if type(passed) is not bool:
                            raise ValueError("Invalid release decision")
                        if passed:
                            pins = result["assets"]
                            if pins["bridge"] != weight or pins["strength"] != gate:
                                raise ValueError("Parent document weights differ")
                            controls = PROMOTED.parent/"controls"
                            filename, expected = character_weights(release, pins)
                            special, spec_path = handles.enter_context(adapter_snapshot(controls/filename))
                            choice, choice_path = handles.enter_context(adapter_snapshot(controls/"word-aware-character-request.json"))
                            if not spec_path or not choice_path or special != expected or choice != pins["choice"]:
                                raise ValueError("Character reader weights differ")
                    except (ValueError, KeyError, TypeError, OSError) as err:
                        raise CheckpointUnavailable("Character model files could not be authenticated.") from err
                    if passed:
                        sources = (source, gate_source, spec_path, choice_path)
                        yield weight, sources, "/".join(("character-document-v2", gate, special, choice))
                        return
            yield weight, (source, gate_source), "adaptive-v1/" + gate
        return
    if request.reader in {"human_dialogue_preview","visual_residual_preview"}:
        visual = request.reader == "visual_residual_preview"
        receipt_path = Path("evidence/table-reasoning-v1/fit.json") if visual else Path("evidence/dialogue-stage-v1/training.json")
        filename = "pictured-table.safetensors" if visual else "human-dialogue.safetensors"
        try:
            expected = json.loads(receipt_path.read_bytes())["checkpoint"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise CheckpointUnavailable("The selected checkpoint receipt is unavailable.") from exc
        with adapter_snapshot(PROMOTED.parent / "controls" / filename) as (weight, source):
            if not source or weight != expected:
                raise CheckpointUnavailable("The selected checkpoint weights could not be verified.")
            yield weight, source, "visual-residual-v1" if visual else "long-vision-v1"
        return
    if request.reader == "published_long_vision":
        published = json.loads(Path("evidence/multimodal/long-vision/checkpoint.json").read_bytes())
        with adapter_snapshot(PROMOTED.parent / "controls/long-vision-3000.safetensors") as (weight, source):
            if weight != published["weights"] or not source:
                raise ValueError("Published checkpoint is unavailable.")
            yield weight, source, "long-vision-v1"
        return
    if request.reader in {"training_preview", "latest_preview"}:
        from research.long_vision_data import RUN
        marker = RUN / ("best.json" if request.reader == "training_preview" else "latest.json")
        if not marker.is_file():
            raise ValueError("No saved training checkpoint is available yet.")
        record = json.loads(marker.read_bytes())
        directory = RUN / f"step-{int(record['step']):08d}"
        expected = json.loads((directory / "state.json").read_bytes())["weights"]
        with adapter_snapshot(directory / "model.safetensors") as (weight, source):
            if weight != expected or not source:
                raise ValueError("Training checkpoint changed during restore. Retry the request.")
            yield weight, source, "long-vision-v1"
        return
    if request.reader == "general":
        with adapter_snapshot(PROMOTED) as (weight, source):
            yield weight, source, configuration(weight)
        return
    if not any(turn.image for turn in request.messages):
        raise ValueError("The entry reader requires a pictured source.")
    from research.chat_assets import checksum
    root = Path("evidence/multimodal/historical-glyph")
    if request.reader == "formation_entry":
        files = root / "formation-views"
        decision = json.loads((files / "results.json").read_bytes())
        fit = json.loads((files / "fit.json").read_bytes())
        approved = decision["specialist_qualified"] and decision["weights"] == fit["weights"]
        asset = "formation-views.safetensors"
        natural = root / "natural-formation"
        if (natural / "results.json").is_file():
            transfer = json.loads((natural / "results.json").read_bytes())
            if approved and transfer["replace"]:
                approved = transfer["fit"] == checksum(natural / "fit.json")
                decision = transfer
                asset = "natural-formation.safetensors"
    else:
        files = root / "bilingual"
        decision = json.loads((files / "result.json").read_bytes())
        approved = decision["accepted"] and decision["fit_sha256"] == checksum(files / "fit.json")
        asset = "historical-bilingual.safetensors"
    with adapter_snapshot(PROMOTED.parent / "controls" / asset) as (weight, source):
        if not approved or weight is None or weight != decision["weights"]:
            raise ValueError("The qualified entry reader is unavailable.")
        yield weight, source, None


def restore_reader(device, source, bundle):
    if isinstance(bundle, str) and bundle.startswith("character-document-v2/"):
        from radial.character_chat import CharacterDocumentChat
        chat = CharacterDocumentChat(device, *source)
        _, chat.strength_digest, chat.specialist_digest, chat.choice_digest = bundle.split("/")
        return chat
    if isinstance(bundle, str) and bundle.startswith("adaptive-v1/"):
        from radial.visual_strength import AdaptiveBridgeChat
        bridge, gate = source
        chat = AdaptiveBridgeChat(device, checkpoint=bridge, gate_path=gate)
        chat.strength_digest = bundle.split("/",1)[1]
        return chat
    if bundle == "visual-residual-v1":
        from radial.visual_residual import VisualResidualChat
        return VisualResidualChat(device, Path("models/vision-chat/controls/natural-formation.safetensors"), source)
    if bundle == "long-vision-v1":
        from radial.long_vision import LongVisionChat
        return LongVisionChat(device, Path("models/vision-chat/controls/natural-formation.safetensors"), source)
    from radial.vision_evidence_serving import restore
    return restore(device, source, bundle)


def gpu_worker():
    import torch
    request = ChatRequest.model_validate_json(sys.stdin.buffer.read())
    turns, images = materialize(request.messages)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("A chat worker needs exactly one leased GPU")
    torch.set_num_threads(2)
    try:
        with selected_adapter(request) as (weight, source, bundle):
            result = generate_reply(restore_reader("cuda", source, bundle), turns, images, request, weight, "cuda")
    except CheckpointUnavailable as exc:
        print(json.dumps({"detail": str(exc)}))
        sys.exit(77)
    except torch.cuda.OutOfMemoryError:
        sys.exit(75)
    except ValueError as exc:
        print(json.dumps({"detail": str(exc)}))
        sys.exit(76)
    print(json.dumps(result, ensure_ascii=False))


def run():
    lock=threading.Lock()
    last=time.monotonic()
    cached=None
    receipt=Path("evidence/multimodal/assets.json")

    @asynccontextmanager
    async def lifespan(app):
        async def retire():
            while True:
                await asyncio.sleep(10)
                if not lock.locked() and time.monotonic()-last>120:
                    server.should_exit=True
                    return
        if os.getenv("LISTEN_FDS") != "1":
            yield
            return
        task=asyncio.create_task(retire())
        try:
            yield
        finally:
            task.cancel()

    app=FastAPI(title="EquiSymbol Vision Chat",lifespan=lifespan)
    from fastapi.staticfiles import StaticFiles
    desk = Path(__file__).resolve().parents[1] / "docs/glyphs"
    if desk.is_dir():
        app.mount("/glyphs", StaticFiles(directory=desk, html=True), name="glyphs")

    @app.get("/")
    def home(model: str | None = None):
        file = "native_chat.html" if model in (None,"native") else "vision_chat.html"
        return FileResponse(Path(__file__).with_name(file))

    @app.get("/v1/native-training")
    def native_training():
        from radial.vision_progress import read_receipt, study_process
        from research.vision_paths import gpu_lock
        native = Path(".local/native-glyph-v1")
        owner = read_receipt(native/"owner.json")
        progress = read_receipt(native/"progress.json")
        modules = {study_process(gpu_lock().with_name(f"ilm_gpu{i}.lock")) for i in (0, 1)}
        exit_record = read_receipt(native/"exit.json")
        stage = "Pretraining"
        active = "research.train_native_glyph" in modules
        step = progress.get("step", 0)
        targets = progress.get("targets", 0)
        if exit_record.get("complete"):
            step, targets = exit_record["step"], exit_record["targets"]
            continuation = read_receipt(native/"dialogue/progress.json")
            step += continuation.get("step", 0)
            targets += continuation.get("targets", 0)
            active = "research.train_native_dialogue" in modules
            stage = "Dialogue training" if active or continuation else "Pretraining complete"
            if read_receipt(native/"dialogue/decision.json"):
                stage = "Evaluating checkpoints"
            if read_receipt(native/"dialogue/preferred.json"):
                stage = "Training complete"
                reader = native/"source-copy"
                extra = read_receipt(reader/"progress.json")
                learning = "research.train_native_copy" in modules
                if extra or learning:
                    step += extra.get("step",0)
                    targets += extra.get("targets",0)
                    active = learning
                    stage = "Reading training" if learning else "Evaluating reading"
                if read_receipt(reader/"selection.json"):
                    stage = "Training complete"
        parallel = native/"parallel"
        if read_receipt(parallel/"owner.json"):
            extra=read_receipt(parallel/"progress.json")
            step+=extra.get("step",0)
            targets+=extra.get("targets",0)
            active="research.train_native_parallel" in modules
            stage="Bilingual training" if active else "Evaluating bilingual model"
        if "research.train_native_grounded" in modules:
            grounded = read_receipt(native/"grounded/progress.json")
            parent = read_receipt(native/"balanced/terminal/release.json")
            goal = read_receipt(native/"grounded/owner.json")
            if parent and goal:
                return dict(active=True, stage="Grounded reading training",
                            step=parent["step"]+grounded.get("step", 0),
                            targets=parent["targets"]+grounded.get("targets", 0),
                            parameters=owner.get("parameters"), max_steps=parent["step"]+goal["steps"])
        # Show the deployed model's lineage once training closes. The earlier
        # source-copy trial used a separate branch of the same base model.
        if not active and (not owner or read_receipt(parallel/"selection.json")):
            from radial.native_glyph import ASSETS
            released = read_receipt(ASSETS / "release.json")
            if released:
                step = released["step"]
                targets = released["targets"]
                return dict(active=False, stage="Released checkpoint", step=step, targets=targets,
                            parameters=(owner.get("parameters") or read_receipt(Path(
                                "evidence/native-glyph-v1/terminal/training.json")).get("parameters")),
                            max_steps=step)
        return dict(active=active, stage=stage, step=step, targets=targets,
                    parameters=owner.get("parameters"), max_steps=owner.get("max_steps"))

    @app.get("/v1/training")
    def training_progress():
        from radial.vision_progress import snapshot
        return snapshot()

    @app.get("/healthz")
    def health():
        return {"assets_verified":receipt.is_file(),"device":"idle-gpu-or-cpu" if os.getenv("EQUISYMBOL_CHAT_GPU_INDEX") else "cpu","loaded":cached is not None}

    @app.post("/v1/chat")
    def chat(request: ChatRequest):
        nonlocal cached,last
        if request.reader != "native" and not receipt.is_file():
            raise HTTPException(503,"The original weights and data are still downloading.")
        if not lock.acquire(blocking=False):
            raise HTTPException(429,"Another reply is being generated.")
        try:
            from radial.vision_device import idle_gpu
            turns, images = materialize(request.messages)
            if request.reader == "native":
                if len(images)>1:
                    raise ValueError("Attach one image per native conversation")
                from radial.native_chat import generate
                cached = None
                try:
                    return generate([(t.role,t.text) for t in request.messages], images[0] if images else None, min(request.max_tokens,256))
                except FileNotFoundError as err:
                    raise CheckpointUnavailable("The native checkpoint is unavailable.") from err
            with idle_gpu() as uuid:
                if uuid:
                    # A short-lived process releases the CUDA context and all device memory
                    # before the shared lock can be obtained by the continual trainer.
                    cached = None
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
                    proc = subprocess.run([sys.executable, "-m", "radial.vision_service", "--gpu-worker"],
                                          input=request.model_dump_json(), capture_output=True, text=True, env=env)
                    if proc.returncode == 0:
                        return json.loads(proc.stdout)
                    if proc.returncode == 77:
                        raise CheckpointUnavailable(json.loads(proc.stdout)["detail"])
                    if proc.returncode == 76:
                        raise ValueError(json.loads(proc.stdout)["detail"])
                    if proc.returncode != 75:
                        print(proc.stderr[-2000:], file=sys.stderr, flush=True)
                        raise HTTPException(503, "The leased GPU could not complete this request.")
            import torch
            torch.set_num_threads(4)
            with selected_adapter(request) as (weight, source, bundle):
                key = (weight, bundle)
                if cached is None or cached[0] != key:
                    cached = None
                    cached = (key, restore_reader("cpu", source, bundle))
            return generate_reply(cached[1], turns, images, request, weight, "cpu")
        except CheckpointUnavailable as exc:
            raise HTTPException(503,str(exc)) from exc
        except (ValueError,UnidentifiedImageError,binascii.Error) as exc:
            raise HTTPException(422,str(exc)) from exc
        finally:
            last=time.monotonic()
            lock.release()
    fd=3 if int(os.getenv("LISTEN_FDS","0"))==1 else None
    server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=8182,fd=fd,log_level="warning"))
    server.run()

if __name__=="__main__":
    if sys.argv[1:] == ["--gpu-worker"]:
        gpu_worker()
    else:
        run()
