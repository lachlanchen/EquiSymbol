"""Socket-activated, local passage QA with an idle CPU worker."""
import asyncio
from contextlib import asynccontextmanager
import os
import threading
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,ConfigDict,Field
import torch
import uvicorn

from .reading import Reader,RELEASE
from research.chat_assets import CHECKPOINT,checksum,WEIGHTS


class Question(BaseModel):
    model_config=ConfigDict(extra="forbid")
    passage:str=Field(min_length=1,max_length=8192)
    question:str=Field(min_length=1,max_length=1024)


class Turn(BaseModel):
    role: Literal["user","assistant"]
    content: str=Field(min_length=1,max_length=8192)


class Conversation(BaseModel):
    backend: Literal["qwen","factored","compact-general"]="qwen"
    messages: list[Turn]=Field(min_length=1,max_length=15)
    max_tokens: int=Field(default=160,ge=1,le=256)


def run():
    torch.set_num_threads(2)
    work=threading.Lock()
    reader=None
    factored=None
    general=None
    release=RELEASE
    last=time.monotonic()

    async def retire():
        while True:
            await asyncio.sleep(5)
            if not work.locked() and time.monotonic()-last>90:
                server.should_exit=True
                return

    @asynccontextmanager
    async def lifespan(app):
        task=asyncio.create_task(retire())
        yield
        task.cancel()

    app=FastAPI(title="Radial passage reader",lifespan=lifespan)
    @app.get("/healthz")
    def health():
        return dict(ready=(release/"fit.json").is_file(),loaded=reader is not None,device="cpu")

    def restored_reader():
        nonlocal reader
        if reader is None:
            if checksum(CHECKPOINT/"model.safetensors")!=WEIGHTS:
                raise RuntimeError("Qwen weight digest mismatch")
            new=Reader()
            new.restore(release)
            reader=new
        return reader

    @app.get("/")
    def desk():
        return FileResponse(Path(__file__).parent/"chat_desk.html")

    @app.post("/v1/chat")
    def chat(request:Conversation):
        nonlocal last,factored,general
        roles=[m.role for m in request.messages]
        if roles[-1]!="user" or any(role!=("user" if i%2==0 else "assistant") for i,role in enumerate(roles)):
            raise HTTPException(422,"Alternate user and assistant turns, ending with the user.")
        if not work.acquire(blocking=False):
            raise HTTPException(429,"Reader busy",headers={"Retry-After":"1"})
        try:
            if request.backend=="compact-general":
                import json
                from .compact_general import CompactGeneral, RELEASE
                folder=RELEASE
                if not (folder/"release.json").is_file():
                    folder=Path(".local/compact-general/preview")
                if not (folder/"release.json").is_file():
                    raise HTTPException(503,"No trained dialogue checkpoint is available")
                manifest=json.loads((folder/"release.json").read_text())
                digest=manifest["files"]["model.safetensors"]
                if general is None or general[0]!=digest:
                    net,tok=CompactGeneral.load(folder)
                    general=(digest,net,tok)
                digest,net,tok=general
                result=net.chat(tok,[m.model_dump() for m in request.messages],request.max_tokens)
                return dict(**result,tokens=len(result["ids"]),route="compact-general",
                            backbone="MiniMind student with glyph input and learned group/slot readout",
                            weight_sha256=digest,step=manifest["step"],phase=manifest["phase"])
            if request.backend=="factored":
                from .factored_minimind import FactoredMiniMind, complete_messages as compact_reply
                folder=Path(__file__).resolve().parents[1]/"models/minimind-factored"
                if not (folder/"release.json").is_file():
                    raise HTTPException(503,"Compressed checkpoint unavailable")
                if factored is None:
                    import json
                    model,tokenizer=FactoredMiniMind.load(folder)
                    weight=json.loads((folder/"release.json").read_text())["files"]["model.safetensors"]
                    factored=(model,tokenizer,weight)
                model,tokenizer,weight=factored
                result=compact_reply(model,tokenizer,[m.model_dump() for m in request.messages],request.max_tokens)
                return dict(**result,backbone="MiniMind-3 / 6.14M",route="factored",weight_sha256=weight)
            from .chat import complete_messages
            result=complete_messages(restored_reader(),[m.model_dump() for m in request.messages],limit=request.max_tokens)
            return dict(text=result["text"],tokens=len(result["ids"]),stop=result["stop"],
                        backbone="Qwen3-0.6B",route="exact-group-conditional",weight_sha256=WEIGHTS)
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        finally:
            last=time.monotonic()
            work.release()

    span_head=None
    def infer(request, mode="free"):
        nonlocal reader,last,span_head
        if not work.acquire(blocking=False):raise HTTPException(429,"Reader busy",headers={"Retry-After":"1"})
        try:
            restored_reader()
            if mode == "bounded":
                from .bounded import answer as bounded_answer
                return bounded_answer(reader,request.passage,request.question) | {"fit_sha256": checksum(release/"fit.json")}
            if mode == "span":
                from .span import RELEASE as span_release, SpanHead, encode, feature_batch, batch_features, extract
                from safetensors.torch import load_file
                import json
                if span_head is None:
                    path=span_release/"radial.safetensors"
                    if checksum(path)!=json.loads((span_release/"fit.json").read_text())["files"][path.name]:
                        raise RuntimeError("Span checkpoint digest mismatch")
                    span_head=SpanHead(reader.width,"radial").eval()
                    span_head.load_state_dict(load_file(str(path)))
                ids,_,offsets=encode(reader.tokenizer,request.passage,request.question)
                if len(ids)>768:raise ValueError("Prompt exceeds 768 tokens")
                with torch.inference_mode():
                    vs=feature_batch(reader,[request.model_dump()])
                    law,*_=span_head(*batch_features(vs,[0]))
                    return dict(text=extract(request.passage,offsets,int(law.argmax())),fit_sha256=checksum(span_release/"fit.json"))
            return reader.answer(request.passage,request.question)|{"fit_sha256":checksum(release/"fit.json")}
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        finally:
            last=time.monotonic()
            work.release()

    @app.post("/v1/passage-answer")
    def answer(request:Question):
        return infer(request)

    @app.post("/v1/span-answer")
    def span_answer(request:Question):
        return infer(request, mode="span")

    @app.post("/v1/bounded-answer")
    def bounded(request:Question):
        return infer(request, mode="bounded")

    listen_fds=int(os.environ.get("LISTEN_FDS","0"))
    cfg=uvicorn.Config(app,fd=3 if listen_fds else None,host="127.0.0.1",port=8179,access_log=False)
    server=uvicorn.Server(cfg)
    server.run()


if __name__=="__main__":run()
