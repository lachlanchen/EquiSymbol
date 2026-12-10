"""Socket-activated, local passage QA with an idle CPU worker."""
import asyncio
from contextlib import asynccontextmanager
import os
import threading
import time

from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,ConfigDict,Field
import torch
import uvicorn

from .reading import Reader,RELEASE
from research.chat_assets import CHECKPOINT,checksum,WEIGHTS


class Question(BaseModel):
    model_config=ConfigDict(extra="forbid")
    passage:str=Field(min_length=1,max_length=8192)
    question:str=Field(min_length=1,max_length=1024)


def run():
    torch.set_num_threads(2)
    work=threading.Lock()
    reader=None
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

    span_head=None
    def infer(request, mode="free"):
        nonlocal reader,last,span_head
        if not work.acquire(blocking=False):raise HTTPException(429,"Reader busy",headers={"Retry-After":"1"})
        try:
            if reader is None:
                if checksum(CHECKPOINT/"model.safetensors")!=WEIGHTS:raise RuntimeError("Base weights digest mismatch")
                new=Reader()
                new.restore(release)
                reader=new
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
