"""Socket-activated, local passage QA with an idle CPU worker."""
import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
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

    @app.post("/v1/passage-answer")
    def answer(request:Question):
        nonlocal reader,last
        if not work.acquire(blocking=False):raise HTTPException(429,"Reader busy",headers={"Retry-After":"1"})
        try:
            if reader is None:
                if checksum(CHECKPOINT/"model.safetensors")!=WEIGHTS:raise RuntimeError("Base weights digest mismatch")
                new=Reader()
                new.restore(release)
                reader=new
            return reader.answer(request.passage,request.question)|{"fit_sha256":checksum(release/"fit.json")}
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        finally:
            last=time.monotonic()
            work.release()

    listen_fds=int(os.environ.get("LISTEN_FDS","0"))
    cfg=uvicorn.Config(app,fd=3 if listen_fds else None,host="127.0.0.1",port=8179,access_log=False)
    server=uvicorn.Server(cfg)
    server.run()


if __name__=="__main__":run()
