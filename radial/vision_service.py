"""Socket-activated local chat with the currently accepted multimodal checkpoint."""
import asyncio
import base64
import binascii
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Literal
from PIL import Image, ImageOps, UnidentifiedImageError
import uvicorn


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=12000)
    image: str | None = Field(default=None,max_length=8_400_000)


class ChatRequest(BaseModel):
    messages: list[Turn] = Field(min_length=1,max_length=31)
    max_tokens: int = Field(default=160, ge=1, le=512)
    symbol_probabilities: bool = False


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
        task=asyncio.create_task(retire())
        yield
        task.cancel()

    app=FastAPI(title="EquiSymbol Vision Chat",lifespan=lifespan)
    @app.get("/")
    def home():
        return FileResponse(Path(__file__).with_name("vision_chat.html"))

    @app.get("/v1/training")
    def training_progress():
        from radial.vision_progress import snapshot
        return snapshot()

    @app.get("/healthz")
    def health():
        return {"assets_verified":receipt.is_file(),"device":"cpu","loaded":cached is not None}

    @app.post("/v1/chat")
    def chat(request: ChatRequest):
        nonlocal cached,last
        if not receipt.is_file():
            raise HTTPException(503,"The original weights and data are still downloading.")
        if not lock.acquire(blocking=False):
            raise HTTPException(429,"Another reply is being generated.")
        try:
            from radial.vision_chat import VisionChat,PROMOTED
            from research.chat_assets import checksum
            import torch
            torch.set_num_threads(4)
            turns,images=materialize(request.messages)
            weight=checksum(PROMOTED) if PROMOTED.is_file() else None
            if cached is None or cached[0]!=weight:
                cached=None
                cached=(weight,VisionChat("cpu",PROMOTED if weight else None))
            from radial.vision_symbol_trace import align, record_decisions
            with record_decisions(cached[1].model.lm_head,request.symbol_probabilities) as trace:
                output=cached[1].generate(turns,images,request.max_tokens,pixels=weight is not None)
            if request.symbol_probabilities:
                output["symbol_probabilities"]=align(trace,output["ids"])
            return dict(**output,base="Qwen3-VL-2B-Instruct",adapter_sha256=weight,device="cpu")
        except (ValueError,UnidentifiedImageError,binascii.Error) as exc:
            raise HTTPException(422,str(exc)) from exc
        finally:
            last=time.monotonic()
            lock.release()
    fd=3 if int(os.getenv("LISTEN_FDS","0"))==1 else None
    server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=8182,fd=fd,log_level="warning"))
    server.run()

if __name__=="__main__":
    run()
