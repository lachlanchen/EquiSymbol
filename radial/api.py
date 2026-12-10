"""Single-worker completion service. Each process loads its model at startup."""
from contextlib import asynccontextmanager
import os
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .runtime import DEFAULT, LIMIT, MAX_PROMPT_BYTES, Reader


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(1)
    app.state.reader = Reader(os.getenv("RADIAL_MODEL",DEFAULT),os.getenv("RADIAL_DEVICE","cpu"))
    app.state.lock = Lock()
    yield


app = FastAPI(title="Radial Spaces Learning",lifespan=lifespan)


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(max_length=MAX_PROMPT_BYTES)
    max_new_tokens: int = Field(default=32,ge=1,le=LIMIT)
    seed: int | None = Field(default=None,ge=0,lt=2**63)


@app.get("/healthz")
def health():
    reader = app.state.reader
    return {"ready":True,"weights_sha256":reader.release,"device":str(reader.device)}


@app.post("/v1/completions")
def complete(request: Request):
    if not app.state.lock.acquire(blocking=False):
        raise HTTPException(429,"Worker busy",headers={"Retry-After":"1"})
    try:
        return app.state.reader.complete(request.prompt,request.max_new_tokens,request.seed)
    except ValueError as error:
        raise HTTPException(422,str(error)) from error
    finally:
        app.state.lock.release()


class SuggestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(max_length=MAX_PROMPT_BYTES)
    k: int = Field(default=5,ge=1,le=32)


@app.post("/v1/next-token")
def next_token(request: SuggestRequest):
    if not app.state.lock.acquire(blocking=False):
        raise HTTPException(429,"Worker busy",headers={"Retry-After":"1"})
    try:
        return {"suggestions":app.state.reader.suggestions(request.prompt,request.k)}
    except ValueError as error:
        raise HTTPException(422,str(error)) from error
    finally:
        app.state.lock.release()
