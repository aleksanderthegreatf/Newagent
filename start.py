import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr
from fastapi import FastAPI, Request, Response

from huggingface.app import demo

app = FastAPI()

PING_WORDS = ("cron", "uptime", "monitor", "ping", "health")


@app.get("/health")
def health():
    return Response(content="ok", media_type="text/plain")


@app.middleware("http")
async def tiny_ping(request: Request, call_next):
    ua = (request.headers.get("user-agent") or "").lower()
    if request.url.path == "/" and any(w in ua for w in PING_WORDS):
        return Response(content="ok", media_type="text/plain")
    return await call_next(request)


gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
