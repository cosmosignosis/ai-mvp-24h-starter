import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import httpx

app = FastAPI(title="24h AI MVP Streaming API")


class ChatRequest(BaseModel):
    prompt: str
    system: str = "You are a concise, high-precision assistant."


async def stream_llm(req: ChatRequest):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        yield "data: [ERROR] Missing OPENAI_API_KEY\n\n"
        return
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": req.system},
            {"role": "user", "content": req.prompt},
        ],
        "stream": True,
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        async with client.stream(
            "POST",
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload,
        ) as r:
            async for chunk in r.aiter_text():
                yield chunk


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    return StreamingResponse(stream_llm(req), media_type="text/event-stream")
