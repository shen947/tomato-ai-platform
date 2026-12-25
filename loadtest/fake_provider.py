"""A fake OpenAI-compatible provider for load tests, so that they cost nothing and measure the
gateway, not the internet. Streams CHUNKS chunks after a fixed time to the first token.

    uvicorn loadtest.fake_provider:app --port 9100 --log-level warning
"""
import asyncio
import json

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

FIRST_TOKEN_S, CHUNKS, GAP_S = 0.3, 60, 0.02
app = FastAPI()


@app.post("/chat/completions")
async def chat(request: Request):
    body = await request.json()
    usage = {"prompt_tokens": 20, "completion_tokens": CHUNKS, "total_tokens": 20 + CHUNKS}
    if not body.get("stream"):
        await asyncio.sleep(FIRST_TOKEN_S)
        return {"model": body["model"], "usage": usage, "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}

    def event(choices, **more) -> str:
        return "data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "model": body["model"],
                                      "choices": choices, **more}) + "\n\n"

    async def stream():
        await asyncio.sleep(FIRST_TOKEN_S)
        for _ in range(CHUNKS):
            yield event([{"index": 0, "delta": {"content": "token "}}])
            await asyncio.sleep(GAP_S)
        yield event([{"index": 0, "delta": {}, "finish_reason": "stop"}])
        yield event([], usage=usage) + "data: [DONE]\n\n"
    return StreamingResponse(stream(), media_type="text/event-stream")
