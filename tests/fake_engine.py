"""A tiny stand-in for llama-server's /v1/chat/completions and /health. No model, adjustable delays."""
import asyncio
import json
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

TOKENS = ["Hello", ",", " world", "!"]


def create_fake_engine() -> FastAPI:
    app = FastAPI()
    st = app.state
    st.first_delay = 0.0  # seconds before the first token
    st.token_delay = 0.0  # seconds after each token
    st.fail_status = None  # set to e.g. 500 to make every completion fail
    st.tokens = list(TOKENS)  # what every answer says
    st.calls = st.active = st.max_active = 0
    st.last_body = None

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        st.calls += 1
        st.last_body = body
        if st.fail_status:
            return JSONResponse({"error": {"message": "fake engine failure"}}, status_code=st.fail_status)
        usage = {"prompt_tokens": sum(len(m["content"].split()) for m in body["messages"]),
                 "completion_tokens": len(st.tokens), "total_tokens": 0}
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        base = {"id": "chatcmpl-fake", "created": int(time.time()), "model": body.get("model", "fake")}

        def enter():
            st.active += 1
            st.max_active = max(st.max_active, st.active)

        if not body.get("stream"):
            enter()
            try:
                await asyncio.sleep(st.first_delay + st.token_delay * len(st.tokens))
            finally:
                st.active -= 1
            message = {"role": "assistant", "content": "".join(st.tokens)}
            return {**base, "object": "chat.completion", "usage": usage,
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}

        def event(**fields) -> str:
            return f"data: {json.dumps({**base, 'object': 'chat.completion.chunk', **fields})}\n\n"

        async def gen():
            enter()
            try:
                yield event(choices=[{"index": 0, "delta": {"role": "assistant", "content": None}, "finish_reason": None}])
                await asyncio.sleep(st.first_delay)
                for tok in st.tokens:
                    yield event(choices=[{"index": 0, "delta": {"content": tok}, "finish_reason": None}])
                    await asyncio.sleep(st.token_delay)
                yield event(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])
                if (body.get("stream_options") or {}).get("include_usage"):
                    yield event(choices=[], usage=usage)
                yield "data: [DONE]\n\n"
            finally:
                st.active -= 1

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app
