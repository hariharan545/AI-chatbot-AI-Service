from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
import google.generativeai as genai
from dotenv import load_dotenv
import asyncio
import os
import logging

app = FastAPI()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "gemini-1.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
logger.info(f"MODEL_NAME: {MODEL_NAME}")
logger.info(f"GEMINI_API_KEY: {GEMINI_API_KEY}")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable is required.")

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(MODEL_NAME)


@app.get("/health")
async def health():
    return JSONResponse({"status": "ok"})


@app.websocket("/ws/generate")
async def generate(ws: WebSocket):
    await ws.accept()
    try:
        data = await ws.receive_text()
        # Expect JSON { "prompt": "..." }
        import json

        msg = json.loads(data)
        user_prompt = msg.get("prompt", "")
        if not user_prompt:
            await ws.close()
            return

        # Stream response from Gemini
        stream = model.generate_content(
            [{"role": "user", "parts": [user_prompt]}],
            generation_config={
                "temperature": 0.7,
                "max_output_tokens": 512,
                "top_p": 0.9,
            },
            stream=True,
        )

        for chunk in stream:
            if not chunk.text:
                continue
            for word in chunk.text.split():
                await ws.send_text(word + " ")
                await asyncio.sleep(0.02)

        await ws.send_text("[END]")
        await ws.close()
    except WebSocketDisconnect:
        return


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)


