from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from lib.llm_client import get_ai_answer

load_dotenv()

BASE_DIR = Path(__file__).parent

app = FastAPI(title="Hotel Look — ИИ и данные бронирования")

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


class AiRequest(BaseModel):
    message: str
    passport_received: bool


@app.get("/")
def index() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/api/ai")
def ai_answer(req: AiRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Сообщение гостя не может быть пустым")
    try:
        answer = get_ai_answer(message=req.message.strip(), passport_received=req.passport_received)
    except Exception as exc:  # noqa: BLE001 — на прототипе показываем понятную ошибку
        raise HTTPException(status_code=502, detail=f"Ошибка вызова языковой модели: {exc}") from exc
    return {"answer": answer}
