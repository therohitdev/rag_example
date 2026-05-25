import os
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from rag.rag_setup import search_user_message

app = FastAPI()

base_dir = os.path.dirname(os.path.abspath(__file__))
templates_path = os.path.join(base_dir, "templates")
templates = Jinja2Templates(directory="templates")

class ChatMessage(BaseModel):
    message: str


@app.get("/", response_class=HTMLResponse)
async def get_chat_page(request: Request):
    """
    Renders and returns the index.html file to the browser.
    """
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/api/chat")
async def process_chat_message(data: ChatMessage):
    """
    Receives the message from the frontend fetch call and replies.
    """
    ai_reply = search_user_message(data.message)
    print(ai_reply)
    return ai_reply