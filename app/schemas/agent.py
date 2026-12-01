from pydantic import BaseModel, Field

from app.graph.chatbot import ChatRunResult, ChatTurn


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    # The chat app's signed-in user, for the saved-profile tools. Needs X-Service-Key when
    # CHAT_SERVICE_KEY is set; without it the profile tools say no user is signed in.
    user_id: str | None = Field(default=None, min_length=1, max_length=255)
    # The token budget, not this count, decides how much history the model reads.
    history: list[ChatTurn] = Field(default_factory=list, max_length=400)


class ChatResponse(ChatRunResult):
    pass
