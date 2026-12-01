from app.api.agent import get_chatbot
from app.graph.builder import AgentRunResult
from app.graph.chatbot import ChatRunResult
from app.tools.sql_tool import SQLToolResult, SQLValidationError


class FakeSQLTool:
    def invoke(self, question: str) -> SQLToolResult:
        return SQLToolResult(
            sql="SELECT COUNT(*) AS count FROM jobs LIMIT 100",
            columns=["count"],
            rows=[[4]],
            row_count=1,
        )


class UnsafeSQLTool:
    def invoke(self, question: str) -> SQLToolResult:
        raise SQLValidationError("Only SELECT or WITH ... SELECT is allowed")


class FakeAgent:
    def invoke(self, question: str) -> AgentRunResult:
        return AgentRunResult(
            question=question,
            route="sql",
            answer='SQL result: {"columns": ["count"], "rows": [[4]]}',
            sql_result=FakeSQLTool().invoke(question),
            latency_ms=1,
        )


class FakeChatbot:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list = []

    def invoke(self, message, history, profile=None):
        self.calls.append((message, [turn.role for turn in history]))
        self.profile = profile
        if self.error:
            raise self.error
        run = FakeAgent().invoke("Có bao nhiêu job?")
        return ChatRunResult(answer="Có 4 job.", tool_runs=[run], llm_calls=2, latency_ms=3)


def test_chat_api_passes_history_and_returns_tool_runs(client) -> None:
    chatbot = FakeChatbot()
    client.app.dependency_overrides[get_chatbot] = lambda: chatbot

    response = client.post(
        "/agent/chat",
        json={
            "message": "còn bao nhiêu job?",
            "history": [
                {"role": "user", "content": "chào"},
                {"role": "assistant", "content": "Chào bạn!"},
            ],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Có 4 job."
    assert body["tool_runs"][0]["sql_result"]["rows"] == [[4]]
    assert chatbot.calls == [("còn bao nhiêu job?", ["user", "assistant"])]


def test_chat_api_reports_a_failed_chat_model(client) -> None:
    client.app.dependency_overrides[get_chatbot] = lambda: FakeChatbot(TimeoutError("down"))

    response = client.post("/agent/chat", json={"message": "chào"})

    assert response.status_code == 503
    assert response.json()["detail"] == "Chat model failed (TimeoutError)"


def test_chat_api_rejects_unknown_roles(client) -> None:
    client.app.dependency_overrides[get_chatbot] = lambda: FakeChatbot()

    response = client.post(
        "/agent/chat", json={"message": "x", "history": [{"role": "system", "content": "y"}]}
    )

    assert response.status_code == 422
