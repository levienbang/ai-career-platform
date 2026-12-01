"""ChatGPT-style chat for the AI Career Platform (Chainlit), with admin buttons.

Local use: one login (admin / admin by default) that is also the admin. Set
CHAT_PASSWORD before exposing it; APP_ENV=production refuses the default.

- Text goes to POST /agent/chat with the last turns as plain text (context.py): the
  chat model answers directly or calls the agent (router -> SQL / search) for data.
- Attach a PDF CV to save it as the user's profile (/profile/cv); the chat then answers
  "which jobs fit me" from it (match_my_cv, skill_gap_for), in this and later chats.
  Type "hồ sơ" to see it and "xoá hồ sơ" to delete it.
- Attach a .json/.csv job file to import it (/jobs/import).
- Admin buttons run at once (stats, skill review, index, LLM check); type "admin" to
  show them again. Chats are saved in a local SQLite file (history.py).
"""

import asyncio
import hmac
import os
import random
import time
from contextlib import asynccontextmanager
from pathlib import Path

import api
import chainlit as cl
import history
import render
from context import chat_history

USERNAME = os.getenv("CHAT_USERNAME", "admin")
PASSWORD = os.getenv("CHAT_PASSWORD", "admin")
if os.getenv("APP_ENV") == "production" and PASSWORD == "admin":
    raise RuntimeError("Set CHAT_PASSWORD: the default admin password is for local use only")
REVIEW_PAGE = 10
HISTORY_TURNS = 400  # the API trims to its token budget
MENU_WORDS = {"admin", "menu", "quản trị", "quan tri"}
SHOW_PROFILE_WORDS = {"hồ sơ", "ho so", "hồ sơ của tôi", "hồ sơ của mình"}
DELETE_PROFILE_WORDS = {"xoá hồ sơ", "xóa hồ sơ", "xoa ho so"}
FIT_QUESTION = "Tìm job phù hợp với hồ sơ của mình"
# Shown while the API works, Claude-style: a pulsing glyph, a new word every couple of
# seconds (shuffled each turn) and a timer.
WAIT_WORDS = [
    "Accomplishing",
    "Actioning",
    "Actualizing",
    "Baking",
    "Bamboozling",
    "Beaming",
    "Befuddling",
    "Billowing",
    "Blanching",
    "Bloviating",
    "Boogieing",
    "Booping",
    "Bootstrapping",
    "Brewing",
    "Burrowing",
    "Calculating",
    "Canoodling",
    "Caramelizing",
    "Cascading",
    "Catapulting",
    "Cerebrating",
    "Channeling",
    "Choreographing",
    "Churning",
    "Clauding",
    "Coalescing",
    "Cogitating",
    "Combobulating",
    "Composing",
    "Computing",
    "Concocting",
    "Conjuring",
    "Considering",
    "Contemplating",
    "Cooking",
    "Crafting",
    "Creating",
    "Crunching",
    "Crystallizing",
    "Cultivating",
    "Daydreaming",
    "Deciphering",
    "Deliberating",
    "Determining",
    "Dilly-dallying",
    "Discombobulating",
    "Distilling",
    "Doodling",
    "Drizzling",
    "Ebbing",
    "Effecting",
    "Elucidating",
    "Embellishing",
    "Enchanting",
    "Envisioning",
    "Evaporating",
    "Excavating",
    "Fermenting",
    "Fiddle-faddling",
    "Finagling",
    "Flambéing",
    "Flibbertigibbeting",
    "Flowing",
    "Flummoxing",
    "Fluttering",
    "Foraging",
    "Forging",
    "Forming",
    "Frolicking",
    "Frosting",
    "Gallivanting",
    "Galloping",
    "Garnishing",
    "Generating",
    "Germinating",
    "Gesticulating",
    "Gitifying",
    "Grooving",
    "Gusting",
    "Harmonizing",
    "Hashing",
    "Hatching",
    "Herding",
    "Honking",
    "Hullaballooing",
    "Hustling",
    "Hyperspacing",
    "Ideating",
    "Imagining",
    "Improvising",
    "Incubating",
    "Inferring",
    "Infusing",
    "Ionizing",
    "Jitterbugging",
    "Jiving",
    "Julienning",
    "Kneading",
    "Leavening",
    "Levitating",
    "Lollygagging",
    "Manifesting",
    "Marinating",
    "Meandering",
    "Metamorphosing",
    "Misting",
    "Moonwalking",
    "Moseying",
    "Mulling",
    "Musing",
    "Mustering",
    "Nebulizing",
    "Nesting",
    "Noodling",
    "Nucleating",
    "Orbiting",
    "Orchestrating",
    "Osmosing",
    "Perambulating",
    "Percolating",
    "Perusing",
    "Philosophising",
    "Photosynthesizing",
    "Pollinating",
    "Pondering",
    "Pontificating",
    "Pouncing",
    "Precipitating",
    "Prestidigitating",
    "Processing",
    "Proofing",
    "Propagating",
    "Puttering",
    "Puzzling",
    "Quantumizing",
    "Razzle-dazzling",
    "Razzmatazzing",
    "Recombobulating",
    "Reticulating",
    "Roosting",
    "Ruminating",
    "Sautéing",
    "Scampering",
    "Schlepping",
    "Scurrying",
    "Seasoning",
    "Shenaniganing",
    "Shimmying",
    "Simmering",
    "Skedaddling",
    "Sketching",
    "Slithering",
    "Smooshing",
    "Sock-hopping",
    "Spelunking",
    "Spinning",
    "Sprouting",
    "Stewing",
    "Sublimating",
    "Swirling",
    "Swooping",
    "Symbioting",
    "Synthesizing",
    "Tempering",
    "Thinking",
    "Thundering",
    "Tinkering",
    "Tomfoolering",
    "Topsy-turvying",
    "Transfiguring",
    "Transmuting",
    "Twisting",
    "Undulating",
    "Unfurling",
    "Unravelling",
    "Vibing",
    "Waddling",
    "Wandering",
    "Warping",
    "Whatchamacalliting",
    "Whirlpooling",
    "Whirring",
    "Whisking",
    "Wibbling",
    "Wiggling",
    "Working",
    "Wrangling",
    "Zesting",
    "Zigzagging",
    "Scouting jobs",
    "Reading résumés",
    "Weighing skills",
    "Matching profiles",
    "Ranking jobs",
    "Consulting recruiters",
    "Shuffling job cards",
    "Sifting listings",
    "Joining tables",
    "Grepping job boards",
    "Counting openings",
    "Polishing answers",
    "Measuring skill gaps",
    "Tidying the SQL",
    "Asking the database nicely",
    "Reranking",
]
WAIT_WORD_SECONDS = 2
WAIT_GLYPHS = "·✢✳✶✻✽✻✶✳✢"
WAIT_TICK_SECONDS = 0.4


@cl.data_layer
def data_layer():
    return history.build_data_layer()


@cl.password_auth_callback
async def login(username: str, password: str) -> cl.User | None:
    if hmac.compare_digest(username.encode(), USERNAME.encode()) and hmac.compare_digest(
        password.encode(), PASSWORD.encode()
    ):
        return cl.User(identifier=USERNAME)
    return None


@cl.set_starters
async def starters(user=None, language=None) -> list[cl.Starter]:
    return [
        cl.Starter(label="Đếm job", message="Có bao nhiêu job software ở Hồ Chí Minh?"),
        cl.Starter(label="Tìm job", message="Tìm job AI engineer cho người biết PyTorch"),
        cl.Starter(
            label="Câu vòng vo",
            message="lập trình ứng dụng cho điện thoại chạy hệ điều hành của Google",
        ),
        cl.Starter(label="Quản trị", message="admin"),
    ]


def _toolbar() -> list[cl.Action]:
    return [
        cl.Action(name="stats", payload={}, label="Thống kê", icon="chart-column"),
        cl.Action(name="review", payload={}, label="Duyệt skill", icon="list-checks"),
        cl.Action(name="aliases", payload={}, label="Alias LLM", icon="undo-2"),
        cl.Action(name="index", payload={}, label="Index", icon="database"),
        cl.Action(name="import_help", payload={}, label="Nạp job", icon="upload"),
        cl.Action(name="check_llm", payload={}, label="Kiểm tra DeepSeek", icon="plug"),
    ]


async def _say(content: str, *, toolbar: bool = False, actions=None) -> None:
    all_actions = [*(actions or []), *(_toolbar() if toolbar else [])]
    await cl.Message(content=content, actions=all_actions).send()


@cl.on_chat_start
async def start() -> None:
    cl.user_session.set("history", [])


@cl.on_chat_resume
async def resume(thread: dict) -> None:
    # Rebuild the context for follow-up questions from the saved messages.
    turns = []
    for step in thread.get("steps", []):
        if step.get("type") == "user_message":
            turns.append({"role": "user", "kind": "text", "content": step.get("output", "")})
        elif step.get("type") == "assistant_message" and step.get("output"):
            turns.append({"role": "assistant", "kind": "text", "content": step["output"][:8000]})
    cl.user_session.set("history", turns[-HISTORY_TURNS:])


def _remember(user_text: str, reply: dict) -> None:
    turns = cl.user_session.get("history") or []
    turns += [{"role": "user", "kind": "text", "content": user_text}, reply]
    cl.user_session.set("history", turns[-HISTORY_TURNS:])


def _kind(element) -> str | None:
    name = (element.name or "").lower()
    if (element.mime or "").endswith("pdf") or name.endswith(".pdf"):
        return "pdf"
    if name.endswith((".json", ".csv")):
        return "jobs"
    return None


def _user_id() -> str | None:
    user = cl.user_session.get("user")
    return getattr(user, "identifier", None)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    text = message.content.strip()
    files = [(el, _kind(el)) for el in message.elements if el.path and _kind(el)]
    command = text.lower()
    if files:
        element, kind = files[0]
        await (_save_cv(element, text) if kind == "pdf" else _import(element))
    elif command in MENU_WORDS:
        await _say("**Công cụ quản trị**: bấm để chạy.", toolbar=True)
    elif command in SHOW_PROFILE_WORDS:
        await _show_profile()
    elif command in DELETE_PROFILE_WORDS:
        await _delete_profile()
    elif text:
        await _ask_agent(text)


# ------------------------------------------------------------------ chat


@asynccontextmanager
async def _waiting():
    """A playful status line while the API works ("✻ Caramelizing… 4s"), then removed."""
    words = random.sample(WAIT_WORDS, len(WAIT_WORDS))
    started = time.monotonic()
    message = cl.Message(content=f"{WAIT_GLYPHS[0]} _{words[0]}…_")
    await message.send()

    async def tick() -> None:
        frame = 0
        while True:
            await asyncio.sleep(WAIT_TICK_SECONDS)
            frame += 1
            elapsed = time.monotonic() - started
            word = words[int(elapsed // WAIT_WORD_SECONDS) % len(words)]
            glyph = WAIT_GLYPHS[frame % len(WAIT_GLYPHS)]
            message.content = f"{glyph} _{word}… {int(elapsed)}s_"
            await message.update()

    task = asyncio.create_task(tick())
    try:
        yield
    finally:
        task.cancel()
        await message.remove()


async def _ask_agent(text: str) -> None:
    history = chat_history(cl.user_session.get("history") or [])
    # One parent step for the whole turn: it spins while the API works, then lists the
    # data lookups the chat model made (route, SQL) as child steps.
    async with _waiting(), cl.Step(name="Trợ lý", type="run") as turn:
        turn.input = text
        data, error = await api.chat(text, history, _user_id())
        if data:
            for run in data.get("profile_runs") or []:
                async with cl.Step(name="Theo hồ sơ", type="tool") as step:
                    step.input = f"{run['tool']} {run.get('args') or {}}"
                    found = len(run.get("matches") or run.get("gaps") or [])
                    changed = "; ".join(run.get("changes") or [])
                    step.output = changed or run.get("notice") or f"{found} kết quả"
            runs = data.get("tool_runs") or []
            for run in runs:
                async with cl.Step(name="Tra dữ liệu", type="tool") as step:
                    step.input = run["question"]
                    repairs = run.get("sql_repairs") or 0
                    fixed = f" · sửa SQL {repairs} lần" if repairs else ""
                    seconds = run.get("latency_ms", 0) / 1000
                    step.output = f"route: {run['route']}{fixed} · {seconds:.1f}s"
                if run.get("sql_result"):
                    async with cl.Step(name="SQL do LLM viết", type="tool", language="sql") as step:
                        step.output = run["sql_result"]["sql"]
            count = len(runs) + len(data.get("profile_runs") or [])
            lookups = f"{count} lần tra dữ liệu" if count else "trả lời trực tiếp"
            turn.output = (
                f"{lookups} · {data.get('llm_calls', 0)} lượt gọi model · "
                f"{data.get('latency_ms', 0) / 1000:.1f}s"
            )
        else:
            turn.output = error
    if error:
        await _say(f"❌ {error}")
        return
    await _say(render.chat_answer(data))
    _remember(text, {"role": "assistant", "kind": "chat", "data": data})


async def _save_cv(pdf, text: str) -> None:
    """Save the CV as the user's profile, then answer the text sent with it (or find
    fitting jobs when none was)."""
    user_id = _user_id()
    if not user_id:
        await _say("❌ Cần đăng nhập để lưu hồ sơ.")
        return
    async with _waiting(), cl.Step(name="Lưu hồ sơ từ CV", type="tool") as step:
        step.input = pdf.name
        data, error = await api.save_cv(user_id, pdf.name, Path(pdf.path).read_bytes())
        step.output = error or ("đã lưu" if data.get("saved") else data.get("notice"))
    if error:
        await _say(f"❌ {error}")
        return
    reply = render.profile_saved(data, pdf.name)
    await _say(reply)
    _remember(
        f"CV: {pdf.name}", {"role": "assistant", "kind": "profile", "data": {"answer": reply}}
    )
    if data.get("saved"):
        await _ask_agent(text or FIT_QUESTION)


async def _show_profile() -> None:
    user_id = _user_id()
    data, error = await api.get_profile(user_id) if user_id else (None, "chưa đăng nhập")
    if error:
        await _say("Chưa có hồ sơ: gửi CV (PDF) để lưu.")
        return
    await _say(
        render.profile_saved(
            {
                "saved": True,
                "profile": data,
                "recognized_skills": [
                    item["skill"] + (" (chat)" if item.get("source") == "chat" else "")
                    for item in data.get("skills", [])
                ],
            },
            "hồ sơ đã lưu",
        )
    )


async def _delete_profile() -> None:
    user_id = _user_id()
    _, error = await api.delete_profile(user_id) if user_id else (None, "chưa đăng nhập")
    await _say("Chưa có hồ sơ nào để xoá." if error else "Đã xoá hồ sơ đã lưu.")


# ----------------------------------------------------------------- admin


@cl.action_callback("stats")
async def on_stats(action: cl.Action) -> None:
    data, error = await api.call("GET", "/admin/stats", admin=True)
    await _say(f"❌ {error}" if error else render.admin_stats(data), toolbar=True)


async def _review(offset: int = 0, decision: str = "pending") -> None:
    data, error = await api.call(
        "GET",
        "/admin/skill-decisions",
        admin=True,
        params={"decision": decision, "limit": REVIEW_PAGE, "offset": offset},
    )
    if error:
        await _say(f"❌ {error}", toolbar=True)
        return
    title = "Skill chờ duyệt" if decision == "pending" else "Alias LLM đã gộp"
    shown = f"{offset + 1}–{offset + len(data['items'])}" if data["items"] else "0"
    hint = (
        "Gõ tên skill chuẩn rồi bấm **Gộp**, hoặc **Giữ riêng**."
        if decision == "pending"
        else "**Hoàn tác** tách alias ra lại thành skill riêng."
    )
    # One table element; its buttons call keep_new / merge / revert below in place.
    table = cl.CustomElement(
        name="SkillReview",
        props={"decision": decision, "items": data["items"]},
        display="inline",
    )
    more = []
    if offset + REVIEW_PAGE < data["total"]:
        more.append(
            cl.Action(
                name="more",
                payload={"offset": offset + REVIEW_PAGE, "decision": decision},
                label=f"Xem {REVIEW_PAGE} mục tiếp",
            )
        )
    await cl.Message(
        content=f"**{title}**: {data['total']} mục · đang xem {shown}. {hint}",
        elements=[table],
        actions=[*more, *_toolbar()],
    ).send()


@cl.action_callback("review")
async def on_review(action: cl.Action) -> None:
    await _review()


@cl.action_callback("aliases")
async def on_aliases(action: cl.Action) -> None:
    await _review(decision="alias")


@cl.action_callback("more")
async def on_more(action: cl.Action) -> None:
    await action.remove()
    await _review(action.payload["offset"], action.payload["decision"])


async def _decide(path: str, body: dict, done: str) -> dict:
    """Run one review decision; the table row shows the returned message."""
    data, error = await api.call("POST", f"/admin/skill-decisions/{path}", admin=True, json=body)
    if error:
        return {"ok": False, "message": error}
    return {"ok": True, "message": done + (" · cần Index" if data.get("reindex_needed") else "")}


@cl.action_callback("keep_new")
async def on_keep_new(action: cl.Action) -> dict:
    return await _decide("keep-new", {"name": action.payload["name"]}, "đã giữ riêng")


@cl.action_callback("merge")
async def on_merge(action: cl.Action) -> dict:
    name, canonical = action.payload["name"], action.payload["canonical"].strip()
    return await _decide("approve", {"name": name, "canonical": canonical}, f"→ {canonical}")


@cl.action_callback("revert")
async def on_revert(action: cl.Action) -> dict:
    return await _decide("revert", {"name": action.payload["name"]}, "đã tách ra")


@cl.action_callback("index")
async def on_index(action: cl.Action) -> None:
    async with cl.Step(name="Index Qdrant", type="tool") as step:
        data, error = await api.call("POST", "/search/index", admin=True, json={})
        step.output = error or data
    if error:
        await _say(f"❌ {error}", toolbar=True)
        return
    await _say(
        f"✅ Index xong: **{data['indexed']}** job được embed lại, **{data['deleted']}** "
        "điểm cũ bị xoá (job không đổi thì bỏ qua, không tốn embedding).",
        toolbar=True,
    )


@cl.action_callback("import_help")
async def on_import_help(action: cl.Action) -> None:
    await _say(
        "Bấm 📎 trong khung chat, chọn file job **.json** hoặc **.csv** (≤ 1 MB) rồi gửi. "
        "Mỗi job mới tốn một lượt DeepSeek. Mẫu: `data/examples/sample_jobs.json`."
    )


async def _import(upload) -> None:
    async with cl.Step(name="Nạp job", type="tool") as step:
        step.input = upload.name
        data, error = await api.call(
            "POST",
            "/jobs/import",
            admin=True,
            files={"file": (upload.name, Path(upload.path).read_bytes(), upload.mime or "")},
        )
    if error:
        await _say(f"❌ {error}", toolbar=True)
        return
    errors = "".join(
        f"\n- bản ghi {item['record']}: {item['error']}" for item in data.get("errors", [])[:10]
    )
    await _say(
        f"✅ Đã xử lý **{data['processed']}**: thêm **{data['inserted']}**, "
        f"trùng **{data['skipped_duplicates']}**, lỗi **{data['failed']}**.{errors}\n\n"
        "Bấm **Index** để đưa job mới vào tìm kiếm.",
        toolbar=True,
    )


@cl.action_callback("check_llm")
async def on_check_llm(action: cl.Action) -> None:
    data, error = await api.call("POST", "/admin/check-llm", admin=True)
    await _say(
        f"❌ {error}"
        if error
        else f"✅ DeepSeek trả lời đúng schema · model `{data['model']}` · "
        f"{data['latency_ms'] / 1000:.1f}s",
        toolbar=True,
    )
