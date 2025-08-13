from __future__ import annotations
import base64, os, secrets, time
from typing import Optional
import httpx
from pydantic import BaseModel
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    linkedin_client_id: str = os.getenv("LINKEDIN_CLIENT_ID", "")
    linkedin_client_secret: str = os.getenv("LINKEDIN_CLIENT_SECRET", "")
    linkedin_redirect_uri: str = os.getenv("LINKEDIN_REDIRECT_URI", "http://localhost:8400/callback")
    token_cache: str = os.getenv("TOKEN_CACHE", "./token.json")

settings = Settings()

class Token(BaseModel):
    access_token: str
    expires_in: int
    refresh_token: Optional[str] = None
    obtained_at: int = int(time.time())

AUTH_BASE = "https://www.linkedin.com/oauth/v2"
API_BASE = "https://api.linkedin.com/v2"

def authorization_url(scopes: list[str]) -> tuple[str, str]:
    state = base64.urlsafe_b64encode(secrets.token_bytes(24)).decode().rstrip("=")
    scope_str = "%20".join(scopes)
    url = (
        f"{AUTH_BASE}/authorization?response_type=code&client_id={settings.linkedin_client_id}"
        f"&redirect_uri={settings.linkedin_redirect_uri}&state={state}&scope={scope_str}"
    )
    return url, state

async def exchange_code_for_token(code: str) -> Token:
    async with httpx.AsyncClient(timeout=30) as client:
        data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": settings.linkedin_redirect_uri,
            "client_id": settings.linkedin_client_id,
            "client_secret": settings.linkedin_client_secret,
        }
        r = await client.post(f"{AUTH_BASE}/accessToken", data=data)
        r.raise_for_status()
        payload = r.json()
        token = Token(
            access_token=payload["access_token"],
            expires_in=payload.get("expires_in", 0),
            refresh_token=payload.get("refresh_token"),
        )
        save_token(token)
        return token

def save_token(token: Token) -> None:
    import json
    with open(settings.token_cache, "w") as f:
        json.dump(token.model_dump(), f, indent=2)

def load_token() -> Optional[Token]:
    import json, pathlib
    p = pathlib.Path(settings.token_cache)
    if not p.exists():
        return None
    return Token(**json.loads(p.read_text()))

# ========================= linkedin_api.py =========================
from __future__ import annotations
import os
import httpx
from typing import Optional
from dotenv import load_dotenv
from auth import load_token

load_dotenv()

API_BASE = "https://api.linkedin.com/v2"
ME_URN_CACHE: Optional[str] = None

async def _auth_headers() -> dict[str, str]:
    token = load_token()
    if not token:
        raise RuntimeError("No LinkedIn token found. Run `python main.py auth`.")
    return {"Authorization": f"Bearer {token.access_token}", "X-Restli-Protocol-Version": "2.0.0"}

async def get_me_urn() -> str:
    global ME_URN_CACHE
    if ME_URN_CACHE:
        return ME_URN_CACHE
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(f"{API_BASE}/me", headers=await _auth_headers())
        r.raise_for_status()
        data = r.json()
        ME_URN_CACHE = data.get("id")
        return f"urn:li:person:{ME_URN_CACHE}"

async def create_text_post(text: str, share_as: str = "member") -> dict:
    """Create a simple UGC post with text only."""
    author = os.getenv("LINKEDIN_ORGANIZATION_URN") if share_as == "organization" else await get_me_urn()
    payload = {
        "author": author,
        "lifecycleState": "PUBLISHED",
        "specificContent": {
            "com.linkedin.ugc.ShareContent": {
                "shareCommentary": {"text": text},
                "shareMediaCategory": "NONE",
            }
        },
        "visibility": {"com.linkedin.ugc.MemberNetworkVisibility": "CONNECTIONS"},
    }
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(f"{API_BASE}/ugcPosts", headers=await _auth_headers(), json=payload)
        r.raise_for_status()
        return r.json() if r.text else {"status": r.status_code}

# ========================= research.py =========================
from __future__ import annotations
import datetime as dt
import feedparser
from typing import Iterable

class SourceItem(dict):
    pass

def fetch_feed_items(feeds: Iterable[str], since_days: int = 3) -> list[SourceItem]:
    cutoff = dt.datetime.utcnow() - dt.timedelta(days=since_days)
    items: list[SourceItem] = []
    for url in feeds:
        feed = feedparser.parse(url)
        for e in feed.entries:
            published = getattr(e, "published_parsed", None)
            if not published:
                continue
            ts = dt.datetime(*published[:6])
            if ts < cutoff:
                continue
            items.append(SourceItem(title=e.title, link=e.link, summary=getattr(e, "summary", ""), published=str(ts)))
    # naive dedupe by title
    seen = set()
    uniq = []
    for it in items:
        t = it["title"].strip().lower()
        if t in seen:
            continue
        seen.add(t)
        uniq.append(it)
    return uniq

# ========================= content_gen.py =========================
from __future__ import annotations
import os, random
from typing import Sequence
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

BRIEF_SYSTEM = """
You are a LinkedIn content strategist and copywriter. Draft concise, high-signal posts
in the specified brand voice. Keep within 120–220 words unless told otherwise. Use a
natural hook in line 1, tight paragraphs, and a skimmable structure (bullets or
line breaks). Add 2–4 relevant hashtags at the end. Avoid clickbait and emojis unless
asked. Include a specific call to conversation (question or prompt) when appropriate.
"""

def draft_posts(brand: dict, sources: Sequence[dict], n: int = 3) -> list[str]:
    """Generate n post drafts referencing provided sources (citations as links)."""
    pillars = ", ".join(brand.get("pillars", []))
    voice = brand.get("tone", "clear and helpful")
    audience = ", ".join(brand.get("target_audience", []))
    src_snippets = "\n".join([f"- {s['title']} — {s['link']}" for s in sources[:6]])

    prompt = f"""
Brand name: {brand.get('name')}
Brand voice: {voice}
Content pillars: {pillars}
Target audience: {audience}

Recent sources (use 1–2 as inspiration and link them inline):
{src_snippets}

Write {n} distinct LinkedIn post drafts.
Each draft must:
- Open with a hook.
- Deliver one strong takeaway or framework.
- Reference at most 2 sources with inline links.
- End with a conversational question.
- Include 2–4 relevant hashtags (no #linkedin).
"""
    resp = client.chat.completions.create(model=MODEL, messages=[{"role": "system", "content": BRIEF_SYSTEM}, {"role": "user", "content": prompt}], temperature=0.7)
    text = resp.choices[0].message.content
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    # Simple split: return top n chunks
    return parts[:n]

# ========================= storage.py =========================
from __future__ import annotations
import datetime as dt
from typing import Optional
from sqlmodel import SQLModel, Field, Session, create_engine, select
import os
from dotenv import load_dotenv

load_dotenv()

db_url = os.getenv("DATABASE_URL", "sqlite:///./agent.db")
engine = create_engine(db_url)

class Source(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    title: str
    link: str
    summary: str = ""
    published: str = ""

class Draft(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    text: str
    status: str = Field(default="pending")  # pending | approved | scheduled | posted
    scheduled_at: Optional[str] = None

class KV(SQLModel, table=True):
    key: str = Field(primary_key=True)
    value: str


def init_db():
    SQLModel.metadata.create_all(engine)


def add_sources(items: list[dict]) -> int:
    with Session(engine) as s:
        for it in items:
            exists = s.exec(select(Source).where(Source.link == it["link"])) .first()
            if exists:
                continue
            s.add(Source(**it))
        s.commit()
    return len(items)


def list_sources(limit: int = 20) -> list[Source]:
    with Session(engine) as s:
        return s.exec(select(Source).order_by(Source.id.desc()).limit(limit)).all()


def add_drafts(texts: list[str]) -> int:
    with Session(engine) as s:
        for t in texts:
            s.add(Draft(text=t))
        s.commit()
    return len(texts)


def list_drafts(status: Optional[str] = None) -> list[Draft]:
    with Session(engine) as s:
        stmt = select(Draft).order_by(Draft.id.desc())
        if status:
            stmt = stmt.where(Draft.status == status)
        return s.exec(stmt).all()


def schedule_draft(draft_id: int, when_iso: str) -> None:
    with Session(engine) as s:
        d = s.get(Draft, draft_id)
        if not d:
            raise ValueError("Draft not found")
        d.scheduled_at = when_iso
        d.status = "scheduled"
        s.add(d)
        s.commit()

# ========================= scheduler.py =========================
from __future__ import annotations
import asyncio, os
from datetime import datetime, timedelta
import pytz
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from storage import list_drafts
from linkedin_api import create_text_post

TZ = os.getenv("TIMEZONE", "Asia/Kolkata")

async def _post_now(text: str, share_as: str = "member") -> None:
    await create_text_post(text=text, share_as=share_as)

async def run_scheduler() -> None:
    scheduler = AsyncIOScheduler(timezone=TZ)
    scheduler.start()

    async def job_runner():
        drafts = list_drafts(status="scheduled")
        now = datetime.now(pytz.timezone(TZ))
        due = [d for d in drafts if d.scheduled_at and datetime.fromisoformat(d.scheduled_at) <= now]
        for d in due:
            await _post_now(d.text)

    # Poll every 60s (MVP). In production, drive exact run dates per draft.
    scheduler.add_job(lambda: asyncio.create_task(job_runner()), "interval", seconds=60)

    print("Scheduler running. Press Ctrl+C to stop.")
    try:
        while True:
            await asyncio.sleep(3600)
    except KeyboardInterrupt:
        pass

# ========================= prompts/brand_voice.md =========================
"""
- Tone: friendly, clear, pragmatic
- Persona: AI/ML engineer who teaches with simple examples and code snippets
- Avoid: hype, vague advice, overuse of emojis
- Do: concrete tips, links to sources, invite discussion
"""

# ========================= prompts/post_templates.md =========================
"""
TEMPLATE 1 — "Mini-framework"
Hook: Unexpected truth about <topic>
Body: 3-step framework with 1–2 lines each + 1 concrete example
CTA: Ask for reader experiences
Tags: 3 hashtags

TEMPLATE 2 — "Myth vs Reality"
Hook: Common myth
Body: Bust myth, cite 1–2 sources, share a quick checklist
CTA: Invite disagreements
Tags: 3–4 hashtags
"""

# ========================= main.py =========================
from __future__ import annotations
import asyncio, json, os, sys
from datetime import datetime, timedelta
import yaml
import typer
from rich import print
from dotenv import load_dotenv
from auth import authorization_url, exchange_code_for_token
from research import fetch_feed_items
from storage import init_db, add_sources, list_sources, add_drafts, list_drafts, schedule_draft
from content_gen import draft_posts
from scheduler import run_scheduler

app = typer.Typer(help="LinkedIn Personal Branding AI Agent")

@app.command()
def init():
    """Initialize DB and show setup tips."""
    load_dotenv()
    init_db()
    print("[green]DB ready. Configure your .env and config.yaml next.[/green]")

@app.command()
def auth():
    """Start OAuth (manual step: paste the 'code' from redirect)."""
    url, state = authorization_url(["w_member_social", "openid", "profile", "email"])
    print("Open this URL, authorize, then copy the 'code' query param:")
    print(url)
    code = typer.prompt("Paste the 'code'")
    asyncio.run(exchange_code_for_token(code))
    print("[green]Token saved.[/green]")

@app.command()
def research(days: int = typer.Option(2, help="Look back window in days")):
    """Fetch fresh items from feeds configured in config.yaml."""
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    items = fetch_feed_items(cfg["research"]["feeds"], since_days=days)
    add_sources(items)
    print(f"Added {len(items)} new sources. Showing latest:")
    for it in list_sources(10):
        print(f"- {it.title} — {it.link}")

@app.command()
def plan(n: int = 3):
    """Generate N post drafts in brand voice from recent sources."""
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    sources = [s.dict() for s in list_sources(12)]
    drafts = draft_posts(cfg["brand"], sources, n=n)
    add_drafts(drafts)
    print("[bold]Drafts created:[/bold]")
    for d in list_drafts()[:n]:
        print("—\n" + d.text + "\n")

@app.command()
def list(status: str = typer.Option(None, help="Filter by status")):
    for d in list_drafts(status=status):
        print(f"[cyan]Draft #{d.id}[/cyan] status={d.status} when={d.scheduled_at}\n{d.text[:140]}…\n")

@app.command()
def schedule(id: int, when: str = typer.Option(..., help="ISO time e.g. 2025-08-14T09:30:00")):
    schedule_draft(id, when)
    print(f"Draft {id} scheduled at {when}")

@app.command()
def run_scheduler_cmd():
    asyncio.run(run_scheduler())

if __name__ == "__main__":
    app()
