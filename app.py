import html
import os
import time
import uuid

import requests
import streamlit as st

from ui_assets import LOGO_SVG
from ui_helpers import (
    company_label,
    describe_tool_call,
    escape_dollars,
    delete_chat,
    find_chat,
    friendly_error,
    new_chat,
    normalize_spaces,
    save_chat,
    stream_words,
)

API_URL = os.getenv("API_URL", "http://localhost:8001")
REPO_URL = "https://github.com/SanduniUDissanayake/agentic-rag-copilot"
STREAM_SECONDS = 2.0  # total cap for the word-by-word answer reveal

st.set_page_config(
    page_title="Annual Report Copilot",
    page_icon=":material/query_stats:",
    layout="centered",
    initial_sidebar_state="auto",  # collapsed on small screens
)

FALLBACK_DOCS = [
    {"company": "BHP", "sector": "Mining"},
    {"company": "CBA", "sector": "Banking"},
    {"company": "Telstra", "sector": "Telecommunications"},
    {"company": "Woolworths", "sector": "Retail"},
]


def esc(text):
    """Normal spaces, and '$' amounts never read as LaTeX math by Markdown."""
    return escape_dollars(normalize_spaces(text))


def h(text):
    """HTML-escape for st.html (and neutralise '$' just in case)."""
    return html.escape(str(text)).replace("$", "&#36;")


# --------------------------------------------------------------------------- #
# Styles
# --------------------------------------------------------------------------- #
CSS = """
<style>
/* Chrome: hide menu, deploy button, footer and the top colour bar */
#MainMenu, footer, [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"], [data-testid="stDecoration"] { display: none !important; }
[data-testid="stHeader"] { background: transparent; }

/* Centered column */
[data-testid="stMainBlockContainer"] { max-width: 820px; padding-top: 2.2rem; padding-bottom: 6rem; }
[data-testid="stBottomBlockContainer"] { max-width: 820px; }

/* Header */
.arc-header { display: flex; align-items: center; gap: .7rem; margin: .2rem 0 .3rem; }
.arc-header svg { width: 36px; height: 36px; flex: none; }
.arc-header .arc-title { font-size: 1.35rem; font-weight: 700; }
.arc-pitch { color: #A3A9BA; margin: 0 0 1.1rem; font-size: .98rem; }
.arc-after-intro { animation: arcHeaderIn .6s ease 2.0s both; }
@keyframes arcHeaderIn { from { opacity: 0; transform: translateY(-6px); } to { opacity: 1; transform: none; } }

/* Knowledge base cards */
.arc-doc-head { display: flex; justify-content: space-between; align-items: baseline; gap: .5rem; }
.arc-doc-co { font-weight: 650; font-size: 1.05rem; }
.arc-doc-meta { color: #A3A9BA; font-size: .82rem; }
.arc-chips { display: flex; flex-wrap: wrap; gap: .35rem; margin: .45rem 0 .1rem; }
.arc-chip { font-size: .74rem; padding: .14rem .55rem; border-radius: 999px;
            background: #222838; color: #C9CEDD; border: 1px solid #2E3548; white-space: nowrap; }
.arc-chip-accent { background: rgba(124,140,255,.14); color: #B8C0FF; border-color: rgba(124,140,255,.35); }
.arc-chip-warn { background: rgba(255,184,77,.12); color: #FFCF85; border-color: rgba(255,184,77,.35); }

/* Chat bubbles: user on the right, tinted. Custom :material/ avatars all get
   data-testid="stChatMessageAvatarCustom", so select on the content's
   aria-label ("Chat message from user" / "... assistant") instead. */
[data-testid="stChatMessage"] { background: transparent; padding: .6rem .2rem; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {
    flex-direction: row-reverse; }
[data-testid="stChatMessageContent"][aria-label="Chat message from user"] {
    background: #1E2433; border: 1px solid #2A3142; border-radius: 1.1rem 1.1rem .3rem 1.1rem;
    padding: .55rem .95rem; max-width: 85%; margin-left: auto; flex: 0 1 auto; }

/* Assistant text: plain spacing and numerals so "$23,405 million" never looks squeezed */
[data-testid="stChatMessageContent"][aria-label="Chat message from assistant"],
[data-testid="stChatMessageContent"][aria-label="Chat message from assistant"] :is(p, li, strong, b) {
    letter-spacing: normal; font-feature-settings: normal; font-variant-numeric: normal; }
[data-testid="stChatMessageContent"][aria-label="Chat message from assistant"] :is(strong, b) {
    word-spacing: 0.1em; }

/* Agent trace */
.arc-step { display: flex; gap: .65rem; padding: .35rem 0; }
.arc-step-n { flex: none; width: 1.5rem; height: 1.5rem; border-radius: 50%; background: #2A3142;
              color: #C9CEDD; font-size: .78rem; display: flex; align-items: center; justify-content: center; }
.arc-step-label { font-weight: 600; font-size: .9rem; }
.arc-step-args { color: #A3A9BA; font-size: .84rem; word-break: break-word; }

/* Source cards */
.arc-src { border: 1px solid #2A3142; border-radius: .8rem; padding: .7rem .85rem; margin: .5rem 0; background: #141824; }
.arc-src-head { display: flex; gap: .5rem; align-items: center; font-size: .86rem; }
.arc-src-co { font-weight: 650; }
.arc-src-page { color: #A3A9BA; }
.arc-src-score { margin-left: auto; color: #A3A9BA; font-variant-numeric: tabular-nums; }
.arc-bar { height: 4px; background: #232938; border-radius: 4px; margin: .45rem 0 .55rem; overflow: hidden; }
.arc-bar > div { height: 100%; background: linear-gradient(90deg, #6D5DFC, #22C1C3); border-radius: 4px; }
.arc-src-text { font-size: .85rem; color: #C9CEDD; line-height: 1.5; }

/* Sidebar status dot */
.arc-status { display: flex; align-items: center; gap: .45rem; font-size: .85rem; color: #A3A9BA; }
.arc-dot { width: .55rem; height: .55rem; border-radius: 50%; }

/* Intro overlay: shown once per session, pure CSS */
.arc-intro { position: fixed; inset: 0; z-index: 1000000; display: flex; align-items: center;
             justify-content: center; pointer-events: none;
             background: radial-gradient(60% 50% at 50% 45%, #1A1F33 0%, #0E1117 70%);
             animation: arcIntroFade 2.5s ease-in-out forwards; }
.arc-intro-mark { display: flex; flex-direction: column; align-items: center; gap: 1rem;
                  animation: arcIntroMove 2.5s cubic-bezier(.65, 0, .35, 1) forwards; }
.arc-intro-mark svg { width: 104px; height: 104px; filter: drop-shadow(0 12px 32px rgba(109,93,252,.35)); }
.arc-intro-title { font-size: 2.1rem; font-weight: 700; color: #E6E8EF; }
@keyframes arcIntroMove {
    0%   { opacity: 0; transform: translateY(14px) scale(.92); }
    20%  { opacity: 1; transform: translateY(0) scale(1); }
    55%  { opacity: 1; transform: translateY(0) scale(1); }
    100% { opacity: 0; transform: translateY(-40vh) scale(.34); }
}
@keyframes arcIntroFade {
    0%, 55% { opacity: 1; visibility: visible; }
    100%    { opacity: 0; visibility: hidden; }
}
@media (prefers-reduced-motion: reduce) {
    .arc-intro { display: none !important; }
    .arc-after-intro { animation: none; }
}
</style>
"""

INTRO_HTML = (
    '<div class="arc-intro" aria-hidden="true"><div class="arc-intro-mark">'
    f'{LOGO_SVG}<div class="arc-intro-title">Annual Report Copilot</div>'
    "</div></div>"
)


# --------------------------------------------------------------------------- #
# API calls (failures are never cached, never shown raw)
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=600, show_spinner=False)
def _get_json_cached(path, ttl_bucket, nonce=0):
    resp = requests.get(f"{API_URL}{path}", timeout=5)
    resp.raise_for_status()
    return resp.json()


def get_json(path, ttl=600, nonce=0):
    """GET an API path; returns None on any failure (exceptions are not cached).

    A new `nonce` forces a fresh request inside the same ttl window.
    """
    try:
        return _get_json_cached(path, int(time.time() // ttl), nonce)
    except Exception:
        return None


def fetch_documents():
    docs = get_json("/documents", ttl=600)
    return docs if isinstance(docs, list) and docs else None


DEFAULT_PROVIDERS = ["Groq", "Gemini"]


def api_health():
    """(online, providers): providers configured on the API with keys set."""
    data = get_json("/health", ttl=15)
    if not isinstance(data, dict):
        return False, []
    providers = data.get("providers")
    if not isinstance(providers, list):
        providers = []
    return True, [str(p) for p in providers]


def usage_today(nonce=0):
    data = get_json("/usage/today", ttl=10, nonce=nonce)
    if not isinstance(data, dict):
        return None
    used, limit = data.get("used"), data.get("limit")
    if not isinstance(used, (int, float)) or not isinstance(limit, (int, float)) or limit <= 0:
        return None
    return used, limit


def ask_api(question, provider):
    """Return (response_dict, None) or (None, friendly message)."""
    try:
        resp = requests.post(
            f"{API_URL}/query",
            json={"question": question, "provider": provider},
            timeout=180,
        )
    except requests.RequestException:
        return None, friendly_error(None)
    if resp.ok:
        try:
            return resp.json(), None
        except ValueError:
            return None, friendly_error(resp.status_code)
    detail = None
    try:
        body = resp.json()
        if isinstance(body, dict):
            detail = body.get("detail")
    except ValueError:
        pass
    return None, friendly_error(resp.status_code, detail)


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def chips_html(items, extra_class=""):
    spans = "".join(
        f'<span class="arc-chip {cls}">{h(text)}</span>' for text, cls in items
    )
    return f'<div class="arc-chips {extra_class}">{spans}</div>'


def render_header(after_intro=False):
    cls = "arc-header arc-after-intro" if after_intro else "arc-header"
    st.html(f'<div class="{cls}">{LOGO_SVG}<span class="arc-title">Annual Report Copilot</span></div>')


def render_meta(r):
    items = []
    provider = r.get("provider")
    if provider:
        if r.get("fallback_used"):
            items.append((f"{provider} · fallback", "arc-chip-warn"))
        else:
            items.append((provider, "arc-chip-accent"))
    latency = r.get("latency_s")
    if isinstance(latency, (int, float)):
        items.append((f"{latency:.1f} s", ""))
    usage = r.get("usage")
    if isinstance(usage, dict) and usage.get("total_tokens"):
        items.append((
            f"{usage.get('prompt_tokens', 0):,} in · {usage.get('completion_tokens', 0):,} out tokens",
            "",
        ))
    if items:
        st.html(chips_html(items))


def render_trace(r):
    calls = r.get("tool_calls") or []
    if not calls:
        return
    with st.expander("How the agent got this answer"):
        rows = []
        for i, c in enumerate(calls, 1):
            label, details = describe_tool_call(c.get("name", ""), c.get("args", ""))
            rows.append(
                f'<div class="arc-step"><div class="arc-step-n">{i}</div><div>'
                f'<div class="arc-step-label">{h(label)}</div>'
                f'<div class="arc-step-args">{h(details)}</div></div></div>'
            )
        st.html("".join(rows))


def render_sources(r):
    sources = r.get("sources") or []
    if not sources:
        return
    with st.expander("Sources"):
        cards = []
        for s in sources:
            score = float(s.get("score") or 0.0)
            width = max(0.0, min(score, 1.0)) * 100
            page = s.get("page")
            page_html = f'<span class="arc-src-page">p. {h(page)}</span>' if page else ""
            # Plain text: collapse whitespace so stray "-" lines stay harmless.
            text = " ".join(str(s.get("text", "")).split())
            cards.append(
                '<div class="arc-src"><div class="arc-src-head">'
                f'<span class="arc-src-co">{h(company_label(s.get("file")))}</span>{page_html}'
                f'<span class="arc-src-score">similarity {score:.2f}</span></div>'
                f'<div class="arc-bar"><div style="width:{width:.0f}%"></div></div>'
                f'<div class="arc-src-text">{h(text)}</div></div>'
            )
        st.html("".join(cards))


def paced(chunks, total=STREAM_SECONDS):
    chunks = list(chunks)
    delay = min(0.035, total / max(len(chunks), 1))
    for chunk in chunks:
        yield chunk
        time.sleep(delay)


def render_answer(item, stream=False):
    if item.get("error"):
        st.warning(item["error"], icon=":material/info:")
        return
    r = item["r"]
    answer = esc(r.get("answer", ""))
    if stream:
        st.write_stream(paced(stream_words(answer)))
    else:
        st.markdown(answer)
    render_meta(r)
    render_trace(r)
    render_sources(r)


def doc_card(doc, key):
    """One knowledge-base card; returns the example question if clicked."""
    with st.container(border=True):
        meta = " · ".join(
            str(x) for x in (doc.get("sector"), doc.get("fiscal_year"),
                             f"{doc['pages']} pages" if doc.get("pages") else None) if x
        )
        topics = [(t, "") for t in doc.get("ask_about", [])]
        st.html(
            f'<div class="arc-doc-head"><span class="arc-doc-co">{h(doc.get("company", ""))}</span>'
            f'<span class="arc-doc-meta">{h(meta)}</span></div>'
            + (chips_html(topics) if topics else "")
        )
        example = doc.get("example_question")
        if example and st.button(esc(example), key=key, icon=":material/arrow_outward:",
                                 type="tertiary"):
            return example
    return None


def knowledge_base(docs, compact=False, key_prefix="kb"):
    """Render the report list; returns a clicked example question or None."""
    clicked = None
    if docs is None:
        st.markdown("\n".join(f"- **{d['company']}** ({d['sector']}), FY2026 annual report"
                              for d in FALLBACK_DOCS))
        return None
    if compact:
        for i, d in enumerate(docs):
            clicked = doc_card(d, f"{key_prefix}_{i}") or clicked
        return clicked
    cols = st.columns(2)
    for i, d in enumerate(docs):
        with cols[i % 2]:
            clicked = doc_card(d, f"{key_prefix}_{i}") or clicked
    return clicked


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.html(CSS)

def _new_id():
    return uuid.uuid4().hex[:8]


# Chats live in session_state only: nothing is stored on the server or on disk.
if "chats" not in st.session_state:
    st.session_state.chats = []          # saved chats, most recent first (max 20)
    st.session_state.current = new_chat(_new_id())
    st.session_state.usage_nonce = 0     # bumped after each answer to refresh usage
first_visit = not st.session_state.get("intro_shown", False)
if first_visit:
    st.html(INTRO_HTML)
    st.session_state.intro_shown = True


def start_new_chat():
    st.session_state.chats = save_chat(st.session_state.chats, st.session_state.current)
    st.session_state.current = new_chat(_new_id())


def open_chat(chat_id):
    st.session_state.chats = save_chat(st.session_state.chats, st.session_state.current)
    chat = find_chat(st.session_state.chats, chat_id)
    if chat is not None:
        st.session_state.current = chat


def remove_chat(chat_id):
    st.session_state.chats = delete_chat(st.session_state.chats, chat_id)
    if st.session_state.current["id"] == chat_id:
        st.session_state.current = new_chat(_new_id())


history = st.session_state.current["messages"]
clicked = None
docs = fetch_documents()

# Sidebar
with st.sidebar:
    st.button("New chat", icon=":material/add:", width="stretch",
              disabled=not history, on_click=start_new_chat)
    chats = st.session_state.chats
    if chats:
        st.caption("Recent chats")
        active_id = st.session_state.current["id"]
        for chat in chats:
            title_col, del_col = st.columns([6, 1], vertical_alignment="center", gap="small")
            with title_col:
                st.button(chat["title"], key=f"chat_{chat['id']}", width="stretch",
                          type="primary" if chat["id"] == active_id else "tertiary",
                          on_click=open_chat, args=(chat["id"],), help=chat["title"])
            with del_col:
                st.button("", key=f"del_{chat['id']}", icon=":material/close:",
                          type="tertiary", help="Delete this chat",
                          on_click=remove_chat, args=(chat["id"],))
    st.caption("Chats are kept only while this page is open.")
    online, providers = api_health()
    st.subheader("Settings")
    preferred = st.radio(
        "Preferred model provider", providers or DEFAULT_PROVIDERS,
        help="If the preferred provider fails, the next configured one answers instead.",
    )
    if online and not providers:
        st.caption("No model provider is configured on the server.")
    # Filled at the end of the script, after any new answer is stored.
    usage_slot = st.empty()
    if history:
        with st.expander("Knowledge base", icon=":material/library_books:"):
            clicked = knowledge_base(docs, compact=True, key_prefix="kb_side") or clicked
    st.html(
        f'<div class="arc-status"><span class="arc-dot" style="background:'
        f'{"#3DD68C" if online else "#F2555A"}"></span>'
        f'{"API online" if online else "API offline"}</div>'
    )

# Header
if history:
    left, right = st.columns([5, 1], vertical_alignment="center")
    with left:
        render_header()
    with right:
        st.button("New chat", key="new_chat_main", icon=":material/add:", type="tertiary",
                  on_click=start_new_chat)
else:
    render_header(after_intro=first_visit)
    st.html('<p class="arc-pitch">Ask questions about four 2026 Australian annual reports. '
            "The agent searches the reports, cites passages and uses a calculator "
            "instead of guessing.</p>")
    st.markdown("##### What's in the knowledge base")
    clicked = knowledge_base(docs, key_prefix="kb_main") or clicked

# Conversation
for item in history:
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(esc(item["q"]))
    with st.chat_message("assistant", avatar=":material/query_stats:"):
        if item["r"] is None and item["error"] is None:
            with st.spinner("Searching the reports..."):
                item["r"], item["error"] = ask_api(item["q"], preferred)
            st.session_state.usage_nonce += 1  # tokens were just spent: refetch usage
        render_answer(item, stream=not item["streamed"])
        item["streamed"] = True

st.caption(f"Research and demonstration only. Not financial advice. · [Source on GitHub]({REPO_URL})")

# Usage bar last, so it already includes the answer produced in this run.
usage = usage_today(st.session_state.usage_nonce)
if usage:
    used, limit = usage
    with usage_slot.container():
        st.caption("Demo usage today")
        st.progress(min(used / limit, 1.0), text=f"{used:,.0f} / {limit:,.0f} tokens")

question = st.chat_input("Ask about the annual reports...") or clicked
if question and question.strip():
    history.append({"q": question.strip(), "r": None, "error": None, "streamed": False})
    # Saved straight away so it shows (highlighted) under Recent chats.
    st.session_state.chats = save_chat(st.session_state.chats, st.session_state.current)
    st.rerun()
