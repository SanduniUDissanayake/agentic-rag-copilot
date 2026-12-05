"""Pure helpers for the Streamlit UI (no streamlit import, easy to test)."""
import ast
import re

# Copied from core.COMPANY_FILES so the UI does not import torch/llama-index.
COMPANY_FILES = {
    "BHP": "260818_bhpannualreport2026.pdf",
    "CBA": "CBA-2026-Annual-Report.pdf",
    "Telstra": "telstra-financial-results-and-annual-report-for-the-year-ended-30-jun-2026.pdf",
    "Woolworths": "woolworths-2026-annual-report.pdf",
}
_FILE_TO_COMPANY = {f: c for c, f in COMPANY_FILES.items()}

TOOL_LABELS = {
    "document_search": "Searched all four reports",
    "company_search": "Searched one company's report",
    "calculator": "Calculated",
}


def friendly_error(status_code, detail=None):
    """Short visitor-facing message. Never includes URLs or tracebacks."""
    detail_text = str(detail or "").lower()
    if status_code == 429:
        if "daily" in detail_text or not detail_text:
            return ("The daily demo limit has been reached. "
                    "Please try again tomorrow.")
        # Per-question token budget (also a 429 from the API).
        return ("That question needed more work than the demo allows. "
                "Try a narrower question, for example about one company.")
    if status_code == 503:
        return ("The model providers are busy right now. "
                "Please try again in a minute.")
    if status_code == 400:
        return "Please type a question first."
    if status_code is None:
        return ("The copilot service is starting up or unreachable. "
                "Please try again shortly.")
    return "Something went wrong while answering. Please try again."


# Narrow/no-break/thin spaces that some models (e.g. gpt-oss) put between
# numbers and units; in Inter they render almost invisibly ("$23,405 million").
_SPECIAL_SPACES = re.compile("[     ]")


def normalize_spaces(text):
    """Turn special spaces into normal ones and non-breaking hyphens into '-'."""
    return _SPECIAL_SPACES.sub(" ", str(text or "")).replace("‑", "-")


def escape_dollars(text):
    """Make every '$' literal for Streamlit Markdown (no KaTeX math).

    Any backslashes already in front of a '$' (e.g. the model wrote '\\$')
    are collapsed to exactly one, so the result is always '\\$'. A plain
    replace would turn '\\$' into '\\\\$', an escaped backslash followed by
    a live '$', which starts math mode and swallows the spaces.
    """
    return re.sub(r"\\*\$", r"\\$", str(text or ""))


def company_label(file_name):
    """Company name for a report file name; unknown files get a tidy stem."""
    name = str(file_name or "").strip()
    if name in _FILE_TO_COMPANY:
        return _FILE_TO_COMPANY[name]
    stem = re.sub(r"\.pdf$", "", name, flags=re.IGNORECASE)
    return stem or "Unknown report"


def stream_words(text):
    """Yield text word by word; joining the chunks gives back the exact text."""
    for match in re.finditer(r"^\s+|\S+\s*", text or ""):
        yield match.group(0)


# ---- Recent chats (kept in st.session_state only) ---------------------------
MAX_CHATS = 20
TITLE_LIMIT = 40
NEW_CHAT_TITLE = "New chat"


def chat_title(question, limit=TITLE_LIMIT):
    """First question as a one-line title of at most `limit` characters."""
    text = " ".join(str(question or "").split())
    if not text:
        return NEW_CHAT_TITLE
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def new_chat(chat_id):
    return {"id": chat_id, "title": NEW_CHAT_TITLE, "messages": []}


def save_chat(chats, chat, max_chats=MAX_CHATS):
    """Put `chat` first in the list (no duplicates), titled from its first
    question; empty chats are not kept. Returns the new list, at most
    `max_chats` long (oldest dropped)."""
    rest = [c for c in chats if c["id"] != chat["id"]]
    if not chat["messages"]:
        return rest[:max_chats]
    chat["title"] = chat_title(chat["messages"][0].get("q"))
    return ([chat] + rest)[:max_chats]


def delete_chat(chats, chat_id):
    return [c for c in chats if c["id"] != chat_id]


def find_chat(chats, chat_id):
    return next((c for c in chats if c["id"] == chat_id), None)


def describe_tool_call(name, args):
    """Readable (label, details) for a tool call from the API trace.

    `args` is the str() of a kwargs dict, e.g. "{'company': 'BHP', ...}".
    """
    label = TOOL_LABELS.get(name, name)
    try:
        parsed = ast.literal_eval(args) if args else {}
    except (ValueError, SyntaxError):
        parsed = None
    if isinstance(parsed, dict):
        details = " · ".join(f"{k}: {v}" for k, v in parsed.items())
    else:
        details = str(args or "")
    return label, details
