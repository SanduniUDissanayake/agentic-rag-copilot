"""Token ledger: appends one JSON line per LLM call."""
import json
import threading
import time
from collections import defaultdict
from pathlib import Path

DEFAULT_PATH = Path("ledger") / "usage.jsonl"
_lock = threading.Lock()


def record(agent, provider, model, prompt_tokens, completion_tokens,
           run_id="adhoc", cached=False, path=DEFAULT_PATH):
    """Append one usage entry and return it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": time.time(),
        "run_id": run_id,
        "agent": agent,
        "provider": provider,
        "model": model,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(prompt_tokens) + int(completion_tokens),
        "cached": bool(cached),
    }
    with _lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    return entry


def summarize(path=DEFAULT_PATH):
    """Return totals grouped by 'agent|model'."""
    path = Path(path)
    if not path.exists():
        return {}
    totals = defaultdict(
        lambda: {"calls": 0, "prompt_tokens": 0,
                 "completion_tokens": 0, "total_tokens": 0}
    )
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        t = totals[f"{e['agent']}|{e['model']}"]
        t["calls"] += 1
        t["prompt_tokens"] += e["prompt_tokens"]
        t["completion_tokens"] += e["completion_tokens"]
        t["total_tokens"] += e["total_tokens"]
    return dict(totals)
