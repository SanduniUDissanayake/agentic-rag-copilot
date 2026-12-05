"""Provider selection and failover.

Pure logic with no LLM libraries, so it can be unit-tested in CI.
"""
import os

KNOWN_PROVIDERS = ("Groq", "Gemini", "HuggingFace")
PROVIDER_KEYS = {
    "Groq": "GROQ_API_KEY",
    "Gemini": "GEMINI_API_KEY",
    "HuggingFace": "HF_TOKEN",
}
DEFAULT_PROVIDERS = "Groq,Gemini"

# Explicit window for every provider: llama-index falls back to 3,900 tokens,
# which makes the query engine split retrieved chunks over several refine calls
# (an early "not found" answer can then stick). 32k is conservative for all
# three providers' models.
LLM_CONTEXT_WINDOW = 32000


def _env(env):
    return os.environ if env is None else env


def parse_providers(raw):
    """'groq, HuggingFace' -> ['Groq', 'HuggingFace'] (case-insensitive, no dupes)."""
    by_lower = {p.lower(): p for p in KNOWN_PROVIDERS}
    out = []
    for part in str(raw or "").split(","):
        name = part.strip()
        if not name:
            continue
        canonical = by_lower.get(name.lower())
        if canonical is None:
            print(f"[copilot] ignoring unknown provider in PROVIDERS: {name}", flush=True)
        elif canonical not in out:
            out.append(canonical)
    return out


def provider_list(env=None):
    """Failover order from the PROVIDERS env var (default 'Groq,Gemini')."""
    return parse_providers(_env(env).get("PROVIDERS", DEFAULT_PROVIDERS))


def has_key(provider, env=None):
    key_var = PROVIDER_KEYS.get(provider)
    return bool(key_var and str(_env(env).get(key_var, "")).strip())


def configured_providers(env=None):
    """Providers from PROVIDERS that also have an API key set."""
    return [p for p in provider_list(env) if has_key(p, env)]


def failover_order(preferred, providers):
    """Put the preferred provider first, if it is one of `providers`."""
    order = list(providers)
    if preferred in order:
        order.remove(preferred)
        order.insert(0, preferred)
    return order


async def run_failover(order, attempt, *, env=None, run_id="", fatal=()):
    """Call `await attempt(provider)` for each provider until one succeeds.

    Providers without an API key are skipped. Exceptions in `fatal` (e.g.
    BudgetExceeded) are re-raised at once instead of falling back.
    """
    errors = []
    tag = f"[copilot] {run_id}".rstrip()
    for provider in order:
        if not has_key(provider, env):
            print(f"[copilot] skipping {provider}: no key", flush=True)
            continue
        print(f"{tag} trying {provider}", flush=True)
        try:
            return await attempt(provider)
        except fatal:
            raise
        except Exception as e:
            print(f"{tag} {provider} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
            errors.append(f"{provider}: {str(e)[:200]}")
    if not errors:
        raise RuntimeError("No model provider is configured (missing API keys).")
    raise RuntimeError("All providers failed. " + " | ".join(errors))
