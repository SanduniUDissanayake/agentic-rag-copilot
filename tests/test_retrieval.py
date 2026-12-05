import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ingest import build_page_documents
from llm.providers import LLM_CONTEXT_WINDOW
from llm.retrieval import add_cover, find_cover_node

ROOT = Path(__file__).resolve().parent.parent
WOOL = "woolworths-2026-annual-report.pdf"


def node(node_id, file_name, page, start=0, text=""):
    return SimpleNamespace(node_id=node_id, text=text, start_char_idx=start,
                           metadata={"file_name": file_name, "page_label": str(page)})


def hit(n, score=0.5):
    return SimpleNamespace(node=n, score=score)


# ---- cover chunk always included for company_search -----------------------

def test_find_cover_node_picks_first_chunk_of_page_1_for_that_file():
    nodes = [
        node("w2", WOOL, 2),
        node("b1", "bhp.pdf", 1),
        node("w1b", WOOL, 1, start=500),
        node("w1a", WOOL, 1, start=0, text="ABN 88 000 014 675"),
    ]
    assert find_cover_node(nodes, WOOL).node_id == "w1a"


def test_find_cover_node_none_without_page_labels():
    old_style = [SimpleNamespace(node_id="x", metadata={"file_name": WOOL})]
    assert find_cover_node(old_style, WOOL) is None


def test_add_cover_appends_when_missing():
    cover = node("cover", WOOL, 1)
    out = add_cover([hit(node("a", WOOL, 7)), hit(node("b", WOOL, 9))], cover,
                    lambda n: hit(n, 0.0))
    assert [r.node.node_id for r in out] == ["a", "b", "cover"]


def test_add_cover_deduplicates():
    cover = node("cover", WOOL, 1)
    out = add_cover([hit(cover), hit(node("a", WOOL, 7))], cover, lambda n: hit(n, 0.0))
    assert [r.node.node_id for r in out] == ["cover", "a"]


def test_add_cover_without_cover_keeps_results():
    results = [hit(node("a", WOOL, 7))]
    assert add_cover(results, None, lambda n: hit(n)) == results


def test_cover_aware_retriever_adds_cover_to_top_k():
    pytest.importorskip("llama_index.core")
    from llama_index.core.schema import NodeWithScore, TextNode

    from llm.cover_retriever import CoverAwareRetriever

    cover = TextNode(id_="cover", text="WOOLWORTHS GROUP LIMITED ABN 88 000 014 675",
                     metadata={"file_name": WOOL, "page_label": "1"})
    top = [NodeWithScore(node=TextNode(id_=f"n{i}", text=f"page text {i}"), score=0.7)
           for i in range(3)]

    class FakeBase:
        def retrieve(self, query_bundle):
            return list(top)

    out = CoverAwareRetriever(FakeBase(), cover).retrieve("What is Woolworths Group's ABN?")
    assert [r.node.node_id for r in out] == ["n0", "n1", "n2", "cover"]

    top.append(NodeWithScore(node=cover, score=0.9))  # already retrieved: no duplicate
    out = CoverAwareRetriever(FakeBase(), cover).retrieve("Woolworths ABN")
    assert [r.node.node_id for r in out].count("cover") == 1


def test_company_search_top_k_is_five():
    """Static check (no imports): company_search keeps top-5 plus the cover."""
    tree = ast.parse((ROOT / "core.py").read_text(encoding="utf-8"))
    values = [n.value.value for n in ast.walk(tree)
              if isinstance(n, ast.Assign)
              and any(getattr(t, "id", None) == "COMPANY_TOP_K" for t in n.targets)]
    assert values == [5]


# ---- page_label on every chunk --------------------------------------------

def test_build_page_documents_labels_every_page_and_skips_blank():
    docs = build_page_documents(WOOL, ["cover ABN", "   ", "page three"])
    assert [m["page_label"] for _, m in docs] == ["1", "3"]
    assert all(m["file_name"] == WOOL and m["company"] == "Woolworths" for _, m in docs)


def test_built_index_has_page_label_on_every_chunk():
    docstore = ROOT / "storage" / "docstore.json"
    if not docstore.exists():
        pytest.skip("index not built here (storage/ is not in git)")
    data = json.loads(docstore.read_text(encoding="utf-8"))["docstore/data"]
    metas = [v["__data__"]["metadata"] for v in data.values()]
    assert metas and all(m.get("page_label") for m in metas)
    assert all(m.get("company") for m in metas)


# ---- context_window set for every provider ---------------------------------

LLM_CLASSES = {"GroqLLM": "Groq", "GoogleGenAI": "Gemini", "OpenAILike": "HuggingFace"}


def test_context_window_constant_is_explicit():
    assert LLM_CONTEXT_WINDOW == 32000


def test_every_llm_constructor_in_core_sets_context_window():
    """Static check (no imports): each provider's constructor passes context_window."""
    tree = ast.parse((ROOT / "core.py").read_text(encoding="utf-8"))
    calls = [c for c in ast.walk(tree)
             if isinstance(c, ast.Call) and getattr(c.func, "id", None) in LLM_CLASSES]
    assert {c.func.id for c in calls} == set(LLM_CLASSES)
    for c in calls:
        kw = {k.arg: k.value for k in c.keywords}
        assert "context_window" in kw, f"{c.func.id} has no context_window"
        assert ast.unparse(kw["context_window"]) == "LLM_CONTEXT_WINDOW"


def test_get_llm_context_window_runtime(monkeypatch):
    """Full check where the app's dependencies exist (skipped in CI)."""
    pytest.importorskip("torch")
    pytest.importorskip("llama_index.llms.google_genai")
    for var in ("GROQ_API_KEY", "GEMINI_API_KEY", "HF_TOKEN"):
        monkeypatch.setenv(var, "dummy-key-for-test")
    import core
    for provider in ("Groq", "Gemini", "HuggingFace"):
        assert core.get_llm(provider).metadata.context_window == LLM_CONTEXT_WINDOW
