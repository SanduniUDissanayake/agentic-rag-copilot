"""Retriever that always adds a report's cover chunk (needs llama-index-core only)."""
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore

from llm.retrieval import add_cover


class CoverAwareRetriever(BaseRetriever):
    """Normal top-k retrieval plus the report's page-1 chunk (deduplicated).

    Company details such as the ABN often appear only on the cover, which
    rarely wins on similarity against long, topical pages.
    """

    def __init__(self, base, cover):
        super().__init__()
        self._base = base
        self._cover = cover

    def _retrieve(self, query_bundle):
        return add_cover(self._base.retrieve(query_bundle), self._cover,
                         lambda node: NodeWithScore(node=node, score=0.0))
