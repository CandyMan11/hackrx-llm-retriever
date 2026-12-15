"""Document chunking with page and source provenance.

The FastAPI path still chunks inside ``main.py``. This package is the shared
ingestion step the graph is built from.
"""

from ingestion.chunking import chunk_pages, document_id_from_bytes

__all__ = ["chunk_pages", "document_id_from_bytes"]
