from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"

print(f"Caching embedding model: {EMBEDDING_MODEL}")
SentenceTransformer(EMBEDDING_MODEL)
print("Embedding model cached.")
