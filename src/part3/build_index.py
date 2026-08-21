from __future__ import annotations

import json
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from part3.knowledge_base import POLICY_DOCS, chunk_documents

MODEL_PATH = ROOT / 'models' / 'policy_chunks.json'
INDEX_PATH = ROOT / 'models' / 'policy_index.faiss'


def build_index(force_rebuild: bool = False):
    if INDEX_PATH.exists() and MODEL_PATH.exists() and not force_rebuild:
        return INDEX_PATH, MODEL_PATH

    chunks = chunk_documents(POLICY_DOCS)
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    embeddings = model.encode([chunk['text'] for chunk in chunks], convert_to_numpy=True, normalize_embeddings=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype('float32'))
    faiss.write_index(index, str(INDEX_PATH))
    MODEL_PATH.write_text(json.dumps({'chunks': chunks}, ensure_ascii=False), encoding='utf-8')
    return INDEX_PATH, MODEL_PATH


def retrieve(query: str, top_k: int = 3):
    index_path, meta_path = build_index()
    chunks_payload = json.loads(meta_path.read_text(encoding='utf-8'))['chunks']
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    query_vector = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype('float32')
    index = faiss.read_index(str(index_path))
    scores, indices = index.search(query_vector, top_k)

    hits = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = chunks_payload[int(idx)]
        hits.append({
            'chunk_id': chunk['chunk_id'],
            'doc_id': chunk['doc_id'],
            'title': chunk['title'],
            'text': chunk['text'],
            'score': float(score),
        })
    return hits


if __name__ == '__main__':
    hits = retrieve('How quickly do COD refunds arrive after return approval?')
    print(hits)
