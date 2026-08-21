from __future__ import annotations

from part3.build_index import retrieve
from part3.knowledge_base import RETRIEVAL_ANSWER_KEY


def compute_doc_level_metrics(query: str, relevant_docs: list[str]):
    hits = retrieve(query, top_k=3)
    seen = []
    for hit in hits:
        if hit['doc_id'] not in seen:
            seen.append(hit['doc_id'])
    relevant_set = set(relevant_docs)
    retrieved_set = set(seen)
    precision = len(relevant_set & retrieved_set) / max(len(retrieved_set), 1)
    recall = len(relevant_set & retrieved_set) / max(len(relevant_set), 1)
    return {
        'query': query,
        'relevant': relevant_docs,
        'retrieved': seen,
        'precision@3': precision,
        'recall@3': recall,
    }


def main():
    rows = []
    for query, relevant in RETRIEVAL_ANSWER_KEY.items():
        rows.append(compute_doc_level_metrics(query, relevant))
    precision_avg = sum(r['precision@3'] for r in rows) / len(rows)
    recall_avg = sum(r['recall@3'] for r in rows) / len(rows)
    print('Per-query document-level Precision@3 / Recall@3:')
    for row in rows:
        print(row)
    print(f'Average Precision@3: {precision_avg:.4f}')
    print(f'Average Recall@3: {recall_avg:.4f}')


if __name__ == '__main__':
    main()
