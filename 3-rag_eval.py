"""Tiny RAG retrieval and answer-grounding eval harness (standard library only).

Retriever: BM25 over a small synthetic corpus.
Metrics: recall@k, MRR, and a simple faithfulness proxy (share of answer
content words that appear in the retrieved context).
"""
import json
import math
import re
import sys
from collections import Counter

STOP = set("a an the of to in on for and or is are was were be by with as at it its this that from".split())


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.ids = [d["id"] for d in docs]
        self.toks = [tokenize(d["text"]) for d in docs]
        self.k1, self.b = k1, b
        self.avgdl = sum(len(t) for t in self.toks) / max(len(self.toks), 1)
        df = Counter()
        for t in self.toks:
            df.update(set(t))
        n = len(self.toks)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def search(self, query, k=3):
        q = tokenize(query)
        scores = []
        for i, toks in enumerate(self.toks):
            tf = Counter(toks)
            s = 0.0
            for w in q:
                if w not in tf:
                    continue
                f = tf[w]
                denom = f + self.k1 * (1 - self.b + self.b * len(toks) / (self.avgdl or 1))
                s += self.idf.get(w, 0) * f * (self.k1 + 1) / denom
            scores.append((s, self.ids[i]))
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [(i, s) for s, i in scores[:k] if s > 0]


def recall_at_k(ranked, relevant, k):
    return 1.0 if set(ranked[:k]) & set(relevant) else 0.0


def reciprocal_rank(ranked, relevant):
    for pos, doc_id in enumerate(ranked, 1):
        if doc_id in relevant:
            return 1.0 / pos
    return 0.0


def faithfulness(answer, context):
    ans = set(tokenize(answer))
    if not ans:
        return 0.0
    ctx = set(tokenize(context))
    return len(ans & ctx) / len(ans)


def evaluate(corpus, questions, k=3):
    index = BM25(corpus)
    by_id = {d["id"]: d["text"] for d in corpus}
    rows = []
    for q in questions:
        hits = [i for i, _ in index.search(q["question"], k)]
        ctx = " ".join(by_id[i] for i in hits)
        rows.append({
            "question": q["question"],
            "retrieved": hits,
            "recall": recall_at_k(hits, q["relevant"], k),
            "rr": reciprocal_rank(hits, q["relevant"]),
            "faith": faithfulness(q["reference_answer"], ctx),
        })
    n = len(rows)
    summary = {
        f"recall@{k}": sum(r["recall"] for r in rows) / n,
        "mrr": sum(r["rr"] for r in rows) / n,
        "faithfulness": sum(r["faith"] for r in rows) / n,
        "n": n,
    }
    return summary, rows


def main(argv):
    data = json.load(open(argv[1] if len(argv) > 1 else "sample_data.json"))
    summary, rows = evaluate(data["corpus"], data["questions"])
    for r in rows:
        flag = "ok  " if r["recall"] else "MISS"
        print(f"{flag} rr={r['rr']:.2f} faith={r['faith']:.2f} {r['question']}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv)
