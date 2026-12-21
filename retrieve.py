"""TF-IDF search over NCERT Biology passages (RAG Under Pressure, Task 04).

Standard library only. Each passage is one document. A question is scored
against every passage with cosine similarity of TF-IDF vectors.
"""
import argparse
import json
import math
import re
import sys
from collections import Counter

# Very common words carry no meaning for search.
STOPWORDS = set(
    "a an and are as at be been by can do does for from has have how in into is it its "
    "of on or that the their there these this to was were what when where which who why "
    "will with".split()
)
TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Index:
    """Vocabulary and IDF weights are learned once from the passage text."""

    def __init__(self, passages):
        self.passages = passages
        counts = [Counter(tokenize(p["text"])) for p in passages]
        df = Counter(term for c in counts for term in c)
        n = len(passages)
        # Smoothed IDF: rare words get a bigger weight, never zero or negative.
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self.vectors = [self._weigh(c) for c in counts]

    def _weigh(self, counts):
        # Sublinear term frequency (1 + log tf), times IDF, then length 1.
        vec = {t: (1 + math.log(c)) * self.idf[t] for t, c in counts.items() if t in self.idf}
        norm = math.sqrt(sum(w * w for w in vec.values()))
        return {t: w / norm for t, w in vec.items()} if norm else {}

    def search(self, question, k=3):
        q = self._weigh(Counter(tokenize(question)))
        scored = []
        for passage, vec in zip(self.passages, self.vectors):
            # Cosine similarity: both vectors have length 1, so it is a dot product.
            score = sum(w * vec[t] for t, w in q.items() if t in vec)
            if score > 0:
                scored.append((score, passage))
        # Highest score first. Equal scores are ordered by passage ID.
        scored.sort(key=lambda s: (-s[0], s[1]["passage_id"]))
        return scored[:k]


def preview(text, n=110):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rstrip() + "..."


def show(question_id, question, hits):
    print(f"\n[{question_id}] {question}")
    if not hits:
        print("  no matches")
    for rank, (score, p) in enumerate(hits, 1):
        print(f"  {rank}. {p['passage_id']}  score={score:.4f}  doc={p['document_id']}")
        print(f"     pages: {', '.join(p['source_page_ids'])}")
        print(f"     {preview(p['text'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--passages", required=True, help="passages JSONL file")
    ap.add_argument("--queries", help="JSONL with question_id and question")
    ap.add_argument("--ask", help="one question typed on the command line")
    ap.add_argument("--k", type=int, default=3, help="results per question (default 3)")
    ap.add_argument("--output", help="write ranked passage IDs as JSONL")
    args = ap.parse_args()
    if args.k < 1:
        sys.exit("--k must be at least 1")
    if not (args.queries or args.ask):
        sys.exit("give --queries or --ask")

    index = Index(read_jsonl(args.passages))
    queries = read_jsonl(args.queries) if args.queries else []
    if args.ask:
        queries.append({"question_id": "ask", "question": args.ask})

    rows = []
    for q in queries:
        hits = index.search(q["question"], args.k)
        show(q["question_id"], q["question"], hits)
        rows.append({"question_id": q["question_id"], "passage_ids": [p["passage_id"] for _, p in hits]})

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"\nWrote {len(rows)} rankings to {args.output}")


if __name__ == "__main__":
    main()
