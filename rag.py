"""Small schema catalog: exact cosine search and Okapi BM25."""
import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen


def catalog():
    docs = [json.loads(p.read_text()) for p in sorted(Path(__file__).with_name("document").glob("*.json"))]
    return {d["table_name"]: d for d in docs}


def ollama(endpoint, **payload):
    with urlopen("http://127.0.0.1:11434/api/" + endpoint,
                 data=json.dumps(payload).encode(), timeout=120) as response:
        return json.load(response)


def embed(texts):
    return ollama("embed", model="nomic-embed-text", input=texts)["embeddings"]


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25(query, texts):
    docs = [Counter(tokens(t)) for t in texts]
    avg = sum(d.total() for d in docs) / len(docs)
    scores = [0.0] * len(docs)
    for term in set(tokens(query)):
        df = sum(term in d for d in docs)
        idf = math.log(1 + (len(docs) - df + .5) / (df + .5))
        for i, d in enumerate(docs):
            tf = d[term]
            scores[i] += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * d.total() / avg))
    return scores


def cosine(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


def fuse(rankings, c=60):
    scores = Counter()
    for weight, names in rankings:
        for rank, name in enumerate(names, 1):
            scores[name] += weight / (rank + c)
    return scores.most_common()


class Retriever:
    def __init__(self, docs, encoder=embed):
        self.docs = docs
        self.texts = [json.dumps(d) for d in docs.values()]
        self.encoder = encoder
        self.vectors = encoder(["search_document: " + t for t in self.texts]) if encoder else None

    def search(self, question, mode="hybrid"):
        def rank(scores, positive=False):
            pairs = zip(self.docs, scores, strict=True)
            return [n for n, s in sorted(pairs, key=lambda p: -p[1]) if not positive or s > 0]

        lexical = rank(bm25(question, self.texts), True)
        if mode == "bm25":
            return fuse([(1, lexical)])
        q = self.encoder(["search_query: " + question])[0]
        dense = rank([cosine(q, v) for v in self.vectors])
        if mode == "dense":
            return fuse([(1, dense)])
        return fuse([(.6, dense), (.4, lexical)])
