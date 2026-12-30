"""
02 - Build the retrievers.

Three, so the comparison is a real comparison:
  * BM25        - lexical, the classic sparse baseline
  * TF-IDF      - cosine over L2-normalised term weights
  * LSA         - truncated SVD of the TF-IDF matrix (300 dims): a dense vector
                  space built from the corpus itself, no external model needed
Each returns ranked chunk ids for a query. Pure numpy, no dependencies.
"""
import json, math, pathlib, re
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IDX = DATA / "index"
IDX.mkdir(exist_ok=True)

STOP = set("""a an the of to in for on and or is are was were be been being that this these those
as at by with from it its such any all if not no nor but than then so which who whom whose what when
where why how may must shall should would could can will""".split())


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9€%.\- ]", " ", text)
    toks = [t.strip(".-") for t in text.split()]
    return [t for t in toks if len(t) > 1 and t not in STOP]


def main() -> None:
    chunks = [json.loads(l) for l in open(DATA / "corpus.jsonl", encoding="utf-8")]
    docs = [tokenize(c["text"]) for c in chunks]

    vocab = {}
    for d in docs:
        for t in set(d):
            vocab.setdefault(t, len(vocab))
    V, N = len(vocab), len(docs)

    # document frequency
    df = np.zeros(V, dtype=np.float64)
    for d in docs:
        for t in set(d):
            df[vocab[t]] += 1

    # TF-IDF matrix (rows L2-normalised)
    tfidf = np.zeros((N, V), dtype=np.float32)
    for i, d in enumerate(docs):
        counts = {}
        for t in d:
            counts[vocab[t]] = counts.get(vocab[t], 0) + 1
        for j, c in counts.items():
            tfidf[i, j] = (1 + math.log(c)) * math.log((N + 1) / (df[j] + 1))
    norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    norms[norms == 0] = 1
    tfidf = tfidf / norms

    # BM25 statistics
    dl = np.array([len(d) for d in docs], dtype=np.float64)
    avgdl = dl.mean()
    idf = np.log((N - df + 0.5) / (df + 0.5) + 1)

    # LSA: truncated SVD of the TF-IDF matrix
    k = min(300, min(tfidf.shape) - 1)
    U, S, Vt = np.linalg.svd(tfidf, full_matrices=False)
    lsa_docs = U[:, :k] * S[:k]
    lsa_docs = lsa_docs / np.maximum(np.linalg.norm(lsa_docs, axis=1, keepdims=True), 1e-9)
    lsa_proj = Vt[:k, :].T

    np.savez_compressed(
        IDX / "index.npz",
        tfidf=tfidf, lsa_docs=lsa_docs, lsa_proj=lsa_proj,
        df=df, dl=dl, idf=idf,
    )
    (IDX / "vocab.json").write_text(json.dumps(vocab))
    (IDX / "meta.json").write_text(json.dumps({
        "chunks": N, "vocab": V, "avgdl": float(avgdl), "lsa_dims": k,
        "bm25": {"k1": 1.5, "b": 0.75},
    }, indent=2))
    print(json.dumps({"chunks": N, "vocab": V, "lsa_dims": k, "avgdl": round(avgdl, 1)}, indent=2))


if __name__ == "__main__":
    main()
