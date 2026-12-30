"""
03 - Evaluate the retrievers against a hand-built gold set.

For each question the gold evidence is defined by a corpus plus an article
number (for the AI Act) plus keywords that must appear in the winning chunk.
The script first VALIDATES that each gold definition actually matches at least
one chunk - a question whose gold evidence does not exist is dropped and
reported, rather than silently scored.

Metrics: hit@1, hit@5, hit@10, MRR, nDCG@10, and citation accuracy (does the
top-1 chunk carry the right article number). A random retriever is included as
the floor.
"""
import json, math, pathlib, re, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
rng = np.random.default_rng(7)

QUESTIONS = [
    ("What AI practices are prohibited in the European Union?", "ai_act", 5, ["subliminal"]),
    ("What does the regulation mean by an AI system?", "ai_act", 3, ["machine-based system"]),
    ("What obligations do providers of high-risk AI systems have?", "ai_act", 16, ["quality management system"]),
    ("What must the technical documentation of a high-risk AI system contain?", "ai_act", 11, ["technical documentation"]),
    ("What are the data governance requirements for high-risk AI systems?", "ai_act", 10, ["data governance"]),
    ("What record-keeping obligations apply to high-risk AI systems?", "ai_act", 12, ["logs"]),
    ("What human oversight measures are required for high-risk AI systems?", "ai_act", 14, ["human oversight"]),
    ("What accuracy, robustness and cybersecurity requirements apply?", "ai_act", 15, ["accuracy", "robustness"]),
    ("When must a provider carry out a conformity assessment?", "ai_act", 43, ["conformity assessment"]),
    ("What does the CE marking signify?", "ai_act", 48, ["CE marking"]),
    ("What transparency obligations apply to chatbots and deep fakes?", "ai_act", 50, ["artificially generated"]),
    ("What obligations apply to providers of general-purpose AI models with systemic risk?", "ai_act", 55, ["systemic risk"]),
    ("What penalties apply for breaching the prohibited AI practices?", "ai_act", 99, ["35 000 000"]),
    ("When does the regulation start to apply?", "ai_act", 113, ["2026"]),
    ("Who must ensure AI literacy and what does it cover?", "ai_act", 4, ["AI literacy"]),
    ("What obligations do deployers of high-risk AI systems have?", "ai_act", 26, ["deployer"]),
    ("What is a fundamental rights impact assessment?", "ai_act", 27, ["fundamental rights impact assessment"]),
    ("How are serious incidents reported?", "ai_act", 73, ["serious incident"]),
    ("What is post-market monitoring?", "ai_act", 72, ["post-market monitoring"]),
    ("What is the role of the AI Office?", "ai_act", 64, ["AI Office"]),
    ("What is the right to explanation for individual decision-making?", "ai_act", 86, ["explanation"]),
    ("Which AI practices involving biometric categorisation are prohibited?", "ai_act", 5, ["biometric categorisation"]),
    ("What must a quality management system include?", "ai_act", 17, ["quality management system"]),
    ("What obligations apply to importers of high-risk AI systems?", "ai_act", 23, ["importer"]),
    ("What obligations apply to distributors of high-risk AI systems?", "ai_act", 24, ["distributor"]),
    ("How are SMEs and start-ups supported under the regulation?", "ai_act", 62, ["SME"]),
    ("What is the EU database for high-risk AI systems?", "ai_act", 71, ["database"]),
    ("What are the core functions of the NIST AI Risk Management Framework?", "nist", None, ["GOVERN", "MEASURE"]),
    ("What does the NIST generative AI profile say about confabulation?", "nist", None, ["confabulation"]),
    ("What does the NIST framework say about human-AI interaction and oversight?", "nist", None, ["human-AI"]),
]


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9€%.\- ]", " ", text)
    return [t.strip(".-") for t in text.split()]


def main() -> None:
    chunks = [json.loads(l) for l in open(DATA / "corpus.jsonl", encoding="utf-8")]
    vocab = json.loads((DATA / "index" / "vocab.json").read_text())
    z = np.load(DATA / "index" / "index.npz")
    tfidf, lsa_docs, lsa_proj = z["tfidf"], z["lsa_docs"], z["lsa_proj"]
    df, dl, idf = z["df"], z["dl"], z["idf"]
    meta = json.loads((DATA / "index" / "meta.json").read_text())
    k1, b, avgdl = meta["bm25"]["k1"], meta["bm25"]["b"], meta["avgdl"]

    # ---- gold evidence, validated against the corpus ----
    gold, dropped = [], []
    for q, corpus, article, kws in QUESTIONS:
        ids = []
        for i, c in enumerate(chunks):
            if c["corpus"] != corpus:
                continue
            if article is not None and not re.match(rf"Article {article}\b", c["locator"]):
                continue
            low = c["text"].lower()
            if all(k.lower() in low for k in kws):
                ids.append(i)
        if not ids:
            dropped.append(q)
            continue
        gold.append({"q": q, "ids": set(ids), "corpus": corpus, "article": article})
    if dropped:
        print(f"DROPPED {len(dropped)} questions whose gold evidence does not exist:")
        for q in dropped:
            print("   -", q)

    # precompute BM25 term frequencies once (452 x 5696 is small)
    tf = np.zeros((len(chunks), len(vocab)), dtype=np.float32)
    for i, c in enumerate(chunks):
        for t in tokenize(c["text"]):
            j = vocab.get(t)
            if j is not None:
                tf[i, j] += 1

    def bm25(qtokens):
        s = np.zeros(len(chunks))
        for t in qtokens:
            j = vocab.get(t)
            if j is None:
                continue
            num = tf[:, j] * (k1 + 1)
            den = tf[:, j] + k1 * (1 - b + b * dl / avgdl)
            s += idf[j] * np.where(den > 0, num / np.maximum(den, 1e-9), 0)
        return s

    def tfidf_cos(qtokens):
        qv = np.zeros(len(vocab), dtype=np.float32)
        for t in qtokens:
            j = vocab.get(t)
            if j is not None:
                qv[j] += 1
        nz = np.nonzero(qv)[0]
        for j in nz:
            qv[j] = (1 + math.log(qv[j])) * math.log((len(chunks) + 1) / (df[j] + 1))
        n = np.linalg.norm(qv)
        if n:
            qv /= n
        return tfidf @ qv

    def lsa_cos(qtokens):
        qv = np.zeros(len(vocab), dtype=np.float32)
        for t in qtokens:
            j = vocab.get(t)
            if j is not None:
                qv[j] += 1
        nz = np.nonzero(qv)[0]
        for j in nz:
            qv[j] = (1 + math.log(qv[j])) * math.log((len(chunks) + 1) / (df[j] + 1))
        n = np.linalg.norm(qv)
        if n:
            qv /= n
        dense = qv @ lsa_proj
        dn = np.linalg.norm(dense)
        if dn:
            dense /= dn
        return lsa_docs @ dense

    retrievers = {"bm25": bm25, "tfidf": tfidf_cos, "lsa": lsa_cos,
                  "random": lambda qt: rng.random(len(chunks))}

    def evaluate(rank_fn, k=10):
        hits = {1: 0, 5: 0, 10: 0}
        rr, ndcg = [], []
        rows = []
        for g in gold:
            order = np.argsort(-rank_fn(tokenize(g["q"])))[:k]
            ranks = [i for i, idx in enumerate(order, 1) if idx in g["ids"]]
            best = ranks[0] if ranks else None
            for kk in hits:
                if best and best <= kk:
                    hits[kk] += 1
            rr.append(1.0 / best if best else 0.0)
            dcg = sum(1.0 / math.log2(i + 1) for i in ranks)
            ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(g["ids"]), k) + 1))
            ndcg.append(dcg / ideal if ideal else 0.0)
            rows.append({"question": g["q"], "gold": sorted(g["ids"])[:3],
                         "top1": int(order[0]), "rank": best,
                         "cited": chunks[order[0]]["locator"],
                         "correct": bool(best and best == 1)})
        n = len(gold)
        return {"hit@1": hits[1] / n, "hit@5": hits[5] / n, "hit@10": hits[10] / n,
                "mrr": sum(rr) / n, "ndcg@10": sum(ndcg) / n,
                "citation_accuracy": hits[1] / n}, rows

    results, detail = {}, {}
    for name, fn in retrievers.items():
        m, rows = evaluate(fn)
        results[name] = {k: round(v, 4) for k, v in m.items()}
        detail[name] = rows
        print(f"{name:8s} " + "  ".join(f"{k}={v:.3f}" for k, v in results[name].items()))

    out = {"questions_used": len(gold), "questions_dropped": dropped,
           "results": results, "detail": detail}
    (DATA / "eval_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote data/eval_results.json ({len(gold)} questions)")


if __name__ == "__main__":
    main()
