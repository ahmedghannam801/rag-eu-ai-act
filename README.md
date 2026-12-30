# RAG over the EU AI Act and the NIST AI Risk Management Framework

A retrieval-augmented answering system built on two real regulatory corpora, with a
retrieval evaluation you can re-run and a hand-written gold set that states what the
right answer is for every question.

## What it does

1. **Corpus** - 413 chunks, 107,917 words, from two sources:
   - **Regulation (EU) 2024/1689 (the AI Act)**, Articles 1-113 - 260 chunks
   - **NIST AI 100-1** (AI Risk Management Framework 1.0) and **NIST AI 600-1**
     (Generative AI Profile) - 153 chunks
2. **Index** - three retrievers over the same vocabulary (5,635 terms):
   BM25 (k1=1.5, b=0.75), TF-IDF cosine, and LSA (300 dimensions from a truncated SVD).
3. **Answers** - extractive: the top-ranked passage is returned verbatim with its
   citation (article number or NIST section heading). No generation, so nothing is
   invented; if retrieval fails, the answer visibly fails.
4. **Evaluation** - 30 hand-written questions, each with a gold article and gold
   keywords that must appear in the winning chunk. The evaluation first checks that
   the gold evidence exists in the corpus, so a question cannot pass by accident.

## Results (30 questions, 413 chunks)

| Retriever | hit@1 | hit@5 | hit@10 | MRR | nDCG@10 | Citation accuracy |
|---|---|---|---|---|---|---|
| BM25 | 66.7% | 86.7% | 96.7% | 0.763 | 0.709 | 66.7% |
| TF-IDF cosine | 70.0% | 90.0% | 90.0% | 0.768 | 0.708 | 70.0% |
| LSA (300d) | 66.7% | 86.7% | 93.3% | 0.768 | 0.721 | 66.7% |
| Random (floor) | 0.0% | 0.0% | 6.7% | 0.008 | 0.006 | 0.0% |

The random floor matters: with 413 chunks, a guess hits the right chunk in the
top 10 about 6.7% of the time. Anything close to that number is noise.

## Where it fails

10 of 30 questions do not have the gold article at rank 1 for BM25:

| Question | Rank | What was cited instead |
|---|---|---|
| What AI practices are prohibited in the European Union? | 3 | `Article 112 (part 4)` |
| What does the regulation mean by an AI system? | >10 | `Article 2 (part 4)` |
| What obligations do providers of high-risk AI systems have? | 7 | `Article 41 (part 3)` |
| What are the data governance requirements for high-risk AI systems? | 2 | `Article 26 (part 2)` |
| What record-keeping obligations apply to high-risk AI systems? | 2 | `Article 17 (part 2)` |
| When must a provider carry out a conformity assessment? | 3 | `Article 39` |
| When does the regulation start to apply? | 10 | `3.7   Fair – with Harmful Bias Managed (part 5)` |
| What is the role of the AI Office? | 2 | `3.4   Accountable and Transparent` |
| Which AI practices involving biometric categorisation are prohibited? | 3 | `Article 3 (part 6)` |
| What does the NIST generative AI profile say about confabulation? | 7 | `5.4   Manage (part 4)` |

Three distinct failure modes, and they are the interesting part:

1. **Corpus-wide terms.** "What does the regulation mean by an AI system?" returns nothing
   from Article 3 in the top 10. Every chunk in the corpus mentions an AI system, so the
   term carries almost no signal; the question needs the word *definition*, which the law
   never uses.
2. **Cross-source contamination.** "When does the regulation start to apply?" cites a NIST
   maturity-tier section, because both corpora sit in one index and the AI Act's Article 113
   is short. Scoping retrieval by source when the question names one fixes this; the index
   here deliberately does not, so the failure is visible.
3. **Paraphrase drift.** "What are the data governance requirements for high-risk AI systems?"
   retrieves Article 26 (deployer duties) rather than Article 10. The question is a summary of
   a section, and lexical matching has no notion of a section.

## What I would do next

- Scope the index by source and route the query first (a one-line fix for failure mode 2).
- Hybrid retrieval: BM25 plus dense embeddings, then reciprocal rank fusion. LSA does not
  beat BM25 here, which is expected - a 300-dimension SVD over 413 chunks loses
  more than it generalises.
- Rewrite questions into the law's own vocabulary before retrieval, and measure the gain.
- A generative answerer with citation checking (does the cited article actually contain the
  claim?) would replace the extractive answer, but only after retrieval stops failing on
  paraphrases.

## Reproduce

```bash
python src/01_build_corpus.py     # parse the 113 article pages + 2 NIST PDFs into chunks
python src/02_build_index.py      # BM25 / TF-IDF / LSA index
python src/03_eval.py             # 30-question evaluation -> data/eval_results.json
```

## Sources

- AI Act article text: https://artificialintelligenceact.eu/article/1/ ... `/article/113/`
  (the site reproduces the Official Journal text; EUR-Lex returns HTTP 202 with an empty
  body to automated requests, which is why it is not the fetch target here)
- NIST AI 100-1: https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf
- NIST AI 600-1: https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf
- Regulation (EU) 2024/1689: https://eur-lex.europa.eu/eli/reg/2024/1689/oj

## Limitations

- Extractive answers are quoted passages, not synthesised prose. A question spanning two
  articles returns one of them.
- The gold set is 30 questions written by one person; it measures retrieval, not truth.
- NIST chunks are split by heading with 60-word overlap, so a sentence can be cut in two.
