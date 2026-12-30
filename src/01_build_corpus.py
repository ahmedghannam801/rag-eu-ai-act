"""
01 - Build the retrieval corpus.

Sources
  * Regulation (EU) 2024/1689 (the AI Act), Articles 1-113. The official text is
    published in the Official Journal; EUR-Lex refuses automated fetches (HTTP 202
    with an empty body), so the article text is taken from the article pages of
    artificialintelligenceact.eu, which state they reproduce the official text
    verbatim. Every chunk carries its article number, so a citation is checkable
    against the OJ.
  * NIST AI 100-1 (AI Risk Management Framework 1.0), 48 pages
  * NIST AI 600-1 (Generative AI Profile), 64 pages

Output: data/corpus.jsonl  (one JSON object per chunk)
        data/corpus_stats.json
"""
import html, json, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)

NOISE = re.compile(
    r"^(BG CS DA|These are the complete|Article \d+ View in|Related recitals|"
    r"Comes into force|Language$|\d+\.?\s*$)", re.I)


def clean_lines(text: str) -> list[str]:
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or NOISE.match(line):
            continue
        out.append(line)
    return out


def strip_term_tips(body: str) -> str:
    """Remove the nested <span class="term-tip"> definition cards.

    A regex cannot do this: the cards are nested inside the <span class="term-ref">
    that opens them, so a non-greedy match stops at the first inner </span> and
    leaves the definition text behind as if it were part of the law.
    """
    out, i = [], 0
    marker = '<span class="term-tip'
    while True:
        k = body.find(marker, i)
        if k < 0:
            out.append(body[i:])
            break
        out.append(body[i:k])
        depth, j = 0, k
        while j < len(body):
            nxt_open = body.find("<span", j)
            nxt_close = body.find("</span>", j)
            if nxt_close < 0:
                j = len(body)
                break
            if 0 <= nxt_open < nxt_close:
                depth += 1
                j = nxt_open + 5
            else:
                depth -= 1
                j = nxt_close + 7
                if depth == 0:
                    break
        i = j
    return "".join(out)


def parse_article(n: int) -> dict | None:
    p = RAW / "act" / f"{n}.html"
    if not p.exists():
        return None
    s = p.read_text(encoding="utf-8", errors="replace")
    i, j = s.find("<main"), s.find("</main>")
    if i < 0 or j < 0:
        return None
    body = s[i:j]
    # the page wraps every paragraph in a tool row (language / ask / copy buttons)
    # and injects hover definitions; both are navigation noise, not the law
    body = strip_term_tips(body)
    body = re.sub(r"<button.*?</button>", "", body, flags=re.S)
    body = re.sub(r"<div[^>]*class=\"[^\"]*(tools|hover|tooltip|glossary)[^\"]*\".*?</div>", "", body, flags=re.S)
    body = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", body, flags=re.S)
    body = re.sub(r"</(p|h1|h2|h3|h4|li|div|tr)>", "\n", body)
    text = html.unescape(re.sub(r"<[^>]+>", " ", body))
    text = re.sub(r"[ \t]+", " ", text)
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if len(line.split()) <= 3:
            continue
        if NOISE.match(line) or "View in the full AI Act Explorer" in line:
            continue
        lines.append(line)
    m = re.search(r"<h1[^>]*>(.*?)</h1>", body, flags=re.S)
    title = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip() if m else f"Article {n}"
    return {"article": n, "title": title, "text": "\n".join(lines)}


def parse_pdf_text(path: pathlib.Path, doc: str) -> list[dict]:
    txt = path.with_suffix(".txt").read_text(encoding="utf-8", errors="replace")
    pages = txt.split("\f")
    sections, current = [], {"heading": f"{doc} - front matter", "lines": []}
    heading = re.compile(r"^\s*(\d+(\.\d+){0,2})\s+[A-Z][A-Za-z].{3,90}$")
    for page in pages:
        for line in page.split("\n"):
            line = line.rstrip()
            if not line.strip():
                continue
            if heading.match(line) and len(line) < 100:
                if current["lines"]:
                    sections.append(current)
                current = {"heading": line.strip(), "lines": []}
            else:
                current["lines"].append(line.strip())
    if current["lines"]:
        sections.append(current)
    return [{"heading": s["heading"], "text": " ".join(s["lines"])} for s in sections if len(s["lines"]) > 3]


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    out, start = [], 0
    while start < len(words):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return out


def main() -> None:
    chunks = []

    for n in range(1, 114):
        art = parse_article(n)
        if not art or len(art["text"].split()) < 15:
            continue
        for k, piece in enumerate(chunk_words(art["text"], 300, 60)):
            chunks.append({
                "doc_id": f"AIACT-{n}" + (f"-{k+1}" if k else ""),
                "source": "Regulation (EU) 2024/1689 (AI Act)",
                "locator": f"Article {n}" + (f" (part {k+1})" if k else ""),
                "title": art["title"],
                "text": piece,
                "corpus": "ai_act",
            })

    for pdf, doc, short in [("NIST.AI.100-1", "NIST AI 100-1 AI Risk Management Framework 1.0", "AI RMF 1.0"),
                            ("NIST.AI.600-1", "NIST AI 600-1 Generative AI Profile", "GenAI Profile")]:
        for sec in parse_pdf_text(RAW / f"{pdf}.txt", short):
            for k, piece in enumerate(chunk_words(sec["text"], 300, 60)):
                chunks.append({
                    "doc_id": f"{pdf}-{len(chunks)}",
                    "source": doc,
                    "locator": sec["heading"] + (f" (part {k+1})" if k else ""),
                    "title": sec["heading"],
                    "text": piece,
                    "corpus": "nist",
                })

    # The first pages of a NIST PDF are the cover, DOI block and publication
    # notice. They match almost any question weakly and outrank real content,
    # so they are not retrieval evidence.
    before = len(chunks)
    chunks = [c for c in chunks
              if "front matter" not in c["locator"]
              and "This publication is available free of charge" not in c["text"]
              and "https://doi.org/10.6028" not in c["text"][:200]]
    print(f"dropped {before - len(chunks)} front-matter chunks")

    with open(OUT / "corpus.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    stats = {
        "chunks": len(chunks),
        "words": sum(len(c["text"].split()) for c in chunks),
        "by_corpus": {},
        "mean_chunk_words": round(sum(len(c["text"].split()) for c in chunks) / len(chunks), 1),
    }
    for c in chunks:
        stats["by_corpus"][c["corpus"]] = stats["by_corpus"].get(c["corpus"], 0) + 1
    (OUT / "corpus_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    for c in chunks[:3]:
        print(c["doc_id"], "|", c["locator"], "|", c["text"][:120])


if __name__ == "__main__":
    main()
