"""Fast CPU (<2 ms) 3-way non-oracle PDF pointer router and #47 scope-tag builder (v0.5).

Implements:
  - unfiltered_topk (Arm A1): Naive BM25 Top-K across all 56 PDFs (0 domain filter, 0 hops).
  - domain_topk     (Arm A2): Shared non-oracle lexical domain collar Top-K (0 pointer hops).
  - pointer_1hop    (Arm B) : Shared non-oracle domain collar + primary hit + 1-hop exception/amendment chase.
  - closed_book     (None)  : Zero corpus retrieval control.
"""

from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_PATH = ROOT_DIR / "corpus_pdfs" / "pointer_index.json"

MAX_PAGES_PER_DOC = 138
SLICE_TEXT_VERSION = "2.1"  # v1: raw ASCII strip; v2: 6-stage Unicode-safe; v2.1: header/title clean + post-NFKC U+2044
VALID_RETRIEVER_MODES = ("unfiltered_topk", "domain_topk", "pointer_1hop", "closed_book")

TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "can", "may", "shall",
    "will", "under", "into", "than", "then", "when", "where", "which", "who",
    "any", "all", "its", "their", "such", "other", "more", "less", "been",
    "what", "how", "does", "must", "cite", "state", "according", "loaded", "corpus",
}


def tokenize_query(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


_SUPERSCRIPT_MAP: dict[str, str] = {
    "\u2070": "0",
    "\u00b9": "1",
    "\u00b2": "2",
    "\u00b3": "3",
    "\u2074": "4",
    "\u2075": "5",
    "\u2076": "6",
    "\u2077": "7",
    "\u2078": "8",
    "\u2079": "9",
    "\u207a": "+",
    "\u207b": "-",
    "\u207c": "=",
    "\u207d": "(",
    "\u207e": ")",
    "\u2071": "i",
    "\u207f": "n",
}
_SUBSCRIPT_MAP: dict[str, str] = {
    "\u2080": "0",
    "\u2081": "1",
    "\u2082": "2",
    "\u2083": "3",
    "\u2084": "4",
    "\u2085": "5",
    "\u2086": "6",
    "\u2087": "7",
    "\u2088": "8",
    "\u2089": "9",
    "\u208a": "+",
    "\u208b": "-",
    "\u208c": "=",
    "\u208d": "(",
    "\u208e": ")",
    "\u2090": "a",
    "\u2091": "e",
    "\u2092": "o",
    "\u2093": "x",
    "\u2095": "h",
    "\u2096": "k",
    "\u2097": "l",
    "\u2098": "m",
    "\u2099": "n",
    "\u209a": "p",
    "\u209b": "s",
    "\u209c": "t",
}
_VULGAR_FRACTION_MAP: dict[str, str] = {
    "\u00bc": "1/4",
    "\u00bd": "1/2",
    "\u00be": "3/4",
    "\u2150": "1/7",
    "\u2151": "1/9",
    "\u2152": "1/10",
    "\u2153": "1/3",
    "\u2154": "2/3",
    "\u2155": "1/5",
    "\u2156": "2/5",
    "\u2157": "3/5",
    "\u2158": "4/5",
    "\u2159": "1/6",
    "\u215a": "5/6",
    "\u215b": "1/8",
    "\u215c": "3/8",
    "\u215d": "5/8",
    "\u215e": "7/8",
}
_SUPERSCRIPT_RE = re.compile("[" + "".join(re.escape(k) for k in _SUPERSCRIPT_MAP) + "]+")
_SUBSCRIPT_RE = re.compile("[" + "".join(re.escape(k) for k in _SUBSCRIPT_MAP) + "]+")
_VULGAR_FRACTION_RE = re.compile("[" + "".join(re.escape(k) for k in _VULGAR_FRACTION_MAP) + "]")

_WORD_SAFE_SYMBOL_MAP: dict[str, str] = {
    # Greek uppercase
    "\u0391": "Alpha",
    "\u0392": "Beta",
    "\u0393": "Gamma",
    "\u0394": "Delta",
    "\u0395": "Epsilon",
    "\u0396": "Zeta",
    "\u0397": "Eta",
    "\u0398": "Theta",
    "\u0399": "Iota",
    "\u039a": "Kappa",
    "\u039b": "Lambda",
    "\u039c": "Mu",
    "\u039d": "Nu",
    "\u039e": "Xi",
    "\u039f": "Omicron",
    "\u03a0": "Pi",
    "\u03a1": "Rho",
    "\u03a3": "Sigma",
    "\u03a4": "Tau",
    "\u03a5": "Upsilon",
    "\u03a6": "Phi",
    "\u03a7": "Chi",
    "\u03a8": "Psi",
    "\u03a9": "Omega",
    # Greek lowercase + math variants
    "\u03b1": "alpha",
    "\u03b2": "beta",
    "\u03b3": "gamma",
    "\u03b4": "delta",
    "\u03b5": "epsilon",
    "\u03b6": "zeta",
    "\u03b7": "eta",
    "\u03b8": "theta",
    "\u03b9": "iota",
    "\u03ba": "kappa",
    "\u03bb": "lambda",
    "\u03bc": "mu",
    "\u03bd": "nu",
    "\u03be": "xi",
    "\u03bf": "omicron",
    "\u03c0": "pi",
    "\u03c1": "rho",
    "\u03c2": "sigma",
    "\u03c3": "sigma",
    "\u03c4": "tau",
    "\u03c5": "upsilon",
    "\u03c6": "phi",
    "\u03c7": "chi",
    "\u03c8": "psi",
    "\u03c9": "omega",
    "\u03d1": "theta",
    "\u03d5": "phi",
    "\u03d6": "pi",
    "\u03f0": "kappa",
    "\u03f1": "rho",
    "\u03f5": "epsilon",
    # Physics / NIST PDF glyph variants (post-NFKC)
    "\u0127": "hbar",
    "\u04e8": "Theta",
    "\u0138": "kappa",
    # Named math operators
    "\u2218": "circ",
    "\u221e": "inf",
    "\u221a": "sqrt",
    "\u2206": "Delta",
    "\u2202": "partial",
    "\u2211": "sum",
    "\u222b": "int",
}
_WORD_SAFE_SYMBOL_RE = re.compile("[" + "".join(re.escape(k) for k in _WORD_SAFE_SYMBOL_MAP) + "]")

_OPERATOR_AND_LATIN_TRANSLATE = str.maketrans(
    {
        # Existing punctuation / currency / degree replacements
        "\u2014": "--",
        "\u2013": "-",
        "\u2010": "-",
        "\u2011": "-",
        "\u2212": "-",
        "\uff0d": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u2032": "'",
        "\u2033": "''",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a3": "GBP ",
        "\u00a0": " ",
        "\u2022": "*",
        "\u00b0": " deg ",
        "\u00a7": "sec. ",
        "\u00a9": "(c)",
        # FIPS 203 & general math operators
        "\u2016": "||",
        "\u2225": "||",
        "\u2236": ":",
        "\u2190": "<-",
        "\u2192": "->",
        "\u2194": "<->",
        "\u21d2": "=>",
        "\u21d4": "<=>",
        "\u2208": " in ",
        "\u2209": " not in ",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2260": "!=",
        "\u2248": "~=",
        "\u2261": "==",
        "\u00b1": "+/-",
        "\u2213": "-/+",
        "\u00d7": "x",
        "\u22c5": "*",
        "\u2217": "*",
        "\u00b7": "*",
        "\u2044": "/",
        "\u2308": "ceil(",
        "\u2309": ")",
        "\u230a": "floor(",
        "\u230b": ")",
        "\u25b7": "// ",
        "\u27e8": "<",
        "\u27e9": ">",
        # Standalone PDF diacritic modifiers
        "\u02c6": "^",
        "\u02c7": "",
        "\u00b4": "",
        "\u00af": "",
        # Non-decomposing Latin letters (not split by NFKD)
        "\u0131": "i",
        "\u00f8": "o",
        "\u00d8": "O",
        "\u00df": "ss",
        "\u00e6": "ae",
        "\u00c6": "AE",
        "\u0153": "oe",
        "\u0152": "OE",
        "\u0142": "l",
        "\u0141": "L",
        "\u0111": "d",
        "\u0110": "D",
        "\u00f0": "d",
        "\u00d0": "D",
        "\u00fe": "th",
        "\u00de": "Th",
    }
)


def _expand_word_safe_symbols(text: str) -> str:
    """Replace Greek & named math symbols, padding spaces only next to alphanumeric chars."""
    parts: list[str] = []
    last = 0
    n = len(text)
    for m in _WORD_SAFE_SYMBOL_RE.finditer(text):
        start, end = m.span()
        if start > last:
            parts.append(text[last:start])
        name = _WORD_SAFE_SYMBOL_MAP[m.group(0)]
        need_left = bool(parts and parts[-1] and parts[-1][-1].isalnum())
        need_right = bool(end < n and text[end].isalnum())
        parts.append((" " if need_left else "") + name + (" " if need_right else ""))
        last = end
    if last == 0:
        return text
    if last < n:
        parts.append(text[last:])
    return "".join(parts)


def ascii_clean_slice_with_stats(text: str) -> tuple[str, int]:
    """6-stage Unicode-safe PDF slice cleaner returning (clean_ascii, alnum_dropped).

    Order (prevents NFKC numeric corruption on SI units / fractions):
      1. Pre-map superscript runs (^), subscript runs (_), U+2044 (/), vulgar fractions, and U+00BA (deg).
      2. NFKC normalize (math-alphanumeric U+1D400-1D7FF -> ASCII Latin & standard Greek).
      3. Word-safe Greek & named symbol expansion (pad spaces only adjacent to alnum).
      4. Math operators, PDF punctuation, and non-decomposing Latin letters.
      5. NFKD + drop combining marks (accents folded: resume, not rsum).
      6. Count residual dropped L/N codepoints and encode clean 7-bit ASCII.
    """
    if not text or text.isascii():
        return text, 0

    # Stage 1: pre-map before NFKC so 10^3 != 103, 1/2 != 12, m^2 != m2, 20 deg C != 20 oC
    out = _SUPERSCRIPT_RE.sub(lambda m: "^" + "".join(_SUPERSCRIPT_MAP[c] for c in m.group(0)), text)
    out = _SUBSCRIPT_RE.sub(lambda m: "_" + "".join(_SUBSCRIPT_MAP[c] for c in m.group(0)), out)
    out = out.replace("\u2044", "/").replace("\u00ba", " deg ")
    if _VULGAR_FRACTION_RE.search(out):
        parts: list[str] = []
        last = 0
        for m in _VULGAR_FRACTION_RE.finditer(out):
            s, e = m.span()
            if s > last:
                parts.append(out[last:s])
            frac = _VULGAR_FRACTION_MAP[m.group(0)]
            pad_left = " " if (parts and parts[-1] and parts[-1][-1].isdigit()) else ""
            parts.append(pad_left + frac)
            last = e
        if last < len(out):
            parts.append(out[last:])
        out = "".join(parts)

    # Stage 2: NFKC (collapses math italic/bold/double-struck Latin & Greek variants)
    out = unicodedata.normalize("NFKC", out)

    # Stage 3: word-safe Greek & named symbols
    out = _expand_word_safe_symbols(out)

    # Stage 4: math operators, typography, and non-decomposing Latin
    out = out.translate(_OPERATOR_AND_LATIN_TRANSLATE)

    # Stage 5: NFKD accent folding (drop combining marks Mn)
    if not out.isascii():
        out = "".join(ch for ch in unicodedata.normalize("NFKD", out) if unicodedata.category(ch) != "Mn")

    # Stage 6: count any residual dropped L/N chars and encode strict 7-bit ASCII
    if out.isascii():
        return out, 0
    dropped = sum(1 for ch in out if ord(ch) > 127 and unicodedata.category(ch)[0] in ("L", "N"))
    return out.encode("ascii", errors="ignore").decode("ascii"), dropped


def ascii_clean_slice(text: str) -> str:
    """Normalize PDF Unicode text into clean 7-bit ASCII without stripping math/accent letters."""
    cleaned, _ = ascii_clean_slice_with_stats(text)
    return cleaned


def build_provenance_scope_tag(loaded_pages: list[dict[str, Any]], max_pages_cap: int = MAX_PAGES_PER_DOC) -> str:
    """Build deterministic Python #47 scratchpad provenance scope tag for slice eviction."""
    loaded_ids = {p["node_id"] for p in loaded_pages}
    loaded_labels: list[str] = []
    ooc_refs: list[str] = []
    intra_unloaded_refs: list[str] = []
    seen_unloaded: set[str] = set()

    for p in loaded_pages:
        h_first = p.get("heading_first") or ""
        h_last = p.get("heading_last") or ""
        headings = [h for h in p.get("headings", []) if h]
        if not h_first and headings:
            h_first = headings[0]
            h_last = headings[-1]
        if h_first and h_last and h_first != h_last:
            sec_tag = f" ({h_first}..{h_last})"
        elif h_first:
            sec_tag = f" ({h_first})"
        elif p.get("active_section"):
            sec_tag = f" ({p['active_section']})"
        else:
            sec_tag = ""
        loaded_labels.append(f"{p['node_id']}{sec_tag}")
        for ooc in p.get("out_of_cap_refs", []):
            label = f"{ooc} (outside p.1-{max_pages_cap} cap)"
            if label not in seen_unloaded:
                seen_unloaded.add(label)
                ooc_refs.append(label)
        for edge in p.get("out_Pointers", []):
            tgt_id = edge["target_node"]
            if tgt_id not in loaded_ids:
                label = f"{edge['ref']} -> {tgt_id}"
                if label not in seen_unloaded:
                    seen_unloaded.add(label)
                    intra_unloaded_refs.append(label)

    # Prioritize out-of-cap annex/schedule warnings ahead of intra-doc unloaded edges before [:8] cap
    unloaded_refs = ooc_refs + intra_unloaded_refs
    loaded_str = ", ".join(loaded_labels) if loaded_labels else "none"
    unloaded_str = ", ".join(unloaded_refs[:8]) if unloaded_refs else "none"
    if len(unloaded_refs) > 8:
        unloaded_str += f" (+{len(unloaded_refs) - 8} more)"
    return f"Loaded: [{loaded_str} only] | Unloaded refs: [{unloaded_str} not fetched]"


@dataclass
class RetrievalResult:
    """Structured output of a single sub-2 ms CPU retrieval pass."""

    mode: str
    inferred_domain: str | None
    domain_mass: dict[str, float]
    node_ids: list[str]
    why_tags: list[str]
    approx_tokens: int
    router_latency_ms: float
    provenance_scope_tag: str
    formatted_context: str
    pages: list[dict[str, Any]] = field(default_factory=list)
    slice_alnum_dropped: int = 0
    slice_text_version: str = SLICE_TEXT_VERSION


class PointerIndexCache:
    """Inverted-index BM25 + XRef graph cache for sub-2 ms per-turn routing."""

    def __init__(self, index_path: Path = DEFAULT_INDEX_PATH) -> None:
        if not index_path.exists():
            raise FileNotFoundError(f"Missing pointer index: {index_path}")
        raw_obj = json.loads(index_path.read_text(encoding="utf-8"))
        self.max_pages_cap: int = int(raw_obj.get("max_pages_per_doc_cap", MAX_PAGES_PER_DOC))
        self.pages: list[dict[str, Any]] = raw_obj["pages"]
        self.node_map: dict[str, dict[str, Any]] = {p["node_id"]: p for p in self.pages}

        self._all_entries = self._precompute_inverted(self.pages)
        by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in self.pages:
            by_dom[p["domain"]].append(p)
        self._domain_entries = {dom: self._precompute_inverted(dpages) for dom, dpages in by_dom.items()}

    @staticmethod
    def _precompute_inverted(pages: list[dict[str, Any]]) -> dict[str, Any]:
        n_docs = len(pages)
        dls: list[int] = []
        df: Counter[str] = Counter()
        raw_tfs: list[Counter[str]] = []
        for p in pages:
            blob = f"{p['doc_id']} {' '.join(p.get('headings', []))} {p['text']}"
            toks = tokenize_query(blob)
            tf = Counter(toks)
            raw_tfs.append(tf)
            dls.append(len(toks))
            for term in tf:
                df[term] += 1
        avg_dl = max(1.0, sum(dls) / max(1, n_docs))
        k1 = 1.5
        b = 0.75
        idfs: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq_docs + 0.5) / (freq_docs + 0.5))
            for term, freq_docs in df.items()
        }
        postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for idx, tf in enumerate(raw_tfs):
            dl = dls[idx]
            norm_denom = k1 * (1.0 - b + b * dl / avg_dl)
            toc_scale = 0.25 if pages[idx].get("is_toc") else 1.0
            for term, f in tf.items():
                w = idfs[term] * (f * (k1 + 1.0)) / (f + norm_denom)
                if toc_scale != 1.0:
                    w *= toc_scale
                postings[term].append((idx, w))
        return {"pages": pages, "postings": dict(postings)}

    @staticmethod
    def _rank_cached(bundle: dict[str, Any], q_terms: list[str]) -> list[tuple[float, dict[str, Any]]]:
        if not q_terms:
            return []
        pages = bundle["pages"]
        postings = bundle["postings"]
        acc: dict[int, float] = defaultdict(float)
        q_counts = Counter(q_terms)
        for qt, qmult in q_counts.items():
            plist = postings.get(qt)
            if not plist:
                continue
            for idx, weight in plist:
                acc[idx] += weight * qmult
        scored = [(sc, pages[idx]) for idx, sc in acc.items() if sc > 0.0]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    def infer_domain_non_oracle(self, q_terms: list[str]) -> tuple[str | None, dict[str, float]]:
        ranked = self._rank_cached(self._all_entries, q_terms)[:12]
        mass: dict[str, float] = defaultdict(float)
        for sc, p in ranked:
            mass[p["domain"]] += sc
        if not mass:
            return None, {}
        best = max(mass.items(), key=lambda kv: kv[1])[0]
        return best, {k: round(v, 2) for k, v in sorted(mass.items(), key=lambda kv: kv[1], reverse=True)}

    @staticmethod
    def _pack_top_k(
        ranked: list[tuple[float, dict[str, Any]]],
        budget_tokens: int,
    ) -> tuple[list[tuple[str, dict[str, Any]]], int]:
        picked: list[tuple[str, dict[str, Any]]] = []
        used = 0
        for sc, p in ranked:
            tok = int(p.get("approx_tokens", 1))
            if used + tok > budget_tokens and picked:
                continue
            if used + tok <= budget_tokens:
                picked.append((f"TOP_K({sc:.2f})", p))
                used += tok
            if used >= budget_tokens * 0.92 or len(picked) >= 5:
                break
        return picked, used

    def retrieve(
        self,
        query: str,
        mode: str = "pointer_1hop",
        budget_tokens: int = 2400,
        explicit_domain: str | None = None,
    ) -> RetrievalResult:
        if mode not in VALID_RETRIEVER_MODES:
            raise ValueError(f"Unsupported retriever mode {mode!r}; expected one of {VALID_RETRIEVER_MODES}")

        t0 = time.perf_counter()
        if mode == "closed_book":
            dt_ms = (time.perf_counter() - t0) * 1000.0
            scope = build_provenance_scope_tag([], self.max_pages_cap)
            return RetrievalResult(
                mode=mode,
                inferred_domain=None,
                domain_mass={},
                node_ids=[],
                why_tags=[],
                approx_tokens=0,
                router_latency_ms=round(dt_ms, 3),
                provenance_scope_tag=scope,
                formatted_context="",
                pages=[],
            )

        q_terms = tokenize_query(query)
        if explicit_domain:
            active_domain = explicit_domain
            dom_mass = {explicit_domain: 1.0}
        else:
            active_domain, dom_mass = self.infer_domain_non_oracle(q_terms)

        if mode == "unfiltered_topk":
            ranked = self._rank_cached(self._all_entries, q_terms)
            picked, used = self._pack_top_k(ranked, budget_tokens)
        elif mode == "domain_topk":
            bundle = self._domain_entries.get(active_domain or "", self._all_entries)
            ranked = self._rank_cached(bundle, q_terms)
            picked, used = self._pack_top_k(ranked, budget_tokens)
        else:  # pointer_1hop (Arm B): 3-phase priority packer (Top-2 primaries -> high-priority 1-hop exception chase -> remaining primaries)
            bundle = self._domain_entries.get(active_domain or "", self._all_entries)
            ranked = self._rank_cached(bundle, q_terms)
            picked = []
            seen: set[str] = set()
            used = 0

            cue_priority = {
                "amended_by_statute": 0,
                "except as provided in": 1,
                "except as provided by": 1,
                "except under": 1,
                "subject to": 2,
                "notwithstanding": 2,
                "excluding": 2,
                "excluded by": 2,
                "by virtue of": 3,
                "provided in": 3,
                "provided that": 3,
                "symbol_call": 3,
                "in accordance with": 4,
                "pursuant to": 4,
                "under": 4,
                "satisfying the requirements in": 4,
                "see": 5,
                "see also": 5,
                "paren_section_ref": 5,
                "intra_doc_schedule_ref": 6,
            }

            def _chase_top_exception(src_page: dict[str, Any], max_hops: int = 1) -> None:
                nonlocal used
                edges = [
                    (cue_priority.get(e.get("cue", ""), 7), e)
                    for e in src_page.get("out_Pointers", [])
                    if not e.get("cue", "").startswith("relative_")
                ]
                edges.sort(key=lambda x: x[0])
                added = 0
                for _, edge in edges:
                    if added >= max_hops or len(picked) >= 5:
                        break
                    tgt = self.node_map.get(edge["target_node"])
                    if not tgt or tgt["node_id"] in seen:
                        continue
                    ttok = int(tgt.get("approx_tokens", 1))
                    if used + ttok <= budget_tokens:
                        short_ref = edge["ref"].split("::")[-1]
                        picked.append((f"1-HOP[{edge['cue']}->{short_ref}]", tgt))
                        seen.add(tgt["node_id"])
                        used += ttok
                        added += 1

            for sc, p in ranked[:6]:
                if len(picked) >= 5 or used >= budget_tokens * 0.92:
                    break
                ptok = int(p.get("approx_tokens", 1))
                if p["node_id"] not in seen and used + ptok <= budget_tokens:
                    picked.append((f"PRIMARY({sc:.2f})", p))
                    seen.add(p["node_id"])
                    used += ptok
                    _chase_top_exception(p, max_hops=1)

        pages = [p for _, p in picked]
        scope_tag = ascii_clean_slice(build_provenance_scope_tag(pages, self.max_pages_cap))
        blocks = [f"[LOADED_CORPUS_SLICE | retriever={mode} | {scope_tag}]"]
        alnum_dropped_total = 0
        for why, p in picked:
            sec = ascii_clean_slice(str(p.get("active_section") or f"page:{p['page']}"))
            clean_title, title_dropped = ascii_clean_slice_with_stats(str(p.get("title") or ""))
            clean_why = ascii_clean_slice(str(why))
            clean_txt, dropped = ascii_clean_slice_with_stats(p["text"])
            alnum_dropped_total += dropped + title_dropped
            blocks.append(
                f"--- NODE {p['node_id']} ({clean_title} | {sec} | {clean_why}) ---\n"
                f"{clean_txt}"
            )
        blocks.append("[/LOADED_CORPUS_SLICE]")
        formatted = "\n\n".join(blocks)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        return RetrievalResult(
            mode=mode,
            inferred_domain=active_domain,
            domain_mass=dom_mass,
            node_ids=[p["node_id"] for p in pages],
            why_tags=[w for w, _ in picked],
            approx_tokens=used,
            router_latency_ms=round(dt_ms, 3),
            provenance_scope_tag=scope_tag,
            formatted_context=formatted,
            pages=pages,
            slice_alnum_dropped=alnum_dropped_total,
            slice_text_version=SLICE_TEXT_VERSION,
        )


_GLOBAL_CACHE: PointerIndexCache | None = None


def get_pointer_cache(index_path: Path = DEFAULT_INDEX_PATH) -> PointerIndexCache:
    global _GLOBAL_CACHE
    if _GLOBAL_CACHE is None:
        _GLOBAL_CACHE = PointerIndexCache(index_path=index_path)
    return _GLOBAL_CACHE


def retrieve_slice(
    query: str,
    mode: str = "pointer_1hop",
    budget_tokens: int = 2400,
    explicit_domain: str | None = None,
) -> RetrievalResult:
    """Retrieve a corpus slice in <2 ms using the cached inverted pointer index."""
    return get_pointer_cache().retrieve(
        query=query,
        mode=mode,
        budget_tokens=budget_tokens,
        explicit_domain=explicit_domain,
    )
