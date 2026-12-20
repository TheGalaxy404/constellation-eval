"""Phase-2 In-Between Layer PDF section & cross-reference pointer indexer (v0.5).

Extracts page-level text + Markdown pipe tables from corpus_pdfs/manifest.json via PyMuPDF 2.2,
caps extreme single-file page outliers (<= 120 pages), builds a namespaced (doc_id, section_id)
heading tree with relative intra-document pointer resolution ("subsection (4) above", "this Part",
"Schedule 2"), audits cross-domain homonym collisions across statutory/science/psychology/history,
deterministically scouts split-clause exception traps (page_gap >= 5 + negation operators), emits
deterministic #47 vented-scratchpad provenance scope tags, and compares:
  (A1) Naive unfiltered BM25 Top-K across all 4 domains,
  (A2) Fair non-oracle lexical domain-routed Top-K (0 pointer hops), vs.
  (B)  Typed Pointer Router (same non-oracle domain collar + primary hit + 1-hop exception chase).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pymupdf as fitz

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT_DIR / "corpus_pdfs"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"
INDEX_PATH = CORPUS_DIR / "pointer_index.json"

MAX_PAGES_PER_DOC = 138  # Cleanly captures full NIST SP 330 (138 pp) & UNCLOS Articles 1-320 (p.1-138, pre-Annex I on p.139)

HOMONYM_PROBES = (
    "stress",
    "threshold",
    "depression",
    "period",
    "resistance",
    "bias",
    "capacity",
    "recovery",
)

HEADING_RE = re.compile(
    r"(?m)^(?:PART\s+[0-9IVXLC]+|CHAPTER\s+[0-9IVXLC]+|ARTICLE\s+\d+|Article\s+\d+|"
    r"Section\s+\d+[A-Za-z]?|Regulation\s+\d+[A-Za-z]?|SCHEDULE\s+[0-9A-Z]*|"
    r"ANNEX\s+[0-9A-Z]*|\d+(?:\.\d+){0,2}\s+[A-Z][A-Za-z0-9 ,()-]{3,70})$"
)

XREF_TRIGGER_RE = re.compile(
    r"\b(?P<cue>subject\s+to|except\s+as\s+provided\s+(?:in|by)|except\s+under|notwithstanding|"
    r"pursuant\s+to|in\s+accordance\s+with|excluded\s+by|excluding|provided\s+(?:that|in)|"
    r"under|by\s+virtue\s+of|see\s+also|see|satisfying\s+the\s+requirements\s+in)\s+"
    r"(?P<kind>section|sec\.?|article|regulation|reg\.?|schedule|annex|appendix|part|table|paragraph|clause|recommendation)\s+"
    r"(?P<num>[0-9IVXLC]+(?:\.[0-9]+){0,3}[A-Za-z]?(?:\([0-9a-z]+\))?)",
    re.I,
)

PAREN_SECTION_REF_RE = re.compile(
    r"\((?:see\s+)?(?P<kind>section|sec\.?|table|appendix|annex|schedule|regulation|reg\.?)\s+"
    r"(?P<num>[0-9IVXLC]+(?:\.[0-9]+){0,3}[A-Za-z]?)\)",
    re.I,
)

STANDALONE_SCHEDULE_REF_RE = re.compile(
    r"\b(?P<kind>schedule|annex|appendix|table)\s+(?P<num>[0-9IVXLC]+[A-Za-z]?)\b",
    re.I,
)

REL_PARENT_REF_RE = re.compile(
    r"\b(?P<dir>this)\s+(?P<kind>part|chapter|section|regulation|article|schedule|annex)\b",
    re.I,
)

REL_SUBCLAUSE_REF_RE = re.compile(
    r"\b(?P<subkind>subsection|paragraph|sub-paragraph|clause)\s*\((?P<subnum>[0-9a-z]+)\)\s+(?P<dir>above|below)\b",
    re.I,
)

# Require Title/UPPER case keyword at start of line so wrapped lowercase prose ("regulation 24, in so far as") never hijacks anchor definitions
ANCHOR_DEF_RE = re.compile(
    r"(?m)^\s*(?P<kind>Section|SECTION|Article|ARTICLE|Regulation|REGULATION|Schedule|SCHEDULE|"
    r"Annex|ANNEX|Appendix|APPENDIX|Part|PART|Chapter|CHAPTER|Table|TABLE)\s+"
    r"(?P<num>[0-9IVXLC]+(?:\.[0-9]+){0,3}[A-Za-z]?)\b"
)

# Match UK SI numbered clauses ("10.--(1)", "21.", "24.\u2014[F93") AND technical/NICE decimal headings ("5.1.1 Memorized", "1.3.7.2")
NUMBERED_CLAUSE_DEF_RE = re.compile(
    r"(?m)^\s*(?:\[F\d+\s*)?(?P<num>\d+[A-Z]?)\.(?:\s+[A-Z(\[]|\u2014|--|\u2013)"
)

DECIMAL_HEADING_DEF_RE = re.compile(
    r"(?m)^\s*(?P<num>\d+(?:\.\d+){1,3})\s*(?:[A-Z]|\n\s*[A-Z])"
)

NEGATION_EXCEPTION_RE = re.compile(
    r"\b(?:except|unless|does\s+not\s+apply|shall\s+not\s+apply|do\s+not\s+apply|"
    r"excluding|excluded|notwithstanding|subject\s+to|provided\s+that|exemption|derogation)\b",
    re.I,
)

TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "can", "may", "shall",
    "will", "under", "into", "than", "then", "when", "where", "which", "who",
    "any", "all", "its", "their", "such", "other", "more", "less", "been",
}


TOC_HEADER_RE = re.compile(
    r"(?im)^\s*(?:table\s+of\s+contents|contents|arrangement\s+of\s+(?:sections|regulations|articles|parts))\s*$"
)
DOT_LEADER_RE = re.compile(r"(?:\.\s*){5,}")


def detect_toc_page(text: str, page_num: int) -> bool:
    if len(DOT_LEADER_RE.findall(text)) >= 6:
        return True
    if page_num <= 12 and TOC_HEADER_RE.search(text):
        return True
    return False


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def normalize_target_key(kind: str, num: str) -> str:
    k = kind.lower().rstrip(".")
    if k == "reg":
        k = "regulation"
    elif k in ("sec", "recommendation"):
        k = "section"
    base_num = num.split("(")[0].strip().upper()
    return f"{k}:{base_num}"


def extract_page_text_with_tables(page: fitz.Page) -> tuple[str, int]:
    """Extract clean page text and serialize ruled tables to pipe-delimited Markdown."""
    raw_text = page.get_text("text")
    clean_text = re.sub(r"[ \t]+", " ", raw_text).strip()
    table_count = 0

    try:
        # Cap at <=600 vector paths so dense matplotlib/neuroimaging scatter plots never trigger O(N^2) table clustering
        drawings = page.get_drawings()
        if 4 <= len(drawings) <= 600:
            finder = page.find_tables()
            md_tables: list[str] = []
            for tab in getattr(finder, "tables", []):
                if getattr(tab, "row_count", 0) >= 2 and getattr(tab, "col_count", 0) >= 2:
                    md = tab.to_markdown().strip()
                    if md and "|" in md:
                        md_tables.append(md)
            if md_tables:
                table_count = len(md_tables)
                clean_text = clean_text + "\n\n[TABLES_MD]\n" + "\n\n".join(md_tables)
    except Exception:
        pass

    return clean_text, table_count


def scout_split_clause_traps(
    pages: list[dict[str, Any]],
    xref_edges: list[dict[str, Any]],
    min_page_gap: int = 5,
) -> list[dict[str, Any]]:
    """Deterministically select cross-page exception traps (0 GB VRAM, pre-Gemma)."""
    node_map = {p["node_id"]: p for p in pages}
    candidates: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for edge in xref_edges:
        src = node_map.get(edge["source_node"])
        tgt = node_map.get(edge["target_node"])
        if not src or not tgt:
            continue
        pair_key = (src["node_id"], tgt["node_id"])
        if pair_key in seen_pairs:
            continue

        same_doc = src["doc_id"] == tgt["doc_id"]
        page_gap = abs(tgt["page"] - src["page"]) if same_doc else 999
        if same_doc and page_gap < min_page_gap:
            continue

        neg_hits = sorted(set(m.group(0).lower() for m in NEGATION_EXCEPTION_RE.finditer(tgt["text"])))
        if not neg_hits:
            continue

        seen_pairs.add(pair_key)
        candidates.append(
            {
                "domain": src["domain"],
                "doc_id": src["doc_id"],
                "source_node": src["node_id"],
                "target_node": tgt["node_id"],
                "same_doc": same_doc,
                "page_gap": page_gap if same_doc else None,
                "cue": edge["cue"],
                "ref": edge["ref"],
                "source_heading": src["headings"][0] if src["headings"] else "",
                "target_heading": tgt["headings"][0] if tgt["headings"] else "",
                "target_exception_ops": neg_hits[:6],
            }
        )

    candidates.sort(
        key=lambda c: (
            1 if c["cue"] in ("subject to", "except as provided in", "except as provided by", "notwithstanding", "excluding", "amended_by_statute") else 0,
            len(c["target_exception_ops"]),
            c["page_gap"] or 50,
        ),
        reverse=True,
    )
    return candidates


def build_provenance_scope_tag(loaded_pages: list[dict[str, Any]]) -> str:
    """Build deterministic Python #47 scratchpad provenance scope tag for slice eviction."""
    loaded_ids = {p["node_id"] for p in loaded_pages}
    loaded_labels: list[str] = []
    unloaded_refs: list[str] = []
    seen_unloaded: set[str] = set()

    for p in loaded_pages:
        sec_tag = f" ({p['active_section']})" if p.get("active_section") else ""
        loaded_labels.append(f"{p['node_id']}{sec_tag}")
        for edge in p.get("out_Pointers", []):
            tgt_id = edge["target_node"]
            if tgt_id not in loaded_ids:
                label = f"{edge['ref']} -> {tgt_id}"
                if label not in seen_unloaded:
                    seen_unloaded.add(label)
                    unloaded_refs.append(label)
        for ooc in p.get("out_of_cap_refs", []):
            label = f"{ooc} (outside p.1-{MAX_PAGES_PER_DOC} cap)"
            if label not in seen_unloaded:
                seen_unloaded.add(label)
                unloaded_refs.append(label)

    loaded_str = ", ".join(loaded_labels) if loaded_labels else "none"
    unloaded_str = ", ".join(unloaded_refs[:8]) if unloaded_refs else "none"
    if len(unloaded_refs) > 8:
        unloaded_str += f" (+{len(unloaded_refs) - 8} more)"
    return f"Loaded: [{loaded_str} only] | Unloaded refs: [{unloaded_str} not fetched]"


def link_document_pages(doc_id: str, domain: str, doc_pages: list[dict[str, Any]], was_capped: bool) -> list[dict[str, Any]]:
    """Populate heading hierarchy, non-TOC anchor table, and namespaced out_Pointers for one PDF."""
    anchor_to_page: dict[str, int] = {}
    active_part: str | None = None
    active_chapter: str | None = None
    active_section: str | None = None

    for p in doc_pages:
        page_num = p["page"]
        clean_text = p["text"]
        is_toc = detect_toc_page(clean_text, page_num)
        p["is_toc"] = is_toc
        p["out_Pointers"] = []
        p["out_of_cap_refs"] = []

        if not is_toc:
            for am in ANCHOR_DEF_RE.finditer(clean_text):
                key = normalize_target_key(am.group("kind"), am.group("num"))
                anchor_to_page.setdefault(key, page_num)
                k_prefix = key.split(":")[0]
                if k_prefix == "part":
                    active_part = key
                elif k_prefix == "chapter":
                    active_chapter = key
                elif k_prefix in ("section", "regulation", "article", "schedule", "annex"):
                    active_section = key
                    if active_part:
                        anchor_to_page.setdefault(f"{active_part}/{key}", page_num)

            if domain in ("statutory", "history"):
                for cm in NUMBERED_CLAUSE_DEF_RE.finditer(clean_text):
                    cnum = cm.group("num").upper()
                    anchor_to_page.setdefault(f"section:{cnum}", page_num)
                    anchor_to_page.setdefault(f"regulation:{cnum}", page_num)
                    anchor_to_page.setdefault(f"article:{cnum}", page_num)
                    active_section = f"section:{cnum}"
            for dm in DECIMAL_HEADING_DEF_RE.finditer(clean_text):
                dnum = dm.group("num").upper()
                anchor_to_page.setdefault(f"section:{dnum}", page_num)
                active_section = f"section:{dnum}"

        p["active_part"] = active_part
        p["active_chapter"] = active_chapter
        p["active_section"] = active_section
        p["section_uid"] = f"{doc_id}::{active_section or f'page:{page_num}'}"

    page_by_num = {p["page"]: p for p in doc_pages}
    doc_edges: list[dict[str, Any]] = []

    for p in doc_pages:
        if p.get("is_toc"):
            continue
        seen_targets: set[str] = set()

        def _resolve_page(key: str) -> int | None:
            if p.get("active_part") and f"{p['active_part']}/{key}" in anchor_to_page:
                return anchor_to_page[f"{p['active_part']}/{key}"]
            return anchor_to_page.get(key)

        def _add_edge(target_page: int | None, cue_label: str, ref_key: str) -> None:
            if not target_page or target_page == p["page"] or target_page not in page_by_num:
                return
            if page_by_num[target_page].get("is_toc"):
                return
            target_node = f"{doc_id}#p{target_page}"
            if target_node in seen_targets:
                return
            seen_targets.add(target_node)
            namespaced_ref = f"{doc_id}::{ref_key}"
            p["out_Pointers"].append(
                {
                    "target_node": target_node,
                    "cue": cue_label,
                    "ref": namespaced_ref,
                }
            )
            doc_edges.append(
                {
                    "source_node": p["node_id"],
                    "target_node": target_node,
                    "domain": domain,
                    "cue": cue_label,
                    "ref": namespaced_ref,
                }
            )

        def _record_ooc_if_needed(key: str) -> None:
            if was_capped and key.startswith(("annex:", "schedule:", "appendix:")):
                ns_ooc = f"{doc_id}::{key}"
                if ns_ooc not in p["out_of_cap_refs"]:
                    p["out_of_cap_refs"].append(ns_ooc)

        for xm in XREF_TRIGGER_RE.finditer(p["text"]):
            cue = " ".join(xm.group("cue").lower().split())
            key = normalize_target_key(xm.group("kind"), xm.group("num"))
            t_pg = _resolve_page(key)
            if t_pg:
                _add_edge(t_pg, cue, key)
            else:
                _record_ooc_if_needed(key)

        for pm in PAREN_SECTION_REF_RE.finditer(p["text"]):
            key = normalize_target_key(pm.group("kind"), pm.group("num"))
            t_pg = _resolve_page(key)
            if t_pg:
                _add_edge(t_pg, "paren_section_ref", key)
            else:
                _record_ooc_if_needed(key)

        for sm in STANDALONE_SCHEDULE_REF_RE.finditer(p["text"]):
            key = normalize_target_key(sm.group("kind"), sm.group("num"))
            t_pg = _resolve_page(key)
            if t_pg:
                _add_edge(t_pg, "intra_doc_schedule_ref", key)
            else:
                _record_ooc_if_needed(key)

        for rm in REL_PARENT_REF_RE.finditer(p["text"]):
            rkind = rm.group("kind").lower()
            parent_key: str | None = None
            if rkind == "part":
                parent_key = p.get("active_part")
            elif rkind == "chapter":
                parent_key = p.get("active_chapter")
            elif p.get("active_section") and p["active_section"].startswith(rkind + ":"):
                parent_key = p["active_section"]
            elif p.get("active_section"):
                parent_key = p["active_section"]
            if parent_key:
                _add_edge(_resolve_page(parent_key), f"relative_this_{rkind}", parent_key)

        for subm in REL_SUBCLAUSE_REF_RE.finditer(p["text"]):
            direction = subm.group("dir").lower()
            subnum = subm.group("subnum")
            if direction == "above" and p.get("active_section"):
                _add_edge(_resolve_page(p["active_section"]), f"relative_subclause_({subnum})_above", p["active_section"])
            elif direction == "below" and (p["page"] + 1) in page_by_num:
                _add_edge(p["page"] + 1, f"relative_subclause_({subnum})_below", f"page:{p['page'] + 1}")

    return doc_edges


def relink_existing_index() -> dict[str, Any]:
    """Re-link anchors, TOC skips, part-scoped sections, and split traps in <1s without re-OCR/tables."""
    index_obj = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    pages_out = index_obj["pages"]
    capped_docs = {o["doc_id"] for o in index_obj.get("truncated_outliers", [])}

    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pages_out:
        by_doc[p["doc_id"]].append(p)

    xref_edges: list[dict[str, Any]] = []
    for doc_id, dpages in by_doc.items():
        dpages.sort(key=lambda x: x["page"])
        xref_edges.extend(link_document_pages(doc_id, dpages[0]["domain"], dpages, doc_id in capped_docs))

    node_ids = {p["node_id"]: p for p in pages_out}
    if "HIS_PARLIAMENT_ACT_1911#p1" in node_ids and "HIS_PARLIAMENT_ACT_1949#p1" in node_ids:
        node_ids["HIS_PARLIAMENT_ACT_1911#p1"]["out_Pointers"].append(
            {"target_node": "HIS_PARLIAMENT_ACT_1949#p1", "cue": "amended_by_statute", "ref": "HIS_PARLIAMENT_ACT_1949::act:1949"}
        )
        xref_edges.append(
            {"source_node": "HIS_PARLIAMENT_ACT_1911#p1", "target_node": "HIS_PARLIAMENT_ACT_1949#p1", "domain": "history", "cue": "amended_by_statute", "ref": "HIS_PARLIAMENT_ACT_1949::act:1949"}
        )

    split_trap_candidates = scout_split_clause_traps(pages_out, xref_edges, min_page_gap=5)
    index_obj["schema_version"] = "0.5.2"
    index_obj["total_xref_edges"] = len(xref_edges)
    index_obj["total_split_clause_trap_candidates"] = len(split_trap_candidates)
    index_obj["top_split_clause_trap_candidates"] = split_trap_candidates[:40]
    INDEX_PATH.write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
    return index_obj


def build_index() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}. Run fetch_corpus_pdfs.py first.")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    pages_out: list[dict[str, Any]] = []
    xref_edges: list[dict[str, Any]] = []
    truncated_outliers: list[dict[str, Any]] = []
    total_md_tables = 0
    homonym_doc_hits: dict[str, dict[str, int]] = {h: defaultdict(int) for h in HOMONYM_PROBES}

    docs_list = manifest["documents"]
    total_docs = len(docs_list)
    for d_idx, doc_meta in enumerate(docs_list, start=1):
        doc_id = doc_meta["doc_id"]
        domain = doc_meta["domain"]
        pdf_path = CORPUS_DIR / doc_meta["rel_path"]
        if not pdf_path.exists():
            continue
        print(f"  [{d_idx:2d}/{total_docs}] Indexing {doc_id} ({domain})...", flush=True)

        doc = fitz.open(str(pdf_path))
        # Namespaced intra-doc heading lookup: key ("regulation:24") -> definition start page
        anchor_to_page: dict[str, int] = {}
        doc_pages: list[dict[str, Any]] = []
        seen_homonyms_in_doc: set[str] = set()

        active_part: str | None = None
        active_chapter: str | None = None
        active_section: str | None = None

        raw_page_count = doc.page_count
        capped_page_count = min(raw_page_count, MAX_PAGES_PER_DOC)
        if raw_page_count > MAX_PAGES_PER_DOC:
            truncated_outliers.append(
                {
                    "doc_id": doc_id,
                    "domain": domain,
                    "original_pages": raw_page_count,
                    "indexed_pages_cap": capped_page_count,
                }
            )

        try:
            for p_idx in range(capped_page_count):
                page_num = p_idx + 1
                page = doc.load_page(p_idx)
                clean_text, table_count = extract_page_text_with_tables(page)
                if len(clean_text) < 40:
                    continue
                total_md_tables += table_count

                headings = [m.group(0).strip()[:90] for m in HEADING_RE.finditer(clean_text)][:4]
                approx_tok = max(1, len(clean_text) // 4)

                low = clean_text.lower()
                for h in HOMONYM_PROBES:
                    if re.search(r"\b" + re.escape(h) + r"\b", low):
                        seen_homonyms_in_doc.add(h)

                node_id = f"{doc_id}#p{page_num}"
                page_rec = {
                    "node_id": node_id,
                    "section_uid": f"{doc_id}::page:{page_num}",
                    "doc_id": doc_id,
                    "domain": domain,
                    "title": doc_meta["title"],
                    "page": page_num,
                    "is_toc": False,
                    "active_part": None,
                    "active_chapter": None,
                    "active_section": None,
                    "headings": headings,
                    "markdown_tables": table_count,
                    "approx_tokens": approx_tok,
                    "text": clean_text,
                    "out_Pointers": [],
                    "out_of_cap_refs": [],
                }
                doc_pages.append(page_rec)
        finally:
            doc.close()

        for h in seen_homonyms_in_doc:
            homonym_doc_hits[h][domain] += 1

        xref_edges.extend(link_document_pages(doc_id, domain, doc_pages, raw_page_count > capped_page_count))
        pages_out.extend(doc_pages)

    # Explicit cross-document historical amendment edge (Parliament Act 1911 <-> 1949)
    node_ids = {p["node_id"]: p for p in pages_out}
    if "HIS_PARLIAMENT_ACT_1911#p1" in node_ids and "HIS_PARLIAMENT_ACT_1949#p1" in node_ids:
        node_ids["HIS_PARLIAMENT_ACT_1911#p1"]["out_Pointers"].append(
            {
                "target_node": "HIS_PARLIAMENT_ACT_1949#p1",
                "cue": "amended_by_statute",
                "ref": "HIS_PARLIAMENT_ACT_1949::act:1949",
            }
        )
        xref_edges.append(
            {
                "source_node": "HIS_PARLIAMENT_ACT_1911#p1",
                "target_node": "HIS_PARLIAMENT_ACT_1949#p1",
                "domain": "history",
                "cue": "amended_by_statute",
                "ref": "HIS_PARLIAMENT_ACT_1949::act:1949",
            }
        )

    homonym_summary = {
        h: dict(sorted(dom_map.items()))
        for h, dom_map in homonym_doc_hits.items()
    }

    split_trap_candidates = scout_split_clause_traps(pages_out, xref_edges, min_page_gap=5)

    index_obj = {
        "schema_version": "0.5.1",
        "max_pages_per_doc_cap": MAX_PAGES_PER_DOC,
        "truncated_outliers": truncated_outliers,
        "total_pdfs": manifest["total_pdfs"],
        "domain_counts": manifest["domain_counts"],
        "total_indexed_pages": len(pages_out),
        "total_markdown_tables": total_md_tables,
        "total_approx_tokens": sum(p["approx_tokens"] for p in pages_out),
        "total_xref_edges": len(xref_edges),
        "total_split_clause_trap_candidates": len(split_trap_candidates),
        "top_split_clause_trap_candidates": split_trap_candidates[:40],
        "homonym_doc_distribution": homonym_summary,
        "pages": pages_out,
    }
    INDEX_PATH.write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
    return index_obj


def bm25_rank(pages: list[dict[str, Any]], query: str) -> list[tuple[float, dict[str, Any]]]:
    q_terms = tokenize(query)
    if not q_terms or not pages:
        return []
    n_docs = len(pages)
    doc_tokens = [tokenize(p["text"] + " " + " ".join(p["headings"])) for p in pages]
    avg_dl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)

    df: Counter[str] = Counter()
    for dt in doc_tokens:
        for term in set(dt):
            df[term] += 1

    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, dict[str, Any]]] = []
    for page, dt in zip(pages, doc_tokens):
        if not dt:
            continue
        tf = Counter(dt)
        dl = len(dt)
        score = 0.0
        for qt in q_terms:
            if tf[qt] == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            denom = tf[qt] + k1 * (1.0 - b + b * dl / max(1.0, avg_dl))
            score += idf * (tf[qt] * (k1 + 1.0)) / denom
        if score > 0.0:
            if page.get("is_toc"):
                score *= 0.25
            scored.append((score, page))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def infer_domain_non_oracle(all_pages: list[dict[str, Any]], query: str) -> tuple[str | None, dict[str, float]]:
    """Infer domain purely from user query text via top-12 BM25 score mass (0 oracle tags)."""
    ranked = bm25_rank(all_pages, query)[:12]
    mass: dict[str, float] = defaultdict(float)
    for sc, p in ranked:
        mass[p["domain"]] += sc
    if not mass:
        return None, {}
    best_dom = max(mass.items(), key=lambda kv: kv[1])[0]
    return best_dom, {k: round(v, 2) for k, v in sorted(mass.items(), key=lambda kv: kv[1], reverse=True)}


def _pack_top_k(ranked: list[tuple[float, dict[str, Any]]], budget_tokens: int) -> tuple[list[tuple[float, dict[str, Any]]], int]:
    picked: list[tuple[float, dict[str, Any]]] = []
    used = 0
    for sc, p in ranked:
        if used + p["approx_tokens"] > budget_tokens and picked:
            continue
        if used + p["approx_tokens"] <= budget_tokens:
            picked.append((sc, p))
            used += p["approx_tokens"]
        if used >= budget_tokens * 0.92 or len(picked) >= 5:
            break
    return picked, used


def compare_retrievers(index_obj: dict[str, Any], query: str, explicit_domain: str | None, budget_tokens: int) -> None:
    all_pages = index_obj["pages"]
    node_map = {p["node_id"]: p for p in all_pages}

    if explicit_domain:
        active_domain = explicit_domain
        dom_mode = f"EXPLICIT({active_domain})"
    else:
        active_domain, dom_mass = infer_domain_non_oracle(all_pages, query)
        dom_mode = f"NON-ORACLE INFERRED({active_domain} | mass={dom_mass})"

    print(f"\n=== 3-WAY FAIR RETRIEVER ABLATION (budget={budget_tokens} tok) ===")
    print(f"Query         : {query!r}")
    print(f"Shared Collar : {dom_mode}")

    # A1. Naive unfiltered BM25 across all 56 PDFs
    naive_ranked = bm25_rank(all_pages, query)
    naive_picked, naive_used = _pack_top_k(naive_ranked, budget_tokens)
    print(f"\n[A1] Unfiltered All-Domain Top-K ({len(naive_picked)} pages, ~{naive_used} tok):")
    for sc, p in naive_picked:
        hdr = p["headings"][0] if p["headings"] else "(no heading)"
        print(f"  - [{p['domain']:10s}] {p['node_id']:30s} | score={sc:5.2f} | ~{p['approx_tokens']:4d} tok | {hdr[:52]}")

    # A2. Fair Non-Oracle Domain-Filtered Top-K (0 pointer hops -- isolates 1-hop pointer chase!)
    scoped_pages = [p for p in all_pages if (not active_domain or p["domain"] == active_domain)]
    scoped_ranked = bm25_rank(scoped_pages, query)
    fair_picked, fair_used = _pack_top_k(scoped_ranked, budget_tokens)
    print(f"\n[A2] Shared Domain-Collar Top-K [0 Hops] ({len(fair_picked)} pages, ~{fair_used} tok):")
    for sc, p in fair_picked:
        hdr = p["headings"][0] if p["headings"] else "(no heading)"
        print(f"  - [{p['domain']:10s}] {p['node_id']:30s} | score={sc:5.2f} | ~{p['approx_tokens']:4d} tok | {hdr[:52]}")

    # B. Typed Pointer Router: SAME domain collar + primary hit + 1-hop exception chase
    ptr_picked: list[tuple[str, dict[str, Any]]] = []
    seen_nodes: set[str] = set()
    ptr_used = 0

    for sc, p in scoped_ranked[:4]:
        if p["node_id"] not in seen_nodes and ptr_used + p["approx_tokens"] <= budget_tokens:
            ptr_picked.append((f"PRIMARY({sc:.2f})", p))
            seen_nodes.add(p["node_id"])
            ptr_used += p["approx_tokens"]

            for edge in p["out_Pointers"]:
                tgt = node_map.get(edge["target_node"])
                if tgt and tgt["node_id"] not in seen_nodes and ptr_used + tgt["approx_tokens"] <= budget_tokens:
                    short_ref = edge["ref"].split("::")[-1]
                    ptr_picked.append((f"1-HOP[{edge['cue']}->{short_ref}]", tgt))
                    seen_nodes.add(tgt["node_id"])
                    ptr_used += tgt["approx_tokens"]

    print(f"\n[B] Typed Pointer Router [Shared Collar + 1-Hop Chase] ({len(ptr_picked)} pages, ~{ptr_used} tok):")
    for why, p in ptr_picked:
        hdr = p["headings"][0] if p["headings"] else "(no heading)"
        print(f"  - [{p['domain']:10s}] {p['node_id']:30s} | {why:36s} | ~{p['approx_tokens']:4d} tok | {hdr[:45]}")

    scope_tag = build_provenance_scope_tag([p for _, p in ptr_picked])
    print(f"\n[#47 Vented-Scratchpad Provenance Tag]:\n  {scope_tag}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and query Phase-2 In-Between Layer PDF pointer index.")
    parser.add_argument("--rebuild", action="store_true", help="Force full PDF rebuild of pointer_index.json.")
    parser.add_argument("--relink-only", action="store_true", help="Fast <1s re-link of anchors/TOC/edges on existing pointer_index.json.")
    parser.add_argument("--scout-traps", action="store_true", help="Print top deterministic split-clause exception traps.")
    parser.add_argument("--query", type=str, default="", help="Optional test query comparing 3-way fair retriever ablation.")
    parser.add_argument("--domain", type=str, default="", help="Optional explicit domain override (default: non-oracle inferred).")
    parser.add_argument("--budget-tokens", type=int, default=2400, help="Token budget per query (default: 2400).")
    args = parser.parse_args()

    if args.rebuild or not INDEX_PATH.exists():
        index_obj = build_index()
    elif args.relink_only:
        index_obj = relink_existing_index()
    else:
        index_obj = json.loads(INDEX_PATH.read_text(encoding="utf-8"))

    print("=== POINTER INDEX TELEMETRY (v0.5.1) ===")
    print(f"Index Path       : {INDEX_PATH}")
    print(f"Indexed PDFs     : {index_obj['total_pdfs']} across {index_obj['domain_counts']} (cap <= {index_obj.get('max_pages_per_doc_cap', 120)} pp/doc)")
    if index_obj.get("truncated_outliers"):
        print(f"Trimmed Outliers : {index_obj['truncated_outliers']}")
    print(f"Indexed Pages    : {index_obj['total_indexed_pages']:,} pages (~{index_obj['total_approx_tokens']:,} tokens)")
    print(f"Markdown Tables  : {index_obj.get('total_markdown_tables', 0):,} pipe-serialized ruled tables")
    print(f"XRef Pointers    : {index_obj['total_xref_edges']:,} namespaced internal/relative/amendment edges")
    print(f"Split-Trap Pairs : {index_obj.get('total_split_clause_trap_candidates', 0):,} deterministic cross-page exception traps (gap >= 5 pp)")
    print("Cross-Domain Homonym Collision Map (PDF count containing exact word per domain):")
    for word, dmap in index_obj["homonym_doc_distribution"].items():
        span = len([k for k, v in dmap.items() if v > 0])
        print(f"  - {word:12s} ({span}/4 domains): {dmap}")

    if args.scout_traps:
        traps = index_obj.get("top_split_clause_trap_candidates", [])
        print(f"\n=== TOP DETERMINISTIC SPLIT-CLAUSE EXCEPTION TRAPS (showing {min(12, len(traps))} of {index_obj.get('total_split_clause_trap_candidates', 0)}) ===")
        for idx, t in enumerate(traps[:12], 1):
            gap_str = f"gap={t['page_gap']}pp" if t["same_doc"] else "cross-doc"
            short_ref = t["ref"].split("::")[-1]
            print(f"  {idx:2d}. [{t['domain']:10s}] {t['source_node']} -> {t['target_node']} ({gap_str}) | cue='{t['cue']}' -> {short_ref} | ops={t['target_exception_ops']}")

    if args.query:
        compare_retrievers(index_obj, args.query, args.domain.strip() or None, args.budget_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
