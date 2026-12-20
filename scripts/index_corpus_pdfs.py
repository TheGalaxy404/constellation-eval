"""Phase-2 In-Between Layer PDF section & cross-reference pointer indexer (v0.5.3).

Extracts page-level text + Markdown pipe tables from corpus_pdfs/manifest.json via PyMuPDF 2.2+,
caps extreme single-file page outliers (<= 138 pages), builds a namespaced (doc_id, section_id)
heading tree with container-scoped clause anchors, external-Act suppression, unique symbol-call
linking (e.g., SampleNTT), orthogonal drawing-cluster table classification, and 1-hop pointer edges.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pymupdf

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pointer_router import MAX_PAGES_PER_DOC, PointerIndexCache, build_provenance_scope_tag

CORPUS_DIR = ROOT_DIR / "corpus_pdfs"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"
INDEX_PATH = CORPUS_DIR / "pointer_index.json"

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
    r"Section\s+\d+[A-Za-z]?|Regulation\s+\d+[A-Za-z]?|Algorithm\s+\d+\s+[A-Za-z0-9_.()-]+|"
    r"SCHEDULE\s+[0-9A-Z]*|ANNEX\s+[0-9A-Z]*|"
    r"\d+(?:\.\d+){0,5}\s+[A-Z][A-Za-z0-9 ,()-]{3,70})$"
)

XREF_TRIGGER_RE = re.compile(
    r"\b(?P<cue>subject\s+to|except\s+as\s+provided\s+(?:in|by)|except\s+under|notwithstanding|"
    r"pursuant\s+to|in\s+accordance\s+with|excluded\s+by|excluding|provided\s+(?:that|in)|"
    r"under|by\s+virtue\s+of|see\s+also|see|satisfying\s+the\s+requirements\s+in)\s+"
    r"(?P<kind>section|sec\.?|article|regulation|reg\.?|schedule|annex|appendix|part|table|algorithm|alg\.?|paragraph|clause|recommendation)\s+"
    r"(?P<num>[0-9IVXLC]+(?:\.[0-9]+){0,5}[A-Za-z]?(?:\([0-9a-z]+\))?)",
    re.I,
)

PAREN_SECTION_REF_RE = re.compile(
    r"\((?:see\s+)?(?P<kind>section|sec\.?|table|algorithm|alg\.?|appendix|annex|schedule|regulation|reg\.?)\s+"
    r"(?P<num>[0-9IVXLC]+(?:\.[0-9]+){0,5}[A-Za-z]?)\)",
    re.I,
)

STANDALONE_SCHEDULE_REF_RE = re.compile(
    r"\b(?P<kind>schedule|annex|appendix|table|algorithm)\s+(?P<num>[0-9IVXLC]+[A-Za-z]?)\b",
    re.I,
)

EXTERNAL_ACT_SUFFIX_RE = re.compile(
    r"^\s+of\s+(?:the\s+)?(?P<ext_title>[A-Z][A-Za-z0-9 ,()'-]{2,70}?\s+"
    r"(?:Act|Regulations?|Order|Rules?|Charter|Convention|Treaty|Code)(?:\s+(?:of\s+)?\d{4})?)\b"
)

REL_PARENT_REF_RE = re.compile(
    r"\b(?P<dir>this)\s+(?P<kind>part|chapter|section|regulation|article|schedule|annex)\b",
    re.I,
)

REL_SUBCLAUSE_REF_RE = re.compile(
    r"\b(?P<subkind>subsection|paragraph|sub-paragraph|clause)\s*\((?P<subnum>[0-9a-z]+)\)\s+(?P<dir>above|below)\b",
    re.I,
)

ANCHOR_DEF_RE = re.compile(
    r"(?m)^\s*(?P<kind>Section|SECTION|Article|ARTICLE|Regulation|REGULATION|Schedule|SCHEDULE|"
    r"Annex|ANNEX|Appendix|APPENDIX|Part|PART|Chapter|CHAPTER|Table|TABLE|Algorithm|ALGORITHM)\s+"
    r"(?P<num>[0-9IVXLC]+(?:\.[0-9]+){0,5}[A-Za-z]?)\b"
)

NUMBERED_CLAUSE_DEF_RE = re.compile(
    r"(?m)^\s*(?:\[F\d+\s*)?(?P<num>\d+[A-Z]?)\.(?:\s+[A-Z(\[]|\u2014|--|\u2013)"
)

DECIMAL_HEADING_DEF_RE = re.compile(
    r"(?m)^\s*(?P<num>\d+(?:\.\d+){1,5})\s*(?:[A-Z]|\n\s*[A-Z])"
)

ALGO_SYMBOL_DEF_RE = re.compile(
    r"(?m)^\s*Algorithm\s+\d+\s+(?P<sym>[A-Z][A-Za-z0-9_.]{2,})\s*\("
)
SYMBOL_CALL_RE = re.compile(r"\b(?P<sym>[A-Z][A-Za-z0-9_.]{2,})\s*\(")

NEGATION_EXCEPTION_RE = re.compile(
    r"\b(?:except|unless|does\s+not\s+apply|shall\s+not\s+apply|do\s+not\s+apply|"
    r"excluding|excluded|notwithstanding|subject\s+to|provided\s+that|exemption|derogation)\b",
    re.I,
)

TOC_HEADER_RE = re.compile(
    r"(?im)^\s*(?:table\s+of\s+contents|contents|list\s+of\s+(?:tables|figures|algorithms)|"
    r"arrangement\s+of\s+(?:sections|regulations|articles|parts))\s*$"
)
DOT_LEADER_RE = re.compile(r"(?:\.\s*){5,}")
TOC_TRAILING_PAGE_LINE_RE = re.compile(
    r"(?m)^\s*(?:\d+(?:\.\d+)+|\d+\s+[A-Z]|[A-Z]\.\d+|Algorithm\s+\d+|Table\s+\d+|Figure\s+\d+)"
    r"[^\n]{3,85}?\s+\d{1,3}\s*$"
)
TABLE_CAPTION_RE = re.compile(r"(?im)^\s*Table\s+[0-9IVXLC]+\b")
ANCHOR_PROSE_VERB_AFTER_RE = re.compile(
    r"^\s+(?:provides?|sets?\s+out|applies|requires?|allows?|permits?|makes?|is|are|was|were|has|have|shall|may|must|amends?|inserts?|omits?|substitutes?)\b",
    re.I,
)

EDGE_CUE_PRIORITY = {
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


def detect_toc_page(text: str, page_num: int) -> bool:
    if len(DOT_LEADER_RE.findall(text)) >= 6:
        return True
    if page_num <= 15 and TOC_HEADER_RE.search(text):
        return True
    if page_num <= 15 and len(TOC_TRAILING_PAGE_LINE_RE.findall(text)) >= 6:
        return True
    return False


def normalize_target_key(kind: str, num: str) -> str:
    k = kind.lower().rstrip(".")
    if k == "reg":
        k = "regulation"
    elif k in ("sec", "recommendation"):
        k = "section"
    elif k == "alg":
        k = "algorithm"
    base_num = num.split("(")[0].strip().upper()
    return f"{k}:{base_num}"


def infer_primary_clause_kind(doc_id: str, doc_title: str, anchor_to_page: dict[str, int]) -> str:
    """Determine primary numbered-clause container kind so '10.--(1)' does not pollute all 3 namespaces."""
    t_low = f"{doc_id} {doc_title}".lower()
    if any(w in t_low for w in ("regulation", "regulations", "tupe", "wtr", "order", "rules")):
        return "regulation"
    if any(w in t_low for w in ("charter", "convention", "treaty", "unclos", "declaration", "statute of")):
        return "article"
    counts = Counter(k.split(":")[0] for k in anchor_to_page if ":" in k)
    for candidate in ("regulation", "article", "section"):
        if counts[candidate] > 0 and counts[candidate] >= max(counts["regulation"], counts["article"], counts["section"]):
            return candidate
    return "section"


def _is_same_document_title(ext_title: str, doc_title: str) -> bool:
    norm_ext = re.sub(r"[^a-z0-9]+", " ", ext_title.lower()).strip()
    norm_doc = re.sub(r"[^a-z0-9]+", " ", doc_title.lower()).strip()
    if not norm_ext or not norm_doc:
        return False
    return norm_ext in norm_doc or norm_doc in norm_ext


def _count_orthogonal_segments(drawings: list[dict[str, Any]], clip_rect: pymupdf.Rect | None = None) -> int:
    """Count horizontal/vertical table-rule line and rectangle primitives (optionally inside clip_rect)."""
    n_orth = 0
    for d in drawings:
        d_rect = d.get("rect")
        if clip_rect is not None and d_rect is not None and not clip_rect.intersects(d_rect):
            continue
        for item in d.get("items", ()):
            op = item[0]
            if op == "l":
                p1, p2 = item[1], item[2]
                dx = abs(p1.x - p2.x)
                dy = abs(p1.y - p2.y)
                if (dx <= 1.0 and dy >= 12.0) or (dy <= 1.0 and dx >= 12.0):
                    n_orth += 1
            elif op == "re":
                r = item[1]
                if abs(r.width) >= 12.0 and abs(r.height) >= 8.0:
                    n_orth += 2
    return n_orth


def _extract_valid_markdown_tables(finder: Any) -> list[str]:
    md_tables: list[str] = []
    for tab in getattr(finder, "tables", []):
        if getattr(tab, "row_count", 0) >= 2 and getattr(tab, "col_count", 0) >= 2:
            md = tab.to_markdown().strip()
            if md and "|" in md:
                md_tables.append(md)
    return md_tables


def extract_page_text_with_tables(page: pymupdf.Page) -> tuple[str, int, dict[str, Any]]:
    """Extract clean page text and serialize ruled/booktabs tables using orthogonal drawing filtering."""
    raw_text = page.get_text("text")
    clean_text = re.sub(r"[ \t]+", " ", raw_text).strip()
    table_count = 0
    has_caption = bool(TABLE_CAPTION_RE.search(raw_text))
    n_paths = 0
    n_orth = 0

    try:
        drawings = page.get_drawings()
        n_paths = len(drawings)
        n_orth = _count_orthogonal_segments(drawings)
        md_tables: list[str] = []

        if 3 <= n_orth <= 480 and n_paths <= 700:
            md_tables = _extract_valid_markdown_tables(page.find_tables())
            if not md_tables and has_caption and n_orth >= 3:
                # Fallback for 3-rule scientific booktabs tables lacking vertical cell borders
                md_tables = _extract_valid_markdown_tables(
                    page.find_tables(vertical_strategy="text", horizontal_strategy="lines")
                )
        elif n_paths > 700 and n_orth >= 4 and hasattr(page, "cluster_drawings"):
            # Mixed dense vector plot + table page: isolate low-path orthogonal drawing clusters
            for bbox in page.cluster_drawings(drawings=drawings):
                c_rect = pymupdf.Rect(bbox)
                if c_rect.width < 90.0 or c_rect.height < 32.0:
                    continue
                c_paths = sum(
                    1 for d in drawings if d.get("rect") is not None and c_rect.intersects(d["rect"])
                )
                c_orth = _count_orthogonal_segments(drawings, clip_rect=c_rect)
                if 3 <= c_orth <= 360 and c_paths <= 480:
                    md_tables.extend(_extract_valid_markdown_tables(page.find_tables(clip=c_rect)))

        if md_tables:
            # Deduplicate identical clipped markdown blocks
            dedup_md = list(dict.fromkeys(md_tables))
            table_count = len(dedup_md)
            clean_text = clean_text + "\n\n[TABLES_MD]\n" + "\n\n".join(dedup_md)
    except Exception:
        pass

    telem = {
        "n_paths": n_paths,
        "n_orth": n_orth,
        "n_tables": table_count,
        "has_caption": int(has_caption),
    }
    return clean_text, table_count, telem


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
                "source_heading": src.get("heading_first") or (src["headings"][0] if src["headings"] else ""),
                "target_heading": tgt.get("heading_first") or (tgt["headings"][0] if tgt["headings"] else ""),
                "target_exception_ops": neg_hits[:6],
            }
        )

    candidates.sort(
        key=lambda c: (
            1
            if c["cue"]
            in (
                "subject to",
                "except as provided in",
                "except as provided by",
                "notwithstanding",
                "excluding",
                "amended_by_statute",
            )
            else 0,
            len(c["target_exception_ops"]),
            c["page_gap"] or 50,
        ),
        reverse=True,
    )
    return candidates


def link_document_pages(
    doc_id: str,
    domain: str,
    doc_title: str,
    doc_pages: list[dict[str, Any]],
    was_capped: bool,
) -> list[dict[str, Any]]:
    """Populate heading hierarchy, container-scoped anchor table, symbol definitions, and out_Pointers."""
    anchor_to_page: dict[str, int] = {}
    prelim_anchors: dict[str, int] = {}
    symbol_def_pages: dict[str, set[int]] = defaultdict(set)

    # First pass: TOC flags + preliminary container counts + unique algorithm symbol definitions
    for p in doc_pages:
        page_num = p["page"]
        clean_text = p["text"]
        is_toc = detect_toc_page(clean_text, page_num)
        p["is_toc"] = is_toc
        p["out_Pointers"] = []
        p["out_of_cap_refs"] = []
        p["unresolved_external_refs"] = []
        if is_toc:
            continue
        for am in ANCHOR_DEF_RE.finditer(clean_text):
            if ANCHOR_PROSE_VERB_AFTER_RE.match(clean_text[am.end() : am.end() + 40]):
                continue
            key = normalize_target_key(am.group("kind"), am.group("num"))
            prelim_anchors.setdefault(key, page_num)
        for sym_m in ALGO_SYMBOL_DEF_RE.finditer(clean_text):
            symbol_def_pages[sym_m.group("sym")].add(page_num)

    unique_symbol_to_page: dict[str, int] = {
        sym: next(iter(pgs)) for sym, pgs in symbol_def_pages.items() if len(pgs) == 1
    }
    primary_clause_kind = infer_primary_clause_kind(doc_id, doc_title, prelim_anchors)

    # Second pass: strict page-order anchor registration so body clauses beat Explanatory Notes
    active_part: str | None = None
    active_chapter: str | None = None
    active_section: str | None = None
    for p in doc_pages:
        page_num = p["page"]
        clean_text = p["text"]
        if not p["is_toc"]:
            for am in ANCHOR_DEF_RE.finditer(clean_text):
                if ANCHOR_PROSE_VERB_AFTER_RE.match(clean_text[am.end() : am.end() + 40]):
                    continue
                key = normalize_target_key(am.group("kind"), am.group("num"))
                anchor_to_page.setdefault(key, page_num)
                k_prefix = key.split(":")[0]
                if k_prefix == "part":
                    active_part = key
                elif k_prefix == "chapter":
                    active_chapter = key
                elif k_prefix in ("section", "regulation", "article", "schedule", "annex", "algorithm"):
                    active_section = key
                    if active_part:
                        anchor_to_page.setdefault(f"{active_part}/{key}", page_num)

            if domain in ("statutory", "history"):
                for cm in NUMBERED_CLAUSE_DEF_RE.finditer(clean_text):
                    cnum = cm.group("num").upper()
                    scoped_key = f"{primary_clause_kind}:{cnum}"
                    anchor_to_page.setdefault(scoped_key, page_num)
                    active_section = scoped_key
                    if active_part:
                        anchor_to_page.setdefault(f"{active_part}/{scoped_key}", page_num)

            for dm in DECIMAL_HEADING_DEF_RE.finditer(clean_text):
                dnum = dm.group("num").upper()
                dkey = f"section:{dnum}"
                anchor_to_page.setdefault(dkey, page_num)
                active_section = dkey

        p["active_part"] = active_part
        p["active_chapter"] = active_chapter
        p["active_section"] = active_section
        p["section_uid"] = f"{doc_id}::{active_section or f'page:{page_num}'}"

    page_by_num = {p["page"]: p for p in doc_pages}
    doc_edges: list[dict[str, Any]] = []

    for p in doc_pages:
        if p.get("is_toc"):
            continue
        edge_by_target: dict[str, dict[str, Any]] = {}

        def _resolve_page(key: str) -> int | None:
            if p.get("active_part") and f"{p['active_part']}/{key}" in anchor_to_page:
                return anchor_to_page[f"{p['active_part']}/{key}"]
            return anchor_to_page.get(key)

        def _is_external_ref(match_end: int, key: str) -> bool:
            tail = p["text"][match_end : match_end + 96]
            em = EXTERNAL_ACT_SUFFIX_RE.match(tail)
            if not em:
                return False
            ext_title = " ".join(em.group("ext_title").split())
            if _is_same_document_title(ext_title, doc_title):
                return False
            ext_rec = f"{key} of {ext_title}"
            if ext_rec not in p["unresolved_external_refs"]:
                p["unresolved_external_refs"].append(ext_rec)
            return True

        def _cue_rank(cue_label: str) -> int:
            if cue_label.startswith("relative_"):
                return 8
            return EDGE_CUE_PRIORITY.get(cue_label, 7)

        def _add_edge(target_page: int | None, cue_label: str, ref_key: str) -> None:
            if not target_page or target_page == p["page"] or target_page not in page_by_num:
                return
            if page_by_num[target_page].get("is_toc"):
                return
            target_node = f"{doc_id}#p{target_page}"
            namespaced_ref = f"{doc_id}::{ref_key}"
            existing = edge_by_target.get(target_node)
            if existing is not None:
                if _cue_rank(cue_label) < _cue_rank(existing["cue"]):
                    existing["cue"] = cue_label
                    existing["ref"] = namespaced_ref
                return
            edge_by_target[target_node] = {
                "target_node": target_node,
                "cue": cue_label,
                "ref": namespaced_ref,
            }

        def _record_ooc_if_needed(key: str) -> None:
            if was_capped and key.startswith(("annex:", "schedule:", "appendix:")):
                ns_ooc = f"{doc_id}::{key}"
                if ns_ooc not in p["out_of_cap_refs"]:
                    p["out_of_cap_refs"].append(ns_ooc)

        for xm in XREF_TRIGGER_RE.finditer(p["text"]):
            cue = " ".join(xm.group("cue").lower().split())
            key = normalize_target_key(xm.group("kind"), xm.group("num"))
            if _is_external_ref(xm.end(), key):
                continue
            t_pg = _resolve_page(key)
            if t_pg:
                _add_edge(t_pg, cue, key)
            else:
                _record_ooc_if_needed(key)

        for pm in PAREN_SECTION_REF_RE.finditer(p["text"]):
            key = normalize_target_key(pm.group("kind"), pm.group("num"))
            if _is_external_ref(pm.end(), key):
                continue
            t_pg = _resolve_page(key)
            if t_pg:
                _add_edge(t_pg, "paren_section_ref", key)
            else:
                _record_ooc_if_needed(key)

        for sm in STANDALONE_SCHEDULE_REF_RE.finditer(p["text"]):
            key = normalize_target_key(sm.group("kind"), sm.group("num"))
            if _is_external_ref(sm.end(), key):
                continue
            t_pg = _resolve_page(key)
            if t_pg:
                _add_edge(t_pg, "intra_doc_schedule_ref", key)
            else:
                _record_ooc_if_needed(key)

        if unique_symbol_to_page:
            for cm in SYMBOL_CALL_RE.finditer(p["text"]):
                sym = cm.group("sym")
                sym_pg = unique_symbol_to_page.get(sym)
                if sym_pg and sym_pg != p["page"]:
                    _add_edge(sym_pg, "symbol_call", f"symbol:{sym}")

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
                _add_edge(
                    _resolve_page(p["active_section"]),
                    f"relative_subclause_({subnum})_above",
                    p["active_section"],
                )
            elif direction == "below" and (p["page"] + 1) in page_by_num:
                _add_edge(p["page"] + 1, f"relative_subclause_({subnum})_below", f"page:{p['page'] + 1}")

        ordered_edges = sorted(edge_by_target.values(), key=lambda e: (_cue_rank(e["cue"]), e["target_node"]))
        p["out_Pointers"] = ordered_edges
        for e in ordered_edges:
            doc_edges.append(
                {
                    "source_node": p["node_id"],
                    "target_node": e["target_node"],
                    "domain": domain,
                    "cue": e["cue"],
                    "ref": e["ref"],
                }
            )

    return doc_edges


def relink_existing_index() -> dict[str, Any]:
    """Re-link anchors, TOC skips, container-scoped sections, and split traps in <1s without re-OCR."""
    index_obj = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    pages_out = index_obj["pages"]
    capped_docs = {o["doc_id"] for o in index_obj.get("truncated_outliers", [])}

    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pages_out:
        all_hdrs = [m.group(0).strip()[:90] for m in HEADING_RE.finditer(p["text"])]
        p["headings"] = all_hdrs[:6]
        p["heading_first"] = all_hdrs[0] if all_hdrs else ""
        p["heading_last"] = all_hdrs[-1] if all_hdrs else ""
        by_doc[p["doc_id"]].append(p)

    xref_edges: list[dict[str, Any]] = []
    for doc_id, dpages in by_doc.items():
        dpages.sort(key=lambda x: x["page"])
        xref_edges.extend(
            link_document_pages(
                doc_id,
                dpages[0]["domain"],
                dpages[0].get("title", doc_id),
                dpages,
                doc_id in capped_docs,
            )
        )

    node_ids = {p["node_id"]: p for p in pages_out}
    if "HIS_PARLIAMENT_ACT_1911#p1" in node_ids and "HIS_PARLIAMENT_ACT_1949#p1" in node_ids:
        node_ids["HIS_PARLIAMENT_ACT_1911#p1"]["out_Pointers"].insert(
            0,
            {
                "target_node": "HIS_PARLIAMENT_ACT_1949#p1",
                "cue": "amended_by_statute",
                "ref": "HIS_PARLIAMENT_ACT_1949::act:1949",
            },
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

    split_trap_candidates = scout_split_clause_traps(pages_out, xref_edges, min_page_gap=5)
    index_obj["schema_version"] = "0.5.3"
    index_obj["total_xref_edges"] = len(xref_edges)
    index_obj["total_split_clause_trap_candidates"] = len(split_trap_candidates)
    index_obj["top_split_clause_trap_candidates"] = split_trap_candidates[:40]
    INDEX_PATH.write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
    return index_obj


def build_index(table_telemetry_csv: Path | None = None) -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}. Run fetch_corpus_pdfs.py first.")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    pages_out: list[dict[str, Any]] = []
    xref_edges: list[dict[str, Any]] = []
    truncated_outliers: list[dict[str, Any]] = []
    table_telem_rows: list[dict[str, Any]] = []
    total_md_tables = 0
    homonym_doc_hits: dict[str, dict[str, int]] = {h: defaultdict(int) for h in HOMONYM_PROBES}

    docs_list = manifest["documents"]
    total_docs = len(docs_list)
    for d_idx, doc_meta in enumerate(docs_list, start=1):
        doc_id = doc_meta["doc_id"]
        domain = doc_meta["domain"]
        doc_title = doc_meta["title"]
        pdf_path = CORPUS_DIR / doc_meta["rel_path"]
        if not pdf_path.exists():
            continue
        print(f"  [{d_idx:2d}/{total_docs}] Indexing {doc_id} ({domain})...", flush=True)

        doc = pymupdf.open(str(pdf_path))
        doc_pages: list[dict[str, Any]] = []
        seen_homonyms_in_doc: set[str] = set()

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
                clean_text, table_count, t_telem = extract_page_text_with_tables(page)
                table_telem_rows.append(
                    {
                        "doc_id": doc_id,
                        "domain": domain,
                        "page": page_num,
                        **t_telem,
                    }
                )
                if len(clean_text) < 40:
                    continue
                total_md_tables += table_count

                all_headings = [m.group(0).strip()[:90] for m in HEADING_RE.finditer(clean_text)]
                headings = all_headings[:6]
                heading_first = all_headings[0] if all_headings else ""
                heading_last = all_headings[-1] if all_headings else ""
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
                    "title": doc_title,
                    "page": page_num,
                    "is_toc": False,
                    "active_part": None,
                    "active_chapter": None,
                    "active_section": None,
                    "headings": headings,
                    "heading_first": heading_first,
                    "heading_last": heading_last,
                    "markdown_tables": table_count,
                    "approx_tokens": approx_tok,
                    "text": clean_text,
                    "out_Pointers": [],
                    "out_of_cap_refs": [],
                    "unresolved_external_refs": [],
                }
                doc_pages.append(page_rec)
        finally:
            doc.close()

        for h in seen_homonyms_in_doc:
            homonym_doc_hits[h][domain] += 1

        xref_edges.extend(
            link_document_pages(doc_id, domain, doc_title, doc_pages, raw_page_count > capped_page_count)
        )
        pages_out.extend(doc_pages)

    if table_telemetry_csv is not None:
        table_telemetry_csv.parent.mkdir(parents=True, exist_ok=True)
        with table_telemetry_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["doc_id", "domain", "page", "n_paths", "n_orth", "n_tables", "has_caption"]
            )
            writer.writeheader()
            writer.writerows(table_telem_rows)

    node_ids = {p["node_id"]: p for p in pages_out}
    if "HIS_PARLIAMENT_ACT_1911#p1" in node_ids and "HIS_PARLIAMENT_ACT_1949#p1" in node_ids:
        node_ids["HIS_PARLIAMENT_ACT_1911#p1"]["out_Pointers"].insert(
            0,
            {
                "target_node": "HIS_PARLIAMENT_ACT_1949#p1",
                "cue": "amended_by_statute",
                "ref": "HIS_PARLIAMENT_ACT_1949::act:1949",
            },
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

    homonym_summary = {h: dict(sorted(dom_map.items())) for h, dom_map in homonym_doc_hits.items()}
    split_trap_candidates = scout_split_clause_traps(pages_out, xref_edges, min_page_gap=5)

    index_obj = {
        "schema_version": "0.5.3",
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


def compare_retrievers(query: str, explicit_domain: str | None, budget_tokens: int) -> None:
    """Delegate CLI --query comparison directly to PointerIndexCache so CLI and runtime never diverge."""
    cache = PointerIndexCache(INDEX_PATH)
    print(f"\n=== 3-WAY FAIR RETRIEVER ABLATION (budget={budget_tokens} tok) ===")
    print(f"Query : {query!r}")
    for label, mode in (
        ("[A1] Unfiltered All-Domain Top-K", "unfiltered_topk"),
        ("[A2] Shared Domain-Collar Top-K [0 Hops]", "domain_topk"),
        ("[B]  Typed Pointer Router [Shared Collar + 1-Hop Chase]", "pointer_1hop"),
    ):
        res = cache.retrieve(query=query, mode=mode, budget_tokens=budget_tokens, explicit_domain=explicit_domain)
        print(
            f"\n{label} ({len(res.pages)} pages, ~{res.approx_tokens} tok, "
            f"domain={res.inferred_domain}, {res.router_latency_ms:.2f} ms):"
        )
        for why, p in zip(res.why_tags, res.pages):
            hdr = p.get("heading_first") or (p["headings"][0] if p["headings"] else "(no heading)")
            print(
                f"  - [{p['domain']:10s}] {p['node_id']:30s} | {why:34s} | "
                f"~{p['approx_tokens']:4d} tok | {hdr[:48]}"
            )
        if mode == "pointer_1hop":
            print(f"\n[#47 Vented-Scratchpad Provenance Tag]:\n  {res.provenance_scope_tag}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and query Phase-2 In-Between Layer PDF pointer index.")
    parser.add_argument("--rebuild", action="store_true", help="Force full PDF rebuild of pointer_index.json.")
    parser.add_argument("--relink-only", action="store_true", help="Fast <1s re-link of anchors/TOC/edges.")
    parser.add_argument("--scout-traps", action="store_true", help="Print top deterministic split-clause traps.")
    parser.add_argument("--query", type=str, default="", help="Optional test query comparing 3-way fair retriever.")
    parser.add_argument("--domain", type=str, default="", help="Optional explicit domain override.")
    parser.add_argument("--budget-tokens", type=int, default=2050, help="Token budget per query (default: 2050).")
    parser.add_argument(
        "--table-telemetry-csv",
        type=Path,
        default=None,
        help="Optional CSV path to log per-page (n_paths, n_orth, n_tables, has_caption) on --rebuild.",
    )
    args = parser.parse_args()

    if args.rebuild or not INDEX_PATH.exists():
        index_obj = build_index(table_telemetry_csv=args.table_telemetry_csv)
    elif args.relink_only:
        index_obj = relink_existing_index()
    else:
        index_obj = json.loads(INDEX_PATH.read_text(encoding="utf-8"))

    print("=== POINTER INDEX TELEMETRY (v0.5.3) ===")
    print(f"Index Path       : {INDEX_PATH}")
    print(
        f"Indexed PDFs     : {index_obj['total_pdfs']} across {index_obj['domain_counts']} "
        f"(cap <= {index_obj.get('max_pages_per_doc_cap', MAX_PAGES_PER_DOC)} pp/doc)"
    )
    if index_obj.get("truncated_outliers"):
        print(f"Trimmed Outliers : {index_obj['truncated_outliers']}")
    print(f"Indexed Pages    : {index_obj['total_indexed_pages']:,} pages (~{index_obj['total_approx_tokens']:,} tokens)")
    print(f"Markdown Tables  : {index_obj.get('total_markdown_tables', 0):,} pipe-serialized ruled tables")
    print(f"XRef Pointers    : {index_obj['total_xref_edges']:,} namespaced internal/relative/symbol/amendment edges")
    print(
        f"Split-Trap Pairs : {index_obj.get('total_split_clause_trap_candidates', 0):,} "
        f"deterministic cross-page exception traps (gap >= 5 pp)"
    )
    print("Cross-Domain Homonym Collision Map (PDF count containing exact word per domain):")
    for word, dmap in index_obj["homonym_doc_distribution"].items():
        span = len([k for k, v in dmap.items() if v > 0])
        print(f"  - {word:12s} ({span}/4 domains): {dmap}")

    if args.scout_traps:
        traps = index_obj.get("top_split_clause_trap_candidates", [])
        print(
            f"\n=== TOP DETERMINISTIC SPLIT-CLAUSE EXCEPTION TRAPS "
            f"(showing {min(12, len(traps))} of {index_obj.get('total_split_clause_trap_candidates', 0)}) ==="
        )
        for idx, t in enumerate(traps[:12], 1):
            gap_str = f"gap={t['page_gap']}pp" if t["same_doc"] else "cross-doc"
            short_ref = t["ref"].split("::")[-1]
            print(
                f"  {idx:2d}. [{t['domain']:10s}] {t['source_node']} -> {t['target_node']} "
                f"({gap_str}) | cue='{t['cue']}' -> {short_ref} | ops={t['target_exception_ops']}"
            )

    if args.query:
        compare_retrievers(args.query, args.domain.strip() or None, args.budget_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
