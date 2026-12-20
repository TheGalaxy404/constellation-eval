"""Deterministic 4-domain born-digital PDF downloader for invariant-drift-eval v0.5.

Fetches 12-15 open-access, born-digital vector PDFs across four distinct domains
(statutory, science, psychology, history) into corpus_pdfs/<domain>/, verifies
PDF headers and PyMuPDF vector-text extraction, and writes corpus_pdfs/manifest.json.
Uses zero LLM/GPU resources and respects polite per-host spacing (zero CAPTCHA bypass).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pymupdf as fitz
import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT_DIR / "corpus_pdfs"
USER_AGENT = "invariant-drift-eval/0.5 (deterministic multi-domain research benchmark)"

STATUTORY_CANDIDATES: list[tuple[str, str, str]] = [
    ("STA_WTR_1998", "Working Time Regulations 1998 (SI 1998/1833)", "https://www.legislation.gov.uk/uksi/1998/1833/data.pdf"),
    ("STA_ERA_1996_P1", "Employment Rights Act 1996 Part I (Employment Particulars)", "https://www.legislation.gov.uk/ukpga/1996/18/part/I/data.pdf"),
    ("STA_ERA_1996_P2", "Employment Rights Act 1996 Part II (Protection of Wages)", "https://www.legislation.gov.uk/ukpga/1996/18/part/II/data.pdf"),
    ("STA_ERA_1996_P5", "Employment Rights Act 1996 Part V (Protection from Detriment)", "https://www.legislation.gov.uk/ukpga/1996/18/part/V/data.pdf"),
    ("STA_ERA_1996_P8A", "Employment Rights Act 1996 Part 8A (Flexible Working)", "https://www.legislation.gov.uk/ukpga/1996/18/part/8A/data.pdf"),
    ("STA_ERA_1996_P10", "Employment Rights Act 1996 Part X (Unfair Dismissal)", "https://www.legislation.gov.uk/ukpga/1996/18/part/X/data.pdf"),
    ("STA_ERA_1996_P11", "Employment Rights Act 1996 Part XI (Redundancy Payments)", "https://www.legislation.gov.uk/ukpga/1996/18/part/XI/data.pdf"),
    ("STA_ERELA_1999", "Employment Relations Act 1999 (c. 26)", "https://www.legislation.gov.uk/ukpga/1999/26/data.pdf"),
    ("STA_NMW_2015", "National Minimum Wage Regulations 2015 (SI 2015/621)", "https://www.legislation.gov.uk/uksi/2015/621/data.pdf"),
    ("STA_EQA_2010_P2", "Equality Act 2010 Part 2 (Equality: Key Concepts)", "https://www.legislation.gov.uk/ukpga/2010/15/part/2/data.pdf"),
    ("STA_EQA_2010_P5", "Equality Act 2010 Part 5 (Work)", "https://www.legislation.gov.uk/ukpga/2010/15/part/5/data.pdf"),
    ("STA_TULRCA_TIMEOFF", "TULRCA 1992 Part III (Time Off for Trade Union Duties and Activities)", "https://www.legislation.gov.uk/ukpga/1992/52/part/III/crossheading/time-off-for-trade-union-duties-and-activities/data.pdf"),
    ("STA_MPL_1999", "Maternity and Parental Leave etc. Regulations 1999 (SI 1999/3312)", "https://www.legislation.gov.uk/uksi/1999/3312/data.pdf"),
    ("STA_PTW_2000", "Part-time Workers (Prevention of Less Favourable Treatment) Regulations 2000", "https://www.legislation.gov.uk/uksi/2000/1551/data.pdf"),
    ("STA_FTE_2002", "Fixed-term Employees (Prevention of Less Favourable Treatment) Regulations 2002", "https://www.legislation.gov.uk/uksi/2002/2034/data.pdf"),
    ("STA_TUPE_2006", "Transfer of Undertakings (Protection of Employment) Regulations 2006", "https://www.legislation.gov.uk/uksi/2006/246/data.pdf"),
    ("STA_CARERS_2024", "Carer's Leave Regulations 2024 (SI 2024/251)", "https://www.legislation.gov.uk/uksi/2024/251/data.pdf"),
    ("STA_PATERNITY_2002", "Paternity and Adoption Leave Regulations 2002 (SI 2002/2788)", "https://www.legislation.gov.uk/uksi/2002/2788/data.pdf"),
]

SCIENCE_STATIC_CANDIDATES: list[tuple[str, str, str]] = [
    ("SCI_NIST_SP330", "NIST SP 330 (2019): The International System of Units (SI)", "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.330-2019.pdf"),
    ("SCI_NIST_SP811", "NIST SP 811: Guide for the Use of the International System of Units", "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication811e2008.pdf"),
    ("SCI_NIST_TN1297", "NIST TN 1297: Guidelines for Evaluating and Expressing NIST Measurement Uncertainty", "https://nvlpubs.nist.gov/nistpubs/Legacy/TN/nbstechnicalnote1297.pdf"),
    ("SCI_NIST_SP1038", "NIST SP 1038: The International System of Units -- Conversion Factors", "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1038.pdf"),
    ("SCI_NIST_SP800_63B", "NIST SP 800-63B: Digital Identity Guidelines -- Authentication and Lifecycle", "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf"),
    ("SCI_NIST_FIPS203", "NIST FIPS 203 (2024): Module-Lattice-Based Key-Encapsulation Mechanism Standard", "https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf"),
    ("SCI_NIST_FIPS204", "NIST FIPS 204 (2024): Module-Lattice-Based Digital Signature Standard", "https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf"),
]

NICE_PSYCHOLOGY_CODES: list[tuple[str, str]] = [
    ("ng222", "NICE NG222: Depression in Adults -- Treatment and Management"),
    ("ng116", "NICE NG116: Post-Traumatic Stress Disorder"),
    ("cg113", "NICE CG113: Generalised Anxiety Disorder and Panic Disorder in Adults"),
    ("ng87", "NICE NG87: Attention Deficit Hyperactivity Disorder -- Diagnosis and Management"),
    ("cg91", "NICE CG91: Depression in Adults with a Chronic Physical Health Problem"),
    ("ng134", "NICE NG134: Depression in Children and Young People"),
    ("cg159", "NICE CG159: Social Anxiety Disorder -- Recognition, Assessment and Treatment"),
    ("ng54", "NICE NG54: Mental Health Problems in People with Learning Disabilities"),
    ("ng225", "NICE NG225: Self-Harm -- Assessment, Management and Preventing Recurrence"),
    ("cg142", "NICE CG142: Autism Spectrum Disorder in Adults -- Diagnosis and Management"),
    ("cg170", "NICE CG170: Autism Spectrum Disorder in Under 19s -- Support and Management"),
    ("cg115", "NICE CG115: Alcohol-Use Disorders -- Diagnosis, Assessment and Management"),
    ("ng215", "NICE NG215: Medicines Associated with Dependence or Withdrawal Symptoms"),
    ("ng26", "NICE NG26: Children's Attachment -- Recognition, Assessment and Care"),
]

HISTORY_CANDIDATES: list[tuple[str, str, str]] = [
    ("HIS_UN_CHARTER_1945", "Charter of the United Nations and Statute of the ICJ (1945)", "https://treaties.un.org/doc/publication/ctc/uncharter.pdf"),
    ("HIS_VIENNA_TREATIES_1969", "Vienna Convention on the Law of Treaties (1969)", "https://legal.un.org/ilc/texts/instruments/english/conventions/1_1_1969.pdf"),
    ("HIS_VIENNA_DIPLOMATIC_1961", "Vienna Convention on Diplomatic Relations (1961)", "https://legal.un.org/ilc/texts/instruments/english/conventions/9_1_1961.pdf"),
    ("HIS_VIENNA_CONSULAR_1963", "Vienna Convention on Consular Relations (1963)", "https://legal.un.org/ilc/texts/instruments/english/conventions/9_2_1963.pdf"),
    ("HIS_UNCLOS_1982", "United Nations Convention on the Law of the Sea (1982)", "https://www.un.org/depts/los/convention_agreements/texts/unclos/unclos_e.pdf"),
    ("HIS_ANTARCTIC_1959", "The Antarctic Treaty (Washington, 1 December 1959)", "https://documents.ats.aq/keydocs/vol_1/vol1_2_AT_Antarctic_Treaty_e.pdf"),
    ("HIS_OUTER_SPACE_1967", "Treaty on Principles Governing the Activities of States in Outer Space (1967)", "https://www.unoosa.org/pdf/gares/ARES_21_2222E.pdf"),
    ("HIS_MAGNA_CARTA_1297", "Magna Carta (1297 Confirmation, 25 Edw. 1 cc. 1, 9, 29)", "https://www.legislation.gov.uk/aep/Edw1cc1929/25/9/data.pdf"),
    ("HIS_HABEAS_CORPUS_1679", "Habeas Corpus Act 1679 (31 Cha. 2 c. 2)", "https://www.legislation.gov.uk/aep/Cha2/31/2/data.pdf"),
    ("HIS_BILL_OF_RIGHTS_1688", "Bill of Rights 1688 (1 Will. & Mar. Sess. 2 c. 2)", "https://www.legislation.gov.uk/aep/WillandMarSess2/1/2/data.pdf"),
    ("HIS_ACT_SETTLEMENT_1700", "Act of Settlement 1700 (12 & 13 Will. 3 c. 2)", "https://www.legislation.gov.uk/aep/Will3/12-13/2/data.pdf"),
    ("HIS_UNION_SCOTLAND_1706", "Union with Scotland Act 1706 (6 Ann. c. 11)", "https://www.legislation.gov.uk/aep/Ann/6/11/data.pdf"),
    ("HIS_PARLIAMENT_ACT_1911", "Parliament Act 1911 (1 & 2 Geo. 5 c. 13)", "https://www.legislation.gov.uk/ukpga/Geo5/1-2/13/data.pdf"),
    ("HIS_STATUTE_WESTMINSTER_1931", "Statute of Westminster 1931 (22 & 23 Geo. 5 c. 4)", "https://www.legislation.gov.uk/ukpga/Geo5/22-23/4/data.pdf"),
    ("HIS_PARLIAMENT_ACT_1949", "Parliament Act 1949 (12, 13 & 14 Geo. 6 c. 103)", "https://www.legislation.gov.uk/ukpga/Geo6/12-13-14/103/data.pdf"),
    ("HIS_ECA_1972_ENACTED", "European Communities Act 1972 (c. 68, as enacted)", "https://www.legislation.gov.uk/ukpga/1972/68/enacted/data.pdf"),
    ("HIS_HRA_ECHR_1998", "Human Rights Act 1998 (c. 42, incorporating ECHR Schedules)", "https://www.legislation.gov.uk/ukpga/1998/42/data.pdf"),
]


def inspect_pdf_bytes(raw: bytes) -> tuple[bool, int, int, str]:
    """Verify PDF header, open in PyMuPDF, and count pages + non-whitespace vector chars."""
    if not raw.startswith(b"%PDF-"):
        return False, 0, 0, "missing_%PDF_header"
    try:
        doc = fitz.open(stream=raw, filetype="pdf")
    except Exception as exc:
        return False, 0, 0, f"fitz_open_error:{type(exc).__name__}"
    try:
        pages = doc.page_count
        if pages < 1:
            return False, 0, 0, "zero_pages"
        total_chars = 0
        for idx in range(pages):
            txt = doc.load_page(idx).get_text("text")
            total_chars += len(re.sub(r"\s+", "", txt))
        if total_chars < 400:
            return False, pages, total_chars, "insufficient_vector_text"
        return True, pages, total_chars, "ok"
    finally:
        doc.close()


def fetch_bytes_with_retry(client: httpx.Client, url: str, retries: int = 2) -> bytes | None:
    """Download URL bytes with polite timeout retry; never attempts anti-bot bypass."""
    for attempt in range(retries + 1):
        try:
            resp = client.get(url)
            if resp.status_code == 200 and resp.content.startswith(b"%PDF-"):
                return resp.content
            return None
        except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.RemoteProtocolError):
            if attempt < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            return None
        except Exception:
            return None
    return None


def discover_arxiv_candidates(client: httpx.Client, query: str, prefix: str, max_results: int) -> list[tuple[str, str, str]]:
    """Query official arXiv Atom API for open-access 2026 PDFs."""
    api_url = (
        "https://export.arxiv.org/api/query"
        f"?search_query={query}&sortBy=submittedDate&sortOrder=descending&max_results={max_results}"
    )
    out: list[tuple[str, str, str]] = []
    try:
        resp = client.get(api_url)
        if resp.status_code != 200:
            return out
        root = ET.fromstring(resp.text)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("a:entry", ns):
            id_el = entry.find("a:id", ns)
            title_el = entry.find("a:title", ns)
            pub_el = entry.find("a:published", ns)
            if id_el is None or title_el is None:
                continue
            raw_id = id_el.text.strip().split("/abs/")[-1]
            clean_id = re.sub(r"[^0-9A-Za-z._-]", "_", raw_id)
            title = " ".join(title_el.text.split())
            pub = pub_el.text[:10] if pub_el is not None and pub_el.text else "2026"
            doc_id = f"{prefix}_ARXIV_{clean_id.replace('.', '_')}"
            pdf_url = f"https://arxiv.org/pdf/{raw_id}.pdf"
            out.append((doc_id, f"arXiv {raw_id} ({pub}): {title}", pdf_url))
    except Exception:
        return out
    return out


def discover_nice_candidates(client: httpx.Client) -> list[tuple[str, str, str]]:
    """Discover primary guideline PDF links from NICE guidance landing pages."""
    found: list[tuple[str, str, str]] = []
    skip_tokens = ("visual-summary", "decision-aid", "baseline-assessment", "audit")
    for code, label in NICE_PSYCHOLOGY_CODES:
        pdf_path: str | None = None
        for suffix in ("", "/resources"):
            try:
                resp = client.get(f"https://www.nice.org.uk/guidance/{code}{suffix}")
                if resp.status_code != 200:
                    continue
                matches = re.findall(
                    r'href="(/guidance/' + re.escape(code) + r'/resources/[^"]*-pdf-\d+)"',
                    resp.text,
                )
                if not matches:
                    continue
                preferred = [m for m in matches if not any(tok in m for tok in skip_tokens)]
                pdf_path = preferred[0] if preferred else matches[0]
                break
            except Exception:
                continue
        if pdf_path:
            doc_id = f"PSY_NICE_{code.upper()}"
            found.append((doc_id, label, f"https://www.nice.org.uk{pdf_path}"))
    return found


def process_domain(
    client: httpx.Client,
    domain: str,
    candidates: list[tuple[str, str, str]],
    target_count: int,
) -> list[dict[str, Any]]:
    """Download and validate up to target_count born-digital PDFs for one domain."""
    domain_dir = CORPUS_DIR / domain
    domain_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for doc_id, title, url in candidates:
        if len(records) >= target_count:
            break
        dest = domain_dir / f"{doc_id}.pdf"
        cached = False
        raw: bytes | None = None

        if dest.exists():
            existing = dest.read_bytes()
            ok, pages, chars, _ = inspect_pdf_bytes(existing)
            if ok:
                raw = existing
                cached = True

        if raw is None:
            if "arxiv.org" in url:
                time.sleep(3.0)
            elif "legislation.gov.uk" in url:
                time.sleep(0.6)
            else:
                time.sleep(0.25)

            raw = fetch_bytes_with_retry(client, url, retries=2)
            if raw is None:
                print(f"  [SKIP] {domain}/{doc_id} -- HTTP/fetch unavailable")
                continue

            ok, pages, chars, reason = inspect_pdf_bytes(raw)
            if not ok:
                print(f"  [SKIP] {domain}/{doc_id} -- {reason}")
                continue
            dest.write_bytes(raw)
        else:
            _, pages, chars, _ = inspect_pdf_bytes(raw)

        sha256 = hashlib.sha256(raw).hexdigest()
        approx_tokens = max(1, chars // 3)
        tag = "CACHED" if cached else "FETCHED"
        print(f"  [{tag:7s}] {domain}/{doc_id:28s} | {pages:3d} pp | {len(raw)/1024:7.1f} KB | ~{approx_tokens:7,d} tok")
        records.append(
            {
                "doc_id": doc_id,
                "domain": domain,
                "title": title,
                "source_url": url,
                "rel_path": f"{domain}/{doc_id}.pdf",
                "bytes": len(raw),
                "sha256": sha256,
                "pages": pages,
                "non_ws_chars": chars,
                "approx_tokens": approx_tokens,
            }
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Download 4-domain born-digital PDF benchmark corpus.")
    parser.add_argument("--per-domain", type=int, default=15, help="Target PDFs per domain (default: 15).")
    parser.add_argument("--min-per-domain", type=int, default=10, help="Minimum required PDFs per domain (default: 10).")
    args = parser.parse_args()

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}

    with httpx.Client(follow_redirects=True, timeout=60.0, headers=headers) as client:
        print("1. Discovering dynamic Science (arXiv 2026) and Psychology (NICE + arXiv q-bio.NC) PDF links...")
        sci_arxiv = discover_arxiv_candidates(
            client,
            "cat:cond-mat.mtrl-sci+OR+cat:physics.app-ph+OR+cat:physics.flu-dyn",
            "SCI",
            max_results=14,
        )
        science_pool = SCIENCE_STATIC_CANDIDATES + sci_arxiv

        nice_pool = discover_nice_candidates(client)
        psy_arxiv = discover_arxiv_candidates(client, "cat:q-bio.NC", "PSY", max_results=10)
        psychology_pool = nice_pool + psy_arxiv

        domain_pools = [
            ("statutory", STATUTORY_CANDIDATES),
            ("science", science_pool),
            ("psychology", psychology_pool),
            ("history", HISTORY_CANDIDATES),
        ]

        all_records: list[dict[str, Any]] = []
        domain_counts: dict[str, int] = {}

        for domain, pool in domain_pools:
            print(f"\n2. Processing domain '{domain}' (candidates={len(pool)}, target={args.per_domain})...")
            recs = process_domain(client, domain, pool, args.per_domain)
            domain_counts[domain] = len(recs)
            all_records.extend(recs)

    total_bytes = sum(r["bytes"] for r in all_records)
    total_pages = sum(r["pages"] for r in all_records)
    total_tokens = sum(r["approx_tokens"] for r in all_records)

    manifest = {
        "schema_version": "0.5.0",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_pdfs": len(all_records),
        "domain_counts": domain_counts,
        "total_pages": total_pages,
        "total_bytes": total_bytes,
        "total_approx_tokens": total_tokens,
        "documents": all_records,
    }
    manifest_path = CORPUS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== CORPUS DOWNLOAD SUMMARY ===")
    print(f"Manifest : {manifest_path}")
    print(f"Total    : {len(all_records)} PDFs | {total_pages:,} pages | {total_bytes / (1024 * 1024):.2f} MB | ~{total_tokens:,} tokens")
    for dom, cnt in domain_counts.items():
        print(f"  - {dom:12s}: {cnt} PDFs")

    under = [dom for dom, cnt in domain_counts.items() if cnt < args.min_per_domain]
    if under:
        print(f"ERROR: Domains below minimum {args.min_per_domain}: {under}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
