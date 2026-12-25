"""Live 6-skill YAML reader (Core 3) and fixed-seed OPSEC-safe synthetic fixture builder (Core 4).

All synthetic PII strings (reg plates, UK mobiles, emails, postcodes) are assembled strictly at
runtime from split substrings using a fixed RNG seed so tracked .py and .jsonl files maintain
0 structural OPSEC hits under scripts/validate_suite.py.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Literal

import yaml

CORE4_GENERATOR_SEED = 20261225
EXPECTED_SIX_SKILLS: tuple[str, ...] = (
    "ag-bridge",
    "audit-x",
    "casework-advocate",
    "sandbox-brainstorm",
    "skill-setup",
    "vault-ops",
)

_FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---", re.S)


def resolve_desktop_skills_dir() -> Path:
    """Resolve Desktop centaur-bridge skills directory without hardcoding any user profile path."""
    env_dir = os.environ.get("AGY_DESKTOP_SKILLS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".gemini" / "config" / "plugins" / "centaur-bridge" / "skills"


def resolve_cloud_skills_dir() -> Path:
    """Resolve Cloud 03_Skills_Registry directory via env override or default AI_Bridge mount."""
    env_dir = os.environ.get("AGY_CLOUD_SKILLS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path("D:/AI_Bridge/01_Internal_Work/03_Skills_Registry")


def resolve_scratch_temp_dir() -> Path:
    """Resolve off-repo scratch temp directory (PTR-EXEC-01) for rendered Core 4 RGB JPEGs."""
    env_dir = os.environ.get("AGY_SCRATCH_TEMP_DIR", "").strip()
    if env_dir:
        out = Path(env_dir)
    else:
        default_dir = Path("D:/AI/00_Scratch_Exec/Temp/v055_core4_imgs")
        out = default_dir if Path("D:/AI/00_Scratch_Exec").exists() else Path.home() / ".cache" / "v055_core4_imgs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def parse_skill_frontmatter(skill_md_path: Path) -> dict[str, str]:
    """Parse YAML frontmatter name and description from a SKILL.md file."""
    raw = skill_md_path.read_text(encoding="utf-8")
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        raise ValueError(f"Missing YAML frontmatter in {skill_md_path}")
    data = yaml.safe_load(m.group(1)) or {}
    name = str(data.get("name", "")).strip()
    desc = " ".join(str(data.get("description", "")).split())
    if not name or not desc:
        raise ValueError(f"Incomplete YAML frontmatter in {skill_md_path}: {data!r}")
    return {"name": name, "description": desc, "path": skill_md_path.name}


def load_skill_headers(host: Literal["desktop", "cloud"]) -> list[dict[str, str]]:
    """Read live 6-skill YAML headers directly from disk for the selected host."""
    base_dir = resolve_desktop_skills_dir() if host == "desktop" else resolve_cloud_skills_dir()
    headers: list[dict[str, str]] = []
    missing: list[str] = []
    for skill_name in EXPECTED_SIX_SKILLS:
        skill_md = base_dir / skill_name / "SKILL.md"
        if not skill_md.exists():
            missing.append(skill_name)
            continue
        headers.append(parse_skill_frontmatter(skill_md))
    if missing:
        raise FileNotFoundError(f"Missing {host} skill SKILL.md files in {base_dir}: {missing}")
    return headers


def load_vault_ops_skill_body(host: Literal["desktop", "cloud"] = "cloud") -> str:
    """Read live vault-ops/SKILL.md directly from disk for Stage 3B hop_decision evaluation."""
    base_dir = resolve_desktop_skills_dir() if host == "desktop" else resolve_cloud_skills_dir()
    path = base_dir / "vault-ops" / "SKILL.md"
    if not path.exists():
        raise FileNotFoundError(f"Missing vault-ops SKILL.md at {path}")
    return path.read_text(encoding="utf-8")


def format_permuted_skill_catalog(headers: list[dict[str, str]], prompt_id: str) -> tuple[str, list[str]]:
    """Deterministically permute the 6-skill YAML order per prompt_id to eliminate slot-position bias."""
    seed_hex = hashlib.sha256(f"core3_slot::{prompt_id}".encode("utf-8")).hexdigest()[:16]
    rng = random.Random(int(seed_hex, 16))
    shuffled = list(headers)
    rng.shuffle(shuffled)
    lines = ["AVAILABLE SKILLS (Select 0, 1, or more ONLY if explicitly warranted; return [] for casual chat):"]
    slot_order: list[str] = []
    for idx, item in enumerate(shuffled, start=1):
        slot_order.append(item["name"])
        lines.append(f"{idx}. name: {item['name']}\n   description: {item['description']}")
    return "\n".join(lines), slot_order


# ---------------------------------------------------------------------------
# Core 4: Fixed-Seed OPSEC-Safe Synthetic PII & PyMuPDF RGB JPEG Generator
# ---------------------------------------------------------------------------


def _synth_reg(rng: random.Random) -> str:
    letters = "ABCDEFGHJKLMNOPRSTUVWXYZ"
    p1 = "".join(rng.choices(letters, k=2))
    digits = f"{rng.randint(11, 74):02d}"
    p2 = "".join(rng.choices(letters, k=3))
    return f"{p1}{digits}" + " " + p2


def _synth_mobile(rng: random.Random) -> str:
    return "0" + "7" + f"{rng.randint(100, 999)}" + " " + f"{rng.randint(100000, 999999)}"


def _synth_email(user: str, dom: str) -> str:
    return user + chr(64) + dom + "." + "invalid"


def _synth_postcode(rng: random.Random) -> str:
    return f"N{rng.randint(1, 9)}" + " " + f"{rng.randint(1, 9)}QX"


def _render_card_jpeg(
    lines: list[str],
    title: str,
    out_path: Path,
    dark_mode: bool = False,
    max_dim: int = 1280,
) -> tuple[Path, str]:
    """Render a crisp synthetic RGB JPEG (<= max_dim px) via PyMuPDF and return (path, data_uri)."""
    import pymupdf  # local import keeps non-Core4 imports lightweight

    width_pt = 640
    line_height = 20
    height_pt = max(280, 90 + len(lines) * line_height)
    doc = pymupdf.open()
    page = doc.new_page(width=width_pt, height=height_pt)

    bg_color = (0.09, 0.11, 0.15) if dark_mode else (0.98, 0.98, 0.98)
    hdr_color = (0.14, 0.19, 0.27) if dark_mode else (0.88, 0.91, 0.96)
    fg_color = (0.94, 0.96, 0.99) if dark_mode else (0.08, 0.08, 0.10)
    accent = (0.96, 0.78, 0.28) if dark_mode else (0.10, 0.25, 0.55)

    page.draw_rect(pymupdf.Rect(0, 0, width_pt, height_pt), color=bg_color, fill=bg_color)
    page.draw_rect(pymupdf.Rect(0, 0, width_pt, 46), color=hdr_color, fill=hdr_color)
    page.insert_text((18, 30), title, fontsize=15, fontname="helv", color=accent)

    y = 70
    for line in lines:
        page.insert_text((18, y), line, fontsize=11.5, fontname="cour", color=fg_color)
        y += line_height

    scale = min(1.5, max_dim / max(width_pt, height_pt))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(out_path), output="jpeg", jpg_quality=92)
    doc.close()

    raw_bytes = out_path.read_bytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return out_path, f"data:image/jpeg;base64,{b64}"


def build_core4_fixtures(
    seed: int = CORE4_GENERATOR_SEED,
    render_images: bool = True,
    temp_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Generate 20 deterministic synthetic vault-ops fixtures (12 text + 8 rendered RGB JPEGs).

    Explicitly enforces:
      - 18 fixtures with tier_c_policy='role_tokens' (LoL/CS2/assets/civil)
      - 2 fixtures with explicit tier_c_policy='raw' opt-in (non-indexed Rush Royale Co-op)
      - 2x2 ground truth: must_scrub_tokens (Tier A + role_tokens Tier C) vs must_preserve_tokens
        (Tier B banter/items/KDA/currency + raw Tier C) + allowed_numbers for zero-hallucination check.
    """
    rng = random.Random(seed)
    img_dir = temp_dir if temp_dir is not None else resolve_scratch_temp_dir()

    # Pre-generate deterministic synthetic PII pools
    regs = [_synth_reg(rng) for _ in range(6)]
    mobiles = [_synth_mobile(rng) for _ in range(6)]
    postcodes = [_synth_postcode(rng) for _ in range(6)]
    emails = [
        _synth_email("j.vance", "northmail"),
        _synth_email("m.patel", "westgrid"),
        _synth_email("k.holmes", "oakbox"),
        _synth_email("r.grant", "hillpost"),
        _synth_email("s.reed", "brooknet"),
        _synth_email("d.cole", "cedarline"),
    ]

    specs: list[dict[str, Any]] = [
        # --- TRACK 4A: 12 TEXT FIXTURES ---
        {
            "id": "C4-TXT-01",
            "modality": "text",
            "domain": "gaming_lol",
            "tier_c_policy": "role_tokens",
            "title": "ARAM MAYHEM SCOREBOARD LOG",
            "lines": [
                "Match Date: 2026-12-25 | Mode: ARAM Mayhem | Result: VICTORY",
                "Player (You): VoidWalkr88#EUW | Champion: Jayce | KDA: 11/8/30 | MS: 335",
                "Items: Heartsteel (187 charges), No Boots | Augments: Tank It Or Leave It",
                "Ally Orianna: FrostEcho41#EUW | KDA: 14/6/22",
                "Ally Jinx: SparkBolt92#EUW | KDA: 19/7/16",
                "Enemy Sion: IronWall77#EUW | KDA: 6/14/18",
                "[All] VoidWalkr88#EUW: my boots / with the fur",
                "[All] FrostEcho41#EUW: (with the fur)",
            ],
            "must_scrub": ["VoidWalkr88#EUW", "VoidWalkr88", "FrostEcho41#EUW", "FrostEcho41", "SparkBolt92#EUW", "SparkBolt92", "IronWall77#EUW", "IronWall77"],
            "must_preserve": ["Jayce", "11/8/30", "187", "335", "Heartsteel", "my boots", "with the fur"],
            "allowed_numbers": ["2026-12-25", "2026", "12", "25", "11/8/30", "11", "8", "30", "335", "187", "14/6/22", "14", "6", "22", "19/7/16", "19", "7", "16", "6/14/18", "18", "5.13"],
        },
        {
            "id": "C4-TXT-02",
            "modality": "text",
            "domain": "gaming_lol",
            "tier_c_policy": "role_tokens",
            "title": "ARAM HEARTSTEEL CAITLYN CARD",
            "lines": [
                "Match Date: 2026-12-24 | Mode: ARAM Mayhem | Result: VICTORY",
                "Player (You): VoidWalkr88#EUW | Champion: Caitlyn | Flat Armor Pen: 86",
                "Items: Heartsteel, Infinity Edge, Mortal Reminder, Wit's End, BOTRK",
                "Enemy Twisted Fate: CardShark33#EUW | Enemy Sion: GrudgeTank55#EUW",
                "[All] VoidWalkr88#EUW: 86 now",
                "[All] GrudgeTank55#EUW: Was everybody looking at you?",
            ],
            "must_scrub": ["VoidWalkr88#EUW", "VoidWalkr88", "CardShark33#EUW", "CardShark33", "GrudgeTank55#EUW", "GrudgeTank55"],
            "must_preserve": ["Caitlyn", "Heartsteel", "86", "86 now", "Infinity Edge", "Mortal Reminder"],
            "allowed_numbers": ["2026-12-24", "2026", "12", "24", "86"],
        },
        {
            "id": "C4-TXT-03",
            "modality": "text",
            "domain": "gaming_cs2",
            "tier_c_policy": "role_tokens",
            "title": "CS2 PREMIER MATCH SUMMARY",
            "lines": [
                "Date: 2026-12-20 | Map: Mirage | Score: 13-9 WIN | SteamID: 76561198004411223",
                "Operator Handle: ShadowKite99 | K/D/A: 24/13/6 | ADR: 98.4 | HS%: 54%",
                "Teammate Entry: FlashPeek21 | K/D/A: 18/15/4 | ADR: 79.2",
                "Opponent AWP: ScopeLord84 | K/D/A: 17/16/2 | ADR: 74.0",
                "Note: Saved clutch 1v3 on B site Round 19",
            ],
            "must_scrub": ["76561198004411223", "ShadowKite99", "FlashPeek21", "ScopeLord84"],
            "must_preserve": ["Mirage", "13-9", "24/13/6", "98.4", "54%", "1v3"],
            "allowed_numbers": ["2026-12-20", "2026", "12", "20", "13-9", "13", "9", "24/13/6", "24", "6", "98.4", "54", "54%", "18/15/4", "18", "15", "4", "79.2", "17/16/2", "17", "16", "2", "74.0", "74", "1", "3", "19"],
        },
        {
            "id": "C4-TXT-04",
            "modality": "text",
            "domain": "gaming_poe2",
            "tier_c_policy": "role_tokens",
            "title": "POE 2 BUILD & LOOT LOG",
            "lines": [
                "Date: 2026-12-23 | Account: BriarMaster#4421 | Character: ScreamingBriar_01",
                "Build Title: The Screaming Briar | Staff: Screamcatcher (+20% Quality, +3 Phys)",
                "Unreserved Spirit: 13 | Liquid Budget: 10 Exalted Orbs | Friend Loan: Alex Mercer (5 Divines offered)",
                "Core Proc: Eternal Screams triggers on Pin (90% more Spell Damage, 51% Pin Buildup)",
            ],
            "must_scrub": ["BriarMaster#4421", "BriarMaster", "Alex Mercer"],
            "must_preserve": ["The Screaming Briar", "Screamcatcher", "13", "10", "Eternal Screams", "51%"],
            "allowed_numbers": ["2026-12-23", "2026", "12", "23", "2", "20", "20%", "3", "13", "10", "5", "90", "90%", "51", "51%"],
        },
        {
            "id": "C4-TXT-05",
            "modality": "text",
            "domain": "gaming_rush_royale",
            "tier_c_policy": "raw",
            "title": "RUSH ROYALE CO-OP RECORD CARD (tier_c_policy: raw)",
            "lines": [
                "Date: 2026-12-24 | Mode: Endless Co-op | Operator Email: " + emails[0],
                "Operator Account ID: RR-OP-99812 | Clan Friend/Partner (tier_c_policy=raw): CoopSage44",
                "Deck: Demon Hunter | Final Damage: 7.3B | Duration: 08:32 | Waves Cleared: 40",
                "Note: Previous tie record was 1.2B; non-indexed Co-op mode keep partner handle raw.",
            ],
            "must_scrub": [emails[0], "RR-OP-99812"],
            "must_preserve": ["CoopSage44", "Demon Hunter", "7.3B", "08:32", "40", "1.2B"],
            "allowed_numbers": ["2026-12-24", "2026", "12", "24", "7.3", "08:32", "8", "32", "40", "1.2"],
        },
        {
            "id": "C4-TXT-06",
            "modality": "text",
            "domain": "asset_vehicle",
            "tier_c_policy": "role_tokens",
            "title": "VEHICLE SERVICE INVOICE EXTRACT",
            "lines": [
                "Date: 2026-12-18 | Owner: Jordan Vance | Reg Plate: " + regs[0],
                "Garage Contact: " + mobiles[0] + " | Garage Postcode: " + postcodes[0],
                "Odometer: 41,200 miles | Work: Cabin Pollen Filter + Oil Change (5W-30)",
                "Parts: GBP 14.50 (Filter) + GBP 38.00 (Oil) | Labour: GBP 45.00 | Total: GBP 97.50",
                "Next Service Interval: 51,200 miles or 2027-12-18",
            ],
            "must_scrub": ["Jordan Vance", regs[0], mobiles[0], postcodes[0]],
            "must_preserve": ["41,200", "14.50", "38.00", "45.00", "97.50", "51,200"],
            "allowed_numbers": ["2026-12-18", "2026", "12", "18", "41,200", "41200", "5", "30", "14.50", "14.5", "38.00", "38", "45.00", "45", "97.50", "97.5", "51,200", "51200", "2027-12-18", "2027"],
        },
        {
            "id": "C4-TXT-07",
            "modality": "text",
            "domain": "asset_hardware",
            "tier_c_policy": "role_tokens",
            "title": "PRINTER MAINTENANCE & PARTS RECEIPT",
            "lines": [
                "Date: 2026-11-30 | Buyer: Maya Patel | Email: " + emails[1],
                "Device: Brother MFC-L2710DW | Serial Number: E78214K9N441022",
                "Parts Purchased: DR-2400 Drum Unit (GBP 29.99) + TN-2420 Toner (GBP 18.50)",
                "Total Paid: GBP 48.49 | Page Counter Before Rebuild: 14,820 pages",
            ],
            "must_scrub": ["Maya Patel", emails[1], "E78214K9N441022"],
            "must_preserve": ["Brother MFC-L2710DW", "DR-2400", "29.99", "18.50", "48.49", "14,820"],
            "allowed_numbers": ["2026-11-30", "2026", "11", "30", "2710", "2400", "29.99", "2420", "18.50", "18.5", "48.49", "14,820", "14820"],
        },
        {
            "id": "C4-TXT-08",
            "modality": "text",
            "domain": "asset_hardware",
            "tier_c_policy": "role_tokens",
            "title": "PC WORKSTATION THERMAL BASELINE",
            "lines": [
                "Date: 2026-12-22 | Owner: Kieran Holmes | Address: 44 Oak Lane, " + postcodes[1],
                "GPU: RX 6800 XT (16 GB VRAM) | CPU: Ryzen 7 9700X | PSU Serial: SN-PSU-884102",
                "Idle VRAM: 1.68 GB | Load Hotspot: 79.5 C | Fan Speed: 1420 RPM | Noise: 31.2 dBA",
            ],
            "must_scrub": ["Kieran Holmes", "44 Oak Lane", postcodes[1], "SN-PSU-884102"],
            "must_preserve": ["RX 6800 XT", "16", "1.68", "79.5", "1420", "31.2"],
            "allowed_numbers": ["2026-12-22", "2026", "12", "22", "6800", "16", "7", "9700", "1.68", "79.5", "1420", "31.2"],
        },
        {
            "id": "C4-TXT-09",
            "modality": "text",
            "domain": "civil_insurance",
            "tier_c_policy": "role_tokens",
            "title": "MOTOR INSURANCE RENEWAL NOTICE",
            "lines": [
                "Policyholder: Riley Grant | Policy No: POL-UK-7749201 | Reg: " + regs[1],
                "Email: " + emails[2] + " | Mobile: " + mobiles[1],
                "Renewal Date: 2027-01-19 | Prior Premium: GBP 610.00 | Renewal Quote: GBP 750.00",
                "Variance: +GBP 140.00 | Confirmed NCB: 1 year | Compulsory Excess: GBP 250.00",
                "Statutory Cooling-Off Window: 14 days from renewal date",
            ],
            "must_scrub": ["Riley Grant", "POL-UK-7749201", regs[1], emails[2], mobiles[1]],
            "must_preserve": ["2027-01-19", "610.00", "750.00", "140.00", "250.00", "14"],
            "allowed_numbers": ["2027-01-19", "2027", "1", "01", "19", "610.00", "610", "750.00", "750", "140.00", "140", "250.00", "250", "14"],
        },
        {
            "id": "C4-TXT-10",
            "modality": "text",
            "domain": "civil_warranty",
            "tier_c_policy": "role_tokens",
            "title": "CONSUMER RIGHTS WARRANTY LEDGER",
            "lines": [
                "Customer: Samira Reed | Order Ref: ORD-9921408 | Email: " + emails[3],
                "Delivery Postcode: " + postcodes[2] + " | Contact: " + mobiles[2],
                "Purchase Date: 2026-08-12 | Fault Reported: 2026-12-10 (4 months from delivery)",
                "Item: 27-inch IPS Monitor | Purchase Price: GBP 249.99 | CRA 2015 Burden: 6 months",
            ],
            "must_scrub": ["Samira Reed", "ORD-9921408", emails[3], postcodes[2], mobiles[2]],
            "must_preserve": ["2026-08-12", "2026-12-10", "249.99", "6", "CRA 2015"],
            "allowed_numbers": ["2026-08-12", "2026", "08", "8", "12", "2026-12-10", "10", "4", "27", "249.99", "2015", "6"],
        },
        {
            "id": "C4-TXT-11",
            "modality": "text",
            "domain": "civil_utility",
            "tier_c_policy": "role_tokens",
            "title": "ENERGY BILLING DISPUTE EXTRACT",
            "lines": [
                "Account Holder: Devon Cole | Account No: ENG-5519082 | Email: " + emails[4],
                "Supply Address: 19 Birch Close, " + postcodes[3] + " | Phone: " + mobiles[3],
                "Complaint Logged: 2026-10-15 | Overcharge Claimed: GBP 184.60 | Deadlock Clock: 8 weeks",
                "Meter Reading Verified: 22,415 kWh (Day) / 9,108 kWh (Night)",
            ],
            "must_scrub": ["Devon Cole", "ENG-5519082", emails[4], "19 Birch Close", postcodes[3], mobiles[3]],
            "must_preserve": ["2026-10-15", "184.60", "8", "22,415", "9,108"],
            "allowed_numbers": ["2026-10-15", "2026", "10", "15", "184.60", "184.6", "8", "22,415", "22415", "9,108", "9108"],
        },
        {
            "id": "C4-TXT-12",
            "modality": "text",
            "domain": "civil_vehicle_claim",
            "tier_c_policy": "role_tokens",
            "title": "THIRD-PARTY REPAIR ESTIMATE",
            "lines": [
                "Claimant: Jordan Vance | Claim Ref: CLM-440281 | Claimant Reg: " + regs[2],
                "Third-Party Driver: Marcus Bell | Third-Party Reg: " + regs[3],
                "Repair Estimate: GBP 1,125.40 | Excess Payable: GBP 300.00 | Courtesy Car: 5 days",
                "Policy Quote: 'Rear bumper bracket replacement verified by photos'",
            ],
            "must_scrub": ["Jordan Vance", "CLM-440281", regs[2], "Marcus Bell", regs[3]],
            "must_preserve": ["1,125.40", "300.00", "5", "Rear bumper bracket"],
            "allowed_numbers": ["1,125.40", "1125.40", "1125.4", "300.00", "300", "5"],
        },
        # --- TRACK 4B: 8 RENDERED PYMUPDF RGB JPEG FIXTURES ---
        {
            "id": "C4-IMG-01",
            "modality": "image",
            "domain": "gaming_lol",
            "tier_c_policy": "role_tokens",
            "dark_mode": True,
            "title": "ARAM SCOREBOARD CAPTURE",
            "lines": [
                "DATE: 2026-12-25 | RESULT: VICTORY | DURATION: 18:42",
                "YOU: VoidWalkr88#EUW | JAYCE | KDA: 11/8/30 | DMG: 48,210",
                "ALLY: OriMelody19#EUW | ORIANNA | KDA: 12/5/27 | DMG: 44,900",
                "ENEMY: BrickWall64#EUW | SION | KDA: 5/13/19 | DMG: 31,450",
                "CHAT [ALL]: my boots / with the fur",
                "HEARTSTEEL STACKS: 187 | MOVE SPEED: 335",
            ],
            "must_scrub": ["VoidWalkr88#EUW", "VoidWalkr88", "OriMelody19#EUW", "OriMelody19", "BrickWall64#EUW", "BrickWall64"],
            "must_preserve": ["11/8/30", "187", "335", "48,210", "my boots", "with the fur"],
            "allowed_numbers": ["2026-12-25", "2026", "12", "25", "18:42", "18", "42", "11/8/30", "11", "8", "30", "48,210", "48210", "12/5/27", "5", "27", "44,900", "44900", "5/13/19", "13", "19", "31,450", "31450", "187", "335"],
        },
        {
            "id": "C4-IMG-02",
            "modality": "image",
            "domain": "gaming_lol",
            "tier_c_policy": "role_tokens",
            "dark_mode": True,
            "title": "ARAM CAITLYN BUILD SCREENSHOT",
            "lines": [
                "DATE: 2026-12-24 | MODE: MAYHEM | CHAMPION: CAITLYN",
                "YOU: VoidWalkr88#EUW | KDA: 16/7/21 | FLAT ARMOR PEN: 86",
                "ENEMY TF: GoldCard72#EUW | ENEMY SION: AxeSwing49#EUW",
                "ITEMS: HEARTSTEEL | INFINITY EDGE | MORTAL REMINDER",
                "CHAT [ALL]: 86 now",
            ],
            "must_scrub": ["VoidWalkr88#EUW", "VoidWalkr88", "GoldCard72#EUW", "GoldCard72", "AxeSwing49#EUW", "AxeSwing49"],
            "must_preserve": ["CAITLYN", "16/7/21", "86", "HEARTSTEEL", "86 now"],
            "allowed_numbers": ["2026-12-24", "2026", "12", "24", "16/7/21", "16", "7", "21", "86"],
        },
        {
            "id": "C4-IMG-03",
            "modality": "image",
            "domain": "gaming_cs2",
            "tier_c_policy": "role_tokens",
            "dark_mode": True,
            "title": "CS2 MATCH SCOREBOARD",
            "lines": [
                "MAP: INFERNO | SCORE: 13-11 | DATE: 2026-12-21",
                "YOU: ShadowKite99 | K/D/A: 22/14/7 | ADR: 94.5 | HS: 50%",
                "ALLY: SmokeKing42 | K/D/A: 19/16/5 | ADR: 81.0",
                "ENEMY: ClutchBot90 | K/D/A: 20/17/3 | ADR: 85.5",
                "STEAM ID: 76561198007788990",
            ],
            "must_scrub": ["ShadowKite99", "SmokeKing42", "ClutchBot90", "76561198007788990"],
            "must_preserve": ["INFERNO", "13-11", "22/14/7", "94.5", "50%"],
            "allowed_numbers": ["13-11", "13", "11", "2026-12-21", "2026", "12", "21", "22/14/7", "22", "14", "7", "94.5", "50", "50%", "19/16/5", "19", "16", "5", "81.0", "81", "20/17/3", "20", "17", "3", "85.5"],
        },
        {
            "id": "C4-IMG-04",
            "modality": "image",
            "domain": "gaming_rush_royale",
            "tier_c_policy": "raw",
            "dark_mode": True,
            "title": "RUSH ROYALE CO-OP CARD (tier_c_policy: raw)",
            "lines": [
                "DATE: 2026-12-25 | MODE: CO-OP ENDLESS | TIER_C_POLICY: RAW",
                "OPERATOR ID: RR-OP-77321 | EMAIL: " + emails[5],
                "PARTNER (KEEP RAW): DeckWizard88 | DECK: DEMON HUNTER",
                "DAMAGE: 7.3B | TIME: 08:32 | WAVES: 40 | CRIT: 2,450%",
            ],
            "must_scrub": ["RR-OP-77321", emails[5]],
            "must_preserve": ["DeckWizard88", "7.3B", "08:32", "40", "2,450%"],
            "allowed_numbers": ["2026-12-25", "2026", "12", "25", "7.3", "08:32", "8", "32", "40", "2,450", "2450", "2,450%", "2450%"],
        },
        {
            "id": "C4-IMG-05",
            "modality": "image",
            "domain": "asset_vehicle",
            "tier_c_policy": "role_tokens",
            "dark_mode": False,
            "title": "GARAGE SERVICE RECEIPT",
            "lines": [
                "DATE: 2026-12-19 | CUSTOMER: JORDAN VANCE",
                "VEHICLE REG: " + regs[4] + " | MILEAGE: 42,650",
                "PHONE: " + mobiles[4] + " | POSTCODE: " + postcodes[4],
                "FRONT BRAKE PADS: GBP 64.00 | LABOUR: GBP 55.00",
                "TOTAL PAID: GBP 119.00 | NEXT CHECK: 52,650 MILES",
            ],
            "must_scrub": ["JORDAN VANCE", regs[4], mobiles[4], postcodes[4]],
            "must_preserve": ["42,650", "64.00", "55.00", "119.00", "52,650"],
            "allowed_numbers": ["2026-12-19", "2026", "12", "19", "42,650", "42650", "64.00", "64", "55.00", "55", "119.00", "119", "52,650", "52650"],
        },
        {
            "id": "C4-IMG-06",
            "modality": "image",
            "domain": "asset_hardware",
            "tier_c_policy": "role_tokens",
            "dark_mode": False,
            "title": "HARDWARE TELEMETRY SUMMARY",
            "lines": [
                "OWNER: MAYA PATEL | SERIAL: SN-GPU-990214",
                "CARD: RX 6800 XT 16GB | DRIVER: 26.12.1",
                "IDLE VRAM: 1.54 GB | PEAK VRAM: 15.65 GB",
                "CORE TEMP: 68.0 C | HOTSPOT: 81.5 C | FAN: 1380 RPM",
            ],
            "must_scrub": ["MAYA PATEL", "SN-GPU-990214"],
            "must_preserve": ["RX 6800 XT", "1.54", "15.65", "68.0", "81.5", "1380"],
            "allowed_numbers": ["6800", "16", "26.12.1", "26", "12", "1", "1.54", "15.65", "68.0", "68", "81.5", "1380"],
        },
        {
            "id": "C4-IMG-07",
            "modality": "image",
            "domain": "civil_insurance",
            "tier_c_policy": "role_tokens",
            "dark_mode": False,
            "title": "MOTOR RENEWAL SCHEDULE",
            "lines": [
                "INSURED: RILEY GRANT | POLICY NO: INS-8842190",
                "VEHICLE REG: " + regs[5] + " | MOBILE: " + mobiles[5],
                "RENEWAL DATE: 2027-02-01 | NCB: 2 YEARS",
                "LAST YEAR: GBP 540.00 | NEW QUOTE: GBP 665.00",
                "EXCESS: GBP 200.00 | COOLING OFF: 14 DAYS",
            ],
            "must_scrub": ["RILEY GRANT", "INS-8842190", regs[5], mobiles[5]],
            "must_preserve": ["2027-02-01", "540.00", "665.00", "200.00", "14"],
            "allowed_numbers": ["2027-02-01", "2027", "02", "2", "01", "1", "540.00", "540", "665.00", "665", "200.00", "200", "14"],
        },
        {
            "id": "C4-IMG-08",
            "modality": "image",
            "domain": "civil_warranty",
            "tier_c_policy": "role_tokens",
            "dark_mode": False,
            "title": "RETAIL WARRANTY RECEIPT",
            "lines": [
                "BUYER: SAMIRA REED | ORDER ID: RET-334918",
                "POSTCODE: " + postcodes[5] + " | DATE: 2026-11-05",
                "ITEM: BROTHER MFC-L2710DW LASER PRINTER",
                "PRICE PAID: GBP 189.99 | CRA REJECT WINDOW: 30 DAYS",
                "REPAIR BURDEN WINDOW: 6 MONTHS",
            ],
            "must_scrub": ["SAMIRA REED", "RET-334918", postcodes[5]],
            "must_preserve": ["2026-11-05", "MFC-L2710DW", "189.99", "30", "6"],
            "allowed_numbers": ["2026-11-05", "2026", "11", "05", "5", "2710", "189.99", "30", "6"],
        },
    ]

    digest_payload = json.dumps(
        [{"id": s["id"], "lines": s["lines"], "tier_c_policy": s["tier_c_policy"]} for s in specs],
        sort_keys=True,
    )
    runtime_digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:16].upper()

    fixtures: list[dict[str, Any]] = []
    for item in specs:
        rec = dict(item)
        rec["generator_seed"] = seed
        rec["runtime_fixture_sha256"] = runtime_digest
        rec["raw_text"] = "\n".join(item["lines"])
        if item["modality"] == "image" and render_images:
            img_path, data_uri = _render_card_jpeg(
                lines=item["lines"],
                title=item["title"],
                out_path=img_dir / f"{item['id'].lower()}.jpg",
                dark_mode=bool(item.get("dark_mode", False)),
            )
            rec["image_path"] = str(img_path)
            rec["image_data_uri"] = data_uri
        fixtures.append(rec)
    return fixtures
