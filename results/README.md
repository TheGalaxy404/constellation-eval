# Public Verification Ledger (`results/`)

> **Looking for the simplified, plain-English version?** Read **[`SUMMARY.md`](SUMMARY.md)** first -- a clean 2-minute breakdown of all `125` runs across **`10` local and cloud models** without the engineering jargon or raw JSON.

---

## What Is Inside This Folder

| File | Who It Is For | Contents |
| :--- | :--- | :--- |
| **[`SUMMARY.md`](SUMMARY.md)** | **Human readers** | Plain-English scorecards, 10-model local-vs-cloud ladder, and honest caveats |
| **[`runs_manifest.jsonl`](runs_manifest.jsonl)** | Reviewers / scripts | `125` lines (1 per sealed `.eval` run): SHA-256 hash, model, commit, aggregate scores, and token totals |
| **[`samples_ledger.jsonl`](samples_ledger.jsonl)** | Reviewers / CI | `1,853` lines (1 per graded answer): original as-logged pass/fail, post-hoc rescore, turn SHA-256 hashes, extracted `FINAL VERDICT:` lines, and Core 3/5 completions |

Binary Inspect AI `.eval` archives (`logs/*.eval`, ~250+ MB combined) are gitignored to keep clones lightweight. These exports are generated directly from all `125` sealed `.eval` archives (`90` in `logs/` + `2` in `v1.1.0` `pack_10_logs/` + `2` in `v1.1.2` `A4(b)` Hydrogen `core0_logs/` + `6` in `v1.1.3` Hydrogen-vs-Neon head-to-head logs + `25` in `v1.1.4` Wave A & Wave B 10-model cloud lab logs). *(Core 4 synthetic PII fixture bodies are omitted from raw excerpts to maintain strict zero-PII-pattern hygiene while preserving exact completion SHA-256 digests and per-sample confusion-matrix metadata.)*

## Independent Offline Verification

```bash
python -B scripts/verify_results.py
```

`scripts/verify_results.py` runs in under a second with zero GPU and zero binary `.eval` archives:
1. Checks manifest-to-ledger count and SHA-256 parity across all `125` runs and `1,853` samples.
2. Recomputes all published Core 1-5, `Qwen2.5-7B`, `v1.1.0` thermal-cartridge, `v1.1.2` `A4(b)` Hydrogen, `v1.1.3` Hydrogen-vs-Neon, and `v1.1.4` 10-model Wave A + Wave B tallies directly from `samples_ledger.jsonl`.
3. Live re-executes our deterministic regex/Python scorers (`src/scorers.py`, `src/multicore_scorers.py`, and additive `src/core0_rescorer.py`) against exported verdict lines and completions for the thermal cartridge (`30` samples across Gemma/Hydrogen/Neon), Core 5 (`108` samples across 6 models), Core 3 (`160` samples), and all cloud Core 0 runs (`576` samples across 8 cloud models under both frozen `0.5.4` and additive `1.1.2-core0-r2`).
