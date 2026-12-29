# Public Verification Ledger (`results/`)

> **Looking for the simplified, plain-English version?** Read **[`SUMMARY.md`](SUMMARY.md)** first -- a clean 2-minute breakdown of all **`228` runs (`2,561` graded answers)** across **`15` local and cloud models from `6` vendors** without the engineering jargon or raw JSON.

---

## What Is Inside This Folder

| File | Who It Is For | Contents |
| :--- | :--- | :--- |
| **[`SUMMARY.md`](SUMMARY.md)** | **Human readers** | Plain-English scorecards, 6-vendor local GPU showdown, 10-model cloud ladder, and honest caveats |
| **[`runs_manifest.jsonl`](runs_manifest.jsonl)** | Reviewers / scripts | `125` lines (sealed `v0.4`--`v1.1.4` archive): SHA-256 hash, model, commit, aggregate scores, and token totals |
| **[`samples_ledger.jsonl`](samples_ledger.jsonl)** | Reviewers / CI | `1,853` lines (sealed `v0.4`--`v1.1.4` archive): original as-logged pass/fail, post-hoc rescore, turn SHA-256 hashes, extracted `FINAL VERDICT:` lines, and Core 3/5 completions |
| **[`waves/`](waves/README.md)** | Reviewers / CI | **`103` append-only `v1.2.0` wave runs (`708` samples, `708/708` live-checked)** across `6` local vendors + cloud `v1.2` dual-channel JSON, `A2` `74`-PDF shootout, `Phi-4` `k=3` seeds, and `Core 6` (`v1.2` + `v1.2.1`) |

Binary Inspect AI `.eval` archives (`logs/*.eval`, ~400+ MB combined) are gitignored to keep clones lightweight. The sealed `v0.4`--`v1.1.4` archive (`125` runs / `1,853` samples) remains untouched at `0` bytes diff while all `v1.2+` runs append cleanly into [`waves/`](waves/README.md). *(Core 4 synthetic PII fixture bodies are omitted from raw excerpts to maintain strict zero-PII-pattern hygiene while preserving exact completion SHA-256 digests and per-sample confusion-matrix metadata.)*

## Independent Offline Verification

```bash
python -B scripts/verify_results.py
```

`scripts/verify_results.py` runs in under two seconds with zero GPU and zero binary `.eval` archives:
1. Checks manifest-to-ledger count and SHA-256 parity across all `125` sealed archive runs (`1,853` samples) plus all `103` `v1.2` wave shard runs (`708` samples) = **`228` runs / `2,561` samples**.
2. Recomputes all published Core 1-5, `Qwen2.5-7B`, `v1.1.0` thermal-cartridge, `v1.1.2`--`v1.1.4` 10-model cloud tallies, and `v1.2.0` 6-vendor local + cloud wave scores directly from tracked JSONL files.
3. Live re-executes our deterministic scorers (`src/scorers.py`, `src/multicore_scorers.py`, `src/core0_rescorer.py`, and `src/scorers_v12.py`) across exported verdict lines, structured `VERDICT_JSON` payloads, Core 5 completions, and Core 6 cold-critic packets (`0` mismatches).
