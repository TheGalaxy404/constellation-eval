# Public Verification Ledger (`results/`)

Binary Inspect AI `.eval` archives (`logs/*.eval`, ~200+ MB combined) are gitignored to keep clones lightweight. To allow outside reviewers to inspect, audit, and independently re-score every published headline claim without downloading binary logs or running a GPU, this directory tracks compact, pure-ASCII per-run and per-sample JSONL exports generated directly from all `100` sealed `.eval` archives (`90` in `logs/` + `2` in `v1.1.0` `pack_10_logs/` + `2` in `v1.1.2` `A4(b)` Hydrogen `core0_logs/` + `6` in `v1.1.3` Hydrogen-vs-Neon head-to-head comparison logs):

- **`runs_manifest.jsonl` (`100` lines):** Per-run metadata including `run_id`, `eval_sha256_16` (16-char uppercase SHA-256 of the source `.eval` archive), UTC timestamp, exact `git_commit`, `git_dirty`, `task`, `model`, `task_args`, aggregate `scores`, and token totals.
- **`samples_ledger.jsonl` (`1,265` lines):** Per-sample receipts containing `sample_id`, `epoch`, original as-logged `passed` verdict, deterministic `rescored_passed` + `rescored_version`, SHA-256 digests of every assistant turn completion, extracted `FINAL VERDICT:` lines + opening excerpts, and full structured completions for Core 3 and Core 5 so offline scorers can re-execute directly against the exported text. *(Core 4 synthetic PII fixture bodies are omitted from raw excerpts to maintain strict zero-PII-pattern hygiene while preserving exact completion SHA-256 digests and per-sample confusion-matrix metadata.)*

## Independent Offline Verification

```bash
python -B scripts/verify_results.py
```

`scripts/verify_results.py` runs in under a second with zero GPU and zero binary `.eval` archives:
1. Checks manifest-to-ledger count and SHA-256 parity across all `100` runs and `1,265` samples.
2. Recomputes all published Core 1-5, `Qwen2.5-7B`, `v1.1.0` thermal-cartridge, `v1.1.2` `A4(b)` Hydrogen, and `v1.1.3` Hydrogen-vs-Neon head-to-head tallies directly from `samples_ledger.jsonl`.
3. Live re-executes our deterministic regex/Python scorers (`src/scorers.py`, `src/multicore_scorers.py`, and additive `src/core0_rescorer.py`) against exported verdict lines and completions for the thermal cartridge (`30` samples across Gemma/Hydrogen/Neon), Core 5 (`72` samples across Gemma/Hydrogen/Neon), Core 3 (`160` samples), and cloud Core 0 (`144` samples across Hydrogen & Neon under both frozen `0.5.4` and additive `1.1.2-core0-r2`).
