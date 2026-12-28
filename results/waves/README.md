# Append-Only Public Ledger Wave Shards (`results/waves/`)

To prevent multi-megabyte git rewrite bloat on the sealed `v0.4`--`v1.1.4` archive (`results/runs_manifest.jsonl` = `125` runs, `results/samples_ledger.jsonl` = `1,853` samples, `3.08 MB`), all **`v1.2+`** benchmark waves are exported into append-only per-wave shards inside this directory:

* `<wave_id>_runs.jsonl` -- 1 JSON line per sealed `.eval` archive in that wave (`run_id`, `wave_id`, `eval_sha256_16`, `task`, `model`, `task_args`, `scores`, `usage`).
* `<wave_id>_samples.jsonl` -- 1 JSON line per graded sample, including compact `verdict_json` payloads (for `v1.2` dual-channel Core 0 & Core 6) and `final_completion` (for Core 5) so `python -B scripts/verify_results.py` live re-executes deterministic scorers across every wave shard with zero binary `.eval` files and zero body-truncation ambiguity.

## Exporting a New Wave Shard

```bash
python -B scripts/export_wave_shard.py --wave-id v120_cloud_smoke --logs-dir reports/v120_runs/
python -B scripts/verify_results.py
```
