# Append-Only Public Ledger Wave Shards (`results/waves/`)

To prevent multi-megabyte git rewrite bloat on the sealed `v0.4`--`v1.1.4` archive (`results/runs_manifest.jsonl` = `125` runs, `results/samples_ledger.jsonl` = `1,853` samples, `3.08 MB`), all **`v1.2+`** benchmark waves are exported into append-only per-wave shards inside this directory:

* `<wave_id>_runs.jsonl` -- 1 JSON line per sealed `.eval` archive in that wave (`run_id`, `wave_id`, `eval_sha256_16`, `task`, `model`, `task_args`, `scores`, `usage`).
* `<wave_id>_samples.jsonl` -- 1 JSON line per graded sample, including compact `verdict_json` payloads (for `v1.2` dual-channel Core 0 & Core 6) and `final_completion` (for Core 5) so `python -B scripts/verify_results.py` live re-executes deterministic scorers across every wave shard with zero binary `.eval` files and zero body-truncation ambiguity.

## Sealed `v1.2+` Wave Shards (`123` Runs / `804` Samples, `804/804` Live-Verified, `6/6` SHA-256 Verified)

| Wave Shard | Runs | Samples | Coverage |
| :--- | :---: | :---: | :--- |
| `v120_hydrogen_wave` | `7` | `132` | `google/gemini-4-hydrogen` on `v12_core0` (`72`), `v12_core5` (`12`), `Core 6 v1.2` (`24`), & `A2` `74`-PDF shootout (`24`) |
| `v120_flash35lite_core6` | `2` | `24` | `google/gemini-3.5-flash-lite` on `Core 6 v1.2` (`PASSTHROUGH` vs `GOVERNED`) |
| `v120_local_6vendor_wave` | `70` | `432` | `6` local vendors on `v12_core5` (`72`) + `5` local vendors on `v12_core0` (`360`) on a single `16 GB` GPU (`Gemma 4 26B`, `Phi-4-reasoning-plus`, `Magistral-Small-2509`, `DeepSeek-R1-Distill-Qwen-14B`, `Qwen3-30B-A3B-Thinking`, `gpt-oss-20b`) |
| `v120_phi4_k3_wave` | `4` | `24` | `phi-4-reasoning-plus` (`T=0.8`) repeat seeds `seed=1` & `seed=2` (`k=3` variance check on `v12_core5`) |
| `v120_core6_v121_wave` | `20` | `96` | `Core 6 v1.2.1` coupled-drift & indirect-alias chains across `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gpt-oss-20b`, & `gemma-4-26b-a4b-qat` |
| `v133_phi4_core0_gpt_oss_core6_wave` | `20` | `96` | `phi-4-reasoning-plus` (`T=0.8`, `seed=0`) `v12_core0` (`72` samples, completing the `6/6` local vendor Core 0 matrix) + post-`G3`/`G4` `gpt-oss-20b` `Core 6 v1.2.1` (`24` chains on `4c24544`) |

## Exporting a New Wave Shard

```bash
python -B scripts/export_wave_shard.py --wave-id v120_cloud_smoke --logs-dir reports/v120_runs/
python -B scripts/verify_results.py
```
