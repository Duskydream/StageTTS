# StageTTS Segmentation & Diarization Benchmark Report

- Collar: `0.25s` | Total runs: `3`

## Summary Comparison

| Runner | Source | Samples | DER ↓ | Spk Confusion ↓ | B-F1@0.25s ↑ | B-F1@0.50s ↑ | CER ↓ | cpCER ↓ | Tiny<1.2s ↓ | Silence Intrus ↓ | Time(s) | Cost($) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen38_omni_flash` | `dialogue` | 1 | — | — | — | — | — | — | 7.7% | 26.1% | 14.7 | 0.0006 |
| `qwen38_omni_flash` | `raw` | 1 | — | — | — | — | — | — | 25.0% | 35.8% | 10.5 | 0.0005 |
| `stagetts_ours` | `dialogue` | 1 | — | — | — | — | — | — | 9.1% | 29.5% | 0.0 | — |
