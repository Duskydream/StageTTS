# StageTTS Segmentation & Diarization Benchmark Report

- Collar: `0.25s` | Total runs: `3`

## Summary Comparison

| Runner | Source | Samples | DER ↓ | Spk Confusion ↓ | B-F1@0.25s ↑ | B-F1@0.50s ↑ | CER ↓ | cpCER ↓ | Tiny<1.2s ↓ | Silence Intrus ↓ | Time(s) | Cost($) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen38_omni_flash` | `dialogue` | 1 | — | — | — | — | — | — | 28.9% | 27.0% | 117.7 | 0.0051 |
| `qwen38_omni_flash` | `raw` | 1 | — | — | — | — | — | — | 23.3% | 60.1% | 94.8 | 0.0040 |
| `stagetts_ours` | `dialogue` | 1 | — | — | — | — | — | — | 15.8% | 29.2% | 0.0 | — |
