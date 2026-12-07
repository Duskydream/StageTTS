# VoxConverse v0.3 Gold Benchmark Report (2026-12-07)

- **Gold Ground Truth**: VoxConverse v0.3 official `dev` RTTMs (`24bf60be`) + shard 0 (`44` recordings).
- **GPU**: NVIDIA GeForce RTX 5060 Laptop GPU (8151 MiB), sequential isolated runs.

## 1. Head-to-Head Comparison (Stratified N=12 Subset, 2–10 speakers)

| System | N | Strict DER@0s ↓ | Miss | FA | Conf | Dub DER@0.25s ↓ | JER ↓ | Spk MAE ↓ | B-F1@0.25s ↑ | B-F1@0.50s ↑ | Med Seg | Tiny<1.25s | Short<2.5s | MidBreak | Time(s) | RTF ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DiariZen Large v2 (Official VBx)` | 12/12 | **3.24%** | 1.28% | 1.24% | 0.72% | **1.01%** | 10.31% | 0.42 | 85.3% | 87.4% | 3.43s | 29.6% | 43.6% | 0 | 185.5s | 0.087 |
| `MOSS-Transcribe-Diarize (Raw)` | 12/12 | **10.76%** | 6.35% | 1.87% | 2.54% | **4.25%** | 14.66% | 0.17 | 29.6% | 34.3% | 3.00s | 16.1% | 40.7% | 195 | 994.1s | 0.466 |
| `MOSS + StageTTS Refine` | 12/12 | **10.91%** | 7.10% | 1.34% | 2.47% | **4.53%** | 14.35% | 0.17 | 44.3% | 47.8% | 5.22s | 9.3% | 18.3% | 10 | 994.2s | 0.466 |

## 2. Extended Scale Evaluation: DiariZen Large v2 on All Shard-0 Recordings (N=44/44, 15267.1s = 254.5 min audio)

- **Strict DER (collar=0.0s, with overlap)**: **4.06%** (Miss `1.45%`, FA `1.71%`, Confusion `0.90%`)
- **Dubbing-Tolerant DER (collar=0.25s, skip overlap)**: **1.70%** (Miss `0.46%`, FA `0.79%`, Confusion `0.45%`)
- **Mean JER**: `11.17%` | **Speaker Count MAE**: `0.45`
- **Total Runtime**: `1391.6s` (RTF `0.091`, ~`11.0x` real-time)

## 3. Per-Recording Head-to-Head Breakdown (N=12)

| URI | Dur | Gold Spk | DZ Spk / DER@0s | MOSS-Raw Spk / DER@0s | MOSS+Refine Spk / DER@0s | Raw->Ref Segs / MidBreaks |
|---|---:|---:|---:|---:|---:|---:|
| `asxwr` | 237.8s | 3 | 4 / 1.87% | 3 / 3.39% | 3 / 3.37% | 70->35 / 27->2 |
| `bwzyf` | 80.2s | 4 | 4 / 1.79% | 4 / 24.5% | 4 / 27.2% | 22->12 / 6->1 |
| `ehpau` | 155.4s | 3 | 3 / 4.97% | 3 / 16.71% | 3 / 16.42% | 52->29 / 10->0 |
| `eziem` | 178.5s | 8 | 7 / 4.67% | 8 / 11.32% | 8 / 11.07% | 48->28 / 17->0 |
| `fsaal` | 198.4s | 7 | 6 / 2.4% | 7 / 3.54% | 7 / 3.78% | 67->34 / 21->0 |
| `ipqqq` | 337.2s | 6 | 6 / 2.08% | 6 / 4.73% | 6 / 5.35% | 113->55 / 29->0 |
| `mesob` | 157.8s | 4 | 3 / 9.74% | 4 / 23.37% | 4 / 23.82% | 61->45 / 15->0 |
| `nxgad` | 169.9s | 2 | 2 / 2.2% | 2 / 18.08% | 2 / 18.07% | 42->27 / 15->2 |
| `tiams` | 151.2s | 5 | 4 / 1.7% | 5 / 3.35% | 5 / 4.06% | 55->30 / 5->0 |
| `xiglo` | 111.0s | 3 | 3 / 2.22% | 3 / 6.5% | 3 / 5.99% | 21->13 / 13->5 |
| `xmfzh` | 181.4s | 10 | 10 / 3.15% | 11 / 4.32% | 11 / 4.61% | 71->33 / 16->0 |
| `zidwg` | 173.3s | 7 | 7 / 1.42% | 8 / 21.49% | 8 / 20.19% | 48->26 / 21->0 |
