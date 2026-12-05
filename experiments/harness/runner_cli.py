"""CLI & benchmark orchestrator comparing StageTTS against Omni baselines."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.harness.metrics import evaluate_transcript
from experiments.harness.runners import create_runner
from experiments.harness.schema import (
    BenchmarkManifest,
    BenchmarkSample,
    CanonicalTranscript,
    from_gold_json,
    from_rttm,
    to_rttm,
)


def _load_gold(sample: BenchmarkSample) -> CanonicalTranscript | None:
    if sample.gold_json:
        p = Path(sample.gold_json)
        if not p.is_file():
            raise FileNotFoundError(f"Gold JSON not found: {p}")
        return from_gold_json(p, sample_id=sample.id)
    if sample.gold_rttm:
        p = Path(sample.gold_rttm)
        if not p.is_file():
            raise FileNotFoundError(f"Gold RTTM not found: {p}")
        return from_rttm(p, sample_id=sample.id)
    return None


def _avg(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def _summarize_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in runs:
        if row.get("status") == "ok":
            grouped[(row["runner_id"], row["audio_source"])].append(row)

    summary: list[dict[str, Any]] = []
    for (runner_id, source), items in sorted(grouped.items()):
        metrics_list = [r["metrics"] for r in items]
        summary.append(
            {
                "runner_id": runner_id,
                "audio_source": source,
                "samples": len(items),
                "der_mean": _avg([m["der"].get("der") for m in metrics_list]),
                "confusion_mean": _avg([m["der"].get("speaker_confusion") for m in metrics_list]),
                "boundary_f1_025": _avg(
                    [m["boundary"].get("by_tolerance", {}).get("@0.25s", {}).get("f1") for m in metrics_list]
                ),
                "boundary_f1_050": _avg(
                    [m["boundary"].get("by_tolerance", {}).get("@0.50s", {}).get("f1") for m in metrics_list]
                ),
                "cer_mean": _avg([m["asr"].get("cer") for m in metrics_list]),
                "cpcer_mean": _avg([m["asr"].get("cpcer") for m in metrics_list]),
                "tiny_ratio_mean": _avg([m["structural"].get("tiny_ratio") for m in metrics_list]),
                "overlong_ratio_mean": _avg([m["structural"].get("overlong_ratio") for m in metrics_list]),
                "silence_intrusion_mean": _avg([m["structural"].get("silence_intrusion_ratio") for m in metrics_list]),
                "elapsed_seconds_total": round(sum(m.get("elapsed_seconds") or 0.0 for m in metrics_list), 2),
                "cost_usd_total": round(sum(m.get("cost_usd") or 0.0 for m in metrics_list), 5)
                if any(m.get("cost_usd") is not None for m in metrics_list)
                else None,
            }
        )
    return summary


def _fmt(val: float | None, *, pct: bool = False, digits: int = 3) -> str:
    if val is None:
        return "—"
    if pct:
        return f"{val * 100:.1f}%"
    return f"{val:.{digits}f}"


def _build_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# StageTTS Segmentation & Diarization Benchmark Report",
        "",
        f"- Collar: `{report['collar_seconds']}s` | Total runs: `{len(report['runs'])}`",
        "",
        "## Summary Comparison",
        "",
        "| Runner | Source | Samples | DER ↓ | Spk Confusion ↓ | B-F1@0.25s ↑ | B-F1@0.50s ↑ | CER ↓ | cpCER ↓ | Tiny<1.2s ↓ | Silence Intrus ↓ | Time(s) | Cost($) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("summary", []):
        lines.append(
            f"| `{row['runner_id']}` | `{row['audio_source']}` | {row['samples']} "
            f"| {_fmt(row['der_mean'], pct=True)} | {_fmt(row['confusion_mean'], pct=True)} "
            f"| {_fmt(row['boundary_f1_025'], pct=True)} | {_fmt(row['boundary_f1_050'], pct=True)} "
            f"| {_fmt(row['cer_mean'], pct=True)} | {_fmt(row['cpcer_mean'], pct=True)} "
            f"| {_fmt(row['tiny_ratio_mean'], pct=True)} | {_fmt(row['silence_intrusion_mean'], pct=True)} "
            f"| {row['elapsed_seconds_total']:.1f} | {_fmt(row['cost_usd_total'], digits=4)} |"
        )

    errors = [r for r in report["runs"] if r.get("status") != "ok"]
    if errors:
        lines.extend(["", "## Failed Runs", ""])
        for err in errors:
            lines.append(f"- `{err['sample_id']}` / `{err['audio_source']}` / `{err['runner_id']}`: {err.get('error')}")
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    manifest: BenchmarkManifest,
    output_dir: Path,
    *,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Execute all configured runners across manifest samples and generate JSON/Markdown reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = output_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    for sample in manifest.samples:
        gold = _load_gold(sample)
        dialogue_path = Path(sample.dialogue_audio) if sample.dialogue_audio else None

        for spec in manifest.runners:
            runner = create_runner(spec)
            sources: list[Literal["raw", "dialogue"]]
            if spec.kind == "stagetts_script":
                if not sample.stagetts_script:
                    continue
                sources = ["dialogue" if sample.dialogue_audio else "raw"]
            else:
                sources = [
                    src for src in manifest.audio_sources
                    if (src == "raw" and sample.raw_audio) or (src == "dialogue" and sample.dialogue_audio)
                ]

            for audio_source in sources:
                stem = f"{sample.id}__{audio_source}__{spec.id}"
                pred_json = preds_dir / f"{stem}.json"
                pred_rttm = preds_dir / f"{stem}.rttm"
                try:
                    if skip_existing and pred_json.is_file():
                        transcript = CanonicalTranscript.model_validate_json(pred_json.read_text(encoding="utf-8"))
                    else:
                        transcript = runner.run_sample(sample, audio_source)
                        pred_json.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
                        pred_rttm.write_text(to_rttm(transcript, uri=sample.id), encoding="utf-8")
                    metrics = evaluate_transcript(
                        transcript,
                        gold,
                        collar=manifest.collar_seconds,
                        dialogue_audio=dialogue_path if dialogue_path and dialogue_path.is_file() else None,
                    )
                    runs.append(
                        {
                            "status": "ok",
                            "sample_id": sample.id,
                            "audio_source": audio_source,
                            "runner_id": spec.id,
                            "prediction_path": str(pred_json),
                            "metrics": metrics,
                        }
                    )
                except Exception as exc:
                    runs.append(
                        {
                            "status": "error",
                            "sample_id": sample.id,
                            "audio_source": audio_source,
                            "runner_id": spec.id,
                            "error": str(exc),
                        }
                    )

    report = {
        "protocol_version": manifest.protocol_version,
        "generated_at": time.time(),
        "collar_seconds": manifest.collar_seconds,
        "runs": runs,
        "summary": _summarize_runs(runs),
    }
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "report.md").write_text(_build_markdown_report(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run StageTTS vs Omni diarization & segmentation benchmark")
    parser.add_argument("--manifest", required=True, type=Path, help="Path to BenchmarkManifest JSON")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for predictions & reports")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse cached prediction JSON files")
    args = parser.parse_args()

    manifest = BenchmarkManifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
    report = run_benchmark(manifest, args.output_dir.resolve(), skip_existing=args.skip_existing)
    ok_count = sum(1 for r in report["runs"] if r.get("status") == "ok")
    err_count = len(report["runs"]) - ok_count
    print(f"[harness] completed {ok_count} ok, {err_count} error -> {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
