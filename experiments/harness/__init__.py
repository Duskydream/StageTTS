"""Standalone evaluation harness comparing StageTTS against Omni model baselines."""

from experiments.harness.metrics import (
    compute_boundary_metrics,
    compute_cer_and_cpcer,
    compute_der,
    compute_structural_metrics,
    evaluate_transcript,
)
from experiments.harness.runner_cli import run_benchmark
from experiments.harness.runners import BaseRunner, GeminiOmniRunner, OpenAICompatibleOmniRunner, StageTTSArtifactRunner, create_runner
from experiments.harness.schema import (
    BenchmarkManifest,
    BenchmarkSample,
    CanonicalSegment,
    CanonicalTranscript,
    RunnerSpec,
    from_gold_json,
    from_rttm,
    from_stagetts_script,
    to_rttm,
)

__all__ = [
    "BaseRunner",
    "BenchmarkManifest",
    "BenchmarkSample",
    "CanonicalSegment",
    "CanonicalTranscript",
    "GeminiOmniRunner",
    "OpenAICompatibleOmniRunner",
    "RunnerSpec",
    "StageTTSArtifactRunner",
    "compute_boundary_metrics",
    "compute_cer_and_cpcer",
    "compute_der",
    "compute_structural_metrics",
    "create_runner",
    "evaluate_transcript",
    "from_gold_json",
    "from_rttm",
    "from_stagetts_script",
    "run_benchmark",
    "to_rttm",
]
