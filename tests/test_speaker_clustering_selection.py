import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments import select_speaker_clustering as experiment


def fixture():
    units = [{"id": index, "start": index, "end": index + 0.8} for index in range(30)]
    activity = [dict(unit, speaker="ABC"[unit["id"] % 3]) for unit in units]
    good = [dict(unit, speaker=str(unit["id"] % 3)) for unit in units]
    default = [dict(row, speaker="3") if row["speaker"] == "0" and row["id"] >= 15 else row for row in good]
    return units, activity, default, good


def candidates(default, alternative, pairs, hint=(4, 4)):
    return [experiment.summarize({"ahc_threshold": threshold}, rows, pairs, hint)
            for threshold, rows in ((0.35, default), (0.37, alternative))]


def test_better_candidate_can_win_outside_the_speaker_hint():
    units, activity, default, better = fixture()
    pairs, evidence = experiment.weak_evidence(units, activity)
    runs = candidates(default, better, pairs)
    result = experiment.choose(runs, pairs, evidence["weak_label_coverage"])

    assert result["recommended_index"] == 1
    assert runs[0]["speakers"] == 4
    assert runs[1]["speakers"] == 3
    assert runs[1]["speaker_count_penalty"] > runs[0]["speaker_count_penalty"]
    assert runs[1]["pair_metrics"]["split"]["macro_error"] == 0
    assert experiment.listening_examples(default, better, pairs)[0]["comparison"] == "weak_agreement_improves"


@pytest.mark.parametrize("problem", ("empty_track", "lost_assignment", "unchanged"))
def test_fallback_when_comparison_cannot_support_a_change(problem):
    units, activity, default, better = fixture()
    if problem == "empty_track":
        activity = []
    elif problem == "lost_assignment":
        better[0] = dict(better[0], speaker="UNKNOWN")
    elif problem == "unchanged":
        better = default
    pairs, evidence = experiment.weak_evidence(units, activity)
    runs = candidates(default, better, pairs)

    assert experiment.choose(runs, pairs, evidence["weak_label_coverage"])["recommended_index"] == 0
    if problem == "lost_assignment":
        assert "lost_default_assignment_or_pair_coverage" in runs[1]["selection_blockers"]
        assert runs[1]["pair_metrics"]["split"]["compared_pairs"] < runs[0]["pair_metrics"]["split"]["compared_pairs"]


def test_ordinary_track_rejects_overlap_cross_turn_and_low_coverage(tmp_path):
    units = [{"id": i, "start": i, "end": i + 1} for i in range(4)]
    track = tmp_path / "activity.json"
    audio = tmp_path / "audio.wav"
    track.write_text(json.dumps({
        "protocol_version": "1.0", "backend": "community-1", "status": "completed", "audio_path": str(audio),
        "exclusive_spans": [{"start": 0, "end": 4, "speaker": "A"}],
        "diarization_spans": [
            {"start": 0, "end": 1, "speaker": "A"},
            {"start": 1, "end": 2, "speaker": "A"},
            {"start": 1.5, "end": 2, "speaker": "B"},
            {"start": 2, "end": 2.5, "speaker": "A"},
            {"start": 2.5, "end": 3, "speaker": "B"},
            {"start": 3, "end": 3.2, "speaker": "A"},
        ],
    }))
    spans = experiment.ordinary_activity(track, audio, "unused", duration=4)
    pairs, evidence = experiment.weak_evidence(units, spans)

    assert not pairs
    assert evidence["unit_labels"] == {0: "A"}
    assert evidence["weak_label_coverage"] == 0.25
    assert evidence["excluded_units_by_reason"] == {
        "overlapping_speaker_activity": 1, "multiple_speaker_turns": 1, "insufficient_speaker_coverage": 1,
    }
    with pytest.raises(ValueError, match="same source audio"):
        experiment.ordinary_activity(track, Path("/other.wav"), "unused", duration=4)


def test_self_labels_can_select_without_community_activity():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    units = [{"id": i, "start": i * 40, "end": i * 40 + 1} for i in range(20)]
    good = [dict(row, speaker=str(i % 2)) for i, row in enumerate(units)]
    default = [dict(row, speaker="2") if i >= 10 and i % 2 == 0 else row for i, row in enumerate(good)]
    vectors = np.array([[1, 0, (-1) ** (i // 2) * 0.3] if i % 2 == 0 else
                        [0, 1, (-1) ** (i // 2) * 0.3] for i in range(20)])[:, None, :]
    pairs, evidence, thresholds = experiment.self_label_evidence((units, list(range(20)), vectors), 0.35)

    assert thresholds[:7] == experiment.sweep_thresholds(0.35)
    assert any(value > 0.41 for value in thresholds)
    assert evidence["weak_label_coverage"] == 1.0
    assert evidence["supported_core_count"] == 2
    assert not any(pair["kind"] == "merge_nearby" for pair in pairs)
    runs = candidates(default, good, pairs, None)
    result = experiment.compare_candidates(runs, {**evidence, "pairs": pairs, "track_status": "missing"})
    assert result["decision"]["recommended_index"] == 1
    assert result["decision"]["evidence_source"] == "wespeaker_acoustic_cores"
    assert result["decision"]["reasons"] == ["clear_weak_label_improvement"]


def test_self_labels_keep_default_when_there_is_no_negative_evidence():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    units, _, baseline, other = fixture()
    embedded = units, list(range(len(units))), np.ones((len(units), 1, 2))
    pairs, evidence, _ = experiment.self_label_evidence(embedded, 0.35)
    result = experiment.choose(candidates(baseline, other, pairs), pairs,
                               evidence["weak_label_coverage"], self_labels=True)
    assert result["recommended_index"] == 0
    assert "merge_all_has_too_few_compared_pairs_or_groups" in result["reasons"]


def test_sweep_reuses_worker_embedding_batch_and_preserves_baseline(monkeypatch, tmp_path):
    units, _, default, _ = fixture()
    source = tmp_path / "source.wav"
    source.touch()
    params = {"ahc_threshold": 0.35, "Fa": 0.15, "Fb": 0.37}
    config = {"clustering": {"args": {"ahc_criterion": "distance"}}}
    waveform = SimpleNamespace(shape=(1, 31), ndim=2)
    for module, mock in (
        ("toml", SimpleNamespace(load=Mock(return_value=config))),
        ("torch", SimpleNamespace(isfinite=Mock(return_value=SimpleNamespace(all=lambda: True)))),
        ("torchaudio", SimpleNamespace(load=Mock(return_value=(waveform, 1)))),
    ):
        monkeypatch.setitem(sys.modules, module, mock)
    clustering, embedding = Mock(), Mock()
    shared = (units, list(range(len(units))), object())
    embed = Mock(return_value=shared)
    cluster = Mock(return_value=default)
    monkeypatch.setattr(experiment, "validate_request", Mock())
    monkeypatch.setattr(experiment, "run_request", Mock(return_value={"status": "completed", "model_revision": None}))
    monkeypatch.setattr(experiment, "_load_diarizen", Mock(return_value=(embedding, clustering)))
    monkeypatch.setattr(experiment, "embed_dialogue_units", embed)
    monkeypatch.setattr(experiment, "cluster_dialogue_embeddings", cluster)

    result = experiment.run_experiment({
        "audio_path": str(source), "dialogue_units": units, "model_path": str(tmp_path), "embedding_path": "model",
    }, None, None)

    embed.assert_called_once_with(embedding, waveform, 1, units)
    runs = result["candidates"]
    assert runs[0]["parameters"] == params
    assert len(runs) == 7
    assert result["decision"]["recommended_index"] == 0
    assert all(call.args == (clustering, *shared) and not call.kwargs for call in cluster.call_args_list)
    assert [call.args[0] for call in clustering.instantiate.call_args_list] == [
        {"ahc_criterion": "distance", **run["parameters"]} for run in runs[1:]
    ]
    assert all(run["parameters"]["Fa"] == params["Fa"] and run["parameters"]["Fb"] == params["Fb"] for run in runs)
