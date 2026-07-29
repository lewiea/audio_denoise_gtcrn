from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from gtcrn_framework.data_prep import prepare_room_impulse_response


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "generate_synthetic_rirs.py"
SPEC = importlib.util.spec_from_file_location("generate_synthetic_rirs", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
RIR_GENERATOR = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RIR_GENERATOR
SPEC.loader.exec_module(RIR_GENERATOR)
SPLIT_IDS = RIR_GENERATOR.SPLIT_IDS
estimate_rt60_s = RIR_GENERATOR.estimate_rt60_s
generate_dataset = RIR_GENERATOR.generate_dataset
generate_rir = RIR_GENERATOR.generate_rir
parameter_slot = RIR_GENERATOR.parameter_slot
sample_parameters = RIR_GENERATOR.sample_parameters


def _args(output_root: Path, **overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "output_root": str(output_root),
        "sample_rate": 16000,
        "max_seconds": 1.25,
        "seed": 47,
        "train_count": 2,
        "valid_count": 1,
        "test_count": 1,
        "dry_run": False,
        "overwrite": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_generated_rir_is_finite_decaying_and_loader_detects_direct_path() -> None:
    params, sample_seed = sample_parameters(160042, "train", 7)
    rir, metrics = generate_rir(params, sample_seed)
    direct_index = int(metrics["direct_index"])

    assert rir.dtype == np.float32
    assert rir.ndim == 1
    assert rir.size == 20000
    assert np.isfinite(rir).all()
    assert 0 < direct_index < rir.size
    assert np.max(np.abs(rir[:direct_index]), initial=0.0) == 0.0
    assert abs(float(rir[direct_index])) == pytest.approx(float(np.max(np.abs(rir))))

    aligned = prepare_room_impulse_response(
        rir,
        16000,
        max_seconds=1.25,
        direct_path_threshold_db=-20.0,
    )
    assert abs(float(aligned[0])) > 0.1
    early_energy = float(np.sum(np.square(aligned[:1600], dtype=np.float64)))
    late_energy = float(np.sum(np.square(aligned[-1600:], dtype=np.float64)))
    assert late_energy < early_energy * 0.01


@pytest.mark.parametrize("split", ["train", "valid", "test"])
def test_rt60_and_drr_are_close_to_requested_values(split: str) -> None:
    params, sample_seed = sample_parameters(91, split, 4)
    rir, metrics = generate_rir(params, sample_seed)
    estimated = estimate_rt60_s(rir, 16000, int(metrics["direct_index"]))

    assert estimated is not None
    assert estimated == pytest.approx(params.rt60_s, rel=0.25, abs=0.04)
    assert float(metrics["achieved_drr_db"]) == pytest.approx(params.drr_db, abs=0.35)


def test_split_seed_namespaces_and_parameter_support_are_disjoint_and_deterministic() -> None:
    first: dict[str, tuple[object, int]] = {}
    for split, split_id in SPLIT_IDS.items():
        sampled = sample_parameters(1234, split, 9)
        assert sampled == sample_parameters(1234, split, 9)
        first[split] = sampled
        params, _ = sampled
        assert parameter_slot(params.rt60_s, 0.18, 1.10) == split_id
        assert parameter_slot(params.drr_db, -8.0, 15.0) == split_id
        assert parameter_slot(params.room_m[0], 3.0, 10.0) == split_id
        assert parameter_slot(params.room_m[1], 2.5, 8.0) == split_id
        assert parameter_slot(params.room_m[2], 2.3, 4.2) == split_id

    assert len({sample_seed for _, sample_seed in first.values()}) == 3
    assert len({params for params, _ in first.values()}) == 3


def test_dataset_writes_reproducible_audio_manifest_and_audit(tmp_path: Path) -> None:
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first = generate_dataset(_args(first_root))
    second = generate_dataset(_args(second_root))

    assert first["status"] == "ok"
    assert second["status"] == "ok"
    assert first["generated_count"] == 4
    records_a = [json.loads(line) for line in (first_root / "manifest.jsonl").read_text().splitlines()]
    records_b = [json.loads(line) for line in (second_root / "manifest.jsonl").read_text().splitlines()]
    assert records_a == records_b
    assert {record["split"] for record in records_a} == {"train", "valid", "test"}
    for record in records_a:
        waveform, sample_rate = sf.read(first_root / record["relative_path"], dtype="float32")
        assert waveform.ndim == 1
        assert sample_rate == 16000
        assert np.isfinite(waveform).all()

    with pytest.raises(FileExistsError):
        generate_dataset(_args(first_root))
    overwritten = generate_dataset(_args(first_root, overwrite=True))
    assert overwritten["generated_count"] == 4


def test_dry_run_does_not_create_output(tmp_path: Path) -> None:
    output_root = tmp_path / "dry"
    plan = generate_dataset(_args(output_root, dry_run=True))
    assert plan["dry_run"] is True
    assert plan["counts"] == {"train": 2, "valid": 1, "test": 1}
    assert not output_root.exists()
