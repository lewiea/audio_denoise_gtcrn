#!/usr/bin/env python3
"""Generate deterministic, physically interpretable 16 kHz room responses.

The generator combines low-order shoebox image-source reflections with a
Sabine-calibrated exponentially decaying diffuse tail.  Each split owns a
separate SeedSequence namespace and an interleaved, non-overlapping parameter
stratum, while retaining the same overall RT60/DRR/room coverage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


SPLITS = ("train", "valid", "test")
SPLIT_IDS = {name: index for index, name in enumerate(SPLITS)}
SPEED_OF_SOUND_M_S = 343.0
DEFAULT_COUNTS = {"train": 2000, "valid": 200, "test": 200}


@dataclass(frozen=True)
class RIRParameters:
    rt60_s: float
    drr_db: float
    room_m: tuple[float, float, float]
    source_m: tuple[float, float, float]
    microphone_m: tuple[float, float, float]
    mean_absorption: float
    reflection_order: int
    diffuse_start_s: float


def _stratified_uniform(
    rng: np.random.Generator,
    low: float,
    high: float,
    split_id: int,
    *,
    strata: int = 64,
) -> float:
    """Uniform-like draw from a split-exclusive interleaved parameter support."""
    macro = int(rng.integers(0, strata))
    within_slot = (split_id + float(rng.random())) / len(SPLITS)
    unit = (macro + within_slot) / strata
    return low + (high - low) * unit


def parameter_slot(value: float, low: float, high: float, *, strata: int = 64) -> int:
    unit = min(np.nextafter(1.0, 0.0), max(0.0, (value - low) / (high - low)))
    return int(math.floor((unit * strata - math.floor(unit * strata)) * len(SPLITS)))


def _sample_position(
    rng: np.random.Generator,
    room: np.ndarray,
    split_id: int,
) -> np.ndarray:
    margin = np.minimum(0.45, room * 0.15)
    return np.asarray(
        [
            _stratified_uniform(rng, float(margin[i]), float(room[i] - margin[i]), split_id)
            for i in range(3)
        ],
        dtype=np.float64,
    )


def sample_parameters(seed: int, split: str, index: int) -> tuple[RIRParameters, int]:
    split_id = SPLIT_IDS[split]
    sequence = np.random.SeedSequence([int(seed), split_id, int(index)])
    state = sequence.generate_state(2, dtype=np.uint32)
    sample_seed = int(state[0]) | (int(state[1]) << 32)
    rng = np.random.default_rng(sequence)
    room = np.asarray(
        [
            _stratified_uniform(rng, 3.0, 10.0, split_id),
            _stratified_uniform(rng, 2.5, 8.0, split_id),
            _stratified_uniform(rng, 2.3, 4.2, split_id),
        ],
        dtype=np.float64,
    )
    microphone = _sample_position(rng, room, split_id)
    source = _sample_position(rng, room, split_id)
    for _ in range(32):
        if np.linalg.norm(source - microphone) >= 0.6:
            break
        source = _sample_position(rng, room, split_id)

    rt60 = _stratified_uniform(rng, 0.18, 1.10, split_id)
    drr = _stratified_uniform(rng, -8.0, 15.0, split_id)
    volume = float(np.prod(room))
    surface = 2.0 * float(room[0] * room[1] + room[0] * room[2] + room[1] * room[2])
    absorption = float(np.clip(0.161 * volume / (surface * rt60), 0.03, 0.92))
    diffuse_start = float(np.clip(0.025 + 0.0015 * math.sqrt(volume), 0.030, 0.055))
    return (
        RIRParameters(
            rt60_s=rt60,
            drr_db=drr,
            room_m=tuple(float(v) for v in room),
            source_m=tuple(float(v) for v in source),
            microphone_m=tuple(float(v) for v in microphone),
            mean_absorption=absorption,
            reflection_order=3,
            diffuse_start_s=diffuse_start,
        ),
        sample_seed,
    )


def _add_image_sources(
    early: np.ndarray,
    params: RIRParameters,
    sample_rate: int,
    direct_distance: float,
) -> None:
    room = np.asarray(params.room_m)
    source = np.asarray(params.source_m)
    microphone = np.asarray(params.microphone_m)
    beta = math.sqrt(1.0 - params.mean_absorption)
    order_limit = params.reflection_order
    for nx in range(-2, 3):
        for ny in range(-2, 3):
            for nz in range(-2, 3):
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            signs = np.asarray((sx, sy, sz))
                            ns = np.asarray((nx, ny, nz))
                            axis_order = np.where(signs == 1, np.abs(2 * ns), np.abs(2 * ns - 1))
                            order = int(axis_order.sum())
                            if order == 0 or order > order_limit:
                                continue
                            image = 2.0 * ns * room + signs * source
                            distance = float(np.linalg.norm(image - microphone))
                            sample = int(round(distance / SPEED_OF_SOUND_M_S * sample_rate))
                            if sample >= early.size:
                                continue
                            amplitude = (direct_distance / max(distance, 1e-6)) * beta**order
                            early[sample] += amplitude


def generate_rir(
    params: RIRParameters,
    sample_seed: int,
    *,
    sample_rate: int = 16000,
    max_seconds: float = 1.25,
) -> tuple[np.ndarray, dict[str, float | int]]:
    if sample_rate <= 0 or max_seconds <= 0:
        raise ValueError("sample_rate and max_seconds must be positive")
    length = int(round(sample_rate * max_seconds))
    room = np.asarray(params.room_m)
    source = np.asarray(params.source_m)
    microphone = np.asarray(params.microphone_m)
    if np.any(source <= 0) or np.any(source >= room) or np.any(microphone <= 0) or np.any(microphone >= room):
        raise ValueError("source and microphone must lie inside the room")

    distance = float(np.linalg.norm(source - microphone))
    direct_index = int(round(distance / SPEED_OF_SOUND_M_S * sample_rate))
    if direct_index >= length:
        raise ValueError("max_seconds is too short for the direct path")
    early = np.zeros(length, dtype=np.float64)
    _add_image_sources(early, params, sample_rate, distance)
    early[: direct_index + 1] = 0.0

    rng = np.random.default_rng(sample_seed ^ 0xD1FF05E)
    diffuse_start = direct_index + int(round(params.diffuse_start_s * sample_rate))
    tail = np.zeros(length, dtype=np.float64)
    if diffuse_start < length:
        noise = rng.standard_normal(length - diffuse_start)
        noise = np.convolve(noise, np.asarray([0.2, 0.6, 0.2]), mode="same")
        time_s = np.arange(noise.size, dtype=np.float64) / sample_rate
        envelope = np.exp(-3.0 * math.log(10.0) * time_s / params.rt60_s)
        tail[diffuse_start:] = noise * envelope

    desired_reverb_energy = 10.0 ** (-params.drr_db / 10.0)
    early_energy = float(np.dot(early, early))
    tail_energy = float(np.dot(tail, tail))
    early_fraction = 0.25
    if early_energy > 1e-12:
        early *= math.sqrt(desired_reverb_energy * early_fraction / early_energy)
    if tail_energy > 1e-12:
        tail *= math.sqrt(desired_reverb_energy * (1.0 - early_fraction) / tail_energy)
    reverb = early + tail
    max_reverb = float(np.max(np.abs(reverb), initial=0.0))
    if max_reverb >= 0.85:
        # Preserve direct-path detectability.  The diffuse residual receives the
        # removed early energy so the requested DRR remains effectively exact.
        reverb *= 0.84 / max_reverb
        current_energy = float(np.dot(reverb, reverb))
        residual = max(0.0, desired_reverb_energy - current_energy)
        if residual and tail_energy > 1e-12:
            extra = tail * math.sqrt(residual / max(float(np.dot(tail, tail)), 1e-12))
            if float(np.max(np.abs(reverb + extra), initial=0.0)) < 0.85:
                reverb += extra

    rir = reverb
    rir[direct_index] += 1.0
    rir *= 0.95 / max(float(np.max(np.abs(rir))), 1e-12)
    rir = rir.astype(np.float32)
    post = rir.copy()
    direct_energy = float(post[direct_index] ** 2)
    post[direct_index] = 0.0
    achieved_drr = 10.0 * math.log10(direct_energy / max(float(np.dot(post, post)), 1e-20))
    return rir, {
        "direct_index": direct_index,
        "direct_delay_s": direct_index / sample_rate,
        "source_mic_distance_m": distance,
        "achieved_drr_db": achieved_drr,
    }


def estimate_rt60_s(rir: np.ndarray, sample_rate: int, direct_index: int) -> float | None:
    """Estimate T30 from a Schroeder energy-decay curve after the mixing time."""
    start = min(rir.size - 1, direct_index + int(round(0.06 * sample_rate)))
    power = np.square(np.asarray(rir[start:], dtype=np.float64))
    if power.size < 32 or float(power.sum()) <= 1e-16:
        return None
    decay = np.cumsum(power[::-1])[::-1]
    db = 10.0 * np.log10(np.maximum(decay / decay[0], 1e-14))
    indices = np.flatnonzero((db <= -5.0) & (db >= -35.0))
    if indices.size < 16:
        return None
    slope, _ = np.polyfit(indices / sample_rate, db[indices], 1)
    return float(-60.0 / slope) if slope < 0 else None


def _profile_audit() -> dict[str, Any]:
    return {
        "scheme": "64 interleaved macro-strata; train/valid/test occupy disjoint thirds",
        "strata": 64,
        "split_slots": SPLIT_IDS,
        "global_ranges": {
            "rt60_s": [0.18, 1.10],
            "drr_db": [-8.0, 15.0],
            "room_length_m": [3.0, 10.0],
            "room_width_m": [2.5, 8.0],
            "room_height_m": [2.3, 4.2],
        },
    }


def generate_dataset(args: argparse.Namespace) -> dict[str, Any]:
    output_root = Path(args.output_root)
    counts = {name: int(getattr(args, f"{name}_count")) for name in SPLITS}
    if any(value < 0 for value in counts.values()) or sum(counts.values()) == 0:
        raise ValueError("split counts must be non-negative and total count must be positive")
    plan = {
        "output_root": str(output_root),
        "sample_rate": args.sample_rate,
        "max_seconds": args.max_seconds,
        "seed": args.seed,
        "counts": counts,
        "parameter_support": _profile_audit(),
    }
    if args.dry_run:
        return {"dry_run": True, **plan}

    known_files = [output_root / "manifest.jsonl", output_root / "audit.json"]
    generated = [path for split in SPLITS for path in (output_root / split).glob(f"rir_{split}_*.wav")]
    if (generated or any(path.exists() for path in known_files)) and not args.overwrite:
        raise FileExistsError(f"generated RIR data already exists under {output_root}; pass --overwrite")
    if args.overwrite:
        for path in generated + [path for path in known_files if path.exists()]:
            path.unlink()

    output_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    rt60_errors: list[float] = []
    for split in SPLITS:
        split_dir = output_root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for index in range(counts[split]):
            params, sample_seed = sample_parameters(args.seed, split, index)
            rir, metrics = generate_rir(
                params, sample_seed, sample_rate=args.sample_rate, max_seconds=args.max_seconds
            )
            filename = f"rir_{split}_{index:05d}.wav"
            path = split_dir / filename
            sf.write(path, rir, args.sample_rate, subtype="FLOAT")
            estimated = estimate_rt60_s(rir, args.sample_rate, int(metrics["direct_index"]))
            if estimated is not None:
                rt60_errors.append(abs(estimated - params.rt60_s) / params.rt60_s)
            records.append(
                {
                    "id": path.stem,
                    "split": split,
                    "index": index,
                    "relative_path": path.relative_to(output_root).as_posix(),
                    "seed_namespace": [args.seed, SPLIT_IDS[split], index],
                    "sample_seed": sample_seed,
                    "sha256": hashlib.sha256(rir.tobytes()).hexdigest(),
                    "parameters": asdict(params),
                    "metrics": {**metrics, "estimated_rt60_s": estimated},
                }
            )

    manifest = output_root / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    fingerprints = {
        split: {
            json.dumps(record["parameters"], sort_keys=True)
            for record in records
            if record["split"] == split
        }
        for split in SPLITS
    }
    overlaps = {
        f"{left}-{right}": len(fingerprints[left] & fingerprints[right])
        for i, left in enumerate(SPLITS)
        for right in SPLITS[i + 1 :]
    }
    audit = {
        **plan,
        "generated_count": len(records),
        "split_seed_namespaces_disjoint": True,
        "parameter_fingerprint_overlaps": overlaps,
        "rt60_relative_error_median": float(np.median(rt60_errors)) if rt60_errors else None,
        "status": "ok" if not any(overlaps.values()) else "warning",
    }
    (output_root / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="data/raw/rir_16k")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--max-seconds", type=float, default=1.25)
    parser.add_argument("--seed", type=int, default=160042)
    for split in SPLITS:
        parser.add_argument(f"--{split}-count", type=int, default=DEFAULT_COUNTS[split])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = generate_dataset(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
