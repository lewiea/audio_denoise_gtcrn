#!/usr/bin/env python3
"""Build leakage-safe 16 kHz source pools without copying audio.

The command is deliberately a dry run unless ``--apply`` is supplied.  Apply
mode creates only file-level symlinks plus deterministic JSON manifest/audit
files.  Source audio is opened read-only and is never renamed or modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import soundfile as sf


SPLITS = ("train", "valid", "test")
KIND_DIRS = {"clean": "clean_16k", "noise": "noise_16k"}
AUDIO_SUFFIXES = {".wav", ".flac"}
DEFAULT_SEED = "gtcrn-16k-layout-v1"
DEFAULT_RATIOS = (0.90, 0.05, 0.05)
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Candidate:
    kind: str
    dataset: str
    split: str
    group_id: str
    source: Path
    source_relative: str
    link_relative: str
    sample_rate: int | None = None
    frames: int | None = None
    channels: int | None = None
    rms: float | None = None


@dataclass(frozen=True)
class Rejection:
    kind: str
    dataset: str
    source_relative: str
    reason: str
    rms: float | None = None
    sample_rate: int | None = None


def stable_hash_value(seed: str, namespace: str, key: str) -> float:
    """Map a stable key to [0, 1), independently of filesystem ordering."""

    payload = f"{seed}\0{namespace}\0{key}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return value / float(1 << 64)


def stable_hash_split(
    seed: str,
    namespace: str,
    key: str,
    ratios: tuple[float, float, float] = DEFAULT_RATIOS,
) -> str:
    train_ratio, valid_ratio, test_ratio = ratios
    if not math.isclose(train_ratio + valid_ratio + test_ratio, 1.0, abs_tol=1e-9):
        raise ValueError("Split ratios must sum to one")
    value = stable_hash_value(seed, namespace, key)
    if value < train_ratio:
        return "train"
    if value < train_ratio + valid_ratio:
        return "valid"
    return "test"


def balanced_group_splits(
    seed: str,
    namespace: str,
    keys: Iterable[str],
    *,
    valid_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> dict[str, str]:
    """Assign small group sets while keeping validation and test non-empty.

    DEMAND has only a small number of acoustic scenes.  Per-file hashing would
    leak a scene, while raw threshold hashing can accidentally leave a split
    empty.  Ranking scene hashes gives deterministic, scene-disjoint quotas.
    """

    unique = sorted(set(keys))
    if not unique:
        return {}
    ranked = sorted(unique, key=lambda key: (stable_hash_value(seed, namespace, key), key))
    if len(ranked) < 3:
        return {
            key: ("train" if index == 0 else "valid" if index == 1 else "test")
            for index, key in enumerate(ranked)
        }
    valid_count = max(1, int(round(len(ranked) * valid_ratio)))
    test_count = max(1, int(round(len(ranked) * test_ratio)))
    while valid_count + test_count >= len(ranked):
        if test_count >= valid_count and test_count > 1:
            test_count -= 1
        elif valid_count > 1:
            valid_count -= 1
        else:  # pragma: no cover - len >= 3 guarantees a train group
            break
    result = {key: "train" for key in ranked}
    for key in ranked[:valid_count]:
        result[key] = "valid"
    for key in ranked[valid_count : valid_count + test_count]:
        result[key] = "test"
    return result


def _audio_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    )


def _relative(path: Path, root: Path) -> str:
    return path.absolute().relative_to(root.absolute()).as_posix()


def _speaker_component(parts: Sequence[str], pattern: str) -> str | None:
    regex = re.compile(pattern, re.IGNORECASE)
    for part in parts:
        if regex.fullmatch(part):
            return part.upper()
    return None


def _native_split(parts: Sequence[str]) -> str | None:
    lowered = {part.lower() for part in parts}
    if "train" in lowered:
        return "train"
    if "dev" in lowered or "valid" in lowered or "validation" in lowered:
        return "valid"
    if "test" in lowered:
        return "test"
    return None


def _make_candidate(
    *,
    raw_root: Path,
    kind: str,
    dataset: str,
    split: str,
    group_id: str,
    source: Path,
    source_root: Path,
) -> Candidate:
    source_rel = _relative(source, raw_root)
    within_source = source.absolute().relative_to(source_root.absolute())
    # Always expose a lowercase .wav name so even scanners limited to
    # ``rglob('*.wav')`` see uppercase WAV and FLAC sources.  libsndfile reads
    # by file header, not by the symlink suffix.  The digest prevents stem
    # collisions without depending on traversal order.
    suffix = hashlib.sha256(source_rel.encode("utf-8")).hexdigest()[:10]
    link_name = f"{within_source.stem}__{suffix}.wav"
    link_rel = (
        Path(KIND_DIRS[kind]) / split / dataset / within_source.parent / link_name
    ).as_posix()
    return Candidate(
        kind=kind,
        dataset=dataset,
        split=split,
        group_id=group_id,
        source=source.absolute(),
        source_relative=source_rel,
        link_relative=link_rel,
    )


def discover_aishell(raw_root: Path, seed: str) -> tuple[list[Candidate], list[str]]:
    source_root = raw_root / "aishell1"
    files = _audio_files(source_root)
    missing: list[str] = []
    if not files:
        return [], ["aishell1"]

    by_speaker: dict[str, list[tuple[Path, str | None]]] = defaultdict(list)
    for path in files:
        rel = path.absolute().relative_to(source_root.absolute())
        speaker = _speaker_component(rel.parts[:-1], r"S\d+")
        if speaker is None:
            match = re.search(r"S\d+", path.stem, re.IGNORECASE)
            speaker = match.group(0).upper() if match else f"UNKNOWN:{rel.as_posix()}"
        by_speaker[speaker].append((path, _native_split(rel.parts[:-1])))

    output: list[Candidate] = []
    for speaker, records in sorted(by_speaker.items()):
        native = {split for _, split in records if split is not None}
        if len(native) > 1:
            raise ValueError(f"AISHELL speaker {speaker} appears in multiple native splits: {native}")
        split = next(iter(native)) if native else stable_hash_split(seed, "aishell-speaker", speaker)
        for path, _ in records:
            output.append(
                _make_candidate(
                    raw_root=raw_root,
                    kind="clean",
                    dataset="aishell1",
                    split=split,
                    group_id=speaker,
                    source=path,
                    source_root=source_root,
                )
            )
    return output, missing


def discover_didispeech(raw_root: Path, seed: str) -> tuple[list[Candidate], list[str]]:
    del seed  # Official partitions take precedence over artificial re-splitting.
    source_root = raw_root / "didispeech" / "extracted"
    files = _audio_files(source_root)
    if not files:
        return [], ["didispeech/extracted"]

    by_speaker: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    for path in files:
        rel = path.absolute().relative_to(source_root.absolute())
        speaker = _speaker_component(rel.parts[:-1], r"SPEAKER\d+")
        if speaker is None:
            raise ValueError(f"Cannot identify DiDiSpeech speaker from {path}")
        upper_parts = {part.upper() for part in rel.parts[:-1]}
        if "TRAIN" in upper_parts:
            split = "train"
        elif "TEST" in upper_parts:
            split = "test"
        elif "DEV" in upper_parts or "VALID" in upper_parts:
            split = "valid"
        else:
            raise ValueError(f"Cannot identify DiDiSpeech native split from {path}")
        by_speaker[speaker].append((path, split))

    output: list[Candidate] = []
    for speaker, records in sorted(by_speaker.items()):
        splits = {split for _, split in records}
        if len(splits) != 1:
            raise ValueError(f"DiDiSpeech speaker {speaker} appears in multiple splits: {splits}")
        split = next(iter(splits))
        for path, _ in records:
            output.append(
                _make_candidate(
                    raw_root=raw_root,
                    kind="clean",
                    dataset="didispeech",
                    split=split,
                    group_id=speaker,
                    source=path,
                    source_root=source_root,
                )
            )
    return output, []


def discover_librispeech(raw_root: Path, seed: str) -> tuple[list[Candidate], list[str]]:
    source_root = raw_root / "librispeech" / "LibriSpeech" / "train-clean-100"
    files = _audio_files(source_root)
    if not files:
        return [], ["librispeech/LibriSpeech/train-clean-100"]
    output: list[Candidate] = []
    for path in files:
        rel = path.absolute().relative_to(source_root.absolute())
        if len(rel.parts) < 2:
            raise ValueError(f"Cannot identify LibriSpeech speaker from {path}")
        speaker = rel.parts[0]
        split = stable_hash_split(seed, "librispeech-speaker", speaker)
        output.append(
            _make_candidate(
                raw_root=raw_root,
                kind="clean",
                dataset="librispeech",
                split=split,
                group_id=speaker,
                source=path,
                source_root=source_root,
            )
        )
    return output, []


def _discover_file_hashed_noise(
    raw_root: Path,
    source_root: Path,
    dataset: str,
    seed: str,
) -> tuple[list[Candidate], list[str]]:
    files = _audio_files(source_root)
    if not files:
        return [], [_relative(source_root, raw_root)]
    output: list[Candidate] = []
    for path in files:
        rel = path.absolute().relative_to(source_root.absolute()).as_posix()
        split = stable_hash_split(seed, f"{dataset}-file", rel)
        output.append(
            _make_candidate(
                raw_root=raw_root,
                kind="noise",
                dataset=dataset,
                split=split,
                group_id=rel,
                source=path,
                source_root=source_root,
            )
        )
    return output, []


def discover_dns(raw_root: Path, seed: str) -> tuple[list[Candidate], list[str]]:
    preferred = raw_root / "dns_noise_fullband" / "datasets_fullband" / "noise_fullband"
    fallback = raw_root / "dns_noise_fullband"
    source_root = preferred if preferred.is_dir() else fallback
    return _discover_file_hashed_noise(raw_root, source_root, "dns", seed)


def discover_musan(raw_root: Path, seed: str) -> tuple[list[Candidate], list[str], int]:
    source_root = raw_root / "musan" / "musan"
    missing: list[str] = []
    output: list[Candidate] = []
    for category in ("noise", "music"):
        records, category_missing = _discover_file_hashed_noise(
            raw_root,
            source_root / category,
            f"musan_{category}",
            seed,
        )
        output.extend(records)
        missing.extend(category_missing)
    speech_count = len(_audio_files(source_root / "speech"))
    return output, missing, speech_count


def discover_babble(raw_root: Path, seed: str) -> tuple[list[Candidate], list[str]]:
    del seed
    source_root = raw_root / "babble_synth"
    files = _audio_files(source_root)
    if not files:
        return [], ["babble_synth"]
    # These mixtures have no trustworthy underlying-speaker manifest.  Keep
    # them training-only so hidden speech cannot leak into held-out noise.
    return [
        _make_candidate(
            raw_root=raw_root,
            kind="noise",
            dataset="babble",
            split="train",
            group_id=path.absolute().relative_to(source_root.absolute()).as_posix(),
            source=path,
            source_root=source_root,
        )
        for path in files
    ], []


def discover_demand(raw_root: Path, seed: str) -> tuple[list[Candidate], list[str]]:
    source_root = raw_root / "demand"
    files = _audio_files(source_root)
    if not files:
        return [], ["demand"]
    scenes: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        rel = path.absolute().relative_to(source_root.absolute())
        if len(rel.parts) < 2:
            raise ValueError(f"DEMAND audio must be nested under a scene directory: {path}")
        scenes[rel.parts[0]].append(path)
    assignments = balanced_group_splits(seed, "demand-scene", scenes)
    output: list[Candidate] = []
    for scene, scene_files in sorted(scenes.items()):
        for path in sorted(scene_files):
            output.append(
                _make_candidate(
                    raw_root=raw_root,
                    kind="noise",
                    dataset="demand",
                    split=assignments[scene],
                    group_id=scene,
                    source=path,
                    source_root=source_root,
                )
            )
    return output, []


def _inspect_audio(
    path: Path,
    compute_rms: bool,
    max_seconds: float | None,
) -> tuple[int, int, int, float | None, bool]:
    with sf.SoundFile(str(path), mode="r") as handle:
        sample_rate = int(handle.samplerate)
        frames = int(handle.frames)
        channels = int(handle.channels)
        if frames <= 0 or channels <= 0:
            return sample_rate, frames, channels, 0.0 if compute_rms else None, False
        # Reject long noise from metadata before reading any sample blocks.
        # DynamicMixDataset otherwise loads the entire file on every draw.
        if max_seconds is not None and frames / sample_rate > max_seconds:
            return sample_rate, frames, channels, None, True
        if not compute_rms:
            return sample_rate, frames, channels, None, False
        sum_squares = 0.0
        sample_count = 0
        for block in handle.blocks(blocksize=262_144, dtype="float32", always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError("audio contains NaN or infinity")
            block64 = block.astype(np.float64, copy=False)
            sum_squares += float(np.sum(np.square(block64), dtype=np.float64))
            sample_count += int(block.size)
        value = math.sqrt(sum_squares / sample_count) if sample_count else 0.0
        return sample_rate, frames, channels, value, False


def quality_filter(
    candidates: Sequence[Candidate],
    *,
    min_noise_rms: float,
    max_noise_seconds: float,
    min_source_sample_rate: int,
    workers: int,
) -> tuple[list[Candidate], list[Rejection]]:
    if workers <= 0:
        raise ValueError("workers must be positive")

    def inspect(candidate: Candidate) -> tuple[Candidate | None, Rejection | None]:
        try:
            sample_rate, frames, channels, value, noise_too_long = _inspect_audio(
                candidate.source,
                candidate.kind == "noise",
                max_noise_seconds if candidate.kind == "noise" else None,
            )
        except Exception as exc:
            return None, Rejection(
                candidate.kind,
                candidate.dataset,
                candidate.source_relative,
                f"unreadable: {exc}",
            )
        if noise_too_long:
            return None, Rejection(
                candidate.kind,
                candidate.dataset,
                candidate.source_relative,
                "noise_too_long",
                sample_rate=sample_rate,
            )
        if frames <= 0:
            return None, Rejection(
                candidate.kind,
                candidate.dataset,
                candidate.source_relative,
                "empty",
                rms=value,
                sample_rate=sample_rate,
            )
        if sample_rate < min_source_sample_rate:
            return None, Rejection(
                candidate.kind,
                candidate.dataset,
                candidate.source_relative,
                f"sample_rate_below_{min_source_sample_rate}",
                rms=value,
                sample_rate=sample_rate,
            )
        if candidate.kind == "noise" and (value is None or value < min_noise_rms):
            return None, Rejection(
                candidate.kind,
                candidate.dataset,
                candidate.source_relative,
                "low_rms",
                rms=value,
                sample_rate=sample_rate,
            )
        return (
            replace(
                candidate,
                sample_rate=sample_rate,
                frames=frames,
                channels=channels,
                rms=value,
            ),
            None,
        )

    kept: list[Candidate] = []
    rejected: list[Rejection] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for accepted, rejection in executor.map(inspect, candidates, chunksize=64):
            if accepted is not None:
                kept.append(accepted)
            if rejection is not None:
                rejected.append(rejection)
    return kept, rejected


def _deduplicate_sources(
    candidates: Sequence[Candidate],
) -> tuple[list[Candidate], list[Rejection]]:
    seen: dict[Path, Candidate] = {}
    kept: list[Candidate] = []
    rejected: list[Rejection] = []
    for candidate in sorted(candidates, key=lambda item: item.source_relative):
        canonical = candidate.source.resolve()
        previous = seen.get(canonical)
        if previous is not None:
            if previous.split != candidate.split:
                raise ValueError(
                    "Canonical source assigned across splits: "
                    f"{previous.source_relative} ({previous.split}) vs "
                    f"{candidate.source_relative} ({candidate.split})"
                )
            rejected.append(
                Rejection(
                    candidate.kind,
                    candidate.dataset,
                    candidate.source_relative,
                    f"duplicate_alias_of:{previous.source_relative}",
                )
            )
            continue
        seen[canonical] = candidate
        kept.append(candidate)
    return kept, rejected


def validate_no_leakage(candidates: Sequence[Candidate]) -> dict[str, object]:
    source_splits: dict[str, set[str]] = defaultdict(set)
    group_splits: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    destinations: Counter[str] = Counter()
    for item in candidates:
        source_splits[str(item.source.resolve())].add(item.split)
        group_splits[(item.kind, item.dataset, item.group_id)].add(item.split)
        destinations[item.link_relative] += 1
    source_leaks = sorted(key for key, splits in source_splits.items() if len(splits) > 1)
    group_leaks = sorted(
        f"{kind}:{dataset}:{group}"
        for (kind, dataset, group), splits in group_splits.items()
        if len(splits) > 1
    )
    destination_collisions = sorted(key for key, count in destinations.items() if count > 1)
    if source_leaks or group_leaks or destination_collisions:
        raise ValueError(
            "Leakage validation failed: "
            f"sources={len(source_leaks)}, groups={len(group_leaks)}, "
            f"destinations={len(destination_collisions)}"
        )
    return {
        "canonical_source_overlap_count": 0,
        "group_overlap_count": 0,
        "destination_collision_count": 0,
        "status": "ok",
    }


def _candidate_to_json(item: Candidate) -> dict[str, object]:
    record: dict[str, object] = {
        "kind": item.kind,
        "dataset": item.dataset,
        "split": item.split,
        "group_id": item.group_id,
        "source": item.source_relative,
        "link": item.link_relative,
        "sample_rate": item.sample_rate,
        "frames": item.frames,
        "channels": item.channels,
    }
    if item.rms is not None:
        record["rms"] = round(item.rms, 12)
    return record


def build_reports(
    candidates: Sequence[Candidate],
    rejections: Sequence[Rejection],
    *,
    seed: str,
    link_mode: str,
    missing_sources: Sequence[str],
    excluded_musan_speech: int,
    min_noise_rms: float,
    max_noise_seconds: float,
    min_source_sample_rate: int,
    leakage: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    ordered = sorted(
        candidates,
        key=lambda item: (item.kind, item.split, item.dataset, item.source_relative),
    )
    entries = [_candidate_to_json(item) for item in ordered]
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "target_sample_rate": 16_000,
        "seed": seed,
        "link_mode": link_mode,
        "entries": entries,
    }
    manifest_bytes = _json_bytes(manifest)

    counts: dict[str, dict[str, dict[str, int]]] = {
        kind: {split: {} for split in SPLITS} for kind in KIND_DIRS
    }
    group_sets: dict[str, dict[str, dict[str, set[str]]]] = {
        kind: {split: defaultdict(set) for split in SPLITS} for kind in KIND_DIRS
    }
    sample_rates: dict[str, Counter[int]] = {kind: Counter() for kind in KIND_DIRS}
    for item in ordered:
        counts[item.kind][item.split][item.dataset] = (
            counts[item.kind][item.split].get(item.dataset, 0) + 1
        )
        group_sets[item.kind][item.split][item.dataset].add(item.group_id)
        if item.sample_rate is not None:
            sample_rates[item.kind][item.sample_rate] += 1
    group_counts = {
        kind: {
            split: {dataset: len(groups) for dataset, groups in datasets.items()}
            for split, datasets in splits.items()
        }
        for kind, splits in group_sets.items()
    }
    rejection_json = [
        {
            "kind": item.kind,
            "dataset": item.dataset,
            "source": item.source_relative,
            "reason": item.reason,
            **({"rms": round(item.rms, 12)} if item.rms is not None else {}),
            **({"sample_rate": item.sample_rate} if item.sample_rate is not None else {}),
        }
        for item in sorted(rejections, key=lambda value: (value.dataset, value.source_relative))
    ]
    rejection_reason_counts = Counter(item.reason.split(":", 1)[0] for item in rejections)
    total_by_kind_split = {
        kind: {split: sum(datasets.values()) for split, datasets in splits.items()}
        for kind, splits in counts.items()
    }
    status = "ok" if candidates and not missing_sources else "warning"
    audit: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "target_sample_rate": 16_000,
        "seed": seed,
        "link_mode": link_mode,
        "minimum_source_sample_rate": min_source_sample_rate,
        "minimum_noise_rms": min_noise_rms,
        "maximum_noise_seconds": max_noise_seconds,
        "split_strategies": {
            "aishell1": "official train/dev/test; speaker hash only when native split is absent",
            "didispeech": "official TRAIN/TEST (TEST remains test)",
            "librispeech": "stable speaker hash 90/5/5",
            "dns": "stable file hash 90/5/5",
            "musan_noise_music": "stable file hash 90/5/5; speech excluded",
            "babble": "training-only separate source; held out because speaker provenance is unknown",
            "demand": "stable scene-hash ranking 80/10/10 quotas",
        },
        "counts": counts,
        "total_by_kind_split": total_by_kind_split,
        "group_counts": group_counts,
        "source_sample_rates": {
            kind: {str(rate): count for rate, count in sorted(rates.items())}
            for kind, rates in sample_rates.items()
        },
        "missing_or_empty_sources": sorted(set(missing_sources)),
        "excluded_musan_speech_files": excluded_musan_speech,
        "rejected_count": len(rejection_json),
        "rejection_reason_counts": dict(sorted(rejection_reason_counts.items())),
        "rejected": rejection_json,
        "leakage": leakage,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
    return manifest, audit


def _json_bytes(payload: object) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode(
        "utf-8"
    )


def _write_json_if_changed(path: Path, payload: object) -> bool:
    content = _json_bytes(payload)
    if path.is_file() and path.read_bytes() == content:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_bytes(content)
    os.replace(temporary, path)
    return True


def _preflight_output_root(root: Path) -> None:
    if root.is_symlink():
        raise FileExistsError(f"Refusing to traverse symlinked managed root: {root}")
    if not root.exists():
        return
    for directory, directory_names, file_names in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        for name in directory_names:
            path = directory_path / name
            if path.is_symlink():
                raise FileExistsError(
                    f"Refusing to traverse symlinked directory in managed layout: {path}"
                )
            if path.is_dir():
                continue
            raise FileExistsError(
                f"Refusing to overwrite non-symlink content in managed layout: {path}"
            )
        for name in file_names:
            path = directory_path / name
            if path.is_symlink():
                continue
            raise FileExistsError(
                f"Refusing to overwrite non-symlink content in managed layout: {path}"
            )


def _link_target(source: Path, destination: Path, link_mode: str) -> str:
    if link_mode == "absolute":
        return str(source.absolute())
    return os.path.relpath(source.absolute(), start=destination.parent.absolute())


def load_owned_links(manifest_path: Path, raw_root: Path) -> dict[Path, str]:
    """Load links owned by a prior manifest and their exact original targets.

    A path alone is insufficient proof of ownership: a user may have replaced
    an old generated link.  Callers must also compare the current ``readlink``
    value with the recorded target before mutating it.
    """

    if not manifest_path.exists():
        return {}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read previous layout manifest {manifest_path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise ValueError(f"Previous layout manifest has invalid structure: {manifest_path}")
    previous_mode = payload.get("link_mode")
    if previous_mode not in {"relative", "absolute"}:
        raise ValueError(f"Previous layout manifest has invalid link_mode: {previous_mode!r}")

    allowed_roots = set(KIND_DIRS.values())
    owned: dict[Path, str] = {}
    for entry in payload["entries"]:
        if not isinstance(entry, dict):
            raise ValueError(f"Previous layout manifest contains a non-object entry: {manifest_path}")
        link_value = entry.get("link")
        source_value = entry.get("source")
        if not isinstance(link_value, str) or not isinstance(source_value, str):
            raise ValueError(f"Previous manifest entry lacks link/source strings: {entry!r}")
        link_relative = Path(link_value)
        source_relative = Path(source_value)
        if (
            link_relative.is_absolute()
            or source_relative.is_absolute()
            or ".." in link_relative.parts
            or ".." in source_relative.parts
            or not link_relative.parts
            or link_relative.parts[0] not in allowed_roots
        ):
            raise ValueError(f"Unsafe path in previous layout manifest: {entry!r}")
        destination = (raw_root / link_relative).absolute()
        source = (raw_root / source_relative).absolute()
        target = _link_target(source, destination, str(previous_mode))
        prior = owned.get(destination)
        if prior is not None and prior != target:
            raise ValueError(f"Conflicting ownership entries for {destination}")
        owned[destination] = target
    return owned


def apply_layout(
    raw_root: Path,
    candidates: Sequence[Candidate],
    link_mode: str,
    previous_owned: dict[Path, str],
) -> dict[str, int]:
    roots = [raw_root / directory for directory in KIND_DIRS.values()]
    for root in roots:
        _preflight_output_root(root)

    expected: dict[Path, str] = {}
    for item in candidates:
        destination = raw_root / item.link_relative
        target = _link_target(item.source, destination, link_mode)
        if destination in expected and expected[destination] != target:
            raise ValueError(f"Destination collision: {destination}")
        expected[destination] = target

    # Resolve every ownership conflict before creating a single new link, so a
    # failed apply cannot leave a partially updated layout.
    for destination, target in expected.items():
        if destination.is_symlink():
            current_target = os.readlink(destination)
            prior_target = previous_owned.get(destination)
            if current_target == target and prior_target == current_target:
                continue
            if prior_target is not None and current_target == prior_target:
                continue
            raise FileExistsError(
                "Refusing to replace or adopt an unowned/user-modified symlink: "
                f"{destination}"
            )
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite {destination}")

    created = 0
    replaced = 0
    unchanged = 0
    for destination, target in sorted(expected.items(), key=lambda pair: str(pair[0])):
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_symlink():
            current_target = os.readlink(destination)
            prior_target = previous_owned.get(destination)
            if current_target == target and prior_target == current_target:
                unchanged += 1
                continue
            if prior_target is None or current_target != prior_target:
                raise FileExistsError(
                    "Refusing to replace an unowned or user-modified symlink: "
                    f"{destination}"
                )
            destination.unlink()
            replaced += 1
        elif destination.exists():  # Guarded by preflight, retained for races.
            raise FileExistsError(f"Refusing to overwrite {destination}")
        destination.symlink_to(target)
        created += 1

    stale_removed = 0
    stale_preserved = 0
    expected_paths = set(expected)
    for path, prior_target in sorted(previous_owned.items(), key=lambda pair: str(pair[0])):
        if path in expected_paths:
            continue
        if path.is_symlink() and os.readlink(path) == prior_target:
            path.unlink()
            stale_removed += 1
        elif path.is_symlink() or path.exists():
            # The prior generated link was changed/replaced after the manifest
            # was written.  It is no longer safe to treat it as ours.
            stale_preserved += 1
    return {
        "created": created,
        "replaced": replaced,
        "unchanged": unchanged,
        "stale_removed": stale_removed,
        "stale_preserved": stale_preserved,
    }


def discover_all(raw_root: Path, seed: str) -> tuple[list[Candidate], list[str], int]:
    candidates: list[Candidate] = []
    missing: list[str] = []
    for discover in (discover_aishell, discover_didispeech, discover_librispeech):
        records, absent = discover(raw_root, seed)
        candidates.extend(records)
        missing.extend(absent)
    for discover in (discover_dns, discover_babble, discover_demand):
        records, absent = discover(raw_root, seed)
        candidates.extend(records)
        missing.extend(absent)
    musan, musan_missing, speech_count = discover_musan(raw_root, seed)
    candidates.extend(musan)
    missing.extend(musan_missing)
    return candidates, missing, speech_count


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create leakage-safe clean_16k/noise_16k symlink pools (dry-run by default)."
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Create/update symlinks and JSON reports. Without this flag nothing is written.",
    )
    parser.add_argument(
        "--link-mode",
        choices=("relative", "absolute"),
        default="relative",
        help="Symlink target style (default: relative).",
    )
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--min-noise-rms", type=float, default=1e-5)
    parser.add_argument(
        "--max-noise-seconds",
        type=float,
        default=30.0,
        help="Reject longer noise before reading samples (default: 30 seconds).",
    )
    parser.add_argument("--min-source-sample-rate", type=int, default=16_000)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--manifest-json", type=Path)
    parser.add_argument("--audit-json", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.min_noise_rms <= 0:
        raise ValueError("--min-noise-rms must be positive")
    if args.max_noise_seconds <= 0:
        raise ValueError("--max-noise-seconds must be positive")
    if args.min_source_sample_rate <= 0:
        raise ValueError("--min-source-sample-rate must be positive")
    raw_root = args.raw_root.absolute()
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw data root does not exist: {raw_root}")

    candidates, missing, excluded_musan_speech = discover_all(raw_root, args.seed)
    candidates, duplicate_rejections = _deduplicate_sources(candidates)
    candidates, quality_rejections = quality_filter(
        candidates,
        min_noise_rms=args.min_noise_rms,
        max_noise_seconds=args.max_noise_seconds,
        min_source_sample_rate=args.min_source_sample_rate,
        workers=args.workers,
    )
    if not any(item.kind == "clean" for item in candidates):
        raise ValueError("No usable clean source audio was found")
    if not any(item.kind == "noise" for item in candidates):
        raise ValueError("No usable noise source audio was found")
    leakage = validate_no_leakage(candidates)
    manifest, audit = build_reports(
        candidates,
        [*duplicate_rejections, *quality_rejections],
        seed=args.seed,
        link_mode=args.link_mode,
        missing_sources=missing,
        excluded_musan_speech=excluded_musan_speech,
        min_noise_rms=args.min_noise_rms,
        max_noise_seconds=args.max_noise_seconds,
        min_source_sample_rate=args.min_source_sample_rate,
        leakage=leakage,
    )

    summary: dict[str, object] = {
        "mode": "apply" if args.apply else "dry-run",
        "status": audit["status"],
        "total_by_kind_split": audit["total_by_kind_split"],
        "rejected_count": audit["rejected_count"],
        "excluded_musan_speech_files": excluded_musan_speech,
        "missing_or_empty_sources": audit["missing_or_empty_sources"],
        "leakage": leakage,
    }
    if args.apply:
        manifest_path = args.manifest_json or raw_root / "gtcrn_16k_layout_manifest.json"
        audit_path = args.audit_json or raw_root / "gtcrn_16k_layout_audit.json"
        previous_owned = load_owned_links(manifest_path, raw_root)
        summary["symlinks"] = apply_layout(
            raw_root,
            candidates,
            args.link_mode,
            previous_owned,
        )
        summary["manifest_written"] = _write_json_if_changed(manifest_path, manifest)
        summary["audit_written"] = _write_json_if_changed(audit_path, audit)
        summary["manifest"] = str(manifest_path)
        summary["audit"] = str(audit_path)
    else:
        summary["note"] = "Dry run only; pass --apply to create symlinks and JSON reports."
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
