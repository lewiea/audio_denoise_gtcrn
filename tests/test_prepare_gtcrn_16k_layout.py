from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "prepare_gtcrn_16k_layout.py"


def _write_audio(
    path: Path,
    *,
    seconds: float = 0.04,
    sample_rate: int = 16_000,
    amplitude: float = 0.1,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(round(seconds * sample_rate))
    time = np.arange(frames, dtype=np.float32) / sample_rate
    waveform = amplitude * np.sin(2 * np.pi * 220.0 * time)
    sf.write(str(path), waveform.astype(np.float32), sample_rate)


def _fixture(raw: Path) -> None:
    _write_audio(raw / "aishell1" / "wav_extracted" / "S0001" / "train" / "S0001" / "a.wav")
    _write_audio(raw / "aishell1" / "wav_extracted" / "S0002" / "dev" / "S0002" / "b.wav")
    _write_audio(raw / "aishell1" / "wav_extracted" / "S0003" / "test" / "S0003" / "c.wav")
    _write_audio(raw / "didispeech" / "extracted" / "TRAIN" / "SPEAKER1" / "SESSION0" / "d.WAV")
    _write_audio(raw / "didispeech" / "extracted" / "TEST" / "SPEAKER2" / "SESSION0" / "e.WAV")
    for speaker in range(40):
        _write_audio(
            raw
            / "librispeech"
            / "LibriSpeech"
            / "train-clean-100"
            / str(speaker)
            / "100"
            / f"{speaker}-100-0000.flac"
        )

    dns = raw / "dns_noise_fullband" / "datasets_fullband" / "noise_fullband"
    for index in range(40):
        _write_audio(dns / f"dns_{index:03d}.wav")
    _write_audio(dns / "silent.wav", amplitude=0.0)
    _write_audio(dns / "too_long.wav", seconds=0.20)

    _write_audio(raw / "musan" / "musan" / "noise" / "free-sound" / "noise.wav")
    _write_audio(raw / "musan" / "musan" / "music" / "fma" / "music.wav")
    _write_audio(raw / "musan" / "musan" / "speech" / "librivox" / "speech.wav")
    _write_audio(raw / "babble_synth" / "babble.wav")
    for scene in ("DKITCHEN", "DLIVING", "NPARK", "OHALLWAY", "PCAFETER"):
        _write_audio(raw / "demand" / scene / "ch01.wav")


def _run(raw: Path, *extra: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--raw-root",
            str(raw),
            "--workers",
            "2",
            "--max-noise-seconds",
            "0.1",
            *extra,
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=check,
    )


def test_layout_is_dry_by_default_then_applies_idempotently_without_leakage(tmp_path: Path):
    raw = tmp_path / "raw"
    _fixture(raw)
    protected_source = raw / "aishell1" / "wav_extracted" / "S0001" / "train" / "S0001" / "a.wav"
    source_digest = hashlib.sha256(protected_source.read_bytes()).hexdigest()

    dry_run = _run(raw)
    dry_summary = json.loads(dry_run.stdout)
    assert dry_summary["mode"] == "dry-run"
    assert not (raw / "clean_16k").exists()
    assert not (raw / "noise_16k").exists()
    assert not (raw / "gtcrn_16k_layout_manifest.json").exists()

    first = _run(raw, "--apply")
    first_summary = json.loads(first.stdout)
    manifest_path = raw / "gtcrn_16k_layout_manifest.json"
    audit_path = raw / "gtcrn_16k_layout_audit.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    entries = manifest["entries"]

    assert first_summary["symlinks"]["created"] == len(entries)
    assert audit["leakage"]["status"] == "ok"
    assert audit["excluded_musan_speech_files"] == 1
    assert audit["rejection_reason_counts"]["low_rms"] == 1
    assert audit["rejection_reason_counts"]["noise_too_long"] == 1
    assert hashlib.sha256(protected_source.read_bytes()).hexdigest() == source_digest

    # Official corpus partitions stay intact.
    split_by_source = {entry["source"]: entry["split"] for entry in entries}
    assert split_by_source[
        "aishell1/wav_extracted/S0001/train/S0001/a.wav"
    ] == "train"
    assert split_by_source["aishell1/wav_extracted/S0002/dev/S0002/b.wav"] == "valid"
    assert split_by_source["aishell1/wav_extracted/S0003/test/S0003/c.wav"] == "test"
    assert split_by_source[
        "didispeech/extracted/TRAIN/SPEAKER1/SESSION0/d.WAV"
    ] == "train"
    assert split_by_source[
        "didispeech/extracted/TEST/SPEAKER2/SESSION0/e.WAV"
    ] == "test"

    # MUSAN speech is never routed as additive noise; synthetic babble is separate.
    assert not any("musan/musan/speech" in entry["source"] for entry in entries)
    assert any(entry["dataset"] == "babble" for entry in entries)
    assert not any(entry["source"].endswith("silent.wav") for entry in entries)
    assert not any(entry["source"].endswith("too_long.wav") for entry in entries)

    # Speaker/scene groups and canonical source paths occur in exactly one split.
    groups: dict[tuple[str, str, str], set[str]] = {}
    sources: dict[str, set[str]] = {}
    for entry in entries:
        groups.setdefault(
            (entry["kind"], entry["dataset"], entry["group_id"]), set()
        ).add(entry["split"])
        sources.setdefault(entry["source"], set()).add(entry["split"])
        link = raw / entry["link"]
        assert link.is_symlink()
        assert link.suffix == ".wav"
        assert not os.path.isabs(os.readlink(link))
        assert link.resolve() == (raw / entry["source"]).resolve()
    assert all(len(splits) == 1 for splits in groups.values())
    assert all(len(splits) == 1 for splits in sources.values())

    # DEMAND is scene-disjoint and the small-set allocator keeps all splits represented.
    demand_splits = {
        entry["split"] for entry in entries if entry["dataset"] == "demand"
    }
    assert demand_splits == {"train", "valid", "test"}

    # An unrelated user-created symlink under a managed root is not ours and
    # must survive every subsequent apply.
    user_link = raw / "noise_16k" / "train" / "user_extra.wav"
    user_link.symlink_to(os.path.relpath(protected_source, user_link.parent))
    second = _run(raw, "--apply")
    second_summary = json.loads(second.stdout)
    assert second_summary["symlinks"]["created"] == 0
    assert second_summary["symlinks"]["replaced"] == 0
    assert second_summary["symlinks"]["unchanged"] == len(entries)
    assert second_summary["manifest_written"] is False
    assert second_summary["audit_written"] is False
    assert manifest_path.read_bytes() == manifest_bytes
    assert user_link.is_symlink()

    # A disappeared source makes its prior generated link owned-and-stale, so
    # it is pruned.  If a user changes another prior link's target, ownership
    # proof no longer matches and that link is preserved instead.
    dns_entries = [entry for entry in entries if entry["dataset"] == "dns"]
    owned_stale, user_modified = dns_entries[:2]
    owned_stale_link = raw / owned_stale["link"]
    user_modified_link = raw / user_modified["link"]
    (raw / owned_stale["source"]).unlink()
    (raw / user_modified["source"]).unlink()
    user_modified_link.unlink()
    user_modified_link.symlink_to(
        os.path.relpath(protected_source, user_modified_link.parent)
    )

    third = _run(raw, "--apply")
    third_summary = json.loads(third.stdout)
    assert third_summary["symlinks"]["stale_removed"] == 1
    assert third_summary["symlinks"]["stale_preserved"] == 1
    assert not owned_stale_link.exists()
    assert not owned_stale_link.is_symlink()
    assert user_link.is_symlink()
    assert user_link.resolve() == protected_source.resolve()
    assert user_modified_link.is_symlink()
    assert user_modified_link.resolve() == protected_source.resolve()


def test_apply_refuses_to_overwrite_regular_files_in_managed_layout(tmp_path: Path):
    raw = tmp_path / "raw"
    _fixture(raw)
    conflict = raw / "clean_16k" / "train" / "manual.wav"
    conflict.parent.mkdir(parents=True)
    conflict.write_text("user data", encoding="utf-8")

    result = _run(raw, "--apply", check=False)

    assert result.returncode == 2
    assert "Refusing to overwrite non-symlink content" in result.stderr
    assert conflict.read_text(encoding="utf-8") == "user data"


def test_apply_does_not_adopt_an_unowned_symlink_at_an_expected_path(tmp_path: Path):
    raw = tmp_path / "raw"
    _fixture(raw)
    source_relative = "aishell1/wav_extracted/S0001/train/S0001/a.wav"
    source = raw / source_relative
    digest = hashlib.sha256(source_relative.encode("utf-8")).hexdigest()[:10]
    collision = (
        raw
        / "clean_16k"
        / "train"
        / "aishell1"
        / "wav_extracted"
        / "S0001"
        / "train"
        / "S0001"
        / f"a__{digest}.wav"
    )
    collision.parent.mkdir(parents=True)
    target = os.path.relpath(source, collision.parent)
    collision.symlink_to(target)

    result = _run(raw, "--apply", check=False)

    assert result.returncode == 2
    assert "unowned/user-modified symlink" in result.stderr
    assert collision.is_symlink()
    assert os.readlink(collision) == target
    assert not (raw / "gtcrn_16k_layout_manifest.json").exists()
    assert len(list((raw / "clean_16k").rglob("*.wav"))) == 1
