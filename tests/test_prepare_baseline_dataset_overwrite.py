import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_wav(path: Path, *, frequency: float, scale: float = 0.1) -> None:
    sample_rate = 16000
    time = np.arange(int(0.2 * sample_rate), dtype=np.float32) / sample_rate
    waveform = scale * np.sin(2 * np.pi * frequency * time).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, waveform, sample_rate)


def _source_dirs(tmp_path: Path) -> tuple[Path, Path]:
    clean_root = tmp_path / 'source' / 'clean'
    noise_root = tmp_path / 'source' / 'noise'
    _write_wav(clean_root / 'clean.wav', frequency=220.0)
    _write_wav(noise_root / 'noise.wav', frequency=47.0, scale=0.04)
    return clean_root, noise_root


def _run_prepare(
    clean_root: Path,
    noise_root: Path,
    output_root: Path,
    *,
    train_count: int,
    valid_count: int,
    overwrite: bool = False,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        'scripts/prepare_baseline_dataset.py',
        '--clean-root',
        str(clean_root),
        '--noise-root',
        str(noise_root),
        '--output-root',
        str(output_root),
        '--train-count',
        str(train_count),
        '--valid-count',
        str(valid_count),
        '--segment-seconds',
        '0.05',
        '--snr-min',
        '0',
        '--snr-max',
        '0',
        '--seed',
        '9',
    ]
    if overwrite:
        command.append('--overwrite')
    return subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True)


def test_existing_managed_outputs_are_refused_without_overwrite(tmp_path: Path) -> None:
    clean_root, noise_root = _source_dirs(tmp_path)
    output_root = tmp_path / 'prepared'
    first = _run_prepare(clean_root, noise_root, output_root, train_count=1, valid_count=1)
    assert first.returncode == 0, first.stderr
    manifest_before = (output_root / 'manifest.jsonl').read_bytes()

    repeated = _run_prepare(clean_root, noise_root, output_root, train_count=1, valid_count=1)

    assert repeated.returncode != 0
    assert 'Refusing to overwrite existing managed dataset outputs' in repeated.stderr
    assert 'Pass --overwrite' in repeated.stderr
    assert (output_root / 'manifest.jsonl').read_bytes() == manifest_before


def test_overwrite_removes_stale_managed_wav_and_known_reports(tmp_path: Path) -> None:
    clean_root, noise_root = _source_dirs(tmp_path)
    output_root = tmp_path / 'prepared'
    first = _run_prepare(clean_root, noise_root, output_root, train_count=1, valid_count=1)
    assert first.returncode == 0, first.stderr
    stale_clean = output_root / 'train' / 'clean' / 'train_99999.wav'
    stale_noisy = output_root / 'train' / 'noisy' / 'train_99999.wav'
    _write_wav(stale_clean, frequency=123.0)
    _write_wav(stale_noisy, frequency=124.0)
    (output_root / 'audit.json').write_text('{"stale": true}', encoding='utf-8')

    repeated = _run_prepare(
        clean_root,
        noise_root,
        output_root,
        train_count=1,
        valid_count=1,
        overwrite=True,
    )

    assert repeated.returncode == 0, repeated.stderr
    assert not stale_clean.exists()
    assert not stale_noisy.exists()
    assert not (output_root / 'audit.json').exists()


def test_overwrite_preserves_unknown_files(tmp_path: Path) -> None:
    clean_root, noise_root = _source_dirs(tmp_path)
    output_root = tmp_path / 'prepared'
    first = _run_prepare(clean_root, noise_root, output_root, train_count=1, valid_count=1)
    assert first.returncode == 0, first.stderr
    root_note = output_root / 'do-not-delete.txt'
    managed_dir_note = output_root / 'train' / 'clean' / 'provenance.txt'
    nested_audio = output_root / 'train' / 'clean' / 'custom' / 'reference.wav'
    root_note.write_text('root note', encoding='utf-8')
    managed_dir_note.write_text('source details', encoding='utf-8')
    _write_wav(nested_audio, frequency=333.0)

    repeated = _run_prepare(
        clean_root,
        noise_root,
        output_root,
        train_count=1,
        valid_count=1,
        overwrite=True,
    )

    assert repeated.returncode == 0, repeated.stderr
    assert root_note.read_text(encoding='utf-8') == 'root note'
    assert managed_dir_note.read_text(encoding='utf-8') == 'source details'
    assert nested_audio.exists()


def test_overwrite_count_change_leaves_no_stale_pairs(tmp_path: Path) -> None:
    clean_root, noise_root = _source_dirs(tmp_path)
    output_root = tmp_path / 'prepared'
    first = _run_prepare(clean_root, noise_root, output_root, train_count=4, valid_count=3)
    assert first.returncode == 0, first.stderr

    repeated = _run_prepare(
        clean_root,
        noise_root,
        output_root,
        train_count=1,
        valid_count=2,
        overwrite=True,
    )

    assert repeated.returncode == 0, repeated.stderr
    expected = {
        ('train', 'clean'): {'train_00000.wav'},
        ('train', 'noisy'): {'train_00000.wav'},
        ('valid', 'clean'): {'valid_00000.wav', 'valid_00001.wav'},
        ('valid', 'noisy'): {'valid_00000.wav', 'valid_00001.wav'},
    }
    for (split, stream), filenames in expected.items():
        actual = {path.name for path in (output_root / split / stream).glob('*.wav')}
        assert actual == filenames

    records = [
        json.loads(line)
        for line in (output_root / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()
    ]
    assert [(record['split'], record['item_id']) for record in records] == [
        ('train', 'train_00000'),
        ('valid', 'valid_00000'),
        ('valid', 'valid_00001'),
    ]


def test_overwrite_refuses_symlinked_output_root(tmp_path: Path) -> None:
    clean_root, noise_root = _source_dirs(tmp_path)
    real_output = tmp_path / 'real-output'
    real_output.mkdir()
    output_link = tmp_path / 'linked-output'
    output_link.symlink_to(real_output, target_is_directory=True)

    result = _run_prepare(
        clean_root,
        noise_root,
        output_link,
        train_count=1,
        valid_count=1,
        overwrite=True,
    )

    assert result.returncode != 0
    assert 'Refusing to use output root that is not a real directory' in result.stderr
    assert not any(real_output.iterdir())
