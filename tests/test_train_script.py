import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_pair(root: Path, split: str, name: str, freq: float) -> None:
    sr = 16000
    t = np.linspace(0.0, 0.2, int(sr * 0.2), endpoint=False, dtype=np.float32)
    clean = 0.1 * np.sin(2 * np.pi * freq * t).astype(np.float32)
    noisy = clean + 0.01 * np.random.randn(*clean.shape).astype(np.float32)
    clean_dir = root / split / 'clean'
    noisy_dir = root / split / 'noisy'
    clean_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)
    sf.write(clean_dir / f'{name}.wav', clean, sr)
    sf.write(noisy_dir / f'{name}.wav', noisy, sr)


def _write_train_config(tmp_path: Path, data_root: Path, distributed: dict | None = None) -> Path:
    config = {
        'seed': 42,
        'device': 'cpu',
        'dataset': {
            'train': {'noisy_dir': str(data_root / 'train' / 'noisy'), 'clean_dir': str(data_root / 'train' / 'clean')},
            'valid': {'noisy_dir': str(data_root / 'valid' / 'noisy'), 'clean_dir': str(data_root / 'valid' / 'clean')},
            'sample_rate': 16000,
            'n_fft': 512,
            'hop_length': 256,
            'win_length': 512,
        },
        'loader': {'batch_size': 1, 'num_workers': 0},
        'optimizer': {'lr': 0.001, 'weight_decay': 0.0},
        'scheduler': {'name': 'step', 'step_size': 1, 'gamma': 0.9},
        'trainer': {
            'epochs': 1,
            'grad_clip': 5.0,
            'checkpoint_dir': str(tmp_path / 'ckpt'),
            'log_dir': str(tmp_path / 'ckpt' / 'logs'),
            'resume_from': None,
        },
    }
    if distributed is not None:
        config['distributed'] = distributed
    config_path = tmp_path / 'train.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    return config_path


def test_train_script_creates_logs_and_metrics(tmp_path: Path):
    data_root = tmp_path / 'data'
    _make_pair(data_root, 'train', 'a', 220.0)
    _make_pair(data_root, 'train', 'b', 330.0)
    _make_pair(data_root, 'valid', 'c', 220.0)

    config_path = _write_train_config(tmp_path, data_root)

    result = subprocess.run(
        [sys.executable, 'scripts/train.py', '--config', str(config_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert 'epoch=1' in result.stdout
    assert (tmp_path / 'ckpt' / 'logs' / 'train.log').exists()
    assert (tmp_path / 'ckpt' / 'logs' / 'metrics.jsonl').exists()
    assert (tmp_path / 'ckpt' / 'last.ckpt').exists()
    full_checkpoint = __import__('torch').load(tmp_path / 'ckpt' / 'last.ckpt', map_location='cpu')
    assert full_checkpoint['global_step'] > 0
    assert full_checkpoint['optimizer_states']
    assert full_checkpoint['lr_schedulers']


def test_train_script_runs_with_single_process_torchrun(tmp_path: Path):
    data_root = tmp_path / 'data'
    _make_pair(data_root, 'train', 'a', 220.0)
    _make_pair(data_root, 'train', 'b', 330.0)
    _make_pair(data_root, 'valid', 'c', 220.0)

    config_path = _write_train_config(
        tmp_path,
        data_root,
        distributed={'enabled': True, 'backend': 'gloo', 'init_method': 'env://'},
    )

    result = subprocess.run(
        [
            sys.executable,
            '-m',
            'torch.distributed.run',
            '--standalone',
            '--nproc_per_node=1',
            'scripts/train.py',
            '--config',
            str(config_path),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert 'epoch=1' in result.stdout
    assert (tmp_path / 'ckpt' / 'last.pt').exists()
    assert (tmp_path / 'ckpt' / 'last.ckpt').exists()
    assert (tmp_path / 'ckpt' / 'logs' / 'metrics.jsonl').exists()
