import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_wav(path: Path, seconds: float, sample_rate: int, freq: float = 220.0, scale: float = 0.1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, seconds, int(sample_rate * seconds), endpoint=False, dtype=np.float32)
    waveform = scale * np.sin(2 * np.pi * freq * t).astype(np.float32)
    sf.write(path, waveform, sample_rate)


def test_download_sources_script_bootstraps_dataset_tree(tmp_path: Path):
    target_root = tmp_path / 'data'

    result = subprocess.run(
        ['bash', 'scripts/download_sources.sh', str(target_root)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert (target_root / 'raw' / 'librispeech').is_dir()
    assert (target_root / 'raw' / 'musan').is_dir()
    assert (target_root / 'raw' / 'demand').is_dir()
    assert (target_root / 'prepared' / 'baseline_v1').is_dir()
    sources_file = target_root / 'SOURCES.md'
    assert sources_file.exists()
    assert 'LibriSpeech' in sources_file.read_text(encoding='utf-8')
    assert 'Bootstrapped dataset source layout' in result.stdout


def test_prepare_baseline_dataset_script_creates_paired_train_and_valid_audio(tmp_path: Path):
    clean_root = tmp_path / 'clean'
    noise_root = tmp_path / 'noise'
    output_root = tmp_path / 'prepared'

    _write_wav(clean_root / 'speaker1' / 'utt_001.wav', seconds=0.8, sample_rate=16000, freq=220.0)
    _write_wav(clean_root / 'speaker1' / 'utt_002.wav', seconds=0.8, sample_rate=16000, freq=330.0)
    _write_wav(clean_root / 'speaker2' / 'utt_003.wav', seconds=0.8, sample_rate=16000, freq=440.0)
    _write_wav(noise_root / 'noise_a.wav', seconds=1.2, sample_rate=16000, freq=30.0, scale=0.05)
    _write_wav(noise_root / 'noise_b.wav', seconds=1.2, sample_rate=16000, freq=60.0, scale=0.05)

    result = subprocess.run(
        [
            sys.executable,
            'scripts/prepare_baseline_dataset.py',
            '--clean-root',
            str(clean_root),
            '--noise-root',
            str(noise_root),
            '--output-root',
            str(output_root),
            '--train-count',
            '2',
            '--valid-count',
            '1',
            '--segment-seconds',
            '0.5',
            '--snr-min',
            '0',
            '--snr-max',
            '0',
            '--seed',
            '7',
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert (output_root / 'train' / 'clean').is_dir()
    assert (output_root / 'train' / 'noisy').is_dir()
    assert (output_root / 'valid' / 'clean').is_dir()
    assert (output_root / 'valid' / 'noisy').is_dir()
    assert len(list((output_root / 'train' / 'clean').glob('*.wav'))) == 2
    assert len(list((output_root / 'train' / 'noisy').glob('*.wav'))) == 2
    assert len(list((output_root / 'valid' / 'clean').glob('*.wav'))) == 1
    assert len(list((output_root / 'valid' / 'noisy').glob('*.wav'))) == 1
    manifest_path = output_root / 'manifest.jsonl'
    assert manifest_path.exists()
    manifest_text = manifest_path.read_text(encoding='utf-8')
    assert 'train' in manifest_text
    assert 'valid' in manifest_text
    assert 'Prepared baseline dataset' in result.stdout


def test_dataset_audit_script_reports_pairing_and_duration_issues(tmp_path: Path):
    dataset_root = tmp_path / 'prepared'

    _write_wav(dataset_root / 'train' / 'clean' / 'ok.wav', seconds=0.5, sample_rate=16000)
    _write_wav(dataset_root / 'train' / 'noisy' / 'ok.wav', seconds=0.5, sample_rate=16000)
    _write_wav(dataset_root / 'train' / 'clean' / 'clean_only.wav', seconds=0.5, sample_rate=16000)
    _write_wav(dataset_root / 'valid' / 'clean' / 'tiny.wav', seconds=0.01, sample_rate=16000)
    _write_wav(dataset_root / 'valid' / 'noisy' / 'tiny.wav', seconds=0.01, sample_rate=16000)

    output_json = tmp_path / 'audit.json'
    result = subprocess.run(
        [
            sys.executable,
            'scripts/dataset_audit.py',
            '--root',
            str(dataset_root),
            '--output-json',
            str(output_json),
            '--min-duration',
            '0.05',
            '--max-duration',
            '1.0',
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    report = json.loads(output_json.read_text(encoding='utf-8'))
    assert report['splits']['train']['paired_count'] == 1
    assert report['splits']['train']['clean_only'] == ['clean_only']
    assert report['splits']['valid']['too_short'] == ['tiny']
    assert report['summary']['status'] == 'warning'
    assert 'warning' in result.stdout.lower()


def test_train_config_defaults_to_baseline_v1_dataset_paths():
    import yaml

    config_path = PROJECT_ROOT / 'configs' / 'train_gtcrn.yaml'
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))

    assert config['dataset']['train']['noisy_dir'] == 'data/prepared/baseline_v1/train/noisy'
    assert config['dataset']['train']['clean_dir'] == 'data/prepared/baseline_v1/train/clean'
    assert config['dataset']['valid']['noisy_dir'] == 'data/prepared/baseline_v1/valid/noisy'
    assert config['dataset']['valid']['clean_dir'] == 'data/prepared/baseline_v1/valid/clean'


def test_make_baseline_v1_script_runs_end_to_end_and_writes_audit(tmp_path: Path):
    data_root = tmp_path / 'data'
    librispeech_root = data_root / 'raw' / 'librispeech'
    musan_root = data_root / 'raw' / 'musan'
    demand_root = data_root / 'raw' / 'demand'

    _write_wav(librispeech_root / 'speaker1' / 'utt_001.wav', seconds=0.8, sample_rate=16000, freq=220.0)
    _write_wav(librispeech_root / 'speaker1' / 'utt_002.wav', seconds=0.8, sample_rate=16000, freq=330.0)
    _write_wav(musan_root / 'noise_a.wav', seconds=1.2, sample_rate=16000, freq=30.0, scale=0.05)
    _write_wav(demand_root / 'noise_b.wav', seconds=1.2, sample_rate=16000, freq=60.0, scale=0.05)

    result = subprocess.run(
        [
            'bash',
            'scripts/make_baseline_v1.sh',
            str(data_root),
            '--train-count',
            '1',
            '--valid-count',
            '1',
            '--segment-seconds',
            '0.5',
            '--snr-min',
            '0',
            '--snr-max',
            '0',
            '--seed',
            '7',
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**__import__('os').environ, 'PYTHON_BIN': sys.executable},
    )

    output_root = data_root / 'prepared' / 'baseline_v1'
    audit_path = output_root / 'audit.json'
    report = json.loads(audit_path.read_text(encoding='utf-8'))

    assert (output_root / 'train' / 'clean' / 'train_00000.wav').exists()
    assert (output_root / 'valid' / 'noisy' / 'valid_00000.wav').exists()
    assert (output_root / 'manifest.jsonl').exists()
    assert audit_path.exists()
    assert report['summary']['status'] == 'ok'
    assert 'Next step: python scripts/train.py --config configs/train_gtcrn.yaml' in result.stdout


def test_make_baseline_v1_script_prints_help():
    result = subprocess.run(
        ['bash', 'scripts/make_baseline_v1.sh', '--help'],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**__import__('os').environ, 'PYTHON_BIN': sys.executable},
    )

    assert 'Usage:' in result.stdout
    assert '--train-count' in result.stdout


def test_tutorial_mentions_baseline_v1_and_cn_workflows():
    tutorial = (PROJECT_ROOT / 'TUTORIAL.md').read_text(encoding='utf-8')

    assert 'bash scripts/make_baseline_v1.sh data' in tutorial
    assert 'scripts/make_baseline_cn_v1.sh' in tutorial
    assert 'AISHELL-1' in tutorial


def test_make_baseline_cn_v1_script_runs_end_to_end_and_writes_audit(tmp_path: Path):
    data_root = tmp_path / 'data'
    aishell_root = data_root / 'raw' / 'aishell1'
    musan_root = data_root / 'raw' / 'musan'
    demand_root = data_root / 'raw' / 'demand'

    _write_wav(aishell_root / 'speaker1' / 'utt_001.wav', seconds=0.8, sample_rate=16000, freq=220.0)
    _write_wav(aishell_root / 'speaker1' / 'utt_002.wav', seconds=0.8, sample_rate=16000, freq=330.0)
    _write_wav(musan_root / 'noise_a.wav', seconds=1.2, sample_rate=16000, freq=30.0, scale=0.05)
    _write_wav(demand_root / 'noise_b.wav', seconds=1.2, sample_rate=16000, freq=60.0, scale=0.05)

    result = subprocess.run(
        [
            'bash',
            'scripts/make_baseline_cn_v1.sh',
            str(data_root),
            '--train-count',
            '1',
            '--valid-count',
            '1',
            '--segment-seconds',
            '0.5',
            '--snr-min',
            '0',
            '--snr-max',
            '0',
            '--seed',
            '7',
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**__import__('os').environ, 'PYTHON_BIN': sys.executable},
    )

    output_root = data_root / 'prepared' / 'baseline_cn_v1'
    audit_path = output_root / 'audit.json'
    report = json.loads(audit_path.read_text(encoding='utf-8'))

    assert (output_root / 'train' / 'clean' / 'train_00000.wav').exists()
    assert (output_root / 'valid' / 'noisy' / 'valid_00000.wav').exists()
    assert (output_root / 'manifest.jsonl').exists()
    assert audit_path.exists()
    assert report['summary']['status'] == 'ok'
    assert 'baseline_cn_v1' in result.stdout


def test_make_baseline_cn_v1_script_prints_help():
    result = subprocess.run(
        ['bash', 'scripts/make_baseline_cn_v1.sh', '--help'],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**__import__('os').environ, 'PYTHON_BIN': sys.executable},
    )

    assert 'Usage:' in result.stdout
    assert 'AISHELL-1' in result.stdout


def test_cn_train_config_points_to_baseline_cn_v1_dataset_paths():
    import yaml

    config_path = PROJECT_ROOT / 'configs' / 'train_gtcrn_cn.yaml'
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))

    assert config['dataset']['train']['noisy_dir'] == 'data/prepared/baseline_cn_v1/train/noisy'
    assert config['dataset']['train']['clean_dir'] == 'data/prepared/baseline_cn_v1/train/clean'
    assert config['dataset']['valid']['noisy_dir'] == 'data/prepared/baseline_cn_v1/valid/noisy'
    assert config['dataset']['valid']['clean_dir'] == 'data/prepared/baseline_cn_v1/valid/clean'
    assert config['trainer']['checkpoint_dir'] == 'checkpoints/gtcrn_baseline_cn'
    assert config['trainer']['log_dir'] == 'checkpoints/gtcrn_baseline_cn/logs'


def test_cn_infer_and_stream_configs_point_to_cn_examples():
    import yaml

    infer_config = yaml.safe_load((PROJECT_ROOT / 'configs' / 'infer_gtcrn_cn.yaml').read_text(encoding='utf-8'))
    stream_config = yaml.safe_load((PROJECT_ROOT / 'configs' / 'stream_infer_gtcrn_cn.yaml').read_text(encoding='utf-8'))

    assert infer_config['checkpoint'] == 'checkpoints/gtcrn_baseline_cn/best.pt'
    assert infer_config['input_wav'] == 'data/prepared/baseline_cn_v1/valid/noisy/valid_00000.wav'
    assert infer_config['output_wav'] == 'outputs/valid_00000_cn_enh.wav'

    assert stream_config['checkpoint'] == 'checkpoints/gtcrn_baseline_cn/best.pt'
    assert stream_config['input_wav'] == 'data/prepared/baseline_cn_v1/valid/noisy/valid_00000.wav'
    assert stream_config['output_wav'] == 'outputs/valid_00000_cn_stream_enh.wav'


def test_make_sample_dataset_cn_script_runs_and_writes_audit(tmp_path: Path):
    data_root = tmp_path / 'data'

    result = subprocess.run(
        [
            'bash',
            'scripts/make_sample_dataset_cn.sh',
            str(data_root),
            '--train-count',
            '3',
            '--valid-count',
            '1',
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**__import__('os').environ, 'PYTHON_BIN': sys.executable},
    )

    sample_root = data_root / 'sample_cn'
    audit_path = sample_root / 'audit.json'
    report = json.loads(audit_path.read_text(encoding='utf-8'))

    assert (sample_root / 'train' / 'clean').is_dir()
    assert (sample_root / 'train' / 'noisy').is_dir()
    assert len(list((sample_root / 'train' / 'clean').glob('*.wav'))) == 3
    assert len(list((sample_root / 'valid' / 'clean').glob('*.wav'))) == 1
    assert audit_path.exists()
    assert report['summary']['status'] == 'ok'
    assert 'train_gtcrn_cn.yaml' in result.stdout


def test_make_sample_dataset_cn_script_prints_help():
    result = subprocess.run(
        ['bash', 'scripts/make_sample_dataset_cn.sh', '--help'],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**__import__('os').environ, 'PYTHON_BIN': sys.executable},
    )

    assert 'Usage:' in result.stdout
    assert 'sample_cn' in result.stdout


def test_cn_train_config_uses_realistic_baseline_defaults():
    import yaml

    config = yaml.safe_load((PROJECT_ROOT / 'configs' / 'train_gtcrn_cn.yaml').read_text(encoding='utf-8'))

    assert config['loader']['batch_size'] == 8
    assert config['trainer']['epochs'] == 20


def test_cn_sample_infer_and_stream_configs_point_to_sample_cn_examples():
    import yaml

    infer_config = yaml.safe_load((PROJECT_ROOT / 'configs' / 'infer_gtcrn_cn_sample.yaml').read_text(encoding='utf-8'))
    stream_config = yaml.safe_load((PROJECT_ROOT / 'configs' / 'stream_infer_gtcrn_cn_sample.yaml').read_text(encoding='utf-8'))

    assert infer_config['checkpoint'] == 'checkpoints/gtcrn_baseline_cn/best.pt'
    assert infer_config['input_wav'] == 'data/sample_cn/valid/noisy/sample_000.wav'
    assert infer_config['output_wav'] == 'outputs/sample_000_cn_enh.wav'

    assert stream_config['checkpoint'] == 'checkpoints/gtcrn_baseline_cn/best.pt'
    assert stream_config['input_wav'] == 'data/sample_cn/valid/noisy/sample_000.wav'
    assert stream_config['output_wav'] == 'outputs/sample_000_cn_stream_enh.wav'


def test_train_script_smoke_runs_with_cn_config_template(tmp_path: Path):
    import yaml

    sample_root = tmp_path / 'sample_cn'
    subprocess.run(
        [
            sys.executable,
            'scripts/make_sample_dataset.py',
            '--root',
            str(sample_root),
            '--train-count',
            '4',
            '--valid-count',
            '1',
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    config = yaml.safe_load((PROJECT_ROOT / 'configs' / 'train_gtcrn_cn.yaml').read_text(encoding='utf-8'))
    config['dataset']['train']['noisy_dir'] = str(sample_root / 'train' / 'noisy')
    config['dataset']['train']['clean_dir'] = str(sample_root / 'train' / 'clean')
    config['dataset']['valid']['noisy_dir'] = str(sample_root / 'valid' / 'noisy')
    config['dataset']['valid']['clean_dir'] = str(sample_root / 'valid' / 'clean')
    config['loader']['batch_size'] = 2
    config['trainer']['epochs'] = 1
    config['trainer']['checkpoint_dir'] = str(tmp_path / 'ckpt_cn')
    config['trainer']['log_dir'] = str(tmp_path / 'ckpt_cn' / 'logs')
    config_path = tmp_path / 'train_gtcrn_cn_smoke.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')

    result = subprocess.run(
        [sys.executable, 'scripts/train.py', '--config', str(config_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert 'epoch=1' in result.stdout
    assert (tmp_path / 'ckpt_cn' / 'logs' / 'train.log').exists()
    assert (tmp_path / 'ckpt_cn' / 'logs' / 'metrics.jsonl').exists()
