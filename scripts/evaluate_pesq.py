from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from gtcrn_framework.data import AudioPairDataset
from gtcrn_framework.data_prep import active_rms, rms
from gtcrn_framework.evaluation import (
    load_manifest_snr,
    log_spectral_distance,
    si_snr,
    summarize_snr_buckets,
    target_active_band_nmse,
    wideband_pesq,
)
from gtcrn_framework.engine import extract_model_state_dict
from gtcrn_framework.models import GTCRN
from gtcrn_framework.utils import AudioConfig, istft, load_yaml_config


def _audio_config(config: dict) -> AudioConfig:
    if 'audio' in config:
        return AudioConfig(**config['audio'])
    dataset = config['dataset']
    keys = ('sample_rate', 'n_fft', 'hop_length', 'win_length', 'center', 'pad_mode', 'window_periodic')
    return AudioConfig(**{key: dataset[key] for key in keys if key in dataset})


def _estimated_snr(noisy: torch.Tensor, clean: torch.Tensor, sample_rate: int) -> float:
    clean_np = clean.detach().cpu().numpy()
    residual_np = (noisy - clean).detach().cpu().numpy()
    return float(20.0 * np.log10(active_rms(clean_np, sample_rate) / max(rms(residual_np), 1e-12)))


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate every configured SNR bucket with 16 kHz WB-PESQ.')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=None)
    parser.add_argument('--output-json', type=Path, default=None)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--no-enforce', action='store_true', help='Write the report without a failing exit code.')
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    evaluation_cfg = dict(config.get('evaluation', {}))
    audio_cfg = _audio_config(config)
    requested_device = args.device or str(config.get('device', 'cpu'))
    if requested_device.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA is unavailable; evaluating on CPU instead.')
        requested_device = 'cpu'
    device = torch.device(requested_device)
    valid_cfg = dict(config['dataset']['valid'])
    dataset_type = str(valid_cfg.pop('type', 'paired')).lower()
    if dataset_type != 'paired':
        raise ValueError('PESQ gate requires a locked paired validation set, not dynamic mixing')
    dataset = AudioPairDataset(**valid_cfg, **audio_cfg.__dict__)

    model_cfg = dict(config.get('model', {}))
    model_cfg.setdefault('sample_rate', audio_cfg.sample_rate)
    model_cfg.setdefault('n_fft', audio_cfg.n_fft)
    model = GTCRN(**model_cfg).to(device).eval()
    checkpoint_value = args.checkpoint or evaluation_cfg.get('checkpoint') or config.get('checkpoint')
    if not checkpoint_value:
        raise ValueError('Set evaluation.checkpoint or pass --checkpoint')
    checkpoint_path = Path(checkpoint_value)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(extract_model_state_dict(checkpoint))

    manifest_path = evaluation_cfg.get('manifest')
    manifest_snr = load_manifest_snr(manifest_path) if manifest_path else {}
    if manifest_path:
        dataset_ids = {item_id for item_id, _, _ in dataset.pairs}
        manifest_ids = set(manifest_snr)
        missing = sorted(dataset_ids - manifest_ids)
        extra = sorted(manifest_ids - dataset_ids)
        if missing or extra:
            raise ValueError(
                'Locked validation manifest does not exactly match paired audio: '
                f'missing_ids={missing[:5]} (total={len(missing)}), '
                f'extra_ids={extra[:5]} (total={len(extra)})'
            )
    records: list[dict] = []
    has_high_frequency_band = audio_cfg.sample_rate / 2 > 8000.0
    with torch.inference_mode():
        for index in range(len(dataset)):
            item = dataset[index]
            noisy = item['noisy_waveform'].to(device)
            clean = item['clean_waveform'].to(device)
            prediction = model(item['noisy_spec'].unsqueeze(0).to(device))[0]
            enhanced = istft(prediction, audio_cfg, length=int(item['length']))
            measured_snr_db = _estimated_snr(noisy, clean, audio_cfg.sample_rate)
            snr_db = manifest_snr[item['id']] if manifest_path else measured_snr_db
            max_snr_error = float(evaluation_cfg.get('max_manifest_snr_error_db', 0.25))
            if manifest_path and abs(measured_snr_db - snr_db) > max_snr_error:
                raise ValueError(
                    f"{item['id']} measured SNR {measured_snr_db:.3f} dB differs from "
                    f'manifest {snr_db:.3f} dB by more than {max_snr_error:.3f} dB'
                )
            record = {
                'id': item['id'],
                'snr_db': snr_db,
                'measured_active_snr_db': measured_snr_db,
                'noisy_pesq': wideband_pesq(noisy, clean, audio_cfg.sample_rate),
                'enhanced_pesq': wideband_pesq(enhanced, clean, audio_cfg.sample_rate),
                'enhanced_si_snr': float(si_snr(enhanced.unsqueeze(0), clean.unsqueeze(0)).item()),
                'lsd_0_8k': log_spectral_distance(enhanced, clean, audio_cfg, 0.0, 8000.0),
                # A 16 kHz experiment ends exactly at 8 kHz. Keep the report
                # schema stable, but use JSON null instead of non-standard NaN
                # for the 24 kHz-only high-frequency diagnostics.
                'lsd_8_12k': (
                    log_spectral_distance(enhanced, clean, audio_cfg, 8000.0, 12000.0)
                    if has_high_frequency_band
                    else None
                ),
                'noisy_hf_nmse_db': (
                    target_active_band_nmse(noisy, clean, audio_cfg, 8000.0, 12000.0)
                    if has_high_frequency_band
                    else None
                ),
                'enhanced_hf_nmse_db': (
                    target_active_band_nmse(enhanced, clean, audio_cfg, 8000.0, 12000.0)
                    if has_high_frequency_band
                    else None
                ),
            }
            records.append(record)
            print(
                f"[{index + 1}/{len(dataset)}] {item['id']} snr={snr_db:.1f} "
                f"pesq={record['enhanced_pesq']:.3f}"
            )

    snr_bins = [float(value) for value in evaluation_cfg.get('snr_bins_db', list(range(-15, 16)))]
    summary = summarize_snr_buckets(
        records,
        snr_bins,
        tolerance_db=float(evaluation_cfg.get('snr_tolerance_db', 0.25)),
        min_samples_per_bin=int(evaluation_cfg.get('min_samples_per_bin', 1)),
        min_mean_pesq=float(evaluation_cfg.get('min_mean_pesq', 2.0)),
        min_utterance_pesq=evaluation_cfg.get('min_utterance_pesq'),
        max_mean_high_frequency_nmse_db=evaluation_cfg.get(
            'max_mean_high_frequency_nmse_db'
        ),
        min_high_frequency_nmse_improvement_db=evaluation_cfg.get(
            'min_high_frequency_nmse_improvement_db'
        ),
        max_utterance_high_frequency_nmse_db=evaluation_cfg.get(
            'max_utterance_high_frequency_nmse_db'
        ),
        min_high_frequency_samples_per_bin=evaluation_cfg.get(
            'min_high_frequency_samples_per_bin'
        ),
    )
    report = {
        'snr_definition': (
            'Manifest target label uses project active-speech RMS: 20 ms frames, '
            '10 ms hop, frames within 40 dB of peak; noise uses full-segment RMS.'
        ),
        'summary': summary,
        'records': records,
    }
    output_path = args.output_json or Path(evaluation_cfg.get('output_json', 'outputs/gtcrn_24k_pesq_report.json'))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\nSNR(dB)  count  noisy  enhanced  median  p10   HF-NMSE  pass')
    for snr, bucket in summary['buckets'].items():
        def fmt(value):
            return '  n/a' if value is None else f'{value:5.3f}'
        print(
            f"{float(snr):7.1f}  {bucket['count']:5d}  {fmt(bucket['noisy_pesq_mean'])}  "
            f"{fmt(bucket['enhanced_pesq_mean'])}  {fmt(bucket['enhanced_pesq_median'])}  "
            f"{fmt(bucket['enhanced_pesq_p10'])}  {fmt(bucket['enhanced_hf_nmse_db_mean'])}  "
            f"{bucket['passed']}"
        )
    print(f"PESQ gate passed={summary['passed']}; report={output_path}")
    if not args.no_enforce and not summary['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
