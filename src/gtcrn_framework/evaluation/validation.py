from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_manifest_snr(path: str | Path, split: str = 'valid') -> dict[str, float]:
    values: dict[str, float] = {}
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            item = json.loads(line)
            if item.get('split') == split:
                item_id = str(item['item_id'])
                if item_id in values:
                    raise ValueError(f'Duplicate {split} item_id in manifest: {item_id}')
                values[item_id] = float(item['snr_db'])
    return values


def summarize_snr_buckets(
    records: list[dict[str, Any]],
    snr_bins_db: list[float],
    *,
    tolerance_db: float,
    min_samples_per_bin: int,
    min_mean_pesq: float,
    min_utterance_pesq: float | None = None,
    max_mean_high_frequency_nmse_db: float | None = None,
    min_high_frequency_nmse_improvement_db: float | None = None,
    max_utterance_high_frequency_nmse_db: float | None = None,
    min_high_frequency_samples_per_bin: int | None = None,
) -> dict[str, Any]:
    if min_high_frequency_samples_per_bin is not None and min_high_frequency_samples_per_bin <= 0:
        raise ValueError('min_high_frequency_samples_per_bin must be positive')
    buckets: dict[str, dict[str, Any]] = {}
    all_passed = True
    for snr_bin in snr_bins_db:
        selected = [record for record in records if abs(float(record['snr_db']) - snr_bin) <= tolerance_db]
        enhanced = np.asarray([record['enhanced_pesq'] for record in selected], dtype=np.float64)
        noisy = np.asarray([record['noisy_pesq'] for record in selected], dtype=np.float64)
        noisy_hf = np.asarray(
            [record.get('noisy_hf_nmse_db', np.nan) for record in selected],
            dtype=np.float64,
        )
        enhanced_hf = np.asarray(
            [record.get('enhanced_hf_nmse_db', np.nan) for record in selected],
            dtype=np.float64,
        )
        enough_samples = len(selected) >= min_samples_per_bin
        mean_pesq = float(enhanced.mean()) if selected else None
        per_utterance_passed = (
            True
            if min_utterance_pesq is None
            else bool(selected) and bool(np.all(enhanced > min_utterance_pesq))
        )
        hf_gate_enabled = (
            max_mean_high_frequency_nmse_db is not None
            or min_high_frequency_nmse_improvement_db is not None
            or max_utterance_high_frequency_nmse_db is not None
        )
        eligible_hf = np.isfinite(noisy_hf) & np.isfinite(enhanced_hf)
        eligible_hf_count = int(eligible_hf.sum())
        required_hf_count = (
            int(min_high_frequency_samples_per_bin)
            if min_high_frequency_samples_per_bin is not None
            else len(selected)
        )
        enough_hf_samples = eligible_hf_count >= required_hf_count
        noisy_hf_values = noisy_hf[eligible_hf]
        enhanced_hf_values = enhanced_hf[eligible_hf]
        noisy_hf_mean = float(noisy_hf_values.mean()) if eligible_hf_count else None
        enhanced_hf_mean = float(enhanced_hf_values.mean()) if eligible_hf_count else None
        enhanced_hf_max = float(enhanced_hf_values.max()) if eligible_hf_count else None
        hf_absolute_passed = (
            True
            if max_mean_high_frequency_nmse_db is None
            else bool(
                enhanced_hf_mean is not None
                and enhanced_hf_mean < max_mean_high_frequency_nmse_db
            )
        )
        hf_improvement_passed = (
            True
            if min_high_frequency_nmse_improvement_db is None
            else bool(
                enhanced_hf_mean is not None
                and noisy_hf_mean is not None
                and noisy_hf_mean - enhanced_hf_mean
                > min_high_frequency_nmse_improvement_db
            )
        )
        hf_per_utterance_passed = (
            True
            if max_utterance_high_frequency_nmse_db is None
            else bool(
                enhanced_hf_max is not None
                and enhanced_hf_max < max_utterance_high_frequency_nmse_db
            )
        )
        high_frequency_passed = bool(
            not hf_gate_enabled
            or (
                enough_hf_samples
                and hf_absolute_passed
                and hf_improvement_passed
                and hf_per_utterance_passed
            )
        )
        passed = bool(
            enough_samples
            and mean_pesq is not None
            and mean_pesq > min_mean_pesq
            and per_utterance_passed
            and high_frequency_passed
        )
        all_passed = all_passed and passed
        buckets[f'{snr_bin:g}'] = {
            'count': len(selected),
            'noisy_pesq_mean': float(noisy.mean()) if selected else None,
            'enhanced_pesq_mean': mean_pesq,
            'enhanced_pesq_median': float(np.median(enhanced)) if selected else None,
            'enhanced_pesq_p10': float(np.percentile(enhanced, 10)) if selected else None,
            'noisy_hf_nmse_db_mean': noisy_hf_mean,
            'enhanced_hf_nmse_db_mean': enhanced_hf_mean,
            'enhanced_hf_nmse_db_max': enhanced_hf_max,
            'high_frequency_eligible_count': eligible_hf_count,
            'high_frequency_passed': high_frequency_passed,
            'passed': passed,
        }
    return {
        'passed': all_passed,
        'criteria': {
            'snr_bins_db': snr_bins_db,
            'tolerance_db': tolerance_db,
            'min_samples_per_bin': min_samples_per_bin,
            'min_mean_pesq_strictly_greater_than': min_mean_pesq,
            'min_utterance_pesq_strictly_greater_than': min_utterance_pesq,
            'max_mean_high_frequency_nmse_db_strictly_less_than': max_mean_high_frequency_nmse_db,
            'min_high_frequency_nmse_improvement_db_strictly_greater_than': min_high_frequency_nmse_improvement_db,
            'max_utterance_high_frequency_nmse_db_strictly_less_than': max_utterance_high_frequency_nmse_db,
            'min_high_frequency_samples_per_bin': min_high_frequency_samples_per_bin,
        },
        'buckets': buckets,
    }
