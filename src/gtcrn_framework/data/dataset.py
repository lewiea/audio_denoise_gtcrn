from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from gtcrn_framework.data_prep import (
    active_rms,
    choose_segment,
    convolve_aligned_rir,
    load_mono_audio,
    mix_speech_target_and_noise,
    prepare_room_impulse_response,
    rms,
    scan_audio_files,
    validate_minimum_sample_rate,
)
from gtcrn_framework.utils.audio import AudioConfig, load_audio, stft


class AudioPairDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        noisy_dir: str | Path,
        clean_dir: str | Path,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 256,
        win_length: int = 512,
        center: bool = True,
        pad_mode: str = 'reflect',
        window_periodic: bool = True,
    ) -> None:
        self.noisy_dir = Path(noisy_dir)
        self.clean_dir = Path(clean_dir)
        self.audio_config = AudioConfig(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            center=center,
            pad_mode=pad_mode,
            window_periodic=window_periodic,
        )
        self.pairs = self._scan_pairs()
        if not self.pairs:
            raise ValueError(f"No paired wav files found under {self.noisy_dir} and {self.clean_dir}")

    def _scan_pairs(self) -> list[tuple[str, Path, Path]]:
        noisy_files = {path.stem: path for path in sorted(self.noisy_dir.glob('*.wav'))}
        clean_files = {path.stem: path for path in sorted(self.clean_dir.glob('*.wav'))}
        shared_ids = sorted(set(noisy_files) & set(clean_files))
        return [(item_id, noisy_files[item_id], clean_files[item_id]) for item_id in shared_ids]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item_id, noisy_path, clean_path = self.pairs[index]
        noisy_waveform = load_audio(noisy_path, self.audio_config.sample_rate)
        clean_waveform = load_audio(clean_path, self.audio_config.sample_rate)
        length = min(noisy_waveform.shape[0], clean_waveform.shape[0])
        noisy_waveform = noisy_waveform[:length]
        clean_waveform = clean_waveform[:length]
        noisy_spec = stft(noisy_waveform, self.audio_config)
        clean_spec = stft(clean_waveform, self.audio_config)
        return {
            'id': item_id,
            'noisy_waveform': noisy_waveform,
            'clean_waveform': clean_waveform,
            'noisy_spec': noisy_spec,
            'clean_spec': clean_spec,
            'length': length,
        }


class DynamicMixDataset(Dataset[dict[str, Any]]):
    """On-the-fly fixed-length speech/noise mixing for broad low-SNR coverage."""

    def __init__(
        self,
        clean_dirs: list[str | Path],
        noise_dirs: list[str | Path],
        examples_per_epoch: int,
        segment_seconds: float = 4.0,
        sample_rate: int = 24000,
        n_fft: int = 512,
        hop_length: int = 120,
        win_length: int = 480,
        center: bool = True,
        pad_mode: str = 'reflect',
        window_periodic: bool = False,
        snr_min: float = -15.0,
        snr_max: float = 15.0,
        snr_distribution: list[dict[str, Any]] | None = None,
        clean_level_dbfs_min: float = -30.0,
        clean_level_dbfs_max: float = -18.0,
        min_clean_active_rms: float = 1e-4,
        max_clean_gain_db: float = 40.0,
        resample: bool = True,
        rir_dirs: list[str | Path] | None = None,
        rir_probability: float = 0.0,
        rir_max_seconds: float = 1.0,
        rir_direct_path_threshold_db: float = -20.0,
        min_source_sample_rate: int | None = None,
        min_noise_rms: float = 1e-5,
        max_noise_attempts: int = 8,
        seed: int = 42,
    ) -> None:
        if examples_per_epoch <= 0:
            raise ValueError('examples_per_epoch must be positive')
        if segment_seconds <= 0:
            raise ValueError('segment_seconds must be positive')
        if snr_min > snr_max:
            raise ValueError('snr_min must be <= snr_max')
        if clean_level_dbfs_min > clean_level_dbfs_max:
            raise ValueError('clean_level_dbfs_min must be <= clean_level_dbfs_max')
        if min_clean_active_rms <= 0 or max_clean_gain_db < 0:
            raise ValueError('min_clean_active_rms must be positive and max_clean_gain_db non-negative')
        if not 0 <= rir_probability <= 1:
            raise ValueError('rir_probability must be in [0, 1]')
        if rir_max_seconds <= 0 or rir_direct_path_threshold_db >= 0:
            raise ValueError('rir_max_seconds must be positive and RIR threshold must be negative')
        if min_source_sample_rate is not None and min_source_sample_rate <= 0:
            raise ValueError('min_source_sample_rate must be positive')
        if min_noise_rms <= 0 or max_noise_attempts <= 0:
            raise ValueError('min_noise_rms and max_noise_attempts must be positive')

        self.clean_files = [path for root in clean_dirs for path in scan_audio_files(root)]
        self.noise_files = [path for root in noise_dirs for path in scan_audio_files(root)]
        self.rir_files = [path for root in (rir_dirs or []) for path in scan_audio_files(root)]
        if not self.clean_files:
            raise ValueError(f'No clean wav files found under {clean_dirs}')
        if not self.noise_files:
            raise ValueError(f'No noise wav files found under {noise_dirs}')
        if rir_probability > 0 and not self.rir_files:
            raise ValueError(f'RIR augmentation is enabled but no RIR wav files were found under {rir_dirs}')
        if min_source_sample_rate is not None:
            validate_minimum_sample_rate(
                (*self.clean_files, *self.noise_files, *self.rir_files),
                min_source_sample_rate,
            )

        self.examples_per_epoch = examples_per_epoch
        self.target_samples = int(round(sample_rate * segment_seconds))
        self.audio_config = AudioConfig(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            center=center,
            pad_mode=pad_mode,
            window_periodic=window_periodic,
        )
        self.snr_min = snr_min
        self.snr_max = snr_max
        self.clean_level_dbfs_min = clean_level_dbfs_min
        self.clean_level_dbfs_max = clean_level_dbfs_max
        self.min_clean_active_rms = min_clean_active_rms
        self.max_clean_gain = 10 ** (max_clean_gain_db / 20.0)
        self.resample = resample
        self.rir_probability = rir_probability
        self.rir_max_seconds = rir_max_seconds
        self.rir_direct_path_threshold_db = rir_direct_path_threshold_db
        self.min_source_sample_rate = min_source_sample_rate
        self.min_noise_rms = min_noise_rms
        self.max_noise_attempts = max_noise_attempts
        self.seed = seed
        self.snr_distribution = self._validate_distribution(snr_distribution)

    @staticmethod
    def _validate_distribution(distribution: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not distribution:
            return None
        normalized: list[dict[str, Any]] = []
        probability_sum = 0.0
        for entry in distribution:
            item = dict(entry)
            probability = float(item.get('probability', 0.0))
            condition = str(item.get('condition', 'mix')).lower()
            if probability <= 0:
                raise ValueError('Every snr_distribution probability must be positive')
            if condition not in {'mix', 'clean'}:
                raise ValueError(f'Unsupported dynamic mixing condition: {condition}')
            if condition == 'mix':
                minimum = float(item['min_db'])
                maximum = float(item.get('max_db', minimum))
                if minimum > maximum:
                    raise ValueError('snr_distribution min_db must be <= max_db')
                item['min_db'] = minimum
                item['max_db'] = maximum
            item['condition'] = condition
            item['probability'] = probability
            probability_sum += probability
            normalized.append(item)
        for item in normalized:
            item['probability'] /= probability_sum
        return normalized

    def __len__(self) -> int:
        return self.examples_per_epoch

    def _rng(self, index: int) -> np.random.Generator:
        # torch's worker-local RNG is seeded by DataLoader/Lightning. Drawing a
        # nonce makes crops and mixtures change between epochs while preserving
        # reproducibility under the same global seed.
        nonce = int(torch.randint(0, 2**31 - 1, (1,)).item())
        return np.random.default_rng(nonce ^ self.seed ^ index)

    def _clean_segment(
        self,
        waveform: np.ndarray,
        rng: np.random.Generator,
        *,
        segment_samples: int | None = None,
        score_offset: int = 0,
    ) -> np.ndarray:
        segment_samples = segment_samples or self.target_samples
        if waveform.size == 0:
            raise ValueError('Clean waveform is empty')
        if waveform.size < segment_samples:
            padded = np.zeros(segment_samples, dtype=np.float32)
            start = int(rng.integers(0, segment_samples - waveform.size + 1))
            padded[start : start + waveform.size] = waveform
            return padded
        candidates = [choose_segment(waveform, segment_samples, rng) for _ in range(4)]
        return max(
            candidates,
            key=lambda item: active_rms(
                item[score_offset : score_offset + self.target_samples],
                self.audio_config.sample_rate,
            ),
        )

    def _sample_condition(self, rng: np.random.Generator) -> tuple[str, float]:
        if not self.snr_distribution:
            return 'mix', float(rng.uniform(self.snr_min, self.snr_max))
        draw = float(rng.random())
        cumulative = 0.0
        selected = self.snr_distribution[-1]
        for entry in self.snr_distribution:
            cumulative += float(entry['probability'])
            if draw <= cumulative:
                selected = entry
                break
        if selected['condition'] == 'clean':
            return 'clean', float('inf')
        minimum = float(selected['min_db'])
        maximum = float(selected['max_db'])
        snr_db = minimum if minimum == maximum else float(rng.uniform(minimum, maximum))
        return 'mix', snr_db

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = self._rng(index)
        rir_applied = bool(self.rir_files and rng.random() < self.rir_probability)
        rir_path: Path | None = None
        rir = np.ones(1, dtype=np.float32)
        if rir_applied:
            rir_path = self.rir_files[int(rng.integers(0, len(self.rir_files)))]
            rir = prepare_room_impulse_response(
                load_mono_audio(
                    rir_path,
                    self.audio_config.sample_rate,
                    resample=self.resample,
                ),
                self.audio_config.sample_rate,
                max_seconds=self.rir_max_seconds,
                direct_path_threshold_db=self.rir_direct_path_threshold_db,
            )
        history_samples = rir.size - 1
        source_segment_samples = self.target_samples + history_samples
        clean_path = self.clean_files[0]
        clean_source = np.empty(0, dtype=np.float32)
        clean_target = np.empty(0, dtype=np.float32)
        speech_input = np.empty(0, dtype=np.float32)
        clean_active_rms = 0.0
        for _ in range(8):
            clean_path = self.clean_files[int(rng.integers(0, len(self.clean_files)))]
            clean_source = load_mono_audio(
                clean_path,
                self.audio_config.sample_rate,
                resample=self.resample,
            )
            clean_source = self._clean_segment(
                clean_source,
                rng,
                segment_samples=source_segment_samples,
                score_offset=history_samples,
            )
            clean_target, speech_input = convolve_aligned_rir(
                clean_source,
                rir,
                self.target_samples,
            )
            clean_active_rms = active_rms(clean_target, self.audio_config.sample_rate)
            if clean_active_rms >= self.min_clean_active_rms:
                break
        else:
            raise ValueError(
                f'Unable to find an active clean segment after 8 attempts; last source={clean_path}'
            )
        noise_path = self.noise_files[0]
        noise = np.empty(0, dtype=np.float32)
        for _ in range(self.max_noise_attempts):
            noise_path = self.noise_files[int(rng.integers(0, len(self.noise_files)))]
            noise = load_mono_audio(
                noise_path,
                self.audio_config.sample_rate,
                resample=self.resample,
            )
            noise = choose_segment(noise, self.target_samples, rng)
            if rms(noise) >= self.min_noise_rms:
                break
        else:
            raise ValueError(
                f'Unable to find an active noise segment after {self.max_noise_attempts} '
                f'attempts; last source={noise_path}'
            )

        desired_dbfs = float(rng.uniform(self.clean_level_dbfs_min, self.clean_level_dbfs_max))
        desired_rms = 10 ** (desired_dbfs / 20.0)
        clean_gain = min(desired_rms / clean_active_rms, self.max_clean_gain)
        clean_target = clean_target * clean_gain
        if rir_applied:
            speech_rms = active_rms(speech_input, self.audio_config.sample_rate)
            speech_input = speech_input * (clean_active_rms / max(speech_rms, 1e-12))
        speech_input = speech_input * clean_gain
        requested_condition, snr_db = self._sample_condition(rng)
        if requested_condition == 'clean':
            peak = max(
                float(np.max(np.abs(clean_target), initial=0.0)),
                float(np.max(np.abs(speech_input), initial=0.0)),
            )
            gain = min(1.0, 0.999 / max(peak, 1e-12))
            clean_target = (clean_target * gain).astype(np.float32)
            speech_input = (speech_input * gain).astype(np.float32)
            noisy = speech_input.copy()
            additive_noise = np.zeros_like(noisy)
            condition = 'reverb' if rir_applied else 'clean'
        else:
            clean_target, noisy, additive_noise, speech_input = mix_speech_target_and_noise(
                speech_input,
                clean_target,
                noise,
                snr_db,
                sample_rate=self.audio_config.sample_rate,
            )
            condition = 'reverb_mix' if rir_applied else 'mix'

        clean_waveform = torch.from_numpy(np.ascontiguousarray(clean_target))
        noisy_waveform = torch.from_numpy(np.ascontiguousarray(noisy))
        noise_waveform = torch.from_numpy(np.ascontiguousarray(additive_noise))
        speech_input_waveform = torch.from_numpy(np.ascontiguousarray(speech_input))
        return {
            'id': f'dynamic_{index:08d}',
            'condition': condition,
            'snr_db': snr_db,
            'rir_applied': rir_applied,
            'rir_id': str(rir_path) if rir_path is not None else None,
            'noisy_waveform': noisy_waveform,
            'clean_waveform': clean_waveform,
            'noise_waveform': noise_waveform,
            'speech_input_waveform': speech_input_waveform,
            'noisy_spec': stft(noisy_waveform, self.audio_config),
            'clean_spec': stft(clean_waveform, self.audio_config),
            'noise_spec': stft(noise_waveform, self.audio_config),
            'speech_input_spec': stft(speech_input_waveform, self.audio_config),
            'length': self.target_samples,
        }


def collate_audio_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [item['id'] for item in batch]
    lengths = torch.tensor([item['length'] for item in batch], dtype=torch.long)
    noisy_waveforms = torch.nn.utils.rnn.pad_sequence([item['noisy_waveform'] for item in batch], batch_first=True)
    clean_waveforms = torch.nn.utils.rnn.pad_sequence([item['clean_waveform'] for item in batch], batch_first=True)
    noisy_specs = torch.stack([item['noisy_spec'] for item in batch], dim=0)
    clean_specs = torch.stack([item['clean_spec'] for item in batch], dim=0)
    output = {
        'id': ids,
        'lengths': lengths,
        'noisy_waveform': noisy_waveforms,
        'clean_waveform': clean_waveforms,
        'noisy_spec': noisy_specs,
        'clean_spec': clean_specs,
    }
    if all('snr_db' in item for item in batch):
        output['snr_db'] = torch.tensor([item['snr_db'] for item in batch], dtype=torch.float32)
    if all('condition' in item for item in batch):
        output['condition'] = [item['condition'] for item in batch]
    for waveform_key in ('noise_waveform', 'speech_input_waveform'):
        if all(waveform_key in item for item in batch):
            output[waveform_key] = torch.stack([item[waveform_key] for item in batch], dim=0)
    for spectrum_key in ('noise_spec', 'speech_input_spec'):
        if all(spectrum_key in item for item in batch):
            output[spectrum_key] = torch.stack([item[spectrum_key] for item in batch], dim=0)
    if all('rir_applied' in item for item in batch):
        output['rir_applied'] = torch.tensor([item['rir_applied'] for item in batch], dtype=torch.bool)
    if all('rir_id' in item for item in batch):
        output['rir_id'] = [item['rir_id'] for item in batch]
    return output
