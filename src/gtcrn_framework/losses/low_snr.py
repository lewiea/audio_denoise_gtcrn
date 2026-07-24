from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from gtcrn_framework.utils.audio import AudioConfig, istft


DEFAULT_WEIGHTS = {
    'compressed_spectral': 0.34,
    'multi_resolution_stft': 0.13,
    'waveform': 0.13,
    'si_sdr': 0.09,
    'spectral_valley': 0.10,
    'harmonic_peak': 0.07,
    'high_frequency_spectral': 0.08,
    'phase': 0.06,
}


def _mean_except_batch(value: torch.Tensor) -> torch.Tensor:
    return value.reshape(value.shape[0], -1).mean(dim=-1)


def _charbonnier(value: torch.Tensor, delta: float) -> torch.Tensor:
    return torch.sqrt(value.square() + delta**2) - delta


def _quadratic_with_linear_tail(value: torch.Tensor, transition: float = 3.0) -> torch.Tensor:
    """Squared penalty near zero without killing gradients on extreme errors."""

    return torch.where(
        value <= transition,
        value.square(),
        2.0 * transition * value - transition**2,
    )


class LowSNRCompositeLoss(nn.Module):
    """Low-SNR objective with explicit speech-preservation and residual-noise terms.

    The base term follows the official GTCRN power-compressed complex/magnitude
    objective. Waveform, multi-resolution STFT and target-derived peak/valley
    terms make gain errors, over-suppression and inter-harmonic residuals visible
    to the optimizer. PESQ is intentionally kept out of the differentiable loss.
    """

    def __init__(
        self,
        audio_config: AudioConfig | Mapping[str, Any] | None = None,
        weights: Mapping[str, float] | None = None,
        compression: float = 0.3,
        complex_ratio: float = 0.3,
        charbonnier_delta: float = 1e-3,
        spectral_epsilon: float = 1e-3,
        rms_floor: float = 1e-4,
        low_snr_boost: float = 0.5,
        low_snr_center_db: float = -10.0,
        low_snr_temperature_db: float = 3.0,
        mrstft_resolutions: Sequence[Sequence[int]] | None = None,
        harmonic_resolution: Sequence[int] = (1024, 960, 240),
        harmonic_warmup_steps: int = 10_000,
        harmonic_ramp_steps: int = 10_000,
        valley_ratio: float = 0.35,
        peak_ratio: float = 0.55,
        peak_pool_bins: int = 17,
        harmonic_floor_ratio: float = 0.02,
        harmonic_margin_db: float = 1.0,
        harmonic_min_hz: float = 80.0,
        harmonic_max_hz: float = 10_000.0,
        high_frequency_min_hz: float = 8_000.0,
        phase_epsilon: float = 1e-3,
        phase_floor_db: float = -35.0,
        phase_warmup_steps: int = 5_000,
        phase_ramp_steps: int = 10_000,
    ) -> None:
        super().__init__()
        if audio_config is None:
            audio_config = AudioConfig()
        elif isinstance(audio_config, Mapping):
            audio_config = AudioConfig(**audio_config)
        self.audio_config = audio_config

        merged_weights = dict(DEFAULT_WEIGHTS)
        if weights:
            unknown = set(weights) - set(merged_weights)
            if unknown:
                raise ValueError(f'Unknown low-SNR loss weights: {sorted(unknown)}')
            merged_weights.update({key: float(value) for key, value in weights.items()})
        if any(value < 0 for value in merged_weights.values()):
            raise ValueError('Loss weights must be non-negative')
        if not all(math.isfinite(value) for value in merged_weights.values()):
            raise ValueError('Loss weights must be finite')
        self.weights = merged_weights

        if not 0 < compression <= 1:
            raise ValueError('compression must be in (0, 1]')
        if not 0 <= complex_ratio <= 1:
            raise ValueError('complex_ratio must be in [0, 1]')
        if peak_pool_bins < 3 or peak_pool_bins % 2 == 0:
            raise ValueError('peak_pool_bins must be an odd integer >= 3')
        if charbonnier_delta <= 0 or spectral_epsilon <= 0 or rms_floor <= 0 or phase_epsilon <= 0:
            raise ValueError(
                'charbonnier_delta, spectral_epsilon, rms_floor and phase_epsilon must be positive'
            )
        if low_snr_temperature_db <= 0:
            raise ValueError('low_snr_temperature_db must be positive')
        if low_snr_boost < 0 or not math.isfinite(low_snr_boost):
            raise ValueError('low_snr_boost must be finite and non-negative')
        if not 0 < valley_ratio < peak_ratio <= 1:
            raise ValueError('Expected 0 < valley_ratio < peak_ratio <= 1')
        if harmonic_floor_ratio <= 0:
            raise ValueError('harmonic_floor_ratio must be positive')
        if harmonic_min_hz < 0 or harmonic_min_hz >= harmonic_max_hz:
            raise ValueError('Expected 0 <= harmonic_min_hz < harmonic_max_hz')
        if not 0 < high_frequency_min_hz <= audio_config.sample_rate / 2:
            raise ValueError('high_frequency_min_hz must be in (0, Nyquist]')
        if phase_floor_db >= 0:
            raise ValueError('phase_floor_db must be negative')
        if phase_warmup_steps < 0 or phase_ramp_steps < 0:
            raise ValueError('phase warmup/ramp steps must be non-negative')

        self.compression = compression
        self.complex_ratio = complex_ratio
        self.charbonnier_delta = charbonnier_delta
        self.spectral_epsilon = spectral_epsilon
        self.rms_floor = rms_floor
        self.low_snr_boost = low_snr_boost
        self.low_snr_center_db = low_snr_center_db
        self.low_snr_temperature_db = low_snr_temperature_db
        self.mrstft_resolutions = tuple(
            tuple(int(value) for value in resolution)
            for resolution in (
                mrstft_resolutions
                or (
                    (256, 240, 60),
                    (512, 480, 120),
                    (1024, 960, 240),
                )
            )
        )
        self.harmonic_resolution = tuple(int(value) for value in harmonic_resolution)
        self.harmonic_warmup_steps = harmonic_warmup_steps
        self.harmonic_ramp_steps = harmonic_ramp_steps
        self.valley_ratio = valley_ratio
        self.peak_ratio = peak_ratio
        self.peak_pool_bins = peak_pool_bins
        self.harmonic_floor_ratio = harmonic_floor_ratio
        self.harmonic_margin_log = harmonic_margin_db * math.log(10.0) / 20.0
        self.harmonic_min_hz = harmonic_min_hz
        self.harmonic_max_hz = min(harmonic_max_hz, audio_config.sample_rate / 2)
        self.high_frequency_min_hz = high_frequency_min_hz
        self.phase_epsilon = phase_epsilon
        self.phase_floor_ratio = 10 ** (phase_floor_db / 20.0)
        self.phase_warmup_steps = phase_warmup_steps
        self.phase_ramp_steps = phase_ramp_steps

        for resolution in (*self.mrstft_resolutions, self.harmonic_resolution):
            if len(resolution) != 3:
                raise ValueError('STFT resolutions must be [n_fft, win_length, hop_length]')
            n_fft, win_length, hop_length = resolution
            if not 0 < hop_length <= win_length <= n_fft:
                raise ValueError(f'Invalid STFT resolution: {resolution}')

    @staticmethod
    def _autocast_disabled(device: torch.device):
        if device.type in {'cpu', 'cuda'}:
            return torch.autocast(device_type=device.type, enabled=False)
        return contextlib.nullcontext()

    def _sample_mask(self, waveform: torch.Tensor, lengths: torch.Tensor | None) -> torch.Tensor:
        if lengths is None:
            return torch.ones_like(waveform)
        positions = torch.arange(waveform.shape[-1], device=waveform.device)
        return (positions.unsqueeze(0) < lengths.to(waveform.device).unsqueeze(1)).to(waveform.dtype)

    def _clean_scale(self, clean_waveform: torch.Tensor, sample_mask: torch.Tensor) -> torch.Tensor:
        sample_count = sample_mask.sum(dim=-1).clamp_min(1.0)
        rms = torch.sqrt((clean_waveform.square() * sample_mask).sum(dim=-1) / sample_count + 1e-12)
        return rms.clamp_min(self.rms_floor).detach()

    def _low_snr_weights(
        self,
        noisy_stft: torch.Tensor | None,
        clean_stft: torch.Tensor,
        explicit_snr_db: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = clean_stft.shape[0]
        if explicit_snr_db is not None:
            snr_db = explicit_snr_db.to(device=clean_stft.device, dtype=clean_stft.dtype)
            if snr_db.shape != (batch_size,):
                raise ValueError(f'Expected snr_db shape {(batch_size,)}, got {snr_db.shape}')
        elif noisy_stft is None:
            ones = clean_stft.new_ones(batch_size)
            return ones, clean_stft.new_full((batch_size,), float('nan'))
        else:
            clean_energy = clean_stft.square().sum(dim=(1, 2, 3))
            noise_energy = (noisy_stft - clean_stft).square().sum(dim=(1, 2, 3))
            snr_db = 10.0 * torch.log10((clean_energy + 1e-8) / (noise_energy + 1e-8))
        emphasis = torch.sigmoid(
            (self.low_snr_center_db - snr_db.detach())
            / max(self.low_snr_temperature_db, 1e-3)
        )
        weights = 1.0 + self.low_snr_boost * emphasis
        return weights, snr_db.detach()

    def _compressed_spectral_loss(
        self,
        pred_stft: torch.Tensor,
        clean_stft: torch.Tensor,
        clean_scale: torch.Tensor,
    ) -> torch.Tensor:
        scale = clean_scale[:, None, None, None]
        pred = pred_stft / scale
        clean = clean_stft / scale
        pred_mag = torch.sqrt(pred.square().sum(dim=-1) + self.spectral_epsilon**2)
        clean_mag = torch.sqrt(clean.square().sum(dim=-1) + self.spectral_epsilon**2)
        pred_compressed = pred * pred_mag.pow(self.compression - 1.0).unsqueeze(-1)
        clean_compressed = clean * clean_mag.pow(self.compression - 1.0).unsqueeze(-1)
        complex_loss = _mean_except_batch(
            _charbonnier(pred_compressed - clean_compressed, self.charbonnier_delta)
        )
        magnitude_loss = _mean_except_batch(
            _charbonnier(
                pred_mag.pow(self.compression) - clean_mag.pow(self.compression),
                self.charbonnier_delta,
            )
        )
        return self.complex_ratio * complex_loss + (1.0 - self.complex_ratio) * magnitude_loss

    def _high_frequency_spectral_loss(
        self,
        pred_stft: torch.Tensor,
        clean_stft: torch.Tensor,
        clean_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Reweight output reconstruction above the 16 kHz-equivalent band."""

        if self.high_frequency_min_hz >= self.audio_config.sample_rate / 2:
            return pred_stft.new_zeros(pred_stft.shape[0])
        split_bin = int(
            math.ceil(
                self.high_frequency_min_hz
                * self.audio_config.n_fft
                / self.audio_config.sample_rate
                - 1e-12
            )
        )
        split_bin = min(max(split_bin, 0), pred_stft.shape[1])
        if split_bin >= pred_stft.shape[1]:
            return pred_stft.new_zeros(pred_stft.shape[0])
        # The full-band clean RMS is intentionally retained. Normalizing by
        # high-band energy would explode on narrow-band or weak-fricative data.
        return self._compressed_spectral_loss(
            pred_stft[:, split_bin:],
            clean_stft[:, split_bin:],
            clean_scale,
        )

    def _smooth_unit_complex(self, value: torch.Tensor) -> torch.Tensor:
        magnitude = torch.sqrt(value.square().sum(dim=-1, keepdim=True) + self.phase_epsilon**2)
        return value / magnitude

    @staticmethod
    def _phase_increment(unit: torch.Tensor, dim: int) -> torch.Tensor:
        leading = unit.narrow(dim, 1, unit.shape[dim] - 1)
        trailing = unit.narrow(dim, 0, unit.shape[dim] - 1)
        real = leading[..., 0] * trailing[..., 0] + leading[..., 1] * trailing[..., 1]
        imag = leading[..., 1] * trailing[..., 0] - leading[..., 0] * trailing[..., 1]
        return torch.stack([real, imag], dim=-1)

    @staticmethod
    def _weighted_phase_distance(
        pred_unit: torch.Tensor,
        clean_unit: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        distance = 0.5 * (pred_unit - clean_unit).square().sum(dim=-1)
        return (distance * weight).sum(dim=(1, 2)) / weight.sum(dim=(1, 2)).clamp_min(1.0)

    def _phase_band_losses(
        self,
        pred_stft: torch.Tensor,
        clean_stft: torch.Tensor,
        start_bin: int,
        end_bin: int,
        lengths: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if end_bin - start_bin < 2:
            return None
        pred = pred_stft[:, start_bin:end_bin]
        clean = clean_stft[:, start_bin:end_bin]
        pred_unit = self._smooth_unit_complex(pred)
        clean_unit = self._smooth_unit_complex(clean)

        # Activity uses the true target magnitude, not the phasor epsilon;
        # otherwise an all-zero frame would appear fully active.
        clean_magnitude = torch.sqrt(clean.square().sum(dim=-1)).detach()
        frame_peak = clean_magnitude.amax(dim=1, keepdim=True)
        utterance_peak = frame_peak.amax(dim=2, keepdim=True)
        relative = clean_magnitude / frame_peak.clamp_min(self.phase_epsilon)
        transition = max(self.phase_floor_ratio * 0.25, 1e-5)
        target_mask = torch.sigmoid((relative - self.phase_floor_ratio) / transition)
        absolute_transition = max(self.phase_epsilon * 0.25, 1e-8)
        target_mask = target_mask * torch.sigmoid(
            (clean_magnitude - self.phase_epsilon) / absolute_transition
        )
        target_mask = target_mask * (
            (frame_peak > utterance_peak * 1e-4)
            & (frame_peak > self.phase_epsilon)
        ).to(target_mask.dtype)
        position_dtype = lengths.dtype if lengths is not None else torch.long
        positions = torch.arange(
            clean.shape[2],
            device=clean.device,
            dtype=position_dtype,
        ) * self.audio_config.hop_length
        if lengths is None:
            resolved_lengths = positions.new_full(
                (clean.shape[0],),
                max((clean.shape[2] - 1) * self.audio_config.hop_length, 0),
            )
        else:
            resolved_lengths = lengths.to(clean.device)
        if self.audio_config.center:
            half_window = self.audio_config.win_length // 2
            valid_frames = (
                (positions[None, :] >= half_window)
                & (positions[None, :] <= resolved_lengths[:, None] - half_window)
            )
        else:  # AudioConfig currently rejects this, retained for local clarity.
            valid_frames = positions[None, :] + self.audio_config.win_length <= resolved_lengths[:, None]
        target_mask = target_mask * valid_frames[:, None, :].to(target_mask.dtype)
        target_mask = target_mask.detach()

        absolute = self._weighted_phase_distance(pred_unit, clean_unit, target_mask)
        pred_group = self._phase_increment(pred_unit, dim=1)
        clean_group = self._phase_increment(clean_unit, dim=1)
        group_mask = torch.sqrt(target_mask[:, 1:] * target_mask[:, :-1])
        group_delay = self._weighted_phase_distance(pred_group, clean_group, group_mask)
        pred_time = self._phase_increment(pred_unit, dim=2)
        clean_time = self._phase_increment(clean_unit, dim=2)
        time_mask = torch.sqrt(target_mask[:, :, 1:] * target_mask[:, :, :-1])
        time_difference = self._weighted_phase_distance(pred_time, clean_time, time_mask)
        return absolute, group_delay, time_difference

    def _phase_loss(
        self,
        pred_stft: torch.Tensor,
        clean_stft: torch.Tensor,
        clean_scale: torch.Tensor,
        lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        """Wrap-safe absolute, group-delay and inter-frame phase objective."""

        pred = pred_stft / clean_scale[:, None, None, None]
        clean = clean_stft / clean_scale[:, None, None, None]
        frequency_bins = pred.shape[1]
        # DC and Nyquist have constrained real phases, so omit both.
        interior_end = max(1, frequency_bins - 1)
        split_bin = int(
            math.ceil(
                self.high_frequency_min_hz
                * self.audio_config.n_fft
                / self.audio_config.sample_rate
                - 1e-12
            )
        )
        split_bin = min(max(split_bin, 1), interior_end)
        band_results = []
        low_result = self._phase_band_losses(pred, clean, 1, split_bin, lengths)
        if low_result is not None:
            band_results.append(low_result)
        if self.high_frequency_min_hz < self.audio_config.sample_rate / 2:
            high_result = self._phase_band_losses(pred, clean, split_bin, interior_end, lengths)
            if high_result is not None:
                band_results.append(high_result)
        if not band_results:
            return pred.new_zeros(pred.shape[0])
        absolute = torch.stack([item[0] for item in band_results]).mean(dim=0)
        group_delay = torch.stack([item[1] for item in band_results]).mean(dim=0)
        time_difference = torch.stack([item[2] for item in band_results]).mean(dim=0)
        return 0.50 * absolute + 0.25 * group_delay + 0.25 * time_difference

    def _waveform_losses(
        self,
        pred_waveform: torch.Tensor,
        clean_waveform: torch.Tensor,
        sample_mask: torch.Tensor,
        clean_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = clean_scale[:, None]
        pred = pred_waveform / scale
        clean = clean_waveform / scale
        sample_count = sample_mask.sum(dim=-1).clamp_min(1.0)
        waveform_loss = (
            _charbonnier(pred - clean, self.charbonnier_delta) * sample_mask
        ).sum(dim=-1) / sample_count

        pred_mean = (pred * sample_mask).sum(dim=-1, keepdim=True) / sample_count[:, None]
        clean_mean = (clean * sample_mask).sum(dim=-1, keepdim=True) / sample_count[:, None]
        pred_zm = (pred - pred_mean) * sample_mask
        clean_zm = (clean - clean_mean) * sample_mask
        target_energy = clean_zm.square().sum(dim=-1, keepdim=True)
        projection_scale = (pred_zm * clean_zm).sum(dim=-1, keepdim=True) / (target_energy + 1e-8)
        projection = projection_scale * clean_zm
        error = pred_zm - projection
        projection_energy = projection.square().sum(dim=-1)
        error_energy = error.square().sum(dim=-1)
        si_sdr_loss = torch.log1p((error_energy + 1e-8) / (projection_energy + 1e-8))
        # SI-SDR is undefined on silent targets. Other terms and the explicit
        # noise-only auxiliary objective handle those examples.
        si_sdr_loss = torch.where(target_energy.squeeze(-1) > 1e-6, si_sdr_loss, torch.zeros_like(si_sdr_loss))
        return waveform_loss, si_sdr_loss

    def _stft_magnitude(
        self,
        waveform: torch.Tensor,
        resolution: tuple[int, int, int],
    ) -> torch.Tensor:
        n_fft, win_length, hop_length = resolution
        window = torch.hann_window(
            win_length,
            periodic=self.audio_config.window_periodic,
            device=waveform.device,
            dtype=waveform.dtype,
        ).sqrt()
        spec = torch.stft(
            waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=True,
            pad_mode='reflect' if waveform.shape[-1] > n_fft // 2 else 'constant',
            return_complex=True,
        )
        return spec.abs()

    def _multi_resolution_stft_loss(
        self,
        pred_waveform: torch.Tensor,
        clean_waveform: torch.Tensor,
        clean_scale: torch.Tensor,
    ) -> torch.Tensor:
        pred = pred_waveform / clean_scale[:, None]
        clean = clean_waveform / clean_scale[:, None]
        losses: list[torch.Tensor] = []
        for resolution in self.mrstft_resolutions:
            pred_mag = self._stft_magnitude(pred, resolution)
            clean_mag = self._stft_magnitude(clean, resolution)
            difference = pred_mag - clean_mag
            clean_norm = torch.linalg.vector_norm(clean_mag.reshape(clean_mag.shape[0], -1), dim=-1)
            spectral_convergence = torch.linalg.vector_norm(
                difference.reshape(difference.shape[0], -1), dim=-1
            ) / clean_norm.clamp_min(1.0)
            log_magnitude = _mean_except_batch(
                _charbonnier(torch.log1p(pred_mag) - torch.log1p(clean_mag), self.charbonnier_delta)
            )
            losses.append(0.5 * spectral_convergence + 0.5 * log_magnitude)
        return torch.stack(losses, dim=0).mean(dim=0)

    def _harmonic_losses(
        self,
        pred_waveform: torch.Tensor,
        clean_waveform: torch.Tensor,
        clean_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred = pred_waveform / clean_scale[:, None]
        clean = clean_waveform / clean_scale[:, None]
        pred_mag = self._stft_magnitude(pred, self.harmonic_resolution).transpose(1, 2)
        clean_mag = self._stft_magnitude(clean, self.harmonic_resolution).transpose(1, 2)
        batch_size, frames, bins = clean_mag.shape

        envelope = F.max_pool1d(
            clean_mag.detach().reshape(batch_size * frames, 1, bins),
            kernel_size=self.peak_pool_bins,
            stride=1,
            padding=self.peak_pool_bins // 2,
        ).reshape(batch_size, frames, bins)
        ratio = clean_mag.detach() / (envelope + 1e-8)

        frequencies = torch.linspace(
            0.0,
            self.audio_config.sample_rate / 2,
            bins,
            device=clean_mag.device,
            dtype=clean_mag.dtype,
        )
        band = ((frequencies >= self.harmonic_min_hz) & (frequencies <= self.harmonic_max_hz)).to(clean_mag.dtype)
        low_frequency_view = (frequencies < self.high_frequency_min_hz).to(clean_mag.dtype)[None, None, :]
        high_frequency_view = 1.0 - low_frequency_view
        low_peak = (envelope * low_frequency_view).amax(dim=-1, keepdim=True)
        high_peak = (envelope * high_frequency_view).amax(dim=-1, keepdim=True)
        # A separate 8--12 kHz reference prevents weak fricatives/harmonics
        # from being masked by a much stronger low-frequency fundamental.
        local_band_peak = low_peak * low_frequency_view + high_peak * high_frequency_view
        energetic = (
            (envelope > local_band_peak * 0.01)
            & (local_band_peak > 1e-8)
        ).to(clean_mag.dtype)

        band_view = band[None, None, :]
        harmonicity_band = ((frequencies >= self.harmonic_min_hz) & (frequencies <= min(4000.0, self.harmonic_max_hz))).to(clean_mag.dtype)
        harmonicity_view = harmonicity_band[None, None, :]
        harmonicity_count = harmonicity_band.sum().clamp_min(1.0)
        arithmetic_mean = (clean_mag.detach() * harmonicity_view).sum(dim=-1) / harmonicity_count
        geometric_mean = torch.exp(
            (torch.log(clean_mag.detach() + 1e-5) * harmonicity_view).sum(dim=-1) / harmonicity_count
        )
        flatness = geometric_mean / (arithmetic_mean + 1e-5)
        harmonic_frame = torch.sigmoid((0.35 - flatness) / 0.08)[:, :, None]
        frame_power = (clean_mag.detach().square() * harmonicity_view).sum(dim=-1) / harmonicity_count
        frame_peak = frame_power.amax(dim=1, keepdim=True).clamp_min(1e-10)
        frame_vad = (frame_power > frame_peak * 1e-4).to(clean_mag.dtype)[:, :, None]

        valley_mask = (
            torch.sigmoid((self.valley_ratio - ratio) / 0.05)
            * harmonic_frame
            * frame_vad
            * energetic
            * band_view
        )
        peak_mask = (
            torch.sigmoid((ratio - self.peak_ratio) / 0.08)
            * harmonic_frame
            * frame_vad
            * energetic
            * band_view
        )
        local_floor = self.harmonic_floor_ratio * envelope + 1e-5
        excess = torch.relu(
            torch.log(pred_mag + local_floor) - torch.log(clean_mag + local_floor)
            - self.harmonic_margin_log
        )
        missing = torch.relu(
            torch.log(clean_mag + local_floor) - torch.log(pred_mag + local_floor)
            - self.harmonic_margin_log
        )

        valley_penalty = _quadratic_with_linear_tail(excess)
        peak_penalty = _quadratic_with_linear_tail(missing)
        valley_loss = (valley_mask * valley_penalty).sum(dim=(1, 2)) / valley_mask.sum(dim=(1, 2)).clamp_min(1.0)
        peak_loss = (peak_mask * peak_penalty).sum(dim=(1, 2)) / peak_mask.sum(dim=(1, 2)).clamp_min(1.0)
        return valley_loss, peak_loss

    def _harmonic_ramp(self, global_step: int | torch.Tensor | None) -> float:
        if torch.is_tensor(global_step):
            step = int(global_step.detach().item())
        else:
            step = int(global_step or 0)
        if step < self.harmonic_warmup_steps:
            return 0.0
        if self.harmonic_ramp_steps <= 0:
            return 1.0
        return min(1.0, (step - self.harmonic_warmup_steps + 1) / self.harmonic_ramp_steps)

    def _phase_ramp(self, global_step: int | torch.Tensor | None) -> float:
        if torch.is_tensor(global_step):
            step = int(global_step.detach().item())
        else:
            step = int(global_step or 0)
        if step < self.phase_warmup_steps:
            return 0.0
        if self.phase_ramp_steps <= 0:
            return 1.0
        return min(1.0, (step - self.phase_warmup_steps + 1) / self.phase_ramp_steps)

    def _noise_only_per_sample(
        self,
        pred_stft: torch.Tensor,
        input_noise_stft: torch.Tensor,
    ) -> torch.Tensor:
        pred = pred_stft.float()
        reference = input_noise_stft.float()
        pred_power = pred.square().mean(dim=(1, 2, 3))
        reference_power = reference.square().mean(dim=(1, 2, 3)).detach()
        return torch.log1p(pred_power / reference_power.clamp_min(self.spectral_epsilon**2))

    def noise_only_loss(
        self,
        pred_stft: torch.Tensor,
        input_noise_stft: torch.Tensor,
    ) -> torch.Tensor:
        """Penalize residual output for a pure-noise input without a silent-target divide."""

        with self._autocast_disabled(pred_stft.device):
            return self._noise_only_per_sample(pred_stft, input_noise_stft).mean()

    def forward(
        self,
        pred_stft: torch.Tensor,
        clean_stft: torch.Tensor,
        *,
        noisy_stft: torch.Tensor | None = None,
        clean_waveform: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        snr_db: torch.Tensor | None = None,
        global_step: int | torch.Tensor | None = None,
        return_components: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if pred_stft.shape != clean_stft.shape:
            raise ValueError(f'pred_stft and clean_stft shapes differ: {pred_stft.shape} vs {clean_stft.shape}')
        if pred_stft.ndim != 4 or pred_stft.shape[-1] != 2:
            raise ValueError('Expected STFT tensors shaped [batch, frequency, frame, 2]')

        with self._autocast_disabled(pred_stft.device):
            pred = pred_stft.float()
            clean = clean_stft.float()
            noisy = noisy_stft.float() if noisy_stft is not None else None
            inferred_length = clean_waveform.shape[-1] if clean_waveform is not None else None
            if inferred_length is None and lengths is not None:
                inferred_length = int(lengths.max().detach().item())
            if inferred_length is None and clean.shape[-2] <= 1:
                raise ValueError('A one-frame STFT loss requires clean_waveform or lengths')
            pred_wave = istft(pred, self.audio_config, length=inferred_length)
            clean_wave = (
                clean_waveform.float()
                if clean_waveform is not None
                else istft(clean, self.audio_config, length=inferred_length)
            )
            if pred_wave.shape[-1] != clean_wave.shape[-1]:
                common_length = min(pred_wave.shape[-1], clean_wave.shape[-1])
                pred_wave = pred_wave[..., :common_length]
                clean_wave = clean_wave[..., :common_length]
                if lengths is not None:
                    lengths = lengths.clamp_max(common_length)

            sample_mask = self._sample_mask(clean_wave, lengths)
            clean_scale = self._clean_scale(clean_wave, sample_mask)
            speech_active = clean_scale > self.rms_floor
            sample_weights, resolved_snr_db = self._low_snr_weights(noisy, clean, snr_db)
            sample_weights = torch.where(speech_active, sample_weights, torch.ones_like(sample_weights))

            compressed = self._compressed_spectral_loss(pred, clean, clean_scale)
            high_frequency = self._high_frequency_spectral_loss(pred, clean, clean_scale)
            phase = self._phase_loss(pred, clean, clean_scale, lengths)
            waveform, si_sdr = self._waveform_losses(pred_wave, clean_wave, sample_mask, clean_scale)
            mrstft = self._multi_resolution_stft_loss(pred_wave, clean_wave, clean_scale)
            valley, peak = self._harmonic_losses(pred_wave, clean_wave, clean_scale)
            ramp = self._harmonic_ramp(global_step)
            phase_ramp = self._phase_ramp(global_step)

            speech_per_sample = (
                self.weights['compressed_spectral'] * compressed
                + self.weights['high_frequency_spectral'] * high_frequency
                + self.weights['multi_resolution_stft'] * mrstft
                + self.weights['waveform'] * waveform
                + self.weights['si_sdr'] * si_sdr
                + ramp * self.weights['spectral_valley'] * valley
                + ramp * self.weights['harmonic_peak'] * peak
                + phase_ramp * self.weights['phase'] * phase
            )
            silence_reference = noisy if noisy is not None else clean
            silence_per_sample = self._noise_only_per_sample(pred, silence_reference)
            per_sample = torch.where(speech_active, speech_per_sample, silence_per_sample)
            total = (per_sample * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)

            active_count = speech_active.sum().clamp_min(1)

            def active_mean(value: torch.Tensor) -> torch.Tensor:
                return torch.where(speech_active, value, torch.zeros_like(value)).sum() / active_count

            components = {
                'compressed_spectral': active_mean(compressed).detach(),
                'high_frequency_spectral': active_mean(high_frequency).detach(),
                'phase': active_mean(phase).detach(),
                'multi_resolution_stft': active_mean(mrstft).detach(),
                'waveform': active_mean(waveform).detach(),
                'si_sdr': active_mean(si_sdr).detach(),
                'spectral_valley': active_mean(valley).detach(),
                'harmonic_peak': active_mean(peak).detach(),
                'silence': torch.where(speech_active, torch.zeros_like(silence_per_sample), silence_per_sample).mean().detach(),
                'harmonic_ramp': total.new_tensor(ramp),
                'phase_ramp': total.new_tensor(phase_ramp),
                'snr_db': torch.where(
                    torch.isfinite(resolved_snr_db),
                    resolved_snr_db,
                    torch.zeros_like(resolved_snr_db),
                ).sum() / torch.isfinite(resolved_snr_db).sum().clamp_min(1),
            }

        if return_components:
            return total, components
        return total
