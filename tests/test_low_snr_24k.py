import math
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from gtcrn_framework.data import DynamicMixDataset
from gtcrn_framework.data_prep import (
    active_rms,
    convolve_aligned_rir,
    mix_clean_and_noise_pair,
    mix_speech_target_and_noise,
    prepare_room_impulse_response,
    rms,
)
from gtcrn_framework.evaluation import (
    log_spectral_distance,
    summarize_snr_buckets,
    target_active_band_nmse,
    wideband_pesq,
)
from gtcrn_framework.engine.lightning import GTCRNLightningModule
from gtcrn_framework.losses import LowSNRCompositeLoss
from gtcrn_framework.losses.low_snr import _quadratic_with_linear_tail
from gtcrn_framework.models import GTCRN, HighFreqLayer
from gtcrn_framework.streaming import GTCRNStreamer
from gtcrn_framework.utils import AudioConfig, istft, stft


def _audio_config() -> AudioConfig:
    return AudioConfig(
        sample_rate=24000,
        n_fft=512,
        hop_length=120,
        win_length=480,
        center=True,
        window_periodic=False,
    )


def test_24k_symmetric_window_reconstructs_and_keeps_257_bins():
    config = _audio_config()
    waveform = torch.randn(4800)

    spectrum = stft(waveform, config)
    reconstructed = istft(spectrum, config, length=waveform.numel())

    assert spectrum.shape[-3] == 257
    assert torch.allclose(config.window, config.window.flip(0), atol=2e-7)
    assert torch.mean((waveform - reconstructed).square()) < 1e-10


def test_24k_gtcrn_routes_only_zero_to_8k_into_erb_and_preserves_shape():
    model = GTCRN(
        sample_rate=24000,
        n_fft=512,
        erb_subband_1=65,
        erb_subband_2=64,
        erb_high_lim=8000,
        erb_input_sample_rate=16000,
        normalize_input=True,
    ).eval()
    spectrum = torch.randn(1, 257, 9, 2)

    with torch.no_grad():
        enhanced = model(spectrum)

    assert enhanced.shape == spectrum.shape
    assert model.low_frequency_bins == 171
    assert model.high_frequency_bins == 86
    assert model.high_freq_layer is not None
    assert model.erb.ierb_fc.weight[-1].abs().sum() > 0
    # Identity initialization makes the new high-band branch safe before its
    # first update, while the low-band GTCRN remains free to enhance 0--8 kHz.
    assert torch.allclose(enhanced[:, 171:], spectrum[:, 171:], atol=2e-6, rtol=2e-6)


def test_high_frequency_layer_identity_initialization_and_causality():
    layer = HighFreqLayer(high_frequency_bins=86).eval()
    context = torch.randn(1, 16, 7, 65)
    high_spec = torch.randn(1, 2, 7, 86)

    with torch.no_grad():
        mask = layer(context, high_spec)
        torch.nn.init.normal_(layer.output_projection.weight, std=0.01)
        torch.nn.init.normal_(layer.output_projection.bias, std=0.01)
        learned_mask = layer(context, high_spec)
        changed_context = context.clone()
        changed_context[:, :, -1] += 100
        changed_mask = layer(changed_context, high_spec)

    assert torch.allclose(mask[:, 0], torch.ones_like(mask[:, 0]), atol=1e-7)
    assert torch.allclose(mask[:, 1], torch.zeros_like(mask[:, 1]), atol=1e-7)
    assert torch.equal(learned_mask[:, :, :-1], changed_mask[:, :, :-1])

    train_layer = HighFreqLayer(high_frequency_bins=86)
    train_mask = train_layer(context, high_spec)
    ((train_mask[:, 0] - 0.5).square().mean() + train_mask[:, 1].square().mean()).backward()
    output_grad = train_layer.output_projection.weight.grad
    assert output_grad is not None
    assert torch.isfinite(output_grad).all()
    assert output_grad.abs().sum() > 0


def test_model_norm_inorm_is_gain_equivariant_and_finite_on_silence():
    model = GTCRN(
        sample_rate=24000,
        erb_input_sample_rate=16000,
        normalize_input=True,
    ).eval()
    spectrum = torch.randn(1, 257, 7, 2)

    with torch.no_grad():
        reference = model(spectrum)
        louder = model(3.5 * spectrum)
        silence = model(torch.zeros_like(spectrum))

    assert torch.allclose(louder, 3.5 * reference, atol=2e-4, rtol=2e-4)
    assert torch.equal(silence, torch.zeros_like(silence))


def test_causal_norm_keeps_future_and_high_band_out_of_low_erb_path():
    model = GTCRN(
        sample_rate=24000,
        erb_input_sample_rate=16000,
        normalize_input=True,
    ).eval()
    spectrum = torch.randn(1, 257, 13, 2)
    future_changed = spectrum.clone()
    future_changed[:, :, -1] *= 100
    high_changed = spectrum.clone()
    high_changed[:, 171:] *= 100

    with torch.no_grad():
        reference = model(spectrum)
        future_output = model(future_changed)
        high_output = model(high_changed)

    assert torch.allclose(reference[:, :, :-1], future_output[:, :, :-1], atol=2e-6, rtol=2e-6)
    assert torch.allclose(reference[:, :171], high_output[:, :171], atol=2e-6, rtol=2e-6)


def test_24k_causal_norm_streaming_matches_offline():
    config = _audio_config()
    model = GTCRN(
        sample_rate=24000,
        erb_input_sample_rate=16000,
        normalize_input=True,
    ).eval()
    waveform = torch.randn(4800)
    with torch.no_grad():
        offline = istft(
            model(stft(waveform, config).unsqueeze(0))[0],
            config,
            length=waveform.numel(),
        )
    streamer = GTCRNStreamer(model, config, torch.device('cpu'))
    pieces = [streamer.process_chunk(chunk) for chunk in waveform.split(333)]
    pieces.append(streamer.flush())
    streamed = torch.cat([piece for piece in pieces if piece.numel()])

    assert streamed.shape == offline.shape
    assert torch.max(torch.abs(streamed - offline)) < 2e-4


def test_low_snr_composite_loss_is_finite_and_backpropagates():
    config = _audio_config()
    time = torch.arange(4800) / config.sample_rate
    clean_waveform = 0.1 * torch.sin(2 * math.pi * 200 * time)
    noisy_waveform = clean_waveform + 0.2 * torch.randn_like(clean_waveform)
    clean_spec = stft(clean_waveform, config).unsqueeze(0)
    noisy_spec = stft(noisy_waveform, config).unsqueeze(0)
    prediction = noisy_spec.clone().requires_grad_()
    criterion = LowSNRCompositeLoss(
        config,
        harmonic_warmup_steps=0,
        harmonic_ramp_steps=0,
    )

    loss, components = criterion(
        prediction,
        clean_spec,
        noisy_stft=noisy_spec,
        clean_waveform=clean_waveform.unsqueeze(0),
        lengths=torch.tensor([clean_waveform.numel()]),
        return_components=True,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()
    assert set(components) == {
        'compressed_spectral',
        'high_frequency_spectral',
        'phase',
        'multi_resolution_stft',
        'waveform',
        'si_sdr',
        'spectral_valley',
        'harmonic_peak',
        'silence',
        'harmonic_ramp',
        'phase_ramp',
        'snr_db',
    }


def test_silent_target_routes_to_bounded_noise_only_loss():
    config = _audio_config()
    clean_waveform = torch.zeros(4800)
    noisy_waveform = 0.2 * torch.randn(4800)
    clean_spec = stft(clean_waveform, config).unsqueeze(0)
    noisy_spec = stft(noisy_waveform, config).unsqueeze(0)
    prediction = noisy_spec.clone().requires_grad_()
    criterion = LowSNRCompositeLoss(config)

    loss, components = criterion(
        prediction,
        clean_spec,
        noisy_stft=noisy_spec,
        clean_waveform=clean_waveform.unsqueeze(0),
        return_components=True,
    )
    loss.backward()

    assert 0 < loss < 10
    assert components['silence'] > 0
    assert torch.isfinite(prediction.grad).all()
    zero_loss = criterion.noise_only_loss(torch.zeros_like(noisy_spec), noisy_spec)
    assert zero_loss == 0


def test_compressed_spectrum_and_robust_tail_keep_finite_nonzero_gradients():
    criterion = LowSNRCompositeLoss(_audio_config())
    prediction = torch.full((1, 2, 2, 2), 1e-8, requires_grad=True)
    target = torch.zeros_like(prediction)

    compressed_loss = criterion._compressed_spectral_loss(prediction, target, torch.ones(1)).mean()
    tail_input = torch.tensor([4.0], requires_grad=True)
    tail_loss = _quadratic_with_linear_tail(tail_input).sum()
    (compressed_loss + tail_loss).backward()

    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad.abs().max() < 1000
    assert tail_input.grad.item() == 6.0


def test_phase_loss_is_wrap_safe_energy_weighted_and_backpropagates_at_zero():
    criterion = LowSNRCompositeLoss(
        _audio_config(),
        phase_warmup_steps=0,
        phase_ramp_steps=0,
    )
    clean = torch.randn(1, 257, 8, 2)
    rotated = torch.stack([-clean[..., 1], clean[..., 0]], dim=-1)
    scale = torch.ones(1)

    oracle = criterion._phase_loss(clean, clean, scale, None)
    rotated_loss = criterion._phase_loss(rotated, clean, scale, None)
    silent_loss = criterion._phase_loss(rotated, torch.zeros_like(clean), scale, None)
    tiny_loss = criterion._phase_loss(rotated, torch.full_like(clean, 1e-12), scale, None)
    zero_prediction = torch.zeros_like(clean, requires_grad=True)
    zero_loss = criterion._phase_loss(zero_prediction, clean, scale, None).mean()
    zero_loss.backward()

    assert torch.equal(oracle, torch.zeros_like(oracle))
    assert torch.equal(silent_loss, torch.zeros_like(silent_loss))
    assert torch.equal(tiny_loss, torch.zeros_like(tiny_loss))
    assert rotated_loss.item() > 0.45
    assert torch.isfinite(zero_loss)
    assert zero_prediction.grad is not None
    assert torch.isfinite(zero_prediction.grad).all()
    assert zero_prediction.grad.abs().sum() > 0

    time = torch.arange(4800) / 24000
    low_tone = 0.1 * torch.sin(2 * math.pi * 200 * time)
    low_tone_spec = stft(low_tone, _audio_config()).unsqueeze(0)
    normalized_low_tone = low_tone_spec / low_tone.square().mean().sqrt()
    high_phase = criterion._phase_band_losses(
        torch.randn_like(normalized_low_tone),
        normalized_low_tone,
        171,
        256,
        None,
    )
    assert high_phase is not None
    assert all(item.abs().max() < 1e-6 for item in high_phase)


def test_high_frequency_spectral_loss_sees_only_the_8_to_12k_branch():
    criterion = LowSNRCompositeLoss(_audio_config())
    clean = torch.randn(1, 257, 5, 2)
    low_changed = clean.clone()
    low_changed[:, :171] += 3
    high_changed = clean.clone()
    high_changed[:, 171:] += 3
    scale = torch.ones(1)

    oracle = criterion._high_frequency_spectral_loss(clean, clean, scale)
    low_loss = criterion._high_frequency_spectral_loss(low_changed, clean, scale)
    high_loss = criterion._high_frequency_spectral_loss(high_changed, clean, scale)

    assert torch.equal(oracle, torch.zeros_like(oracle))
    assert torch.equal(low_loss, torch.zeros_like(low_loss))
    assert high_loss.item() > 0


def test_spectral_valley_term_detects_inter_harmonic_residual():
    config = _audio_config()
    time = torch.arange(6000) / config.sample_rate
    clean = sum(
        (0.08 / harmonic) * torch.sin(2 * math.pi * 200 * harmonic * time)
        for harmonic in range(1, 8)
    )
    contaminated = clean + 0.05 * torch.sin(2 * math.pi * 300 * time)
    clean_spec = stft(clean, config).unsqueeze(0)
    contaminated_spec = stft(contaminated, config).unsqueeze(0)
    criterion = LowSNRCompositeLoss(config, harmonic_warmup_steps=0, harmonic_ramp_steps=0)

    _, oracle_components = criterion(
        clean_spec,
        clean_spec,
        clean_waveform=clean.unsqueeze(0),
        return_components=True,
    )
    _, residual_components = criterion(
        contaminated_spec,
        clean_spec,
        clean_waveform=clean.unsqueeze(0),
        return_components=True,
    )

    assert residual_components['spectral_valley'] > oracle_components['spectral_valley'] + 1e-4


def test_pair_mixing_keeps_target_gain_aligned_at_minus_15_db():
    rng = np.random.default_rng(3)
    clean = (0.7 * np.sin(2 * np.pi * 220 * np.arange(24000) / 24000)).astype(np.float32)
    noise = rng.normal(0.0, 0.2, clean.shape).astype(np.float32)

    scaled_clean, mixture = mix_clean_and_noise_pair(clean, noise, -15.0, sample_rate=24000)
    residual = mixture - scaled_clean

    measured_snr = 20 * np.log10(active_rms(scaled_clean, 24000) / rms(residual))
    assert np.isclose(measured_snr, -15.0, atol=0.05)
    assert np.max(np.abs(mixture)) <= 0.9991
    assert np.max(np.abs(scaled_clean)) < np.max(np.abs(clean))


def test_rir_alignment_full_convolution_and_separate_additive_noise():
    raw_rir = np.asarray([0.0, 0.0, 1.0, 0.5], dtype=np.float32)
    rir = prepare_room_impulse_response(raw_rir, 24000, max_seconds=1.0)
    dry_with_history = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    dry_target, reverberant = convolve_aligned_rir(dry_with_history, rir, target_samples=4)
    expected_reverberant = np.asarray([
        2 * rir[0] + rir[1],
        3 * rir[0] + 2 * rir[1],
        4 * rir[0] + 3 * rir[1],
        5 * rir[0] + 4 * rir[1],
    ])
    noise = np.random.default_rng(9).normal(0, 0.1, 4).astype(np.float32)
    target, mixture, additive_noise, speech_input = mix_speech_target_and_noise(
        reverberant,
        dry_target,
        noise,
        -15.0,
        sample_rate=24000,
    )

    assert rir.shape == (2,)
    assert np.isclose(rir[1] / rir[0], 0.5, atol=1e-6)
    assert np.array_equal(dry_target, np.asarray([2, 3, 4, 5], dtype=np.float32))
    assert np.allclose(reverberant, expected_reverberant, atol=1e-6)
    assert np.allclose(mixture, speech_input + additive_noise, atol=2e-7)
    measured_snr = 20 * np.log10(active_rms(speech_input, 24000) / rms(additive_noise))
    assert np.isclose(measured_snr, -15.0, atol=0.05)


def test_mixing_rejects_silent_and_near_silent_noise():
    speech = np.ones(1000, dtype=np.float32) * 0.1
    for noise in (
        np.zeros_like(speech),
        np.ones_like(speech) * 1e-12,
    ):
        with pytest.raises(ValueError, match='Noise RMS'):
            mix_speech_target_and_noise(
                speech,
                speech,
                noise,
                -15.0,
                sample_rate=24000,
            )


def test_dynamic_rir_mix_returns_true_noise_for_auxiliary_training(tmp_path: Path):
    clean_dir = tmp_path / 'clean'
    noise_dir = tmp_path / 'noise'
    rir_dir = tmp_path / 'rir'
    clean_dir.mkdir()
    noise_dir.mkdir()
    rir_dir.mkdir()
    sample_rate = 24000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    clean = (0.1 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    noise = np.random.default_rng(10).normal(0, 0.03, time.shape).astype(np.float32)
    rir = np.zeros(1200, dtype=np.float32)
    rir[24] = 1.0
    rir[264] = 0.45
    sf.write(clean_dir / 'clean.wav', clean, sample_rate, subtype='FLOAT')
    sf.write(noise_dir / 'noise.wav', noise, sample_rate, subtype='FLOAT')
    sf.write(rir_dir / 'room.wav', rir, sample_rate, subtype='FLOAT')
    dataset = DynamicMixDataset(
        clean_dirs=[clean_dir],
        noise_dirs=[noise_dir],
        rir_dirs=[rir_dir],
        rir_probability=1.0,
        min_source_sample_rate=24000,
        examples_per_epoch=1,
        segment_seconds=0.25,
        snr_distribution=[{'probability': 1.0, 'min_db': -15, 'max_db': -15}],
    )

    item = dataset[0]
    measured_snr = 20 * np.log10(
        active_rms(item['speech_input_waveform'].numpy(), sample_rate)
        / rms(item['noise_waveform'].numpy())
    )

    assert item['condition'] == 'reverb_mix'
    assert item['rir_applied'] is True
    assert np.isclose(measured_snr, -15.0, atol=0.1)
    assert torch.allclose(
        item['noisy_waveform'],
        item['speech_input_waveform'] + item['noise_waveform'],
        atol=2e-6,
    )
    assert not torch.allclose(item['noise_spec'], item['noisy_spec'] - item['clean_spec'])


def test_dynamic_mix_fails_clearly_when_all_noise_segments_are_silent(tmp_path: Path):
    clean_dir = tmp_path / 'clean'
    noise_dir = tmp_path / 'silent_noise'
    clean_dir.mkdir()
    noise_dir.mkdir()
    time = np.arange(6000, dtype=np.float32) / 24000
    sf.write(
        clean_dir / 'clean.wav',
        0.1 * np.sin(2 * np.pi * 220 * time),
        24000,
        subtype='FLOAT',
    )
    sf.write(noise_dir / 'silence.wav', np.zeros_like(time), 24000, subtype='FLOAT')
    dataset = DynamicMixDataset(
        clean_dirs=[clean_dir],
        noise_dirs=[noise_dir],
        examples_per_epoch=1,
        segment_seconds=0.25,
        max_noise_attempts=2,
    )

    with pytest.raises(ValueError, match='Unable to find an active noise segment'):
        dataset[0]


def test_lightning_noise_auxiliary_uses_explicit_additive_noise():
    config = _audio_config()
    time = torch.arange(2400) / config.sample_rate
    clean_waveform = 0.1 * torch.sin(2 * math.pi * 220 * time)
    noisy_waveform = clean_waveform + 0.03 * torch.randn_like(clean_waveform)
    additive_noise = 0.02 * torch.randn_like(clean_waveform)
    clean_spec = stft(clean_waveform, config).unsqueeze(0)
    noisy_spec = stft(noisy_waveform, config).unsqueeze(0)
    noise_spec = stft(additive_noise, config).unsqueeze(0)

    class CaptureModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inputs = None

        def forward(self, value):
            self.inputs = value.detach().clone()
            return value

    module = GTCRNLightningModule(
        audio_config=config.__dict__,
        loss_config={
            'name': 'low_snr',
            'harmonic_warmup_steps': 100000,
            'phase_warmup_steps': 100000,
            'auxiliary': {
                'fraction': 1.0,
                'identity_weight': 0.0,
                'noise_weight': 0.1,
            },
        },
    )
    capture = CaptureModel()
    module.model = capture
    batch = {
        'noisy_spec': noisy_spec,
        'clean_spec': clean_spec,
        'noise_spec': noise_spec,
        'clean_waveform': clean_waveform.unsqueeze(0),
        'lengths': torch.tensor([clean_waveform.numel()]),
        'snr_db': torch.tensor([-5.0]),
    }

    module.training_step(batch, 0)

    assert capture.inputs is not None
    assert capture.inputs.shape[0] == 2
    assert torch.equal(capture.inputs[1:], noise_spec)


def test_dynamic_mix_dataset_resamples_and_emits_fixed_minus_15_db(tmp_path: Path):
    clean_dir = tmp_path / 'clean'
    noise_dir = tmp_path / 'noise'
    clean_dir.mkdir()
    noise_dir.mkdir()
    source_rate = 48000
    time = np.arange(source_rate, dtype=np.float32) / source_rate
    clean = (0.1 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    noise = np.random.default_rng(7).normal(0.0, 0.03, time.shape).astype(np.float32)
    sf.write(clean_dir / 'clean.wav', clean, source_rate)
    sf.write(noise_dir / 'noise.wav', noise, source_rate)
    dataset = DynamicMixDataset(
        clean_dirs=[clean_dir],
        noise_dirs=[noise_dir],
        examples_per_epoch=1,
        segment_seconds=0.25,
        snr_distribution=[{'probability': 1.0, 'min_db': -15, 'max_db': -15}],
    )

    item = dataset[0]
    residual = (item['noisy_waveform'] - item['clean_waveform']).numpy()
    measured_snr = 20 * np.log10(active_rms(item['clean_waveform'].numpy(), 24000) / rms(residual))

    assert item['noisy_waveform'].shape == (6000,)
    assert item['noisy_spec'].shape[0] == 257
    assert np.isclose(measured_snr, -15.0, atol=0.1)


def test_validation_preparation_covers_requested_snr_grid(tmp_path: Path):
    clean_dir = tmp_path / 'source_clean'
    noise_dir = tmp_path / 'source_noise'
    output_dir = tmp_path / 'prepared'
    clean_dir.mkdir()
    noise_dir.mkdir()
    sample_rate = 24000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    sf.write(clean_dir / 'clean.wav', 0.1 * np.sin(2 * np.pi * 220 * time), sample_rate)
    sf.write(noise_dir / 'noise.wav', np.random.default_rng(8).normal(0, 0.03, time.shape), sample_rate)
    root = Path(__file__).resolve().parents[1]

    subprocess.run(
        [
            sys.executable,
            'scripts/prepare_baseline_dataset.py',
            '--clean-root', str(clean_dir),
            '--noise-root', str(noise_dir),
            '--output-root', str(output_dir),
            '--sample-rate', '24000',
            '--train-count', '0',
            '--valid-count', '3',
            '--segment-seconds', '0.25',
            '--snr-min', '-1',
            '--snr-max', '1',
            '--valid-snr-step', '1',
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    manifest = [json.loads(line) for line in (output_dir / 'manifest.jsonl').read_text().splitlines()]

    assert [item['snr_db'] for item in manifest] == [-1.0, 0.0, 1.0]


def test_validation_preparation_rejects_upsampled_16k_sources(tmp_path: Path):
    clean_dir = tmp_path / 'clean16'
    noise_dir = tmp_path / 'noise16'
    clean_dir.mkdir()
    noise_dir.mkdir()
    time = np.arange(16000, dtype=np.float32) / 16000
    sf.write(clean_dir / 'clean.wav', 0.1 * np.sin(2 * np.pi * 220 * time), 16000)
    sf.write(noise_dir / 'noise.wav', np.random.default_rng(11).normal(0, 0.03, time.shape), 16000)
    root = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [
            sys.executable,
            'scripts/prepare_baseline_dataset.py',
            '--clean-root', str(clean_dir),
            '--noise-root', str(noise_dir),
            '--output-root', str(tmp_path / 'prepared'),
            '--sample-rate', '24000',
            '--train-count', '0',
            '--valid-count', '1',
            '--snr-min', '-15',
            '--snr-max', '-15',
            '--resample',
            '--min-source-sample-rate', '24000',
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert 'below minimum_sample_rate=24000' in result.stderr


def test_pesq_gate_requires_every_snr_bucket_to_pass():
    records = [
        {'snr_db': -15.0, 'noisy_pesq': 1.1, 'enhanced_pesq': 2.1},
        {'snr_db': -14.0, 'noisy_pesq': 1.2, 'enhanced_pesq': 1.9},
    ]
    summary = summarize_snr_buckets(
        records,
        [-15.0, -14.0],
        tolerance_db=0.25,
        min_samples_per_bin=1,
        min_mean_pesq=2.0,
    )

    assert summary['buckets']['-15']['passed'] is True
    assert summary['buckets']['-14']['passed'] is False
    assert summary['passed'] is False


def test_pesq_gate_cannot_pass_by_deleting_the_high_frequency_band():
    records = [{
        'snr_db': -15.0,
        'noisy_pesq': 1.0,
        'enhanced_pesq': 2.5,
        'noisy_hf_nmse_db': 8.0,
        'enhanced_hf_nmse_db': 0.0,
    }]
    summary = summarize_snr_buckets(
        records,
        [-15.0],
        tolerance_db=0.25,
        min_samples_per_bin=1,
        min_mean_pesq=2.0,
        max_mean_high_frequency_nmse_db=0.0,
        min_high_frequency_nmse_improvement_db=0.0,
    )

    assert summary['buckets']['-15']['high_frequency_passed'] is False
    assert summary['passed'] is False


def test_high_frequency_gate_does_not_average_away_one_deleted_utterance():
    records = [
        {
            'snr_db': -15.0,
            'noisy_pesq': 1.0,
            'enhanced_pesq': 2.5,
            'noisy_hf_nmse_db': 8.0,
            'enhanced_hf_nmse_db': -100.0,
        },
        {
            'snr_db': -15.0,
            'noisy_pesq': 1.0,
            'enhanced_pesq': 2.5,
            'noisy_hf_nmse_db': 8.0,
            'enhanced_hf_nmse_db': 0.0,
        },
    ]
    summary = summarize_snr_buckets(
        records,
        [-15.0],
        tolerance_db=0.25,
        min_samples_per_bin=2,
        min_mean_pesq=2.0,
        max_mean_high_frequency_nmse_db=0.0,
        min_high_frequency_nmse_improvement_db=0.0,
        max_utterance_high_frequency_nmse_db=0.0,
        min_high_frequency_samples_per_bin=2,
    )

    assert summary['buckets']['-15']['enhanced_hf_nmse_db_mean'] < 0
    assert summary['buckets']['-15']['enhanced_hf_nmse_db_max'] == 0.0
    assert summary['buckets']['-15']['high_frequency_passed'] is False


def test_target_active_high_frequency_nmse_distinguishes_oracle_and_deletion():
    config = _audio_config()
    time = torch.arange(4800) / config.sample_rate
    target = 0.1 * torch.sin(2 * math.pi * 9000 * time)

    oracle = target_active_band_nmse(target, target, config, 8000, 12000)
    deleted = target_active_band_nmse(torch.zeros_like(target), target, config, 8000, 12000)
    inter_harmonic_residual = target + 0.2 * torch.sin(2 * math.pi * 10500 * time)
    residual = target_active_band_nmse(
        inter_harmonic_residual,
        target,
        config,
        8000,
        12000,
    )

    assert oracle < -80
    assert abs(deleted) < 1e-4
    assert residual > 5.0


def test_log_spectral_distance_accepts_batched_waveforms():
    waveform = torch.randn(2, 2400)

    distance = log_spectral_distance(waveform, waveform, _audio_config(), 0, 8000)

    assert distance == 0.0


def test_wideband_pesq_resamples_24k_and_preserves_reference_order(monkeypatch):
    captured = {}

    def fake_pesq(sample_rate, reference, degraded, mode):
        captured.update(
            sample_rate=sample_rate,
            reference=reference,
            degraded=degraded,
            mode=mode,
        )
        return 3.0

    monkeypatch.setitem(sys.modules, 'pesq', types.SimpleNamespace(pesq=fake_pesq))
    reference = torch.linspace(-0.5, 0.5, 24000)
    degraded = reference * 0.8

    score = wideband_pesq(degraded, reference, 24000)

    assert score == 3.0
    assert captured['sample_rate'] == 16000
    assert captured['mode'] == 'wb'
    assert captured['reference'].shape == (16000,)
    assert np.max(np.abs(captured['degraded'])) < np.max(np.abs(captured['reference']))


def test_24k_config_covers_every_integer_snr_and_uses_designed_loss():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / 'configs' / 'train_gtcrn_24k_low_snr.yaml').read_text())

    assert config['dataset']['sample_rate'] == 24000
    assert config['dataset']['hop_length'] == 120
    assert config['dataset']['win_length'] == 480
    assert config['dataset']['window_periodic'] is False
    assert config['model']['erb_input_sample_rate'] == 16000
    assert config['model']['erb_subband_1'] == 65
    assert config['model']['erb_subband_2'] == 64
    assert config['model']['normalize_input'] is True
    assert config['dataset']['train']['rir_probability'] > 0
    assert config['dataset']['train']['min_source_sample_rate'] == 24000
    assert config['dataset']['train']['min_noise_rms'] > 0
    assert config['loss']['name'] == 'low_snr'
    assert config['loss']['weights']['phase'] > 0
    assert config['loss']['weights']['high_frequency_spectral'] > 0
    assert config['evaluation']['snr_bins_db'] == list(range(-15, 16))
    assert config['evaluation']['min_mean_pesq'] == 2.0
    assert config['evaluation']['max_utterance_high_frequency_nmse_db'] == 0.0
