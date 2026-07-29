from pathlib import Path

import torch
import yaml

from gtcrn_framework.engine import GTCRNLightningModule
from gtcrn_framework.losses import LowSNRCompositeLoss
from gtcrn_framework.utils import AudioConfig, stft


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / 'configs' / 'train_gtcrn_16k_low_snr.yaml'


def _load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding='utf-8'))


def _audio_config(config: dict) -> dict:
    dataset = config['dataset']
    keys = (
        'sample_rate',
        'n_fft',
        'hop_length',
        'win_length',
        'center',
        'pad_mode',
        'window_periodic',
    )
    return {key: dataset[key] for key in keys}


def test_16k_low_snr_config_has_full_band_gtcrn_and_strict_pesq_grid():
    config = _load_config()

    assert _audio_config(config) == {
        'sample_rate': 16000,
        'n_fft': 512,
        'hop_length': 80,
        'win_length': 320,
        'center': True,
        'pad_mode': 'reflect',
        'window_periodic': False,
    }
    assert config['model']['erb_input_sample_rate'] == 16000
    assert config['model']['normalize_input'] is True
    assert config['dataset']['train']['rir_probability'] > 0
    assert config['dataset']['train']['min_source_sample_rate'] == 16000
    assert config['loss']['weights']['phase'] > 0
    assert config['loss']['weights']['spectral_valley'] > 0
    assert config['loss']['weights']['high_frequency_spectral'] == 0
    assert sum(config['loss']['weights'].values()) == 1.0
    assert config['evaluation']['snr_bins_db'] == list(range(-15, 16))
    assert config['evaluation']['min_mean_pesq'] == 2.0


def test_16k_config_constructs_model_and_low_snr_loss_forward_backward():
    config = _load_config()
    audio_config = _audio_config(config)
    module = GTCRNLightningModule(
        audio_config=audio_config,
        model_config=config['model'],
        loss_config=config['loss'],
        optimizer_config=config['optimizer'],
        scheduler_config=config['scheduler'],
    )

    assert module.model.low_frequency_bins == 257
    assert module.model.high_frequency_bins == 0
    assert module.model.high_freq_layer is None
    assert isinstance(module.criterion, LowSNRCompositeLoss)

    torch.manual_seed(7)
    clean_waveform = torch.randn(1, 1280) * 0.03
    noise = torch.randn_like(clean_waveform) * 0.10
    resolved_audio_config = AudioConfig(**audio_config)
    clean_spec = stft(clean_waveform, resolved_audio_config)
    noisy_spec = stft(clean_waveform + noise, resolved_audio_config)

    module.model.eval()
    prediction = module.model(noisy_spec)
    loss, components = module.criterion(
        prediction,
        clean_spec,
        noisy_stft=noisy_spec,
        clean_waveform=clean_waveform,
        lengths=torch.tensor([clean_waveform.shape[-1]]),
        snr_db=torch.tensor([-15.0]),
        global_step=20_000,
        return_components=True,
    )

    assert prediction.shape == noisy_spec.shape
    assert torch.isfinite(prediction).all()
    assert torch.isfinite(loss)
    assert components['high_frequency_spectral'].item() == 0.0
    assert torch.isfinite(components['phase'])
    loss.backward()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in module.model.parameters()
    )
