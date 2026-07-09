import torch

from gtcrn_framework.models.gtcrn import GTCRN
from gtcrn_framework.streaming.processor import GTCRNStreamer
from gtcrn_framework.utils import AudioConfig, istft, stft


def test_streamer_emits_audio_before_flush_and_matches_final_length():
    model = GTCRN().eval()
    audio_config = AudioConfig(sample_rate=16000, n_fft=512, hop_length=256, win_length=512)
    waveform = torch.randn(16000)

    with torch.no_grad():
        offline_spec = model(stft(waveform, audio_config).unsqueeze(0))[0]
        offline_waveform = istft(offline_spec, audio_config, length=waveform.shape[0])

    streamer = GTCRNStreamer(model=model, audio_config=audio_config, device=torch.device('cpu'))
    emitted = []
    non_empty_chunks = 0
    for chunk in waveform.split(512):
        piece = streamer.process_chunk(chunk)
        if piece.numel() > 0:
            non_empty_chunks += 1
            emitted.append(piece)
    emitted.append(streamer.flush())
    streaming_waveform = torch.cat([piece for piece in emitted if piece.numel() > 0])

    assert non_empty_chunks > 0
    assert streaming_waveform.shape == offline_waveform.shape
    assert torch.max(torch.abs(streaming_waveform - offline_waveform)).item() < 5e-3
