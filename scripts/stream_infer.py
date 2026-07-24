from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from gtcrn_framework.models import GTCRN
from gtcrn_framework.engine import extract_model_state_dict
from gtcrn_framework.streaming import GTCRNStreamer
from gtcrn_framework.utils import AudioConfig, load_audio, load_yaml_config, save_audio


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--chunk-size', type=int, default=1024)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    device = torch.device(config.get('device', 'cpu'))
    audio_cfg = AudioConfig(**config['audio'])

    model_config = dict(config.get('model', {}))
    model_config.setdefault('sample_rate', audio_cfg.sample_rate)
    model_config.setdefault('n_fft', audio_cfg.n_fft)
    model = GTCRN(**model_config).to(device).eval()
    checkpoint = torch.load(config['checkpoint'], map_location=device)
    model.load_state_dict(extract_model_state_dict(checkpoint))

    waveform = load_audio(config['input_wav'], audio_cfg.sample_rate).to(device)
    streamer = GTCRNStreamer(model=model, audio_config=audio_cfg, device=device)

    outputs = []
    for chunk in waveform.split(args.chunk_size):
        piece = streamer.process_chunk(chunk)
        if piece.numel() > 0:
            outputs.append(piece)
    outputs.append(streamer.flush())
    enhanced = torch.cat([piece for piece in outputs if piece.numel() > 0])

    save_audio(config['output_wav'], enhanced.cpu(), audio_cfg.sample_rate)
    print(f"saved streaming enhanced audio to {config['output_wav']}")


if __name__ == '__main__':
    main()
