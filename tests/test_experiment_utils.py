from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from gtcrn_framework.engine.checkpoint import extract_model_state_dict, load_checkpoint, save_checkpoint
from gtcrn_framework.models.gtcrn import GTCRN
from gtcrn_framework.utils.experiment import append_metrics_jsonl, create_text_logger


def test_checkpoint_roundtrip_restores_epoch_and_best_loss(tmp_path: Path):
    model = GTCRN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    checkpoint_path = tmp_path / 'last.pt'

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        epoch=3,
        train_metrics={'loss': 1.2},
        valid_metrics={'loss': 0.8},
        best_loss=0.8,
        config={'seed': 42},
    )

    restored = load_checkpoint(checkpoint_path, model=model, optimizer=optimizer, map_location='cpu')

    assert restored['epoch'] == 3
    assert restored['best_loss'] == 0.8
    assert restored['valid_metrics']['loss'] == 0.8


def test_extract_model_state_dict_accepts_lightning_checkpoint():
    model = GTCRN()
    lightning_checkpoint = {
        'state_dict': {f'model.{key}': value for key, value in model.state_dict().items()},
        'optimizer_states': [],
    }

    extracted = extract_model_state_dict(lightning_checkpoint)

    assert set(extracted) == set(model.state_dict())


def test_experiment_logging_writes_text_and_jsonl(tmp_path: Path):
    logger = create_text_logger(tmp_path / 'logs' / 'train.log', logger_name='gtcrn-test')
    logger.info('hello logging')
    append_metrics_jsonl(tmp_path / 'logs' / 'metrics.jsonl', {'epoch': 1, 'loss': 0.5})

    text = (tmp_path / 'logs' / 'train.log').read_text(encoding='utf-8')
    metrics = (tmp_path / 'logs' / 'metrics.jsonl').read_text(encoding='utf-8')

    assert 'hello logging' in text
    assert '"loss": 0.5' in metrics


def test_tensorboard_writer_creates_event_file(tmp_path: Path):
    writer = SummaryWriter(log_dir=tmp_path / 'tb')
    writer.add_scalar('train/loss', 0.25, 1)
    writer.close()

    assert list((tmp_path / 'tb').glob('events.out.tfevents.*'))
