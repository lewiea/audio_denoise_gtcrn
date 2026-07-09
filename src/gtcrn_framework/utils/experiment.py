from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any


def create_text_logger(log_path: str | Path, logger_name: str = 'gtcrn') -> logging.Logger:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    existing = [handler for handler in logger.handlers if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename) == log_path]
    if not existing:
        handler = logging.FileHandler(log_path, encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
        logger.addHandler(handler)
    return logger


def append_metrics_jsonl(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(payload, ensure_ascii=False) + '\n')
