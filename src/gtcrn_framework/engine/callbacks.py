from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EarlyStopping:
    patience: int = 5
    min_delta: float = 0.0
    best_value: float | None = None
    bad_epochs: int = 0

    def step(self, current_value: float) -> bool:
        if self.best_value is None or current_value < self.best_value - self.min_delta:
            self.best_value = current_value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience
