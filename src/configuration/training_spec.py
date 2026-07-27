from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingSpec:
    epochs: int = 15
    learning_rate: float = 1e-4
    learning_rate_gamma: float = 0.85
    gradient_accumulation_steps: int = 1
    early_stopping_patience: int = 6
    save_top_k: int = 3
    validation_check_interval: float = 0.25
    log_every_n_steps: int = 200
    save_predictions: bool = True
