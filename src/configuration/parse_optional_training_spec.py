from collections.abc import Mapping
from typing import Any

from configuration.configuration_error import ConfigurationError
from configuration.configuration_keys import (
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    LEARNING_RATE_GAMMA,
    LOG_EVERY_N_STEPS,
    SAVE_PREDICTIONS,
    SAVE_TOP_K,
    TRAINING,
    VALIDATION_CHECK_INTERVAL,
)
from configuration.training_spec import TrainingSpec


def parse_optional_training_spec(raw_training: Any) -> TrainingSpec | None:
    if raw_training is None:
        return None
    if not isinstance(raw_training, Mapping):
        raise ConfigurationError(f"{TRAINING} must be a mapping or null")

    epochs = raw_training.get(EPOCHS, 15)
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
        raise ConfigurationError(f"{TRAINING}.{EPOCHS} must be a positive integer")

    learning_rate = raw_training.get(LEARNING_RATE, 1e-4)
    if (
        not isinstance(learning_rate, (int, float))
        or isinstance(learning_rate, bool)
        or learning_rate <= 0
    ):
        raise ConfigurationError(
            f"{TRAINING}.{LEARNING_RATE} must be a positive number"
        )

    learning_rate_gamma = raw_training.get(LEARNING_RATE_GAMMA, 0.85)
    if (
        not isinstance(learning_rate_gamma, (int, float))
        or isinstance(learning_rate_gamma, bool)
        or learning_rate_gamma <= 0
    ):
        raise ConfigurationError(
            f"{TRAINING}.{LEARNING_RATE_GAMMA} must be a positive number"
        )

    gradient_accumulation_steps = raw_training.get(
        GRADIENT_ACCUMULATION_STEPS, 1
    )
    if (
        not isinstance(gradient_accumulation_steps, int)
        or isinstance(gradient_accumulation_steps, bool)
        or gradient_accumulation_steps <= 0
    ):
        raise ConfigurationError(
            f"{TRAINING}.{GRADIENT_ACCUMULATION_STEPS} must be a positive integer"
        )

    early_stopping_patience = raw_training.get(EARLY_STOPPING_PATIENCE, 6)
    if (
        not isinstance(early_stopping_patience, int)
        or isinstance(early_stopping_patience, bool)
        or early_stopping_patience < 0
    ):
        raise ConfigurationError(
            f"{TRAINING}.{EARLY_STOPPING_PATIENCE} must be a non-negative integer"
        )

    save_top_k = raw_training.get(SAVE_TOP_K, 3)
    if (
        not isinstance(save_top_k, int)
        or isinstance(save_top_k, bool)
        or save_top_k < -1
    ):
        raise ConfigurationError(
            f"{TRAINING}.{SAVE_TOP_K} must be an integer greater than or equal to -1"
        )

    validation_check_interval = raw_training.get(VALIDATION_CHECK_INTERVAL, 0.25)
    if (
        not isinstance(validation_check_interval, (int, float))
        or isinstance(validation_check_interval, bool)
        or not 0 < validation_check_interval <= 1
    ):
        raise ConfigurationError(
            f"{TRAINING}.{VALIDATION_CHECK_INTERVAL} must be greater than 0 "
            "and less than or equal to 1"
        )

    log_every_n_steps = raw_training.get(LOG_EVERY_N_STEPS, 200)
    if (
        not isinstance(log_every_n_steps, int)
        or isinstance(log_every_n_steps, bool)
        or log_every_n_steps <= 0
    ):
        raise ConfigurationError(
            f"{TRAINING}.{LOG_EVERY_N_STEPS} must be a positive integer"
        )

    save_predictions = raw_training.get(SAVE_PREDICTIONS, True)
    if not isinstance(save_predictions, bool):
        raise ConfigurationError(f"{TRAINING}.{SAVE_PREDICTIONS} must be a boolean")

    return TrainingSpec(
        epochs=epochs,
        learning_rate=float(learning_rate),
        learning_rate_gamma=float(learning_rate_gamma),
        gradient_accumulation_steps=gradient_accumulation_steps,
        early_stopping_patience=early_stopping_patience,
        save_top_k=save_top_k,
        validation_check_interval=float(validation_check_interval),
        log_every_n_steps=log_every_n_steps,
        save_predictions=save_predictions,
    )
