BASE_BUNDLE_ERROR = "IRM training requires an IRM model bundle"
CHECKPOINT_DIRECTORY_NAME = "checkpoints"
CHECKPOINT_FILENAME = "model-{epoch}-{val_loss:.2f}"
CSV_LOGGER_NAME = "csv_logs"
IGNORED_CAUSAL_LM_LABEL_ID = -100
MISSING_INJECTION_ERROR = "IRM model bundle has no injection handle"
NO_TRAINABLE_PARAMETERS_ERROR = "IRM exposes no trainable parameters"
UNEXPECTED_TRAINABLE_PARAMETERS_ERROR = (
    "Unexpected trainable parameters: {parameter_names}"
)
TRAIN_LOSS_METRIC = "train_loss"
TENSORBOARD_LOGGER_NAME = "tb_logs"
VALIDATION_LOSS_METRIC = "val_loss"
VALIDATION_PERPLEXITY_METRIC = "val_perplexity"
VALIDATION_PREDICTIONS_FILE_NAME = "validation_predictions.txt"
