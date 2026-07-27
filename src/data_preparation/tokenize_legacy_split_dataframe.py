from pathlib import Path

import pandas as pd
from transformers import PreTrainedTokenizerBase


def tokenize_legacy_split_dataframe(
    source_path: Path,
    tokenizer: PreTrainedTokenizerBase,
) -> pd.DataFrame:
    dataframe = pd.read_csv(
        source_path,
        dtype=str,
        na_filter=False,
    )
    dataframe["Tokenized_Data"] = dataframe["text"].apply(
        lambda text: tokenizer(
            text,
            add_special_tokens=True,
            padding=False,
        )["input_ids"]
    )
    return dataframe.drop(["text"], axis=1)
