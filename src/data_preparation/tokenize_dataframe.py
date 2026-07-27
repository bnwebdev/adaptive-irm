import pandas as pd
from transformers import PreTrainedTokenizerBase


def tokenize_dataframe(
    dataframe: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
) -> pd.DataFrame:
    tokenized_values = dataframe["text"].apply(
        lambda text: tokenizer(
            text,
            add_special_tokens=True,
            padding=False,
        )["input_ids"]
    )
    return pd.DataFrame(
        {
            "Index": dataframe.index,
            "Tokenized_Data": tokenized_values.values,
        }
    )
