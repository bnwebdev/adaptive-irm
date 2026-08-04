import pandas as pd
from transformers import PreTrainedTokenizerBase

from data_preparation.data_constants import CONTEXT_SIGNALS_COLUMN
from data_preparation.data_constants import PREPARED_INDEX_COLUMN
from data_preparation.data_constants import SOURCE_TEXT_COLUMN
from data_preparation.data_constants import TOKENIZED_DATA_COLUMN


def tokenize_dataframe(
    dataframe: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    include_context_signals: bool = False,
) -> pd.DataFrame:
    tokenized_values = dataframe[SOURCE_TEXT_COLUMN].apply(
        lambda text: tokenizer(
            text,
            add_special_tokens=True,
            padding=False,
        )["input_ids"]
    )
    prepared_columns = {
        PREPARED_INDEX_COLUMN: dataframe.index,
        TOKENIZED_DATA_COLUMN: tokenized_values.values,
    }
    if include_context_signals:
        prepared_columns[CONTEXT_SIGNALS_COLUMN] = dataframe[
            CONTEXT_SIGNALS_COLUMN
        ].values
    return pd.DataFrame(prepared_columns)
