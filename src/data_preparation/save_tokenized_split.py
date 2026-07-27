from pathlib import Path

import pandas as pd


def save_tokenized_split(
    dataframe: pd.DataFrame,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_pickle(output_path)
