import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


def write_crisis_comparison_rows(
    output_data: pd.DataFrame,
    output_path: Path,
    force: bool,
) -> None:
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Output already exists: {output_path}. Pass --force to replace it."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            dir=output_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            output_data.to_csv(temporary_file, index=False)
        os.replace(temporary_path, output_path)
    except Exception:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
        raise
