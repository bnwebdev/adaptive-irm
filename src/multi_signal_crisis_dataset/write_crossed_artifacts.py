import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


def write_crossed_artifacts(
    input_data: pd.DataFrame,
    manifest_data: pd.DataFrame,
    input_path: Path,
    manifest_path: Path,
    force: bool,
) -> None:
    if input_path == manifest_path:
        raise ValueError("Input and manifest paths must be different")
    existing_paths = [
        output_path
        for output_path in (input_path, manifest_path)
        if output_path.exists()
    ]
    if existing_paths and not force:
        raise FileExistsError(
            "Output already exists: "
            f"{existing_paths[0]}. Pass --force to replace both artifacts."
        )

    input_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[Path] = []
    replacements = ((input_data, input_path), (manifest_data, manifest_path))
    try:
        for output_data, output_path in replacements:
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
                output_data.to_csv(temporary_file, index=False, lineterminator="\n")
            temporary_paths.append(temporary_path)

        backups: list[tuple[Path, Path]] = []
        installed_paths: list[Path] = []
        try:
            for temporary_path, (_, output_path) in zip(temporary_paths, replacements):
                backup_path = output_path.with_name(f".{output_path.name}.backup")
                if backup_path.exists():
                    raise FileExistsError(
                        f"Preparation backup path already exists: {backup_path}"
                    )
                if output_path.exists():
                    os.replace(output_path, backup_path)
                    backups.append((backup_path, output_path))
                os.replace(temporary_path, output_path)
                installed_paths.append(output_path)
        except Exception:
            for installed_path in installed_paths:
                if installed_path.exists():
                    installed_path.unlink()
            for backup_path, output_path in reversed(backups):
                if backup_path.exists():
                    os.replace(backup_path, output_path)
            raise
        for backup_path, _ in backups:
            try:
                backup_path.unlink()
            except OSError:
                pass
    finally:
        for temporary_path in temporary_paths:
            if temporary_path.exists():
                temporary_path.unlink()
