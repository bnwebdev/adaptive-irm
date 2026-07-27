from typing import Any


def remove_none_values(
    values: dict[str, Any],
) -> dict[str, Any]:
    return {
        key: value
        for key, value in values.items()
        if value is not None
    }
