from collections.abc import Collection


def validate_base_checkpoint_keys(
    missing_keys: Collection[str],
    unexpected_keys: Collection[str],
) -> None:
    if not missing_keys and not unexpected_keys:
        return

    problems = []
    if missing_keys:
        problems.append(
            "missing keys: " + ", ".join(sorted(missing_keys))
        )
    if unexpected_keys:
        problems.append(
            "unexpected keys: " + ", ".join(sorted(unexpected_keys))
        )

    raise ValueError(
        "Base checkpoint does not match the resolved model: "
        + "; ".join(problems)
    )
