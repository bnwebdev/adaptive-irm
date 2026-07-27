def validate_layer_index(
    layer_index: int,
    number_of_layers: int,
) -> None:
    if layer_index < 0 or layer_index >= number_of_layers:
        raise ValueError(
            f"Layer index {layer_index} is outside the valid range "
            f"[0, {number_of_layers})"
        )
