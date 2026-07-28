from configuration import ModelSpec
from model_profiles import ResolvedModelProfile


def resolve_maximum_sequence_length(
    model_spec: ModelSpec,
    profile: ResolvedModelProfile,
) -> int:
    profile_limit = profile.maximum_sequence_length
    requested_limit = model_spec.maximum_sequence_length

    if requested_limit is None:
        return profile_limit

    if requested_limit > profile_limit:
        raise ValueError(
            f"Requested maximum sequence length {requested_limit} for profile "
            f"'{profile.name}' exceeds profile limit {profile_limit}"
        )

    return requested_limit
