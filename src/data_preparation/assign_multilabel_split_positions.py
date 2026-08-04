import numpy as np


def assign_multilabel_split_positions(
    feature_matrix: np.ndarray,
    split_sizes: tuple[int, ...],
    random_seed: int,
) -> tuple[list[int], ...]:
    random_generator = np.random.RandomState(random_seed)
    number_of_rows = feature_matrix.shape[0]
    remaining_positions = set(range(number_of_rows))
    remaining_capacities = np.asarray(split_sizes, dtype=int)
    desired_feature_counts = np.outer(
        remaining_capacities / number_of_rows,
        feature_matrix.sum(axis=0),
    )
    split_positions = [[] for _ in split_sizes]

    while remaining_positions:
        ordered_remaining = np.asarray(
            sorted(remaining_positions),
            dtype=int,
        )
        remaining_feature_counts = feature_matrix[
            ordered_remaining
        ].sum(axis=0)
        available_features = np.flatnonzero(
            remaining_feature_counts > 0
        )

        if available_features.size == 0:
            selected_position = int(
                random_generator.choice(ordered_remaining)
            )
            candidate_positions = [selected_position]
            selected_feature = None
        else:
            rarest_count = remaining_feature_counts[
                available_features
            ].min()
            rarest_features = available_features[
                remaining_feature_counts[available_features]
                == rarest_count
            ]
            selected_feature = int(
                random_generator.choice(rarest_features)
            )
            candidate_positions = ordered_remaining[
                feature_matrix[ordered_remaining, selected_feature]
            ]
            candidate_positions = list(
                random_generator.permutation(candidate_positions)
            )

        for selected_position in candidate_positions:
            selected_position = int(selected_position)
            if selected_position not in remaining_positions:
                continue

            available_splits = np.flatnonzero(
                remaining_capacities > 0
            )
            if selected_feature is None:
                split_scores = remaining_capacities[
                    available_splits
                ].astype(float)
            else:
                primary_scores = desired_feature_counts[
                    available_splits,
                    selected_feature,
                ]
                best_primary_score = primary_scores.max()
                available_splits = available_splits[
                    primary_scores == best_primary_score
                ]
                row_features = feature_matrix[selected_position]
                split_scores = desired_feature_counts[
                    available_splits
                ][:, row_features].sum(axis=1)

            best_score = split_scores.max()
            candidate_splits = available_splits[
                split_scores == best_score
            ]
            largest_capacity = remaining_capacities[
                candidate_splits
            ].max()
            candidate_splits = candidate_splits[
                remaining_capacities[candidate_splits]
                == largest_capacity
            ]
            selected_split = int(
                random_generator.choice(candidate_splits)
            )

            split_positions[selected_split].append(selected_position)
            remaining_positions.remove(selected_position)
            remaining_capacities[selected_split] -= 1
            desired_feature_counts[
                selected_split,
                feature_matrix[selected_position],
            ] -= 1.0

    return tuple(split_positions)
