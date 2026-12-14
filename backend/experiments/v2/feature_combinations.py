from itertools import combinations

from backend.experiments.v2.feature_groups import (
    get_feature_groups,
)


SELECTED_GROUPS = (
    "match_balance",
    "poisson",
    "team_strength",
    "performance_trends",
)


def create_combined_configurations():

    groups = get_feature_groups()

    configurations = {}

    for size in range(2, len(SELECTED_GROUPS) + 1):

        for selected in combinations(
            SELECTED_GROUPS, size
        ):

            name = "v1_plus_" + "_and_".join(
                selected
            )

            columns = groups["original"].copy()

            for group in selected:
                columns.extend(groups[group])

            if len(columns) != len(set(columns)):
                raise ValueError(
                    "Features duplicadas."
                )

            configurations[name] = columns

    if len(configurations) != 11:
        raise ValueError(
            "Quantidade incorreta de combinacoes."
        )

    return configurations