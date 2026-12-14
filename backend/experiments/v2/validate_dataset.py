import numpy as np
import pandas as pd

from backend.experiments.v2.config import (
    DATASET_PATH,
    DEVELOPMENT_SEASONS,
    METADATA_COLUMNS,
)

from backend.experiments.v2.build_dataset import (
    OUTPUT_FILE,
)


def validate_dataset():

    v1 = pd.read_csv(DATASET_PATH)
    v2 = pd.read_csv(OUTPUT_FILE)

    v1 = v1[
        v1["season"].isin(DEVELOPMENT_SEASONS)
    ].copy()

    assert len(v2) == 2660
    assert len(v2.columns) == 495
    assert not v2["match_id"].duplicated().any()
    assert not v2.columns.duplicated().any()

    assert set(v2["season"]) == set(
        DEVELOPMENT_SEASONS
    )

    assert v2.groupby("season").size().eq(380).all()

    assert set(v2["match_id"]) == set(v1["match_id"])

    assert set(v2["target"]) == {0, 1, 2}

    print("[OK] Estrutura do dataset")
    print("[OK] Temporadas de desenvolvimento")
    print("[OK] Identificadores e classes")

    v1 = v1.sort_values(
        "match_id"
    ).reset_index(drop=True)

    v2 = v2.sort_values(
        "match_id"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        v1,
        v2[v1.columns],
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )

    print("[OK] Dados originais da V1 preservados")

    features = [
        c for c in v2.columns
        if c not in METADATA_COLUMNS
    ]

    new_features = [
        c for c in features
        if c not in v1.columns
    ]

    assert len(features) == 488
    assert len(new_features) == 243

    assert not v2[
        METADATA_COLUMNS
    ].isna().any().any()

    assert all(
        pd.api.types.is_numeric_dtype(v2[c])
        for c in features
    )

    values = v2[features].to_numpy(dtype=float)

    assert not np.isinf(values).any()

    print("[OK] Features numericas e sem infinitos")

    empty = [
        c for c in features
        if v2[c].isna().all()
    ]

    constant = [
        c for c in features
        if v2[c].nunique(dropna=True) == 1
    ]

    print()
    print("Features totalmente ausentes:", len(empty))
    print("Features constantes:", len(constant))

    if empty:
        print(empty)

    if constant:
        print(constant)

    print()
    print("COMPLETUDE POR TEMPORADA")

    for season, group in v2.groupby("season"):

        completeness = (
            1 - group[features].isna().to_numpy().mean()
        ) * 100

        print(f"{season}: {completeness:.2f}%")

    print()
    print("VALIDACAO ESTRUTURAL CONCLUIDA")


if __name__ == "__main__":
    validate_dataset()