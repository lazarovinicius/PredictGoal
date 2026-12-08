import json
from datetime import date
import hashlib
from datetime import datetime, timezone
import pandas as pd

from backend.collectors.openfootball import (
    BASE_DIR,
    CONFIG,
    extract_score,
)

from backend.collectors.open_matchday import (
    DATA_DIR as MATCHDAY_DIR,
    SEASON_CODE,
    STATS_COLUMNS,
    validate_data,
)

from backend.preprocessing.correct_data import (
    CORRECTED_DIR,
)

from backend.preprocessing.team_names import (
    normalize_team,
)

from backend.preprocessing.build_dataset import (
    create_match_id,
    get_result,
    get_target,
)


CURRENT_SEASON = int(
    CONFIG.get("CURRENT_SEASON", 2026)
)

SEASON = (
    f"{CURRENT_SEASON}-"
    f"{(CURRENT_SEASON + 1) % 100:02d}"
)

OUTPUT_DIR = (
    BASE_DIR
    / CONFIG.get(
        "DATA_PROCESSED_DIR",
        "data/processed",
    )
    / "premier_league"
)

HISTORICAL_PATH = (
    OUTPUT_DIR / "historical_matches.csv"
)

RESULTS_PATH = (
    MATCHDAY_DIR / f"results_{SEASON_CODE}.csv"
)

FIXTURES_PATH = (
    MATCHDAY_DIR / f"fixtures_{SEASON_CODE}.csv"
)

OPENFOOTBALL_PATH = (
    CORRECTED_DIR / f"{SEASON}.json"
)

MATCHES_OUTPUT = (
    OUTPUT_DIR / "operational_matches.csv"
)

STATISTICS_OUTPUT = (
    OUTPUT_DIR / "operational_statistics.csv"
)

AUDIT_OUTPUT = (
    OUTPUT_DIR / "operational_audit.json"
)

def load_historical_matches():
    """Carrega a base historica preservada."""

    df = pd.read_csv(HISTORICAL_PATH)

    required_columns = {
        "match_id",
        "season",
        "date",
        "round",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
        "result",
        "target",
        "status",
        "source",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Colunas historicas ausentes: {missing}"
        )

    if df.empty:
        raise ValueError("Base historica vazia.")

    df["date"] = pd.to_datetime(
        df["date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    if df[list(required_columns)].isna().any().any():
        raise ValueError(
            "Dados historicos incompletos."
        )

    if df["match_id"].duplicated().any():
        raise ValueError(
            "Partidas historicas duplicadas."
        )

    if not df["status"].eq("finished").all():
        raise ValueError(
            "Historico com partidas nao concluidas."
        )

    if not df["season"].lt(SEASON).all():
        raise ValueError(
            "Temporada atual encontrada no historico."
        )

    return df.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)


def load_matchday_data():
    """Carrega os arquivos locais do Open Matchday."""

    results = pd.read_csv(RESULTS_PATH)
    fixtures = pd.read_csv(FIXTURES_PATH)

    summary = validate_data(results, fixtures)

    for df in (results, fixtures):

        df["home"] = df["home"].map(
            normalize_team
        )

        df["away"] = df["away"].map(
            normalize_team
        )

        df["date"] = pd.to_datetime(
            df["date"],
            format="%Y-%m-%d",
            errors="raise",
        )

    return results, fixtures, summary


def load_openfootball_matches():
    """Carrega a temporada atual do OpenFootball."""

    with OPENFOOTBALL_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    matches = {}

    for match in data["matches"]:

        home = normalize_team(match["team1"])
        away = normalize_team(match["team2"])

        key = (home, away)

        if key in matches:
            raise ValueError(
                f"Partida duplicada: {key}"
            )

        matches[key] = {
            "date": pd.to_datetime(
                match["date"],
                format="%Y-%m-%d",
                errors="raise",
            ),
            "score": extract_score(match),
            "round": int(
                match["round"].split()[-1]
            ),
        }

    if len(matches) != 380:
        raise ValueError(
            "Calendario OpenFootball incompleto."
        )

    return matches

def reconcile_sources(results, fixtures, openfootball):
    """Compara as fontes locais da temporada atual."""

    matchday = {}

    for df, finished in (
        (results, True),
        (fixtures, False),
    ):
        for row in df.to_dict("records"):

            key = (row["home"], row["away"])

            if key in matchday:
                raise ValueError(
                    f"Partida duplicada: {key}"
                )

            score = (
                (
                    int(row["ft_home"]),
                    int(row["ft_away"]),
                )
                if finished
                else None
            )

            matchday[key] = {
                "date": row["date"],
                "round": int(row["gw"]),
                "score": score,
            }

    keys_of = set(openfootball)
    keys_md = set(matchday)

    common = keys_of & keys_md

    audit = {
        "openfootball_matches": len(keys_of),
        "matchday_matches": len(keys_md),
        "matching_matches": len(common),
        "only_openfootball": sorted(
            keys_of - keys_md
        ),
        "only_matchday": sorted(
            keys_md - keys_of
        ),
        "matching_scores": 0,
        "date_differences": [],
        "round_differences": [],
        "score_differences": [],
        "recovered_results": [],
        "missing_results": [],
    }

    for key in sorted(common):

        of = openfootball[key]
        md = matchday[key]

        match_id = create_match_id(
            SEASON, key[0], key[1]
        )

        if of["date"] != md["date"]:
            audit["date_differences"].append({
                "match_id": match_id,
                "openfootball": str(
                    of["date"].date()
                ),
                "matchday": str(
                    md["date"].date()
                ),
            })

        if of["round"] != md["round"]:
            audit["round_differences"].append({
                "match_id": match_id,
                "openfootball": of["round"],
                "matchday": md["round"],
            })

        if of["score"] is not None:

            if md["score"] is None:
                audit["missing_results"].append(
                    match_id
                )

            elif of["score"] != md["score"]:
                audit["score_differences"].append({
                    "match_id": match_id,
                    "openfootball": of["score"],
                    "matchday": md["score"],
                })

            else:
                audit["matching_scores"] += 1

        elif md["score"] is not None:
            audit["recovered_results"].append(
                match_id
            )

    return audit

def build_current_matches(
    results,
    fixtures,
    openfootball,
    audit,
):
    """Constroi registros operacionais provisórios."""

    blocking_conflicts = [
        "only_openfootball",
        "only_matchday",
        "score_differences",
        "round_differences",
        "missing_results",
    ]

    for conflict in blocking_conflicts:
        if audit[conflict]:
            raise ValueError(
                f"Conflito encontrado: {conflict}"
            )

    records = []
    today = date.today()

    for df, finished in (
        (results, True),
        (fixtures, False),
    ):
        for row in df.to_dict("records"):

            home = row["home"]
            away = row["away"]

            key = (home, away)
            of = openfootball[key]

            match_date = row["date"]
            original_date = of["date"]

            home_goals = None
            away_goals = None
            total_goals = None
            result = None
            target = None

            if finished:

                home_goals = int(row["ft_home"])
                away_goals = int(row["ft_away"])

                total_goals = (
                    home_goals + away_goals
                )

                result = get_result(
                    home_goals,
                    away_goals,
                )

                target = get_target(result)
                status = "finished"

            elif match_date.date() > today:
                status = "scheduled"

            elif match_date.date() == today:
                status = "today"

            else:
                status = "pending_result"

            record = {
                "match_id": create_match_id(
                    SEASON, home, away
                ),
                "season": SEASON,
                "date": match_date,
                "original_date": original_date,
                "date_corrected": False,
                "date_conflict": (
                    match_date != original_date
                ),
                "round": int(row["gw"]),
                "home_team": home,
                "away_team": away,
                "home_goals": home_goals,
                "away_goals": away_goals,
                "total_goals": total_goals,
                "result": result,
                "target": target,
                "status": status,
                "source": "open_matchday",
                "upstream_source": row.get(
                    "source"
                ),
                "time": row.get("time"),
                "date_source": "open_matchday",
                "provisional": True,
            }

            records.append(record)

    current = pd.DataFrame(records)

    if len(current) != 380:
        raise ValueError(
            "Quantidade incorreta de partidas."
        )

    if current["match_id"].duplicated().any():
        raise ValueError(
            "Identificadores duplicados."
        )

    integer_columns = [
        "home_goals",
        "away_goals",
        "total_goals",
        "target",
    ]

    for column in integer_columns:
        current[column] = current[column].astype(
            "Int64"
        )

    return current.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

def build_complementary_statistics(results):
    """Constroi a base de estatisticas complementares."""

    statistics_columns = [
        *STATS_COLUMNS,
        "ht_home",
        "ht_away",
    ]

    records = []

    for row in results.to_dict("records"):

        record = {
            "match_id": create_match_id(
                SEASON,
                row["home"],
                row["away"],
            ),
            "season": SEASON,
            "date": row["date"],
            "home_team": row["home"],
            "away_team": row["away"],
            "source": "open_matchday",
            "upstream_source": row["source"],
            "provisional": True,
        }

        for column in statistics_columns:
            value = row[column]

            if pd.isna(value):
                record[column] = None
            else:
                record[column] = value

        records.append(record)

    df = pd.DataFrame(records)

    if df["match_id"].duplicated().any():
        raise ValueError(
            "Estatisticas duplicadas."
        )

    for column in statistics_columns:

        values = pd.to_numeric(
            df[column],
            errors="raise",
        )

        valid = values.dropna()

        if (
            (valid < 0).any()
            or (valid % 1 != 0).any()
        ):
            raise ValueError(
                f"Estatistica invalida: {column}"
            )

        df[column] = values.astype("Int64")

    for side in ("home", "away"):

        invalid = (
            df[f"{side}_target"]
            > df[f"{side}_shots"]
        ).fillna(False)

        if invalid.any():
            raise ValueError(
                f"Finalizacoes inconsistentes: {side}"
            )

    df["available_statistics"] = (
        df[statistics_columns]
        .notna()
        .sum(axis=1)
    )

    df["statistics_completeness"] = (
        df["available_statistics"]
        / len(statistics_columns)
    )

    return df.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)

def combine_operational_matches(historical, current):
    """Integra historico e temporada atual."""

    historical = historical.copy()
    current = current.copy()

    historical["date_conflict"] = False
    historical["upstream_source"] = None
    historical["time"] = None
    historical["date_source"] = "openfootball"
    historical["provisional"] = False

    combined = pd.concat(
        [historical, current],
        ignore_index=True,
    )

    combined["original_date"] = pd.to_datetime(
        combined["original_date"],
        errors="raise",
    )

    for column in (
        "home_goals",
        "away_goals",
        "total_goals",
        "target",
    ):
        combined[column] = combined[column].astype(
            "Int64"
        )

    if combined["match_id"].duplicated().any():
        raise ValueError(
            "Partidas operacionais duplicadas."
        )

    if len(combined) != len(historical) + 380:
        raise ValueError(
            "Quantidade incorreta de partidas."
        )

    return combined.sort_values(
        ["date", "match_id"]
    ).reset_index(drop=True)


def validate_operational_dataset(matches, statistics):
    """Valida a integridade da base operacional."""

    finished = matches[
        matches["status"] == "finished"
    ]

    pending = matches[
        matches["status"] != "finished"
    ]

    result_columns = [
        "home_goals",
        "away_goals",
        "total_goals",
        "result",
        "target",
    ]

    if finished[result_columns].isna().any().any():
        raise ValueError(
            "Partidas concluidas sem resultado."
        )

    if pending[result_columns].notna().any().any():
        raise ValueError(
            "Partidas pendentes com resultado."
        )

    current_finished = finished[
        finished["season"] == SEASON
    ]

    if set(statistics["match_id"]) != set(
        current_finished["match_id"]
    ):
        raise ValueError(
            "Estatisticas sem correspondencia."
        )

    merged = statistics.merge(
        current_finished[
            ["match_id", "home_goals", "away_goals"]
        ],
        on="match_id",
        validate="one_to_one",
    )

    for side in ("home", "away"):

        invalid = (
            merged[f"ht_{side}"]
            > merged[f"{side}_goals"]
        ).fillna(False)

        if invalid.any():
            raise ValueError(
                f"Placar de intervalo invalido: {side}"
            )

    return {
        "total_matches": len(matches),
        "finished_matches": len(finished),
        "pending_matches": len(pending),
        "statistics_matches": len(statistics),
        "seasons": int(matches["season"].nunique()),
        "date_conflicts": int(
            matches["date_conflict"].sum()
        ),
        "provisional_matches": int(
            matches["provisional"].sum()
        ),
        "duplicates": int(
            matches["match_id"].duplicated().sum()
        ),
        "validation_passed": True,
    }

def calculate_file_hash(path):
    """Calcula o SHA-256 de um arquivo."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def build_operational_audit(
    matches,
    statistics,
    reconciliation,
    validation,
):
    """Gera o relatorio de auditoria operacional."""

    input_files = {
        "historical": HISTORICAL_PATH,
        "open_matchday_results": RESULTS_PATH,
        "open_matchday_fixtures": FIXTURES_PATH,
        "openfootball": OPENFOOTBALL_PATH,
    }

    files = {}

    for name, path in input_files.items():

        files[name] = {
            "path": str(
                path.relative_to(BASE_DIR)
            ),
            "size_bytes": path.stat().st_size,
            "sha256": calculate_file_hash(path),
        }

    report = {
        "schema_version": "1.0.0",
        "project": "PredictGoal",
        "league": "Premier League",
        "current_season": SEASON,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "input_files": files,
        "validation": validation,
        "reconciliation": reconciliation,
        "statistics": {
            "matches": len(statistics),
            "average_completeness": float(
                statistics[
                    "statistics_completeness"
                ].mean()
            ),
        },
        "status_distribution": {
            str(key): int(value)
            for key, value in matches[
                "status"
            ].value_counts().items()
        },
        "governance": {
            "provisional": True,
            "publication_authorized": False,
            "source_permissions_verified": False,
            "date_conflicts_verified": False,
            "timezone_verified": False,
            "historical_dataset_modified": False,
            "scientific_model_modified": False,
        },
        "limitations": [
            "Permissoes da fonte complementar pendentes.",
            "Divergencias de datas nao verificadas.",
            "Fuso horario dos jogos nao confirmado.",
            "Estatisticas complementares incompletas.",
            "Dados atuais sujeitos a atualizacoes.",
        ],
    }

    json.dumps(
        report,
        ensure_ascii=False,
        allow_nan=False,
    )

    return report

def export_operational_dataset(
    matches,
    statistics,
    audit,
):
    """Exporta dados provisórios para testes locais."""

    if not audit["validation"]["validation_passed"]:
        raise ValueError(
            "Base operacional nao validada."
        )

    if audit["governance"]["publication_authorized"]:
        raise ValueError(
            "Autorizacao inesperada de publicacao."
        )

    provisional_dir = OUTPUT_DIR / "provisional"

    provisional_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    matches_path = (
        provisional_dir / MATCHES_OUTPUT.name
    )

    statistics_path = (
        provisional_dir / STATISTICS_OUTPUT.name
    )

    audit_path = (
        provisional_dir / AUDIT_OUTPUT.name
    )

    matches.to_csv(
        matches_path,
        index=False,
        encoding="utf-8",
        date_format="%Y-%m-%d",
    )

    statistics.to_csv(
        statistics_path,
        index=False,
        encoding="utf-8",
        date_format="%Y-%m-%d",
    )

    audit["output_files"] = {}

    for path in (matches_path, statistics_path):

        audit["output_files"][path.name] = {
            "size_bytes": path.stat().st_size,
            "sha256": calculate_file_hash(path),
        }

    audit_path.write_text(
        json.dumps(
            audit,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    return {
        "matches": matches_path,
        "statistics": statistics_path,
        "audit": audit_path,
    }

def build_operational_dataset():

    print("=" * 55)
    print("PREDICTGOAL - BASE OPERACIONAL")
    print("=" * 55)

    historical = load_historical_matches()

    results, fixtures, summary = (
        load_matchday_data()
    )

    openfootball = load_openfootball_matches()

    reconciliation = reconcile_sources(
        results,
        fixtures,
        openfootball,
    )

    current = build_current_matches(
        results,
        fixtures,
        openfootball,
        reconciliation,
    )

    matches = combine_operational_matches(
        historical,
        current,
    )

    statistics = build_complementary_statistics(
        results
    )

    validation = validate_operational_dataset(
        matches,
        statistics,
    )

    audit = build_operational_audit(
        matches,
        statistics,
        reconciliation,
        validation,
    )

    paths = export_operational_dataset(
        matches,
        statistics,
        audit,
    )

    print("\nRESUMO OPERACIONAL")

    for key, value in validation.items():
        print(f"{key}: {value}")

    print("\nARQUIVOS GERADOS")

    for name, path in paths.items():
        print(f"{name}: {path}")
        print(f"Tamanho: {path.stat().st_size} bytes")

    print("\nATENCAO: BASE PROVISORIA.")
    print("Publicacao nao autorizada.")
    print("\nProcessamento concluido!")


if __name__ == "__main__":
    build_operational_dataset()