import re
import unicodedata


TEAM_ALIASES = {
    "bournemouth": "Bournemouth",
    "arsenal": "Arsenal",
    "aston villa": "Aston Villa",
    "brentford": "Brentford",
    "brighton": "Brighton & Hove Albion",
    "brighton and hove albion": "Brighton & Hove Albion",
    "chelsea": "Chelsea",
    "coventry": "Coventry City",
    "coventry city": "Coventry City",
    "crystal palace": "Crystal Palace",
    "everton": "Everton",
    "fulham": "Fulham",
    "hull": "Hull City",
    "hull city": "Hull City",
    "ipswich": "Ipswich Town",
    "ipswich town": "Ipswich Town",
    "leeds": "Leeds United",
    "leeds united": "Leeds United",
    "liverpool": "Liverpool",
    "man city": "Manchester City",
    "manchester city": "Manchester City",
    "man utd": "Manchester United",
    "man united": "Manchester United",
    "manchester united": "Manchester United",
    "newcastle": "Newcastle United",
    "newcastle united": "Newcastle United",
    "nottm forest": "Nottingham Forest",
    "nottingham forest": "Nottingham Forest",
    "sunderland": "Sunderland",
    "spurs": "Tottenham Hotspur",
    "tottenham": "Tottenham Hotspur",
    "tottenham hotspur": "Tottenham Hotspur",

    # Equipes de temporadas anteriores
    "burnley": "Burnley",
    "cardiff": "Cardiff City",
    "cardiff city": "Cardiff City",
    "huddersfield": "Huddersfield Town",
    "huddersfield town": "Huddersfield Town",
    "leicester": "Leicester City",
    "leicester city": "Leicester City",
    "luton": "Luton Town",
    "luton town": "Luton Town",
    "middlesbrough": "Middlesbrough",
    "norwich": "Norwich City",
    "norwich city": "Norwich City",
    "sheffield utd": "Sheffield United",
    "sheffield united": "Sheffield United",
    "southampton": "Southampton",
    "stoke": "Stoke City",
    "stoke city": "Stoke City",
    "swansea": "Swansea City",
    "swansea city": "Swansea City",
    "watford": "Watford",
    "west brom": "West Bromwich Albion",
    "west bromwich albion": "West Bromwich Albion",
    "west ham": "West Ham United",
    "west ham united": "West Ham United",
    "wolves": "Wolverhampton Wanderers",
    "wolverhampton": "Wolverhampton Wanderers",
    "wolverhampton wanderers": "Wolverhampton Wanderers",
}


def normalize_key(name):
    """Transforma o nome em uma chave padronizada."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Nome de equipe invalido.")

    name = unicodedata.normalize("NFKD", name)

    name = "".join(
        char for char in name
        if not unicodedata.combining(char)
    )

    name = name.lower().strip()
    name = name.replace("&", " and ")
    name = name.replace("'", "")
    name = name.replace("’", "")

    # Remove FC e AFC
    name = re.sub(r"\b(?:afc|fc)\b", "", name)

    # Remove caracteres especiais
    name = re.sub(r"[^a-z0-9\s]", " ", name)

    # Remove espacos duplicados
    name = " ".join(name.split())

    return name


def normalize_team(name):
    """Retorna o nome oficial usado pelo PredictGoal."""

    key = normalize_key(name)

    if key not in TEAM_ALIASES:
        raise ValueError(
            f"Equipe nao reconhecida: {name}"
        )

    return TEAM_ALIASES[key]
