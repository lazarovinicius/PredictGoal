from pathlib import Path
from io import BytesIO
import unicodedata
import requests
from PIL import Image

from backend.preprocessing.team_names import TEAM_ALIASES


PASTA = (
    Path(__file__).resolve().parent
    / "frontend"
    / "assets"
    / "escudos"
)

PASTA.mkdir(parents=True, exist_ok=True)

REPOSITORIO = "luukhopman/football-logos"

API = (
    f"https://api.github.com/repos/"
    f"{REPOSITORIO}/git/trees/master?recursive=1"
)


def normalizar(nome):

    nome = unicodedata.normalize("NFKD", nome)

    nome = "".join(
        c for c in nome
        if not unicodedata.combining(c)
    )

    nome = nome.lower().strip()
    nome = nome.replace("&", "and")

    return nome.replace(" ", "_")


ALIASES = {
    "Bournemouth": ["AFC Bournemouth"],
    "Brighton & Hove Albion": ["Brighton"],
    "Hull City": ["Hull City AFC"],
    "Leeds United": ["Leeds United FC"],
    "Newcastle United": ["Newcastle United FC"],
    "Tottenham Hotspur": ["Tottenham"],
    "Wolverhampton Wanderers": ["Wolves"],
    "Cardiff City": ["Cardiff", "Cardiff City FC"],
    "Huddersfield Town": ["Huddersfield", "Huddersfield Town AFC"],
    "Middlesbrough": ["Middlesbrough FC", "Boro"],
    "Norwich City": ["Norwich", "Norwich City FC"],
    "Stoke City": ["Stoke", "Stoke City FC"],
    "Swansea City": ["Swansea", "Swansea City AFC"],
    "West Bromwich Albion": ["West Brom", "West Bromwich", "WBA"],
}


sessao = requests.Session()

resposta = sessao.get(API, timeout=60)
resposta.raise_for_status()

arquivos = resposta.json()["tree"]

imagens = {}

for arquivo in arquivos:

    caminho = arquivo["path"]

    if not caminho.lower().endswith(".png"):
        continue

    chave = normalizar(Path(caminho).stem)

    imagens.setdefault(chave, []).append(caminho)


times = sorted(set(TEAM_ALIASES.values()))

baixados = 0
existentes = 0
falhas = []

for time in times:

    destino = PASTA / f"{normalizar(time)}.png"

    if destino.exists():
        print(f"[EXISTENTE] {time}")
        existentes += 1
        continue

    nomes = [
        time,
        f"{time} FC",
        f"{time} AFC",
        *ALIASES.get(time, []),
    ]

    candidatos = []

    for nome in nomes:
        candidatos.extend(
            imagens.get(normalizar(nome), [])
        )



    if not candidatos:
        print(f"[NAO ENCONTRADO] {time}")
        falhas.append(time)
        continue

    candidatos.sort(
        key=lambda caminho: (
            "premier" not in caminho.lower(),
            caminho,
        )
    )

    caminho = candidatos[0]

    url = (
        f"https://raw.githubusercontent.com/"
        f"{REPOSITORIO}/master/{caminho}"
    )

    try:

        resposta = sessao.get(url, timeout=30)
        resposta.raise_for_status()

        with Image.open(BytesIO(resposta.content)) as img:

            img = img.convert("RGBA")
            img.thumbnail((256, 256))

            img.save(destino, format="PNG")

        baixados += 1

        print(f"[OK] {time}")

    except Exception as erro:

        print(f"[ERRO] {time}: {erro}")
        falhas.append(time)


print("\n" + "=" * 45)
print("RESULTADO DO DOWNLOAD")
print("=" * 45)

print(f"Total de clubes: {len(times)}")
print(f"Baixados: {baixados}")
print(f"Ja existentes: {existentes}")
print(f"Falhas: {len(falhas)}")

if falhas:

    print("\nEscudos pendentes:")

    for time in falhas:
        print(f"- {time}")