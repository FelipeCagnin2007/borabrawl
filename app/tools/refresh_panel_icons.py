"""Refresh the dashboard's locally served BrawlAPI icon sheet."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from brawl_ball_catalog import brawler_key, load_catalog
from circuit_policy import save_json


API = "https://api.brawlapi.com/v1/"
CDN = "cdn.brawlify.com"
OUTPUT = Path(__file__).resolve().parents[1] / "borabrawl_web/static/game-icons"
MODE_IDS = {
    "brawl-ball": 48000005, "showdown-trio": 48000038, "gem-grab": 48000000, "knockout": 48000020,
    "hot-zone": 48000017, "bounty": 48000003, "heist": 48000002,
}
CELL_SIZE = 64
COLUMNS = 12


def read(url):
    with urlopen(Request(url, headers={"User-Agent": "BoraBrawl dashboard"}), timeout=12) as response:
        return response.read()


def sources():
    brawlers = json.loads(read(API + "brawlers.json"))["list"]
    modes = {item["id"]: item for item in json.loads(read(API + "gamemodes.json"))["list"]}
    names_by_id = {item.id: item.name for item in load_catalog().roster()}
    characters = {}
    for row in brawlers:
        name = brawler_key(normalize("NFKD", names_by_id.get(row["id"], row["name"])))
        characters[name] = (row.get("imageUrl2"), row.get("imageUrl"))
    events = {key: (modes[code]["imageUrl"],) for key, code in MODE_IDS.items()}
    return {"modes": events, "brawlers": characters}


def download(entry):
    group, name, urls = entry
    failure = None
    for url in dict.fromkeys(url for url in urls if isinstance(url, str)):
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != CDN or not parsed.path.endswith(".png"):
            continue
        try:
            with Image.open(BytesIO(read(url))) as image:
                extent = CELL_SIZE - (4 if group == "modes" else 0)
                return ImageOps.contain(image.convert("RGBA"), (extent, extent), Image.Resampling.LANCZOS)
        except (OSError, ValueError) as error:
            failure = error
    raise RuntimeError(f"Ícone indisponível na BrawlAPI · {name}") from failure


def refresh(output):
    catalog = sources()
    entries = [(group, name, catalog[group][name]) for group in catalog for name in sorted(catalog[group])]
    rows = (len(entries) + COLUMNS - 1) // COLUMNS
    sheet = Image.new("RGBA", (COLUMNS * CELL_SIZE, rows * CELL_SIZE))
    cells = {group: {} for group in catalog}
    with ThreadPoolExecutor(max_workers=6) as workers:
        for index, ((group, name, _), image) in enumerate(zip(entries, workers.map(download, entries))):
            x, y = index % COLUMNS, index // COLUMNS
            cells[group][name] = [x, y]
            sheet.alpha_composite(image, (x * CELL_SIZE + (CELL_SIZE - image.width) // 2,
                                          y * CELL_SIZE + (CELL_SIZE - image.height) // 2))
    packed = BytesIO()
    sheet.save(packed, format="WEBP", lossless=True, method=4)
    content = packed.getvalue()
    filename = sha256(content).hexdigest()[:16] + ".webp"
    output.mkdir(parents=True, exist_ok=True)
    destination = output / filename
    if not destination.exists() or destination.read_bytes() != content:
        with TemporaryDirectory(dir=output) as folder:
            staged = Path(folder) / filename
            staged.write_bytes(content)
            staged.replace(destination)
    manifest = {"source": API, "sheet": filename, "columns": COLUMNS, "rows": rows, **cells}
    save_json(output / "catalog.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    refreshed = refresh(args.output)
    print(f"{len(refreshed['brawlers'])} brawlers e {len(refreshed['modes'])} eventos no painel.")
