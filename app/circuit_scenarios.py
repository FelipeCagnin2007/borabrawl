"""Replay links and synthetic game positions for the observed tactical situations."""

from circuit_rules import BALL, BOUNTY, GEMS, HEIST, KNOCKOUT, TRIO, ZONE


_CUP = "https://www.youtube.com/watch?v=ExT7-Aqo6UM&t="
_SEMI = "https://www.youtube.com/watch?v=EIxoKbdGWNw&t="
CLIPS = {
    BALL: (_SEMI + "930s", "HMBLE distribui o ataque em faixas antes de abrir o placar", "torneio"),
    TRIO: ("https://www.youtube.com/watch?v=fekuWLzZuJU&t=110s",
           "As duas equipes restantes perdem espaço conforme o gás fecha", "fila pública"),
    GEMS: (_CUP + "140s", "SK perde gemas depois de abrir a contagem", "torneio"),
    KNOCKOUT: (_CUP + "1210s", "As equipes disputam ângulos separados atrás das paredes", "torneio"),
    ZONE: (_CUP + "1000s", "A zona está disputada e parcialmente coberta por dano em área", "torneio"),
    BOUNTY: (_CUP + "770s", "HMBLE defende uma vantagem curta nos segundos finais", "torneio"),
    HEIST: (_SEMI + "100s", "O corredor de ataque ao cofre concentra a pressão", "torneio"),
}
_EDGAR = "https://www.youtube.com/watch?v=8_4JChSCPG4"
WORLD_FINAL = "https://www.youtube.com/watch?v=CEEFBI6bI5w"
WORLD_MAPS = {
    GEMS: "Hard Rock Mine", BALL: "Pinhole Punt", BOUNTY: "Layer Cake",
    ZONE: "Open Business", KNOCKOUT: "Out in the Open", HEIST: "Safe Zone",
}


def role_opening(mode, brawler):
    """Use normalized arena geometry. Positions and HP are experimental inputs."""
    url, observation, source = CLIPS[mode]
    hero = (474, 277)
    allies = [(389, 270), (568, 313)]
    enemies = [(489, 160), (629, 134), (282, 109)]
    walls = [(407, 202, 58, 25), (540, 183, 52, 24)]
    extras = {}
    ammo = 3
    if mode == BALL:
        extras["ball"] = (510, 139)
        enemies = [(512, 174), (402, 88), (710, 130)]
        if brawler == "darryl":
            hero, extras["ball"], allies[1] = (596, 347), (654, 131), (625, 183)
            enemies = [(413, 178), (380, 105), (319, 122)]
        if brawler == "elprimo":
            hero = (488, 235)
            enemies[0] = (501, 319)
            extras["carrier"] = 3
    elif mode == TRIO:
        enemies = [(486, 172), (654, 156), (307, 142)]
        allies[1] = (541, 230)
        extras.update(pickups=((527, 243), (424, 197)), elapsed=28, absent_teams=(2, 3))
        if brawler == "carl":
            ammo = 0
            extras["pickups"] = ((556, 255),)
    elif mode == GEMS:
        allies[1] = (556, 336)
        extras.update(pickups=((542, 246), (496, 224)), gems=0 if brawler in {"ash", "8bit"} else 2)
        if brawler == "ash":
            extras["ally_gems"] = (1, 10)
        else:
            enemies = [(308, 121), (643, 106), (293, 187)]
            ammo = 0
    elif mode == KNOCKOUT:
        if brawler == "carl":
            ammo = 0
            walls = [(454, 214, 42, 22)]
            enemies = [(487, 174), (662, 102), (259, 97)]
        elif brawler == "darryl":
            hero, allies[1] = (607, 330), (607, 180)
            enemies = [(648, 126), (388, 129), (284, 129)]
    elif mode == ZONE:
        hero = (491, 300)
        allies[1] = (545, 273)
        enemies = [(410, 151), (641, 111), (276, 135)]
        extras.update(zones=((494, 266),), area=(440, 238))
    elif mode == BOUNTY:
        extras.update(score=(5, 3), elapsed=29)
    elif mode == HEIST:
        hero = (527, 134) if brawler != "carl" else (474, 316)
        if brawler == "carl":
            enemies[0], allies[1] = (505, 384), (545, 365)
            walls = [(480, 348, 24, 15)]
        else:
            allies[1] = (566, 150)
            enemies = [(318, 144), (333, 328), (668, 305)]
        extras["safes"] = (.69, .54)
    return {
        "scenario": f"{mode}/{brawler}", "clip": url, "source": source, "observation": observation,
        "extra_clip": _EDGAR if brawler == "edgar" else None, "walls": walls,
        "own": ((hero, .84, ammo, True),),
        "allies": tuple((point, .42 if mode == ZONE and index == 1 else .78, 2, False)
                        for index, point in enumerate(allies)),
        "enemies": tuple((point, .30 if index == 0 else .82, 0 if index == 0 else 2, False)
                         for index, point in enumerate(enemies)),
        **extras,
    }


def practice_openings(mode, brawler):
    """Synthetic variations of the annotated situation for the search split."""
    original = role_opening(mode, brawler)
    position, _, ammo, charged = original["own"][0]
    routes = (
        ("abertura", 0, .85, ammo, charged, (0, 0)),
        ("disputa-lateral", 5, .82, 2, True, (-13, 4)),
        ("vantagem", 16, .72, 2, False, (18, -6)),
        ("desvantagem", 20, .59, 1, False, (-25, 10)),
        ("retomada", 25, .80, 3, True, (17, 16)),
        ("fim", 36, .64, 1, True, (0, -16)),
    )
    cases = []
    for phase, elapsed, health, cartridges, ready, (dx, dy) in routes:
        case = {**original, "scenario": f"{mode}/{brawler}/{phase}", "elapsed": elapsed,
                "own": (((position[0] + dx, position[1] + dy), health, cartridges, ready),),
                "world_final": WORLD_FINAL if mode in WORLD_MAPS else None, "world_map": WORLD_MAPS.get(mode)}
        if mode == TRIO:
            case["absent_teams"] = (2, 3) if phase == "fim" else (3,) if elapsed >= 20 else ()
        if phase == "desvantagem":
            if "score" in case:
                case["score"] = tuple(reversed(case["score"]))
            if "safes" in case:
                case["safes"] = (.39, .67)
        if phase == "abertura":
            case.pop("carrier", None)
            case.pop("ally_gems", None)
            case.pop("area", None)
        cases.append(case)
    return tuple(cases)
