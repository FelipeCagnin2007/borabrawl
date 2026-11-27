"""Event definitions and evidence rules for the top-three circuit."""

from dataclasses import dataclass


BALL = "brawl-ball"
TRIO = "showdown-trio"
GEMS = "gem-grab"
KNOCKOUT = "knockout"
ZONE = "hot-zone"
BOUNTY = "bounty"
HEIST = "heist"
CIRCUIT = "top3-v1"
SERIES_LENGTH = 2


@dataclass(frozen=True)
class EventSpec:
    title: str
    brawlers: tuple[str, ...]
    labels: tuple[str, ...]


EVENTS = {
    BALL: EventSpec("Fute-Brawl", ("darryl", "edgar", "elprimo"), ("FUTEBRAWL", "BRAWLBALL", "BALONBRAWL")),
    TRIO: EventSpec("Combate Triplo", ("shelly", "edgar", "carl"), (
        "COMBATETRIPLO", "COMBATEATRES", "TRIOSHOWDOWN", "SHOWDOWNTRIO", "SUPERVIVENCIATRIO",
    )),
    GEMS: EventSpec("Pique-Gema", ("ash", "8bit", "carl"), ("PIQUEGEMA", "GEMGRAB", "ATRAPAGEMAS")),
    KNOCKOUT: EventSpec("Nocaute", ("najia", "carl", "darryl"), ("NOCAUTE", "KNOCKOUT", "NOQUEO")),
    ZONE: EventSpec("Zona Estratégica", ("ash", "poco", "jessie"), ("ZONAESTRATEGICA", "HOTZONE", "ZONARESTRINGIDA")),
    BOUNTY: EventSpec("Caça-Estrelas", ("najia", "8bit", "carl"), ("CACAESTRELAS", "BOUNTY", "CAZARESTELAR")),
    HEIST: EventSpec("Roubo", ("jessie", "8bit", "carl"), ("ROUBO", "HEIST", "ATRACO")),
}
TEAM_MODES = frozenset(EVENTS) - {TRIO}
SELECTED = tuple(dict.fromkeys(brawler for spec in EVENTS.values() for brawler in spec.brawlers))


def qualifying_failure(mode, row):
    if row.get("confirmed") is not True or row.get("started") is False:
        return "Resultado inconclusivo"
    if row.get("combat_mode") not in {None, "active"}:
        return "Estratégia de combate inativa"
    if row.get("result") != ("1st" if mode == TRIO else "victory"):
        return "Resultado diferente da meta"
    if mode == BALL:
        goals = row.get("own_goals")
        if type(goals) is not int or goals < 0:
            return "Autoria do gol inconclusiva"
        return "Vitória sem gol próprio" if goals == 0 else ""
    if mode == GEMS:
        gems = row.get("own_gems_collected")
        if row.get("gems_confirmed") is not True or type(gems) is not int or gems < 0:
            return "Coleta de gema inconclusiva"
        if gems == 0:
            return "Vitória sem coleta própria"
        return "Apoio da equipe inconclusivo" if row.get("gem_support") is not True else ""
    if mode in {TRIO, KNOCKOUT, BOUNTY}:
        stats = row.get("statistics") or {}
        kills, deaths = stats.get("eliminations"), stats.get("deaths")
        if row.get("statistics_confirmed") is not True or type(kills) is not int or type(deaths) is not int:
            return "Abates ou mortes inconclusivos"
        if min(kills, deaths) < 0:
            return "Abates ou mortes inconclusivos"
        if deaths or row.get("respawns_seen", 0):
            return "Morte do brawler"
        if mode != KNOCKOUT and not kills:
            return "Vitória sem abate próprio"
    return ""


def series_complete(mode, pair):
    return len(pair) == SERIES_LENGTH and (
        mode != KNOCKOUT or any(row["statistics"]["eliminations"] for row in pair)
    )
