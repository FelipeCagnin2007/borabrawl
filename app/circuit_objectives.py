"""Team objectives shared by the USB engine and tactical simulations."""

from dataclasses import dataclass, replace
import math

from brawl_ball_combat import Decision, decide
from circuit_rules import BOUNTY, GEMS, HEIST, KNOCKOUT, ZONE


@dataclass(frozen=True)
class Objective:
    pickups: tuple = ()
    zones: tuple = ()
    own_safe: tuple | None = None
    enemy_safe: tuple | None = None
    score: tuple | None = None
    seconds: int | None = None
    gems: int | None = None


def _lane(view, tile, path_clear):
    origin = view.own.position
    if view.allies:
        ally = min(view.allies, key=lambda item: item.position[1]).position
        sign = -1 if origin[0] < ally[0] else 1
        for side in (sign, -sign):
            lane = (ally[0] + side * tile * 1.65, ally[1] + tile * 0.50)
            if path_clear(origin, lane):
                return lane
    return None


def _nearest(origin, points):
    return min(points, key=lambda point: math.dist(origin, point), default=None)


def _safer(view, point, tile, clear):
    return all(math.dist(enemy.position, point) > tile * 3 or not clear(enemy.position, point)
               for enemy in view.enemies)


def _safe_retreat(view, tile, clear, path_clear):
    origin = view.own.position
    if not view.enemies:
        return _lane(view, tile, path_clear)
    options = ((origin[0] + x * tile, origin[1] + y * tile)
               for x, y in ((0, 1.8), (-1.8, 0.6), (1.8, 0.6), (0, -1.8)))

    def safety(point):
        isolation = min((math.dist(point, ally.position) for ally in view.allies), default=0)
        distance = min(math.dist(point, enemy.position) for enemy in view.enemies)
        covered = sum(not clear(enemy.position, point) for enemy in view.enemies)
        return distance - isolation * 0.15 + covered * tile * 3

    return max((point for point in options if path_clear(origin, point)), key=safety, default=None)


def team_decision(mode, view, objective, tile, clear, path_clear, *, tuning, **timing):
    if objective.score is not None or objective.seconds is not None:
        view = replace(view, score=objective.score, seconds=objective.seconds)
    battle = decide(view, None, tile, clear, path_clear, mode=mode, retreat_percent=tuning.retreat_percent, **timing)
    own = view.own
    origin = own.position
    lead = objective.score[0] - objective.score[1] if objective.score else 0
    late = objective.seconds is not None and objective.seconds < 24
    lane = _lane(view, tile, path_clear)
    if battle.retreat:
        return battle

    if mode == GEMS:
        if (objective.gems or 0) and (late and lead > 0 or objective.gems >= 4):
            safe = _safe_retreat(view, tile, clear, path_clear)
            return replace(battle, reason="Protegendo as gemas", move=safe, retreat=True)
        pickup = _nearest(origin, (point for point in objective.pickups
                                   if path_clear(origin, point) and _safer(view, point, tile, clear)))
        if pickup is not None and (own.fraction or 0) >= 0.40:
            return replace(battle, reason="Recolhendo gema com cobertura", move=pickup)
        if battle.action == "hold" and lane is not None:
            return Decision("Cobrindo a saída do meio", lane, relative_move=True)

    elif mode in {KNOCKOUT, BOUNTY}:
        threshold = (tuning.retreat_percent + (12 if mode == KNOCKOUT else 8)) / 100
        preserve = mode == BOUNTY and lead >= 2 and late
        if view.enemies and (preserve or own.fraction is not None and own.fraction < threshold):
            safe = _safe_retreat(view, tile, clear, path_clear)
            if safe is not None:
                return replace(battle, reason="Mantendo cobertura e saída", move=safe, retreat=True)
        if battle.action == "hold" and battle.move is None and lane is not None:
            return Decision("Mantendo ângulo com a equipe", lane, relative_move=True)

    elif mode == ZONE:
        reachable = [point for point in objective.zones if path_clear(origin, point)]
        if reachable:
            zone = min(reachable, key=lambda point: (
                math.dist(origin, point) + tile * sum(math.dist(ally.position, point) < tile * 1.5 for ally in view.allies)
            ))
            if math.dist(origin, zone) <= tile * 0.95:
                return replace(battle, reason="Sustentando a zona", move=None)
            if (own.fraction or 0) > 0.48 or _safer(view, zone, tile, clear):
                return replace(battle, reason="Rotacionando para capturar", move=zone)

    elif mode == HEIST:
        friendly, enemy = objective.own_safe, objective.enemy_safe
        threatened = friendly is not None and any(math.dist(item.position, friendly) < tile * 3.0 for item in view.enemies)
        if threatened and (lead >= 0 or enemy is None):
            return replace(battle, reason="Interceptando ataque ao cofre", move=friendly)
        if enemy is not None and own.profiles and battle.action == "hold":
            ability = own.profiles[0].attack
            distance = math.dist(origin, enemy)
            line = ability.pierces or ability.aim == "lob" or clear(origin, enemy)
            if own.ammo and own.ammo[0] and line and distance <= tile * (ability.reach - 0.2):
                action = "charge" if ability.charge else "stream" if ability.stream else "attack"
                return Decision("Pressionando o cofre", action=action, target=enemy, ability=ability, target_is_box=True)
            if _safer(view, enemy, tile, clear):
                return replace(battle, reason="Buscando linha para o cofre", move=enemy)

    return battle
