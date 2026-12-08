"""Team objectives shared by the USB engine and tactical simulations."""

from dataclasses import dataclass, replace
import math

from brawl_ball_combat import Decision, _at_distance, _danger, _effective_hp, _on_field, decide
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
    hud_visible: bool = False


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


def _covered_route(view, point, tile, clear, limit):
    origin = view.own.position
    midpoint = _at_distance(origin, point, math.dist(origin, point) * .5)
    capacity = _effective_hp(view.own) * limit
    for sample in (midpoint, point):
        danger, super_threat = _danger(sample, view.own, view.enemies, tile, clear)
        if super_threat or danger >= capacity:
            return False
    return True


def _heist_exit_lane(origin, tile, path_clear):
    x, y = origin
    offsets = ((0, -2), (-1.6, -1.4), (1.6, -1.4), (-2.3, -.6), (2.3, -.6),
               (0, -.85), (-1, -.55), (1, -.55))
    routes = ((x + dx * tile, y + dy * tile) for dx, dy in offsets)
    return next((point for point in routes if _on_field(point) and path_clear(origin, point)), None)


def team_decision(mode, view, objective, tile, clear, path_clear, *, tuning, **timing):
    if objective.score is not None or objective.seconds is not None:
        view = replace(view, score=objective.score, seconds=objective.seconds)
    battle = decide(view, None, tile, clear, path_clear, mode=mode, retreat_percent=tuning.retreat_percent, **timing)
    own = view.own
    origin = own.position
    lead = objective.score[0] - objective.score[1] if objective.score else 0
    late = objective.seconds is not None and objective.seconds < 24
    lane = _lane(view, tile, path_clear)
    specialized = tuning.objective_play
    if battle.retreat:
        return battle

    if mode == GEMS:
        countdown = specialized and objective.score and objective.score[0] >= 10 and lead > 0 and (objective.gems or 0) >= 2
        if (objective.gems or 0) and (countdown or late and lead > 0 or objective.gems >= 4):
            safe = _safe_retreat(view, tile, clear, path_clear)
            return replace(battle, reason="Protegendo as gemas na contagem" if countdown else "Protegendo as gemas",
                           move=safe, retreat=True, objective_priority=bool(specialized))
        pickup = _nearest(origin, (point for point in objective.pickups
                                   if path_clear(origin, point) and _safer(view, point, tile, clear)
                                   and (not specialized or math.dist(point, origin) < tile * 2.25
                                        or (own.fraction or 0) >= .65 and not own.taking_damage
                                        or _covered_route(view, point, tile, clear, .53))))
        if pickup is not None and (own.fraction or 0) >= 0.40:
            return replace(battle, reason="Recolhendo gema com cobertura", move=pickup)
        if battle.action == "hold" and lane is not None:
            return Decision("Cobrindo a saída do meio", lane, relative_move=True)

    elif mode in {KNOCKOUT, BOUNTY}:
        threshold = (tuning.retreat_percent + (12 if mode == KNOCKOUT else 8)) / 100
        preserve = mode == BOUNTY and lead >= 2 and (late or specialized and objective.seconds is not None
                                                     and objective.seconds <= 42)
        if view.enemies and (preserve or own.fraction is not None and own.fraction < threshold):
            safe = _safe_retreat(view, tile, clear, path_clear)
            if safe is not None:
                return replace(battle, reason="Mantendo cobertura e saída", move=safe, retreat=True)
        if (specialized and mode == KNOCKOUT and view.enemies and battle.action == "hold" and lane is not None
                and (battle.move is None or not _covered_route(view, battle.move, tile, clear, .30))
                and _on_field(lane) and _covered_route(view, lane, tile, clear, .27)):
            return Decision("Abrindo ângulo protegido no Nocaute", lane, relative_move=True, objective_priority=True)
        if battle.action == "hold" and battle.move is None and lane is not None:
            return Decision("Mantendo ângulo com a equipe", lane, relative_move=True)

    elif mode == ZONE:
        reachable = [point for point in objective.zones if path_clear(origin, point)]
        if specialized:
            inside = _nearest(origin, (zone for zone in objective.zones if math.dist(origin, zone) <= tile * 1.2))
            if inside is not None and battle.action == "hold":
                return Decision("Mantendo a posição de captura", objective_priority=True)
            reachable = [zone for zone in reachable if _covered_route(view, zone, tile, clear, .45)]
        if reachable:
            zone = min(reachable, key=lambda point: (
                math.dist(origin, point) + tile * sum(math.dist(ally.position, point) < tile * 1.5 for ally in view.allies)
            ))
            if math.dist(origin, zone) <= tile * 0.95:
                return replace(battle, reason="Sustentando a zona", move=None, objective_priority=bool(specialized))
            if (own.fraction or 0) > 0.48 or _safer(view, zone, tile, clear):
                return replace(battle, reason="Rotacionando para capturar", move=zone, objective_priority=bool(specialized))

    elif mode == HEIST:
        friendly, enemy = objective.own_safe, objective.enemy_safe
        threatened = friendly is not None and any(math.dist(item.position, friendly) < tile * 3.0 for item in view.enemies)
        if threatened and (lead >= 0 or enemy is None):
            if specialized:
                intruder = min(view.enemies, key=lambda rival: math.dist(rival.position, friendly))
                guard = _at_distance(origin, intruder.position, min(tile * 1.5, math.dist(origin, intruder.position) * .6))
                if (battle.action != "hold" or _on_field(guard) and path_clear(origin, guard)
                        and _covered_route(view, guard, tile, clear, .33)):
                    return replace(battle, reason="Interceptando antes do cofre",
                                   move=battle.move if battle.action != "hold" else guard, objective_priority=True)
                return battle
            return replace(battle, reason="Interceptando ataque ao cofre", move=friendly)
        if enemy is not None and own.profiles and battle.action == "hold":
            ability = own.profiles[0].attack
            distance = math.dist(origin, enemy)
            line = ability.pierces or ability.aim == "lob" or clear(origin, enemy)
            if own.ammo and own.ammo[0] and line and distance <= tile * (ability.reach - 0.2):
                action = "charge" if ability.charge else "stream" if ability.stream else "attack"
                return Decision("Pressionando o cofre", action=action, target=enemy, ability=ability, target_is_box=True)
            if _safer(view, enemy, tile, clear) and (not specialized or _covered_route(view, enemy, tile, clear, .42)):
                return replace(battle, reason="Buscando linha para o cofre", move=enemy)
        stalled = battle.move is None or battle.move[1] >= origin[1] - tile * .45
        active_hud = objective.hud_visible or friendly is not None or objective.score is not None
        known_ready = (own.fraction or 0) >= .55 or (own.fraction is None and bool(own.profiles)
                                                   and (objective.hud_visible or own.ammo and own.ammo[0] >= 1))
        if (enemy is None and active_hud and stalled and battle.action == "hold" and not view.enemies
                and not own.taking_damage and known_ready):
            if (exit_lane := _heist_exit_lane(origin, tile, path_clear)) is not None:
                return Decision("Saindo pela faixa livre em direção ao cofre rival", exit_lane, relative_move=True)

    return battle
