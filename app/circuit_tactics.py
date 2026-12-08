"""Opt-in decisions for one brawler in one event, shared by the phone and arena."""

from dataclasses import dataclass, replace
import math

from brawl_ball_combat import (
    Decision, _ally_pressure, _at_distance, _danger, _dash_engagement, _effective_hp, _on_field, forecast,
)
from circuit_rules import BALL, BOUNTY, EVENTS, GEMS, HEIST, KNOCKOUT, TRIO, ZONE
from utils import normalize_brawler_name


RETARGET_SUPER = {(BALL, "edgar"), (BALL, "elprimo"), (TRIO, "edgar"), (GEMS, "8bit"),
                  (ZONE, "poco"), (ZONE, "jessie"), (HEIST, "8bit"), (HEIST, "jessie")}


@dataclass(frozen=True)
class Position:
    view: object
    tile: float
    clear: object
    walk: object

    @property
    def own(self):
        return self.view.own

    @property
    def origin(self):
        return self.own.position

    def safe(self, point, limit=.36, *, crossing=True):
        if not _on_field(point) or not self.walk(self.origin if crossing else point, point):
            return False
        hp = _effective_hp(self.own)
        points = (point, _at_distance(self.origin, point, math.dist(self.origin, point) / 2)) if crossing else (point,)
        for location in points:
            incoming, charged = _danger(location, self.own, self.view.enemies, self.tile, self.clear)
            if charged or incoming >= hp * limit:
                return False
        return True

    def allies_near(self, point, distance=4.5):
        return any((ally.fraction is None or ally.fraction >= .40) and math.dist(point, ally.position) <= self.tile * distance
                   for ally in self.view.allies)

    def angle(self, target, *, reach, limit=.34, back=False):
        x, y = self.origin
        options = ((x + side * offset * self.tile, y + depth * self.tile)
                   for offset, depth in ((1.5, .55), (2.0, 0), (1.2, -.65), (2.4, .27)) for side in (-1, 1))
        return next((point for point in options if (not back or point[1] >= y)
                     and self.tile * 1.2 < math.dist(point, target) <= self.tile * reach
                     and self.allies_near(point, 6) and self.safe(point, limit) and self.clear(point, target)), None)


def _move(action, point, reason):
    if point is None:
        return action
    return replace(action, reason=reason, move=point, objective_priority=True, relative_move=True)


def _super(reason, target, ability):
    return Decision(reason, action="super", target=target, ability=ability, objective_priority=True)


def _cast_ready(state, minimum=.58, ammo=0):
    own = state.own
    return (own.super == "ready" and (own.fraction or 0) >= minimum
            and (not ammo or own.ammo is not None and own.ammo[0] >= ammo))


def _isolated_jump(state, attack, special, *, focus=None, return_to_team=False):
    own, tile = state.own, state.tile
    if special.aim != "jump" or not _cast_ready(state, .68, 2):
        return None
    for rival in sorted(state.view.enemies, key=lambda item: math.dist(state.origin, item.position)):
        if (rival.health is None or rival.shield or rival.super != "unready"
                or focus is not None and math.dist(rival.position, focus) > tile * 3.2
                or not attack.reach <= math.dist(state.origin, rival.position) / tile <= special.reach - .4):
            continue
        x, y = rival.position
        offsets = (tile * .60, -tile * .60) if state.origin[0] >= x else (-tile * .60, tile * .60)
        for offset in offsets:
            landing = (x + offset, y + tile * .38)
            if (math.dist(state.origin, landing) > tile * (special.reach - .25) or not state.allies_near(landing, 4.8)
                    or not state.safe(landing, .41, crossing=False)
                    or any(other is not rival and math.dist(landing, other.position) < tile * 3.6 for other in state.view.enemies)):
                continue
            if return_to_team and not any((ally.fraction or 0) >= .40 and math.dist(landing, ally.position) <= tile * 4.2
                                          and state.walk(landing, ally.position) for ally in state.view.allies):
                continue
            shot = forecast(attack, landing, rival, own.levels[0], own.ammo[0], tile, state.clear,
                            horizon=1.08, damage_multiplier=own.damage_multiplier)
            if math.isfinite(shot.kill_time):
                return landing
    return None


def _ball(name, state, action, profile, ball):
    if ball is None or ball.holding or ball.suppress_combat:
        return action
    own, tile, special = state.own, state.tile, profile.super
    if name == "darryl" and ball.objective == "collect" and special.aim == "dash" and _cast_ready(state, .68, 1):
        distance = math.dist(state.origin, ball.target) / tile
        if abs(distance - special.reach) <= .72 and ball.target[1] < state.origin[1] - tile:
            x, y = state.origin
            scale = special.reach / max(.1, distance)
            landing = (x + (ball.target[0] - x) * scale, y + (ball.target[1] - y) * scale)
            ahead = (landing[0] + (480 - landing[0]) * .25, landing[1] - tile * 1.8)
            if (state.safe(landing, .30) and state.clear(landing, ahead)
                    and (state.allies_near(landing, 5) or not state.view.enemies)):
                return _super("Darryl rola para abrir a faixa da bola", ball.target, special)
    if name == "edgar" and not ball.defensive and ball.objective in {"collect", "support"}:
        if (landing := _isolated_jump(state, profile.attack, special, focus=ball.target)) is not None:
            return _super("Edgar entra pela lateral do defensor isolado", landing, special)
    if name == "elprimo" and ball.defensive and ball.carrier is not None and special.aim == "jump" and _cast_ready(state, .60):
        rival = min(state.view.enemies, key=lambda item: math.dist(item.position, ball.carrier), default=None)
        if (rival and not rival.shield and math.dist(rival.position, ball.carrier) <= tile
                and rival.position[1] >= state.origin[1] + tile * .6
                and tile * 2 <= math.dist(state.origin, rival.position) <= tile * (special.reach - .3)
                and state.safe(rival.position, .45, crossing=False)):
            return _super("El Primo intercepta o portador com o Super", rival.position, special)
    if name == "elprimo" and ball.objective == "support" and action.action == "hold" and state.allies_near(ball.target):
        point = state.angle(ball.target, reach=profile.attack.reach + 1, limit=.30)
        return _move(action, point, "El Primo encurta pela cobertura")
    return action


def _trio(name, state, action, profile, cubes):
    tile = state.tile
    if name == "edgar" and (landing := _isolated_jump(state, profile.attack, profile.super, return_to_team=True)) is not None:
        return _super("Edgar finaliza com caminho de volta ao trio", landing, profile.super)
    if name == "shelly" and state.view.enemies and action.action in {"hold", "attack"}:
        enemy = min(state.view.enemies, key=lambda item: math.dist(state.origin, item.position))
        if (2.6 < math.dist(state.origin, enemy.position) / tile < 7 and state.allies_near(state.origin)
                and not state.clear(state.origin, enemy.position)):
            point = state.angle(enemy.position, reach=min(4.4, profile.attack.reach), back=True)
            return _move(action, point, "Shelly cobre a passagem a curta distância")
    if name == "carl" and action.action == "hold" and (state.own.fraction or 0) >= .65:
        drops = cubes.get("drops", ()) if isinstance(cubes, dict) else cubes
        for point in sorted(drops, key=lambda item: math.dist(state.origin, item)):
            if (math.dist(state.origin, point) <= tile * 5.4 and state.allies_near(point, 3.3) and state.safe(point, .23)
                    and all(math.dist(point, enemy.position) >= tile * 3.3 for enemy in state.view.enemies)):
                return _move(action, point, "Carl pega o cubo enquanto o trio cobre")
    return action


def _deployment(name, state, action, profile, target):
    special, tile = profile.super, state.tile
    if not target or not special.utility or special.aim != "lob" or not _cast_ready(state):
        return action
    x, y = state.origin
    positions = ((x - tile * 1.7, y + tile * .55), (x + tile * 1.7, y + tile * .55), (x, y + tile))
    reach = 4.3 if name == "jessie" else max(profile.attack.reach, 4.5)
    for point in positions:
        if (math.dist(state.origin, point) > special.reach * tile or not state.allies_near(point, 4.0)
                or not state.safe(point, .23, crossing=False) or math.dist(point, target) > reach * tile):
            continue
        if not state.clear(point, target) and name == "jessie":
            continue
        return _super("Jessie instala a torre com alcance ao objetivo" if name == "jessie"
                      else "8-Bit instala o amplificador junto da equipe", point, special)
    return action


def _gems(name, state, action, profile, objective):
    tile, own = state.tile, state.own
    countdown = objective.score and objective.score[0] >= 10 and objective.score[0] > objective.score[1]
    if name == "8bit" and not objective.gems and action.action in {"hold", "super"}:
        target = min(objective.pickups, key=lambda point: math.dist(state.origin, point), default=None)
        return _deployment(name, state, action, profile, target)
    if countdown and (objective.gems or name == "ash") and action.action in {"hold", "attack"}:
        ally = max(state.view.allies, key=lambda fighter: fighter.position[1], default=None)
        if ally is not None and ally.position[1] > state.origin[1] + tile * .65:
            destination = ally.position
            if name == "ash" and not objective.gems:
                destination = (ally.position[0], ally.position[1] - tile * 1.3)
            step = _at_distance(state.origin, destination, tile * (1.8 if name == "8bit" else 2.4))
            if math.dist(step, state.origin) >= tile * .7 and state.safe(step, .32):
                return _move(action, step, "Ash cobre a retirada da equipe" if name == "ash" and not objective.gems
                             else f"{profile.name} protege as gemas durante a contagem")
    if name == "carl" and action.action == "hold" and not countdown and (own.fraction or 0) >= .60:
        for gem in sorted(objective.pickups, key=lambda point: math.dist(state.origin, point)):
            if state.allies_near(gem, 4) and math.dist(gem, state.origin) <= tile * 5 and state.safe(gem, .28):
                return _move(action, gem, "Carl recolhe a gema na faixa coberta")
    return action


def _knockout(name, state, action, profile):
    view, tile = state.view, state.tile
    if name == "darryl" and profile.super.aim == "dash" and _cast_ready(state, .72, 2):
        supported = any(_ally_pressure(ally, enemy, tile, state.clear) for ally in view.allies for enemy in view.enemies)
        if supported and (target := _dash_engagement(view, profile.attack, profile.super, tile, state.clear,
                                                    state.walk, _effective_hp(state.own))) is not None:
            return _super("Darryl entra junto ao ataque do aliado", target, profile.super)
        return action
    if not view.enemies or action.action not in {"hold", "attack"}:
        return action
    rival = min(view.enemies, key=lambda fighter: math.dist(state.origin, fighter.position))
    if name == "najia" and (action.move and not state.safe(action.move, .30)
                             or action.action == "hold" and not state.clear(state.origin, rival.position)):
        point = state.angle(rival.position, reach=profile.attack.reach - .3, limit=.24, back=True)
        if point:
            return _move(action, point, "Nájia troca para um corredor protegido")
        if action.action == "attack" and state.allies_near(state.origin) and state.safe(state.origin, .27):
            return replace(action, reason="Nájia sustenta a cobertura", move=None, objective_priority=True)
    if name == "carl" and action.action == "hold" and not state.clear(state.origin, rival.position):
        point = state.angle(rival.position, reach=profile.attack.reach - .3, limit=.27)
        return _move(action, point, "Carl abre um segundo ângulo com a equipe")
    return action


def _zone(name, state, action, profile, objective):
    tile = state.tile
    zone = min(objective.zones, key=lambda point: math.dist(state.origin, point), default=None)
    if zone is None:
        return action
    if name == "jessie":
        return _deployment(name, state, action, profile, zone)
    if name == "poco" and profile.super.heal and _cast_ready(state, .42):
        wounded = [ally for ally in state.view.allies if ally.fraction is not None and ally.fraction < .49
                   and math.dist(ally.position, zone) <= tile * 2.1
                   and math.dist(state.origin, ally.position) <= tile * (profile.super.reach - .2)
                   and (profile.super.pierces or state.clear(state.origin, ally.position))]
        if wounded:
            ally = min(wounded, key=lambda fighter: fighter.fraction)
            return _super("Poco cura o aliado que sustenta a zona", ally.position, profile.super)
    if name == "ash" and (state.own.fraction or 0) >= .55 and action.action in {"hold", "attack"}:
        if math.dist(state.origin, zone) <= tile * 1.16 and state.safe(state.origin, .40):
            return _move(action, state.origin, "Ash sustenta a frente dentro da zona")
    return action


def _bounty(name, state, action, profile, objective):
    if not objective.score or objective.score[0] - objective.score[1] < 2 or objective.seconds is None \
            or objective.seconds > 42 or action.action not in {"hold", "attack"}:
        return action
    enemy = min(state.view.enemies, key=lambda rival: math.dist(state.origin, rival.position), default=None)
    if enemy is None:
        return action
    if name == "8bit" and state.allies_near(state.origin, 3.5) and state.safe(state.origin, .20):
        return _move(action, state.origin, "8-Bit ancora a vantagem junto de um aliado")
    if name in {"najia", "carl"}:
        point = state.angle(enemy.position, reach=profile.attack.reach * (.90 if name == "najia" else .83),
                            limit=.25 if name == "najia" else .30, back=True)
        return _move(action, point, "Nájia protege o acesso" if name == "najia" else "Carl pressiona de um flanco com saída")
    return action


def _heist(name, state, action, profile, objective):
    tile = state.tile
    intruder = None
    if objective.own_safe is not None:
        intruder = min(state.view.enemies, key=lambda rival: math.dist(objective.own_safe, rival.position), default=None)
        if intruder and math.dist(objective.own_safe, intruder.position) >= tile * 3.2:
            intruder = None
    if name in {"jessie", "8bit"} and intruder is None:
        return _deployment(name, state, action, profile, objective.enemy_safe)
    if (name == "carl" and intruder is not None
            and (action.target is None or math.dist(action.target, intruder.position) >= tile)):
        angle = state.angle(intruder.position, reach=profile.attack.reach - .3, limit=.29)
        if angle:
            return _move(Decision("Mantendo defesa"), angle, "Carl gira para interceptar o invasor do cofre")
    return action


def _roster_tactics(mode, state, action, profile, ball, objective, cubes):
    own, tile, view = state.own, state.tile, state.view
    if (own.fraction is None or own.fraction < .55 or own.taking_damage or not view.allies
            or action.action != "hold" or action.objective_priority):
        return action
    score = objective.score if objective else None
    if mode == TRIO:
        drops = cubes.get("drops", ()) if isinstance(cubes, dict) else cubes
        for point in sorted(drops, key=lambda value: math.dist(state.origin, value)):
            if (math.dist(state.origin, point) <= 4.5 * tile and state.allies_near(point, 3.8)
                    and all(math.dist(point, enemy.position) > 3.3 * tile for enemy in view.enemies)
                    and state.safe(point, .23)):
                return _move(action, point, "Recolhendo o cubo com cobertura do trio")
        if profile.super.aim == "jump" and (landing := _isolated_jump(
                state, profile.attack, profile.super, return_to_team=True)) is not None:
            return _super("Finalizando com o Super e caminho de volta ao trio", landing, profile.super)
    if mode == GEMS and objective is not None and score and score[0] >= 10 and score[0] > score[1]:
        if objective.gems:
            ally = max(view.allies, key=lambda fighter: fighter.position[1], default=None)
            if ally and ally.position[1] >= state.origin[1] + .8 * tile:
                point = _at_distance(state.origin, ally.position, tile * 2.5)
                if state.safe(point, .24):
                    return _move(action, point, "Recuando com as gemas pela faixa coberta")
        return action
    if mode == ZONE and objective and objective.zones:
        target = min(objective.zones, key=lambda point: math.dist(state.origin, point))
        point = _at_distance(state.origin, target, tile * 2.1)
        if (math.dist(state.origin, point) >= .75 * tile and state.allies_near(point, 4.0) and state.safe(point, .28)):
            return _move(action, point, "Retomando a zona com um aliado em alcance")
        return action
    if mode == HEIST and objective and objective.enemy_safe and objective.own_safe and score:
        intruder = any(math.dist(enemy.position, objective.own_safe) <= 3.5 * tile for enemy in view.enemies)
        target = objective.own_safe if intruder and score[0] <= score[1] + 12 else objective.enemy_safe
        point = _at_distance(state.origin, target, 2.0 * tile)
        if (math.dist(state.origin, target) > profile.attack.reach * tile and state.allies_near(point, 4.5)
                and state.safe(point, .24)):
            return _move(action, point, "Cobrindo o acesso ao cofre" if target == objective.own_safe else
                         "Abrindo uma janela ao cofre junto da equipe")
        return action
    if mode == BALL and (ball is None or ball.holding or ball.defensive or ball.suppress_combat):
        return action
    if not view.enemies or not own.ammo or own.ammo[0] < 1:
        return action
    target = min(view.enemies, key=lambda enemy: (enemy.fraction if enemy.fraction is not None else 1.0,
                                                  math.dist(state.origin, enemy.position)))
    lead = (mode == BOUNTY and score and score[0] > score[1] and objective.seconds is not None
            and objective.seconds <= 45)
    reach = profile.attack.reach
    if (mode == TRIO and not target.shield and target.health is not None and target.super == "unready"
            and own.fraction >= .70 and own.ammo[0] >= 1 and math.dist(state.origin, target.position) > reach * tile):
        point = _at_distance(target.position, state.origin, tile * max(1.3, reach * .76))
        if (math.dist(state.origin, point) <= 2.6 * tile and state.allies_near(point, 5.5)
                and state.safe(point, .30) and math.isfinite(forecast(
                    profile.attack, point, target, own.levels[0], own.ammo[0], tile, state.clear,
                    horizon=.90, damage_multiplier=own.damage_multiplier).kill_time)):
            return _move(action, point, "Encurtando com apoio para finalizar")
    if not state.clear(state.origin, target.position):
        point = state.angle(target.position, reach=reach, limit=.22 if lead else .29, back=bool(lead))
        return _move(action, point, "Protegendo a vantagem com cobertura" if lead else
                     "Abrindo um ângulo de tiro com cobertura")
    return action


def specialize(mode, name, view, action, tile, clear, path_clear, *, ball=None, objective=None, cubes=(), escape=None,
               include_roster=False):
    name = normalize_brawler_name(name or "")
    retarget_super = action.action == "super" and (mode, name) in RETARGET_SUPER
    if (mode not in EVENTS or not view.own.profiles or action.retreat or escape is not None
            or action.action not in {"hold", "attack"} and not retarget_super):
        return action
    profile = view.own.profiles[0]
    state = Position(view, tile, clear, path_clear)
    result = action
    if name in EVENTS[mode].brawlers:
        if mode == BALL:
            result = _ball(name, state, action, profile, ball)
        elif mode == TRIO:
            result = _trio(name, state, action, profile, cubes)
        elif mode == KNOCKOUT:
            result = _knockout(name, state, action, profile)
        elif objective is not None:
            result = {GEMS: _gems, ZONE: _zone, BOUNTY: _bounty, HEIST: _heist}[mode](
                name, state, action, profile, objective)
    if result is action and include_roster:
        result = _roster_tactics(mode, state, action, profile, ball, objective, cubes)
    return result
