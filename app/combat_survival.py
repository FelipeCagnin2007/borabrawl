"""Check the exposure of the route the bot is about to take."""

from collections import deque
from dataclasses import replace
import math

from brawl_ball_combat import Decision, _at_distance, _danger, _effective_hp, _on_field, escape_super, forecast
from circuit_hazards import _crosses
from circuit_rules import BOUNTY, GEMS, KNOCKOUT, TRIO, ZONE


_DIRECTIONS = tuple((math.cos(index * math.pi / 4), math.sin(index * math.pi / 4)) for index in range(8))
_MOVING_SUPERS = {"dash", "jump"}


class BurstRecovery:
    """Use a recent healthy position to break contact after observed burst damage."""

    def __init__(self):
        self.samples = deque(maxlen=48)
        self.damage_seen = -math.inf

    def reset(self):
        self.samples.clear()
        self.damage_seen = -math.inf

    def observe(self, own, now, offset):
        while self.samples and now - self.samples[0][0] > 1.8:
            self.samples.popleft()
        if own.fraction is None:
            return
        if self.samples:
            seen, previous, _ = self.samples[-1]
            if 0 < now - seen <= .52 and previous - own.fraction >= .095:
                self.damage_seen = now
        if not self.samples or now - self.samples[-1][0] >= .035:
            point = tuple(pixel - shift for pixel, shift in zip(own.position, offset))
            self.samples.append((now, own.fraction, point))

    def choose(self, view, action, *, tile, clear, walk, now, offset, protect, hazards):
        own = view.own
        if (not self.samples or protect or own.shield or action.action in {"kick", "super_kick"}
                or action.action == "super" and action.retreat):
            return action
        seen, fraction, _ = self.samples[-1]
        if (now - seen > .45 or fraction > .59
                or not (own.taking_damage or now - self.damage_seen <= .65)):
            return action

        origin = own.position
        planned = _at_distance(origin, action.move or origin, tile * 1.75)
        moving_super = action.action == "super" and getattr(action.ability, "aim", None) in _MOVING_SUPERS
        healthy = max(.59, fraction + (.29 if fraction > .48 else .22))
        for _, health, world_point in reversed(self.samples):
            if health < healthy:
                continue
            anchor = tuple(pixel + shift for pixel, shift in zip(world_point, offset))
            distance = math.dist(origin, anchor)
            if not tile * .75 <= distance <= tile * 5:
                continue
            step = _at_distance(origin, anchor, tile * 1.75)
            if (not _on_field(step) or not walk(origin, step)
                    or any(_crosses(area, origin, step, .16 * tile) for area in hazards)):
                continue
            if not moving_super and math.dist(planned, anchor) <= math.dist(step, anchor) + .45 * tile:
                return action
            if view.enemies and not self._safer_step(view, step, planned, tile, clear):
                return action
            reason = "Recuando após perder vida rapidamente"
            if moving_super:
                return Decision(reason, step, retreat=True)
            return replace(action, move=step, reason=reason, retreat=True, relative_move=False)
        return action

    @staticmethod
    def _safer_step(view, step, planned, tile, clear):
        incoming, charged = _danger(step, view.own, view.enemies, tile, clear, seconds=.68)
        planned_damage, _ = _danger(planned, view.own, view.enemies, tile, clear, seconds=.68)
        if charged or incoming > max(450., planned_damage * .86):
            return False
        return not any(math.dist(step, enemy.position) < min(6 * tile, math.dist(planned, enemy.position) - .45 * tile)
                       and clear(step, enemy.position) for enemy in view.enemies)


class SurvivalGuard:
    def __init__(self):
        self.health = deque(maxlen=24)
        self.cover = None

    def reset(self):
        self.health.clear()
        self.cover = None

    def observe(self, own, now):
        while self.health and not 0 <= now - self.health[0][0] <= 1.05:
            self.health.popleft()
        if own.fraction is not None:
            self.health.append((now, own.fraction, own.health))

    def choose(self, view, action, *, mode, tile, clear, walk, now, offset, delay, target, protect,
               intended_move=None, objective=None, ball=None, hazards=()):
        own = view.own
        if (not view.enemies or own.shield or action.action in {"kick", "super_kick"}
                or action.action == "super" and action.retreat):
            self.cover = None
            return action
        if own.fraction is None:
            if not self.health or now - self.health[-1][0] > .62:
                self.cover = None
                return action
            _, fraction, health = self.health[-1]
            own = replace(own, fraction=fraction, health=health)
            view = replace(view, own=own)
        origin, hp = own.position, _effective_hp(own)
        loss = max((fraction - own.fraction for _, fraction, _ in self.health), default=0)
        under_fire = own.taking_damage or loss >= .16
        carrier = mode == GEMS and objective is not None and (objective.gems or 0) >= 2
        contesting = bool(protect or (mode == GEMS and objective is not None and not carrier
                                      and intended_move in objective.pickups and own.fraction >= .52))
        limit = .99
        if own.fraction <= .35:
            limit = .43
        elif own.fraction <= .62 and (under_fire or own.ammo is not None and own.ammo[1] < 1):
            limit = .58
        elif loss >= .24:
            limit = .68
        if mode in {TRIO, KNOCKOUT} or carrier:
            limit -= .08
        if view.score and view.seconds is not None and view.seconds <= 24:
            if mode in {GEMS, BOUNTY} and view.score[0] > view.score[1]:
                limit -= .07
            elif view.score[0] < view.score[1] and not carrier:
                limit += .12
        if contesting and not carrier:
            limit += .18

        ability = action.ability
        moving_super = action.action == "super" and ability is not None and ability.aim in _MOVING_SUPERS
        planned = action.move or origin
        if moving_super and action.target is not None:
            planned = action.target
            if ability.aim == "dash" and not ability.variable_distance:
                distance = max(1, math.dist(origin, planned))
                planned = tuple(a + (b - a) * ability.reach * tile / distance for a, b in zip(origin, planned))
        else:
            planned = _at_distance(origin, planned, tile * 1.55)

        risks = {}

        def danger(point):
            point = tuple(point)
            if point not in risks:
                damage, charged = _danger(point, own, view.enemies, tile, clear, seconds=.68)
                pressure = damage / hp
                if loss >= .18 and pressure >= .12:
                    pressure += min(.24, .25 * loss / max(.22, own.fraction))
                risks[point] = pressure + .12 * charged
            return risks[point]

        def exposure(point):
            middle = tuple((a + b) * .5 for a, b in zip(origin, point))
            end = danger(point)
            return .65 * end + .35 * max(end, danger(middle))

        planned_risk = danger(planned) if moving_super else exposure(planned)
        if planned_risk < limit:
            self.cover = None
            return action
        if (not moving_super and action.action in {"attack", "quick_shot"} and target is not None
                and ability is not None and own.ammo and own.ammo[0] >= 1 and danger(origin) < .60):
            shot = forecast(ability, origin, target, own.levels[0], own.ammo[0], tile, clear,
                            horizon=.47, damage_multiplier=own.damage_multiplier, input_delay=delay)
            if shot.kill_time <= .47 and planned_risk < 1.12:
                return replace(action, move=None) if action.move is not None and planned_risk > danger(origin) + .25 else action

        def safe_path(start, end):
            return (walk(start, end) and not any(_crosses(area, start, end, .16 * tile) for area in hazards))

        goal = intended_move or action.move
        if protect and ball is not None:
            goal = ball.target
        if mode == ZONE and objective is not None and objective.zones:
            zone = min(objective.zones, key=lambda point: math.dist(origin, point))
            if math.dist(origin, zone) <= 1.45 * tile:
                goal = zone
        points = [(origin[0] + dx * tile * 1.55, origin[1] + dy * tile * 1.55) for dx, dy in _DIRECTIONS]
        if self.cover and now < self.cover[1]:
            place = tuple(value + delta for value, delta in zip(self.cover[0], offset))
            if math.dist(origin, place) >= tile * .32:
                points.insert(0, place)
        if danger(origin) <= limit * .78 and action.move is not None:
            points.append(origin)

        def cost(point):
            progress = (math.dist(point, goal) - math.dist(origin, goal)) / tile if goal is not None else 0
            support = min((math.dist(point, ally.position) / tile for ally in view.allies), default=0)
            if contesting and planned_risk < 1.18 and progress > .90:
                return math.inf
            shooting = (target is not None and ability is not None and not moving_super
                        and math.dist(point, target.position) <= tile * ability.reach
                        and (ability.pierces or ability.aim == "lob" or clear(point, target.position)))
            return exposure(point) + (.055 if contesting else .028) * progress + .012 * min(support, 6) - .035 * shooting

        step = min((point for point in points if _on_field(point) and safe_path(origin, point)), key=cost, default=None)
        if (step is None or not math.isfinite(cost(step)) or exposure(step) > planned_risk - .18
                or danger(step) >= max(limit, .90)):
            return action
        if (not contesting and not carrier and step != origin and under_fire and own.fraction <= .56
                and danger(origin) >= .72 and own.super == "ready" and own.profiles):
            aim = tuple(start + 2.7 * (end - start) for start, end in zip(origin, step))
            escaped = escape_super(view, own.profiles[0].super, tile, clear, safe_path, aim)
            if escaped is not None:
                return escaped

        move = step if step != origin else None
        self.cover = (tuple(value - delta for value, delta in zip(step, offset)), now + .48) if move else None
        reason = "Buscando cobertura após perder vida" if under_fire else "Evitando uma rota exposta"
        if moving_super:
            return Decision(reason, move, retreat=True, objective_priority=action.objective_priority)
        return replace(action, move=move, reason=reason, retreat=True, relative_move=False)
