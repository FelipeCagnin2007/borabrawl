"""Bounded, per-match adjustments shared by the phone and the reactive arena."""

from collections import defaultdict, deque
from dataclasses import replace
import math
from statistics import median

from brawl_ball_combat import (
    HEAL_WITH_ATTACK, Decision, _at_distance, _danger, _effective_hp, _on_field, forecast,
)
from circuit_rules import BOUNTY, GEMS, KNOCKOUT, TRIO
from combat_survival import BurstRecovery, SurvivalGuard
from combat_geometry import SHARED_GEOMETRY, WallRoute


FEATURES = ("aim", "walls", "survival", "movement")
SURVIVAL_FEATURE = "survival_v2"
BURST_FEATURE = "survival_burst"
RELEASE_AIM = "release_aim"
ROUTE_SURVIVAL = "route_survival"
COMBAT_FEATURES = (*FEATURES, SURVIVAL_FEATURE, BURST_FEATURE, SHARED_GEOMETRY, RELEASE_AIM, ROUTE_SURVIVAL)
SHOT_ACTIONS = frozenset(("attack", "charge", "stream", "quick_shot", "secondary_attack"))
_DIRECTIONS = tuple((math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)) for i in range(8))


def world(point, offset):
    return point[0] - offset[0], point[1] - offset[1]


def screen(point, offset):
    return point[0] + offset[0], point[1] + offset[1]


def target_for(view, action, tile):
    if action.target is None or action.target_is_box or action.reason == HEAL_WITH_ATTACK:
        return None
    if action.track_id is not None:
        return next((enemy for enemy in view.enemies if enemy.track_id == action.track_id), None)
    choices = sorted(view.enemies, key=lambda enemy: math.dist(enemy.position, action.target))
    if not choices:
        return None
    distance = math.dist(choices[0].position, action.target)
    if distance > tile * 1.75 or (len(choices) > 1
            and math.dist(choices[1].position, action.target) - distance < tile * .36):
        return None
    return choices[0]


def requires_clear(action):
    ability = action.ability
    return action.action in {"kick", "super_kick", "secondary_attack"} or (
        ability is not None and not ability.pierces and ability.aim not in {"lob", "jump", "self"}
    )


def shot_end(origin, target, action, tile):
    return (_at_distance(origin, target, max(0, math.dist(origin, target) - tile * .68))
            if action.target_is_box else target)


class LocalGeometry:
    """Align cached camera-relative detections and tolerate a single missed scan."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sample = None
        self.seen = -math.inf
        self.boxes = ([], [])

    @staticmethod
    def _translate(box, offset):
        x, y = offset
        return box[0] + x, box[1] + y, box[2] + x, box[3] + y

    def update(self, sample, stamp, offset, paths, shots, now):
        if sample is not None and sample != self.sample:
            self.sample, self.seen = sample, stamp
            for previous, current in zip(self.boxes, (paths, shots)):
                aligned = [self._translate(box, (-offset[0], -offset[1])) for box in current]
                # Near-equal corners match despite quantization and a little camera jitter.
                carried = [(box, 1) for box, missed in previous if not missed and
                           not any(max(abs(a - b) for a, b in zip(box, seen)) <= 11 for seen in aligned)]
                previous[:] = [(box, 0) for box in aligned] + carried
        fresh = 0 <= now - self.seen <= .68
        result = tuple(tuple(self._translate(box, offset) for box, _ in group) for group in self.boxes)
        return *result, fresh


class MotionProgress:
    def __init__(self):
        self.active_ms = self.stalled_ms = self.reversals = 0
        self.clear()

    def clear(self):
        self.last = None
        self.command = None
        self.anchor = None
        self.heading = None
        self.turns = deque(maxlen=4)
        self.stalled = False

    def observe(self, location, now, tile):
        if self.last is not None:
            elapsed = now - self.last
            if not 0 < elapsed <= .62:
                self.clear()
            else:
                self.active_ms += round(elapsed * 1000)
                if self.command is not None and self.anchor is not None:
                    point, since = self.anchor
                    displacement = math.dist(point, location)
                    if displacement >= tile * .34:
                        self.anchor = (location, now)
                        self.stalled = False
                    elif now - since >= .60:
                        self.stalled_ms += round(elapsed * 1000)
                        self.stalled = True
        self.last = now

    def sent(self, vector, location, now, tile):
        if vector is None or math.hypot(*vector) < .01:
            self.command = self.anchor = self.heading = None
            self.turns.clear()
            self.stalled = False
            return
        length = math.hypot(*vector)
        direction = tuple(value / length for value in vector)
        if self.anchor is None:
            self.anchor = location, now
        if self.heading and sum(a * b for a, b in zip(direction, self.heading)) < -.38:
            if math.dist(self.anchor[0], location) < tile * .55:
                self.turns.append(now)
                if len(self.turns) >= 3 and now - self.turns[-3] <= 1.4:
                    self.reversals += 1
                    self.stalled = True
                    self.turns.clear()
        self.command, self.heading = vector, direction


class CombatAdaptation:
    def __init__(self, features=()):
        self.features = frozenset(features)
        self.motion = MotionProgress()
        self.geometry = LocalGeometry()
        self.changes = defaultdict(int)
        self.survival = SurvivalGuard() if SURVIVAL_FEATURE in self.features else None
        self.burst_recovery = BurstRecovery() if BURST_FEATURE in self.features else None
        self.wall_route = WallRoute() if SHARED_GEOMETRY in self.features else None
        self.route_survival = SurvivalGuard() if self.wall_route is not None and ROUTE_SURVIVAL in self.features else None
        self.reset()

    def reset(self):
        self.geometry.reset()
        self.motion.clear()
        self.leads = defaultdict(lambda: deque(maxlen=6))
        self.hit_lanes = deque(maxlen=8)
        self.previous = self.detour = self.banned_step = None
        if self.survival is not None:
            self.survival.reset()
        if self.burst_recovery is not None:
            self.burst_recovery.reset()
        if self.wall_route is not None:
            self.wall_route.reset()
        if self.route_survival is not None:
            self.route_survival.reset()

    def observe(self, view, now, offset, tile):
        point = world(view.own.position, offset)
        self.motion.observe(point, now, tile)
        health = view.own.fraction
        if self.previous and health is not None:
            then, before = self.previous
            if .02 < now - then <= .35 and before - health >= .14:
                self.hit_lanes.append((point, now))
        self.previous = (now, health) if health is not None else None
        if self.survival is not None:
            self.survival.observe(view.own, now)
        if self.burst_recovery is not None:
            self.burst_recovery.observe(view.own, now, offset)
        if self.route_survival is not None:
            self.route_survival.observe(view.own, now)

    def feedback(self, track, ability, residual):
        if "aim" in self.features and track is not None and math.isfinite(residual):
            self.leads[track, ability].append(max(-.05, min(.05, residual)))

    def _lead(self, enemy, ability, default):
        remaining = default
        if enemy.turn_age is not None and enemy.turn_age < .24:
            remaining *= .78
        samples = self.leads.get((enemy.track_id, ability), ())
        if len(samples) >= 4:
            ordered = median(samples)
            if abs(ordered) >= .012 and sum(s * ordered > 0 for s in samples) >= 4:
                remaining += max(-.028, min(.028, ordered))
        return max(.055, min(.30, remaining))

    def _aim(self, view, action, tile, delay, clear):
        if action.action not in SHOT_ACTIONS or action.action == "secondary_attack" or action.ability is None:
            return action
        origin, ability = action.aim_origin or view.own.position, action.ability
        enemy = target_for(view, action, tile)
        if enemy is None or enemy.shield or ability.aim not in {"line", "lob"}:
            return action
        level = view.own.levels[0]
        if (view.own.ammo or (1,))[0] < 1:
            return action
        timing = self._lead(enemy, ability.aim, delay)
        if abs(timing - delay) < .009:
            return action
        shot = forecast(ability, origin, enemy, level, 1, tile, clear, input_delay=timing)
        if shot.damage > 0 and math.dist(shot.target, action.target) > tile * .035:
            self.changes["aim"] += 1
            return replace(action, target=shot.target, track_id=enemy.track_id)
        return action

    def _recent_danger(self, point, now, tile):
        return sum(0 <= now - seen <= 5 and math.dist(point, location) <= tile * 1.45
                   for location, seen in self.hit_lanes) >= 2

    def _routes(self, origin, goal, tile, walk):
        for dx, dy in _DIRECTIONS:
            point = (origin[0] + dx * tile * 1.30, origin[1] + dy * tile * 1.30)
            if not _on_field(point) or not walk(origin, point):
                continue
            # Test the second part of the route so a free pocket is not mistaken for an exit.
            probe = _at_distance(point, goal, tile * 1.35)
            continuation = _on_field(probe) and walk(point, probe)
            progress = math.dist(probe if continuation else point, goal)
            yield point, progress + (0 if continuation else tile * .65)

    def choose(self, view, action, *, mode, tile, clear, walk, now, offset=(0, 0), delay=.10,
               emergency=False, protect=False, geometry_fresh=True, objective=None, ball=None, hazards=()):
        selected = self._choose(view, action, mode=mode, tile=tile, clear=clear, walk=walk, now=now, offset=offset,
                                delay=delay, emergency=emergency, protect=protect, geometry_fresh=geometry_fresh)
        if emergency:
            return selected
        if self.survival is not None:
            safe = self.survival.choose(view, selected, mode=mode, tile=tile, clear=clear, walk=walk, now=now, offset=offset,
                                        delay=delay, target=target_for(view, selected, tile), protect=protect,
                                        intended_move=action.move, objective=objective, ball=ball, hazards=hazards)
            if safe is not selected:
                self.changes["survival_interventions"] += 1
                if safe.move != selected.move:
                    self.detour = None
                return safe
        if self.burst_recovery is not None:
            safe = self.burst_recovery.choose(view, selected, tile=tile, clear=clear, walk=walk, now=now,
                                              offset=offset, protect=protect, hazards=hazards)
            if safe is not selected:
                self.changes["burst_retreats"] += 1
                self.detour = None
                return safe
        return selected

    def final_route(self, view, action, *, mode, tile, clear, walk, blocked, now, walls, shape, offset=(0, 0),
                    delay=.10, geometry_fresh=True, protect=False, emergency=False, ball=None, objective=None, hazards=()):
        if self.wall_route is None:
            return action
        if not geometry_fresh:
            return replace(action, move=None) if action.move is not None else action
        requested = action.move
        rerouting = self.motion.stalled and self.motion.heading is not None
        move = self.wall_route.choose(view.own.position, requested, offset, tile, now, walls=walls, blocked=blocked,
                                      walk=walk, shape=shape, motion=self.motion,
                                      risk=lambda point: self._risk(point, view, tile, clear, now, offset)
                                      / _effective_hp(view.own))
        if move != requested:
            action = replace(action, move=move, relative_move=False)
            if move is not None:
                self.changes["wall_route_recovery" if rerouting else "wall_route_detours"] += 1
        if self.route_survival is not None and not emergency:
            safer = self.route_survival.choose(view, action, mode=mode, tile=tile, clear=clear, walk=walk, now=now,
                                               offset=offset, delay=delay, target=target_for(view, action, tile),
                                               protect=protect, intended_move=requested, ball=ball, objective=objective,
                                               hazards=hazards)
            if safer is not action:
                self.changes["route_survival_interventions"] += 1
                self.wall_route.waypoint = None
                return safer
        return action

    def _choose(self, view, action, *, mode, tile, clear, walk, now, offset, delay, emergency, protect, geometry_fresh):
        if not self.features:
            return action
        if "aim" in self.features:
            action = self._aim(view, action, tile, delay, clear)
        origin = view.own.position
        known_block = (action.target is not None and requires_clear(action) and
                       not clear(action.aim_origin or origin, shot_end(action.aim_origin or origin,
                                                                       action.target, action, tile)))
        if "walls" in self.features and known_block and action.action in SHOT_ACTIONS and not protect:
            ability = action.ability
            if view.own.ammo and view.own.ammo[0] >= 1 and ability is not None:
                options = ((enemy, forecast(ability, origin, enemy, view.own.levels[0], 1, tile, clear,
                                            input_delay=self._lead(enemy, ability.aim, delay)))
                           for enemy in view.enemies if not enemy.shield)
                alternative = max(((enemy, shot) for enemy, shot in options if shot.damage > 0),
                                  key=lambda candidate: candidate[1].damage, default=None)
                if alternative is not None:
                    enemy, shot = alternative
                    self.changes["wall_target"] += 1
                    action = replace(action, target=shot.target, track_id=enemy.track_id, target_is_box=False)
                    known_block = False
        if emergency:
            return action
        goal = action.move
        if "survival" in self.features and not protect and goal is not None and view.own.fraction is not None and view.enemies:
            step = _at_distance(origin, goal, tile * 1.75)
            danger, charged = _danger(step, view.own, view.enemies, tile, clear)
            hp = _effective_hp(view.own)
            limit = .92 if mode in {TRIO, KNOCKOUT, BOUNTY, GEMS} else 1.02
            if view.own.fraction < .46:
                limit -= .19
            if view.score and view.seconds is not None and mode in {BOUNTY, GEMS}:
                if view.score[0] > view.score[1] and view.seconds < 25:
                    limit -= .10
                if view.score[0] < view.score[1] and view.seconds < 15:
                    limit += .12
            if danger >= hp * limit or (danger >= hp * .43 and self._recent_danger(world(step, offset), now, tile)):
                target = target_for(view, action, tile)
                possible_finish = (
                    not charged and action.ability is not None and target is not None and view.own.ammo
                    and forecast(action.ability, action.aim_origin or origin, target, view.own.levels[0],
                                 view.own.ammo[0], tile, clear, input_delay=delay).kill_time <= .48
                    and danger < hp * .95
                )
                if not possible_finish:
                    alternatives = [(self._risk(point, view, tile, clear, now, offset), point)
                                    for point, _ in self._routes(origin, origin, tile, walk)]
                    if alternatives and (best := min(alternatives))[0] < danger - hp * .20:
                        self.changes["safer_route"] += 1
                        if action.action == "super" and action.retreat or (
                                action.action in SHOT_ACTIONS and not charged and action.target is not None
                                and (not requires_clear(action) or clear(best[1], action.target))):
                            return replace(action, move=best[1], retreat=True)
                        return Decision("Recuando por risco de dano letal", move=best[1], retreat=True)
        if "movement" not in self.features or not geometry_fresh:
            return action
        if known_block and goal is None and not protect:
            goal = action.target
        if goal is None or math.dist(origin, goal) < tile * .42:
            self.detour = None
            return action
        if self.motion.stalled and self.motion.heading:
            dx, dy = self.motion.heading
            self.banned_step = (world((origin[0] + dx * tile, origin[1] + dy * tile), offset), now + 2.5)
            self.motion.clear()
            self.detour = None
            self.changes["stalls"] += 1
        goal_world = world(goal, offset)
        if self.detour:
            previous_goal, location, until = self.detour
            point = screen(location, offset)
            if now < until and math.dist(previous_goal, goal_world) < tile * 2.1 and (
                    math.dist(origin, point) > tile * .36 and walk(origin, point)):
                return replace(action, move=point)
            self.detour = None
        banned = self.banned_step[0] if self.banned_step and now < self.banned_step[1] else None
        direct = _at_distance(origin, goal, tile * 1.45)
        if (not known_block and walk(origin, direct)
                and (banned is None or math.dist(world(direct, offset), banned) > tile * .80)):
            return action
        approaches = [(point, progress) for point, progress in self._routes(origin, goal, tile, walk)
                      if banned is None or math.dist(world(point, offset), banned) > tile * .80]
        if not approaches:
            return replace(action, move=None)
        hp = _effective_hp(view.own)
        def score(option):
            point, progress = option
            if known_block and clear(point, action.target):
                progress -= tile * 2
            return progress + tile * 2.0 * self._risk(point, view, tile, clear, now, offset) / hp

        point, _ = min(approaches, key=score)
        if known_block and not action.move and self._risk(point, view, tile, clear, now, offset) >= hp * .32:
            return action
        self.detour = goal_world, world(point, offset), now + .54
        self.changes["detours"] += 1
        return replace(action, move=point)

    def _risk(self, point, view, tile, clear, now, offset):
        incoming, _ = _danger(point, view.own, view.enemies, tile, clear)
        return incoming + (0.20 * _effective_hp(view.own) if self._recent_danger(world(point, offset), now, tile) else 0)
