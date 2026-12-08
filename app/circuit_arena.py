"""An original, deterministic arena for testing the USB policy in feedback loops."""

from copy import deepcopy
from dataclasses import dataclass, replace
import math
from random import Random
from types import SimpleNamespace

from brawl_ball import BallPlan, _point_distance_to_path, choose_goal_shot, goal_kick_targets, goal_shot_value
from brawl_ball_catalog import at_power, load_catalog
from brawl_ball_combat import Decision, decide
from brawl_ball_vision import CombatFrame, Fighter
from circuit_episodes import ACTION_SIZE, KINDS, OBSERVATION_SIZE, observation, trajectory_motion
from circuit_hazards import Area, AreaExit, GROUND_EFFECTS
from circuit_objectives import Objective, team_decision
from circuit_rules import BALL, BOUNTY, GEMS, HEIST, KNOCKOUT, TRIO, ZONE, qualifying_failure
from circuit_simulator import Outcome, TILE, _clear, _geometry, _walk
from combat_adaptation import CombatAdaptation, RELEASE_AIM, SHOT_ACTIONS, target_for
from combat_aim import AimSnapshot, resolve_aim
from phone_powers import gadget_use
from showdown_trio import decide_trio


ARENA_VERSION = "reactive-8"
STEP_SECONDS = .46
CENTER = (480, 230)
RED_GOAL, BLUE_GOAL = (480, 70), (480, 390)
GOAL_SPAN = 152
FLOOR = (201, 49, 760, 412)
RIVALS = ("colt", "shelly", "ash", "carl", "8bit", "barley", "frank", "poco", "edgar", "jacky", "jessie", "bull")
SPAWNS = ((480, 345), (480, 106), (250, 222), (710, 231))
ACTION_NAMES = tuple(KINDS)
SEARCH_CASES = {"posse_sem_gol", "chute_sem_gol", "linha_bloqueada", "rota_repetida", "morte", "super_sem_uso",
                "gadget_sem_uso", "coleta_ausente", "latencia_alta", "dano_em_area", "morte_com_gemas"}


@dataclass
class Actor:
    profile: object
    side: int
    start: tuple
    position: tuple
    level: int
    style: str
    hp: float = 0
    ammo: float = 0
    charge: float = 0
    gems: int = 0
    cubes: int = 0
    respawn: int | None = None
    last_hit: int = -10
    velocity: tuple = (0, 0)
    gadget: str | None = None
    gadget_at: int = 0
    hyper_meter: float = 0
    hyper_until: int = 0
    stars: int = 2
    track_id: int | None = None
    last_turn: int | None = None

    @property
    def maximum(self):
        return at_power(self.profile.health, self.level) + self.cubes * 400

    def reset(self):
        self.hp = self.maximum
        self.ammo = self.profile.ammo
        self.charge = min(self.charge, .7)
        self.position, self.velocity = self.start, (0, 0)
        self.hyper_until, self.last_hit = 0, -10
        self.respawn = None
        self.stars = 2
        self.last_turn = None

    def fighter(self, tick):
        return Fighter(self.position, (self.profile,), (self.level,), (self.hp, self.hp), self.hp / self.maximum,
                       (int(self.ammo), int(self.ammo)), "ready" if self.charge >= 1 else "unready",
                       self.velocity, cubes=self.cubes, taking_damage=tick - self.last_hit <= 2,
                       track_id=self.track_id,
                       turn_age=(tick - self.last_turn) * STEP_SECONDS if self.last_turn is not None else None)


class Arena:
    def __init__(self, mode, brawler, tuning, seed, *, frame_delay_ms=125, heldout=False, rival_tuning=None, case=None,
                 combat_features=(), measure_combat=False, portfolio=False, coached=False, coach_model=None,
                 coach_trace=None):
        self.mode, self.tuning, self.rival_tuning = mode, tuning, rival_tuning
        self.portfolio, self.coached, self.coach_model, self.coach_trace = portfolio, coached, coach_model, coach_trace
        self.coach_checks = 0
        self.rng = rng = Random(seed)
        self.delay = frame_delay_ms
        self.layout = rng.randrange(4) + (4 if heldout else 0)
        self.walls = _geometry(self.layout)
        if mode == BALL and self.layout in {5, 6}:
            # Keep the reserved openings distinct from the wall setup derived from the device replay.
            opening = 44 if self.layout == 5 else 51
            for goal_y in (82, 357):
                self.walls += ((420 - opening, goal_y, 60, 24), (480 + opening, goal_y, 60, 24))
        self.bushes = ((275 + 17 * (self.layout % 3), 189, 56, 58), (597, 221 - 12 * (self.layout % 2), 72, 55))
        self.limit = 54 if mode in {KNOCKOUT, TRIO} else 44
        if portfolio and mode == TRIO:
            self.limit = 84
        catalog = load_catalog()
        avatar = catalog.get(brawler)
        if avatar is None:
            raise ValueError(f"Brawler ausente do catálogo · {brawler}")
        self.actors = []
        sides = 4 if mode == TRIO else 2
        names = rng.sample(RIVALS, sides * 3 - 1)
        for side in range(sides):
            x, y = SPAWNS[side]
            for lane in range(3):
                is_hero = not side and lane == 0
                shift = (0, -57, 57)[lane] + rng.randint(-13, 13)
                spawn = (x + shift, y) if side < 2 else (x, y + shift)
                profile = avatar if is_hero else catalog.get(names.pop())
                actor = Actor(profile, side, spawn, spawn, rng.choice((8, 9, 9, 10, 11)),
                              rng.choice(("press", "cover", "flank")), track_id=len(self.actors) + 1)
                actor.reset()
                actor.charge = rng.uniform(.15, .8)
                if profile.gadgets and (seed + side + lane) % 4 != 0:
                    actor.gadget = profile.gadgets[(seed + side + lane) % len(profile.gadgets)][1]
                self.actors.append(actor)
        self.tick = 0
        self.score = [0, 0]
        self.safes = [8400.0, 8400.0]
        self.rounds = [0, 0]
        self.ball = (CENTER[0] + rng.randint(-40, 40), CENTER[1])
        self.carrier = None
        self.pickups = [(411, 232), (480, 222), (540, 235)] if mode == GEMS else []
        self.boxes = {(407, 159): 2100, (548, 307): 2100, (356, 285): 2100, (614, 155): 2100} if mode == TRIO else {}
        self.zones = ((471, 230),) if self.layout % 2 else ((401, 209), (558, 252))
        self.kills = self.deaths = self.goals = self.gems = self.support = self.blocked = self.turns = 0
        self.reactions = []
        self.ground = []
        self.deployments = []
        self.zone_ticks = self.safe_damage = 0
        self.trio_placement = None
        self.gem_countdown = [0, 0]
        self.area_exits = {}
        self.area_exposure_ms = self.area_deaths = 0
        self.previous_heading = None
        self.route = None
        self.adaptation = CombatAdaptation(combat_features) if combat_features or measure_combat else None
        self.motion_samples = []
        self.combat_shots = self.combat_hits = 0
        self.hero_attack_hit = False
        self.done = False
        if case is not None and not heldout:
            self._set_case(case)

    @property
    def hero(self):
        return self.actors[0]

    def _set_case(self, case):
        if isinstance(case, dict):
            self._replay_opening(case)
            return
        enemy = self.actors[3]
        if case == "posse_sem_gol" and self.mode == BALL:
            self.hero.position = (471, 217)
            enemy.position, enemy.hp = (472, 155), enemy.maximum * .28
            self.carrier = self.hero
        elif case == "chute_sem_gol" and self.mode == BALL:
            side = self.rng.choice((-1, 1))
            self.hero.position = (480 + side * self.rng.randint(119, 143), self.rng.randint(147, 170))
            self.hero.charge = 1
            enemy.position = (480 + side * self.rng.randint(94, 145), self.rng.randint(69, 116))
            self.carrier = self.hero
            self.walls += ((375, 72, 60, 25), (529, 74, 60, 25))
        elif case in {"linha_bloqueada", "rota_repetida"}:
            self.walls = (*self.walls, (433, 192, 88, 32))
            self.hero.position, enemy.position = (474, 251), (474, 163)
        elif case == "morte":
            self.hero.hp *= .42
            enemy.position, enemy.charge = (self.hero.position[0] + 46, self.hero.position[1] - 57), 1.0
        elif case == "dano_em_area":
            self.ground.append((enemy, Area(self.hero.position, TILE * 1.5), self.tick + 5, self.hero.maximum * .15))
        elif case in {"super_sem_uso", "gadget_sem_uso"}:
            self.hero.charge = 1
            if case == "gadget_sem_uso" and self.hero.profile.gadgets:
                self.hero.gadget = self.hero.gadget or self.hero.profile.gadgets[0][1]
            if case == "super_sem_uso":
                self.hero.hyper_meter = 1
            enemy.position, enemy.hp = (self.hero.position[0], self.hero.position[1] - 72), enemy.maximum * .45
        elif case == "coleta_ausente" and self.mode in {GEMS, TRIO}:
            self.pickups.append((self.hero.position[0], self.hero.position[1] - 41))
        elif case == "morte_com_gemas" and self.mode == GEMS:
            self.hero.gems = 3
            self.hero.hp *= .54
            enemy.position = (self.hero.position[0] + 46, self.hero.position[1] - 62)
        elif case == "latencia_alta":
            self.delay = max(self.delay, 175)

    def _replay_opening(self, case):
        self.walls = tuple(case["walls"]) if case["walls"] else self.walls
        sides = ((self.hero,), self.actors[1:3], self.actors[3:])
        for actors, observations in zip(sides, (case["own"], case["allies"], case["enemies"])):
            for actor, (position, fraction, ammo, super_ready) in zip(actors, observations):
                if self.passable(position, position):
                    actor.position = tuple(position)
                if fraction is not None:
                    actor.hp = max(1, actor.maximum * fraction)
                if ammo is not None:
                    actor.ammo = min(actor.profile.ammo, ammo)
                if super_ready is not None:
                    actor.charge = 1 if super_ready else min(actor.charge, .8)
        if self.mode == BALL and case.get("holding"):
            self.carrier, self.ball = self.hero, self.hero.position
        if self.mode == GEMS and case.get("gems") is not None:
            self.hero.gems = case["gems"]
        if case.get("pickups") and self.mode in {GEMS, TRIO}:
            self.pickups = [tuple(point) for point in case["pickups"] if self.passable(point, point)]
        if case.get("zones") and self.mode == ZONE:
            visible = tuple(tuple(point) for point in case["zones"] if self.passable(point, point))
            if visible:
                self.zones = visible
        if "scenario" in case:
            self._annotated_objective(case)

    def _annotated_objective(self, case):
        self.tick = case.get("elapsed", 0)
        if self.mode == BALL:
            if "carrier" in case:
                self.carrier = self.actors[case["carrier"]]
                self.ball = self.carrier.position
            elif "ball" in case:
                self.ball = tuple(case["ball"])
        elif self.mode == TRIO:
            for actor in self.actors:
                if actor.side in case.get("absent_teams", ()):
                    actor.hp = 0
        elif self.mode == GEMS:
            for ally, gems in zip(self.actors[1:3], case.get("ally_gems", ())):
                ally.gems = gems
            self.score[0] = sum(ally.gems for ally in self.actors[:3])
            if self.score[0] >= 10:
                self.gem_countdown[0] = 1
        elif self.mode == ZONE and "area" in case:
            self.ground.append((self.actors[3], Area(case["area"], TILE * 1.35), self.tick + 6, self.hero.maximum * .1))
        elif self.mode == BOUNTY:
            self.score[:] = case.get("score", self.score)
        elif self.mode == HEIST:
            self.safes[:] = [8400 * fraction for fraction in case["safes"]]

    def projectile(self, origin, target):
        return _clear(origin, target, self.walls)

    def passable(self, origin, target):
        x0, y0, x1, y1 = FLOOR
        return x0 < target[0] < x1 and y0 < target[1] < y1 and _clear(origin, target, self.walls, padding=7)

    def gas_radius(self):
        return 305 - (302 if self.portfolio else 246) * (self.tick / self.limit) ** 1.55

    def _visible(self, viewer, actor):
        if math.dist(viewer.position, actor.position) < TILE * 2.1 or self.tick - actor.last_hit < 4:
            return True
        x, y = actor.position
        return not any(a < x < a + w and b < y < b + h for a, b, w, h in self.bushes)

    def view(self, viewer=None):
        viewer = viewer or self.hero
        allies, rivals = [], []
        for actor in self.actors:
            if actor is viewer or actor.hp <= 0:
                continue
            if actor.side == viewer.side:
                allies.append(actor.fighter(self.tick))
            elif self._visible(viewer, actor):
                rivals.append(actor.fighter(self.tick))
        score = tuple(self.score)
        if self.mode == HEIST:
            score = tuple(round(100 * value / 8400) for value in self.safes)
        if viewer.side == 1:
            score = score[::-1]
        return CombatFrame(viewer.fighter(self.tick), tuple(rivals), tuple(allies), score,
                           round(100 * (1 - self.tick / self.limit)))

    def _ball_goal_shot(self, actor, goal, view, extra_lanes):
        origin = actor.position
        reach = TILE * (6.1 if actor.charge >= 1 else 4.6)
        flipped = actor.side != 0
        towards_top = (origin[0], 460 - origin[1]) if flipped else origin
        def lanes(extra):
            for x, y in goal_kick_targets(RED_GOAL, GOAL_SPAN, towards_top, extra=extra):
                yield x, 460 - y if flipped else y

        def score(target):
            if math.dist(origin, target) > reach or not _clear(origin, target, self.walls, padding=7):
                return None
            gap = min((self._ball_interception_gap(origin, target, enemy) for enemy in view.enemies), default=90)
            if gap < 24:
                return None
            ally_gap = min((_point_distance_to_path(ally.position, origin, target) for ally in view.allies), default=90)
            return goal_shot_value(origin, goal, target, gap, ally_gap)

        def wide(target):
            return _clear(origin, target, self.walls, padding=13)

        return choose_goal_shot(lanes(False), lanes(True), score, wide if extra_lanes else None)

    def _ball_interception_gap(self, origin, target, fighter):
        arrival = self.delay / 1000 + min(.55, math.dist(origin, fighter.position) / 238)
        future = tuple(point + speed * arrival for point, speed in zip(fighter.position, fighter.velocity))
        current = _point_distance_to_path(fighter.position, origin, target)
        return min(current, _point_distance_to_path(future, origin, target)) if self.passable(fighter.position, future) else current

    def _ball_plan(self, actor, view=None, *, extra_lanes=False):
        goal, own = (RED_GOAL, BLUE_GOAL) if actor.side == 0 else (BLUE_GOAL, RED_GOAL)
        if self.carrier is actor:
            target = None
            if actor.ammo >= 1:
                if view is not None:
                    target = self._ball_goal_shot(actor, goal, view, extra_lanes)
                elif (math.dist(actor.position, goal) <= TILE * (6.1 if actor.charge >= 1 else 4.6)
                      and self.projectile(actor.position, goal)):
                    target = goal
            if target is None:
                return BallPlan("Conduzindo", goal, holding=True, objective="advance")
            return BallPlan("Linha de gol", target, holding=True, kick=True,
                            super_kick=math.dist(actor.position, target) > 4.6 * TILE, objective="goal")
        target = self.carrier.position if self.carrier else self.ball
        defensive = bool(self.carrier and self.carrier.side != actor.side and math.dist(target, own) < TILE * 4.5)
        objective = "defend" if defensive else "support" if self.carrier and self.carrier.side == actor.side else "collect"
        return BallPlan("Disputando o objetivo", target, defensive=defensive, objective=objective,
                        carrier=self.carrier.position if self.carrier else None)

    def decision(self, actor=None, tuning=None):
        actor, tuning = actor or self.hero, tuning or self.tuning
        view = self.view(actor)
        delay = max(.05, (self.delay + tuning.lead_ms) / 1000)
        timing = {"input_delay": delay, "can_probe": False}
        plan, objective, cubes, escape = None, None, (), None
        if self.mode == BALL:
            plan = self._ball_plan(actor, view, extra_lanes=tuning.extra_goal_lanes)
            action = decide(view, plan, TILE, self.projectile, self.passable,
                            retreat_percent=tuning.retreat_percent, objective_play=tuning.objective_play, **timing)
        elif self.mode == TRIO:
            escape = CENTER if math.dist(actor.position, CENTER) > self.gas_radius() - 30 else None
            cubes = {"boxes": tuple(self.boxes), "drops": tuple(self.pickups)}
            action = decide_trio(view, TILE, self.projectile, self.passable,
                                 cubes=cubes, escape=escape,
                                 retreat_percent=tuning.retreat_percent, objective_play=tuning.objective_play, **timing)
        else:
            own_safe, enemy_safe = ((BLUE_GOAL, RED_GOAL) if actor.side == 0 else (RED_GOAL, BLUE_GOAL))
            objective = Objective(tuple(self.pickups), self.zones, own_safe, enemy_safe, view.score, view.seconds, actor.gems)
            action = team_decision(self.mode, view, objective, TILE, self.projectile, self.passable, tuning=tuning, **timing)
        coached = self.coached and actor is self.hero
        if tuning.role_play or coached:
            from circuit_tactics import specialize

            def walk(origin, target):
                return ((self.mode != TRIO or math.dist(target, CENTER) <= self.gas_radius() - 8)
                        and self.passable(origin, target))

            options = {"ball": plan, "objective": objective, "cubes": cubes, "escape": escape}
            baseline = specialize(self.mode, actor.profile.name, view, action, TILE, self.projectile, walk,
                                 **options) if tuning.role_play else action
            if coached:
                from tactical_policy import MIN_SCORE, eligible, features

                alternative = specialize(self.mode, actor.profile.name, view, action, TILE, self.projectile, walk,
                                         include_roster=True, **options)
                protected = bool(plan and (plan.holding or plan.defensive))
                usable = alternative != baseline and eligible(
                    self.mode, view, alternative, baseline, TILE, self.projectile, walk,
                    escape=escape, protected=protected,
                )
                if self.coach_trace is not None and self.coach_checks < 6 and not protected and escape is None:
                    probe = alternative if usable else self._exploratory_action(view, baseline, walk)
                    if probe is not None:
                        self.coach_checks += 1
                        effect = self._compare_coaching_actions(baseline, probe)
                        if effect is not None:
                            self.coach_trace.extend((
                                (features(self.mode, view, baseline, probe, TILE).tolist(), effect),
                                (features(self.mode, view, probe, baseline, TILE).tolist(), 1 - effect),
                            ))
                if usable and (self.coach_model is None or
                               self.coach_model.score(features(self.mode, view, baseline, alternative, TILE)) >= MIN_SCORE):
                    baseline = alternative
            action = baseline
        action = self._avoid_area(actor, action, tuning)
        protected = bool(plan and (plan.holding or plan.defensive))
        leaving_area = action.reason == "Saindo de dano em área"
        if self.adaptation is not None and actor is self.hero:
            stamp = self.tick * STEP_SECONDS
            self.adaptation.observe(view, stamp, (0, 0), TILE)

            def walk(origin, target):
                return self.passable(origin, target) and (self.mode != TRIO or math.dist(target, CENTER) <= self.gas_radius())

            action = self.adaptation.choose(view, action, mode=self.mode, tile=TILE, clear=self.projectile,
                                            walk=walk, now=stamp, delay=delay, emergency=leaving_area or escape is not None,
                                            protect=protected or action.objective_priority, objective=objective,
                                            ball=plan, hazards=self.hazards(actor))
            if self.adaptation.wall_route is not None:
                rectangles = tuple((x, y, x + w, y + h) for x, y, w, h in self.walls)

                def blocked(origin, target, boxes):
                    return not _clear(origin, target, ((x, y, right - x, bottom - y)
                                                       for x, y, right, bottom in boxes), padding=7)

                action = self.adaptation.final_route(
                    view, action, mode=self.mode, tile=TILE, clear=self.projectile, walk=walk, blocked=blocked,
                    now=stamp, walls=rectangles, shape=(456, 960), delay=delay,
                    protect=protected or action.objective_priority, emergency=leaving_area or escape is not None,
                    ball=plan, objective=objective, hazards=self.hazards(actor))
        if protected or leaving_area:
            return action
        if action.action == "super" and actor.level >= 11 and actor.profile.hypercharge and actor.hyper_meter >= 1:
            return replace(action, action="hypercharge", target=actor.position)
        if actor.gadget and self.tick >= actor.gadget_at and gadget_use(
                actor.gadget, view, action, TILE, self.projectile, self.passable):
            target = min(view.enemies, key=lambda rival: math.dist(actor.position, rival.position)).position
            return replace(action, action="gadget", target=target)
        return action

    def _exploratory_action(self, view, baseline, walk):
        from tactical_policy import eligible

        if (baseline.objective_priority or baseline.retreat or baseline.move is None
                or math.dist(view.own.position, baseline.move) < TILE * .65):
            return None
        probe = replace(baseline, move=None)
        return probe if eligible(self.mode, view, probe, baseline, TILE, self.projectile, walk) else None

    def _compare_coaching_actions(self, baseline, alternative):
        """Branch the same state and random stream for one action, then replay the reference."""
        values = []
        for action in (baseline, alternative):
            branch = deepcopy(self)
            branch.coached, branch.coach_trace = False, None
            branch.step(branch._avoid_area(branch.hero, action, branch.tuning))
            for _ in range(3):
                if branch.done:
                    break
                branch.step(branch.decision())
            values.append(branch._coaching_value())
        gain = values[1] - values[0]
        return int(gain > 0) if abs(gain) >= .25 else None

    def _coaching_value(self):
        own = self.hero
        health = sum((1 if actor.side == 0 else -.5) * actor.hp / actor.maximum
                     for actor in self.actors)
        value = 2 * own.hp / own.maximum + health + 4 * self.kills - 13 * self.deaths - 4 * self.blocked
        if self.mode == TRIO:
            return value + .8 * own.cubes
        if self.mode == HEIST:
            return value + (self.safes[0] - self.safes[1]) / 840
        if self.mode == KNOCKOUT:
            return value + 5 * (self.rounds[0] - self.rounds[1])
        weight = {BALL: 10, BOUNTY: 1, GEMS: 1.75, ZONE: .45}[self.mode]
        return value + weight * (self.score[0] - self.score[1]) + .35 * self.gems

    def hazards(self, actor):
        return tuple(area for owner, area, ends, _ in self.ground if owner.side != actor.side and self.tick < ends)

    def _avoid_area(self, actor, action, tuning):
        areas = self.hazards(actor)
        key = id(actor)
        if not areas:
            self.area_exits.pop(key, None)
            return action
        if key not in self.area_exits:
            self.area_exits[key] = AreaExit()
        return self.area_exits[key].choose(action, actor.position, areas, TILE, self.passable,
                                           self.tick * STEP_SECONDS, tuning.hazard_margin,
                                           can_fight=actor.hp >= actor.maximum * .45)[0]

    def _rival(self, actor):
        enemies = [other for other in self.actors if other.hp > 0 and other.side != actor.side]
        visible = [other for other in enemies if self._visible(actor, other)]
        target = min(visible, key=lambda other: math.dist(other.position, actor.position), default=None)
        position = actor.position
        if self.mode == BALL:
            plan = self._ball_plan(actor)
            if plan.kick:
                return Decision("Chute rival", action="super_kick" if plan.super_kick else "kick", target=plan.target)
            objective = plan.target
        elif self.mode == TRIO and math.dist(position, CENTER) > self.gas_radius() - 26:
            objective = CENTER
        elif self.mode == TRIO and self.pickups:
            objective = min(self.pickups, key=lambda point: math.dist(point, position))
        elif self.mode == GEMS and self.pickups:
            objective = min(self.pickups, key=lambda point: math.dist(point, position))
        elif self.mode == ZONE:
            objective = min(self.zones, key=lambda point: math.dist(point, position))
        elif self.mode == HEIST:
            objective = RED_GOAL if actor.side == 0 else BLUE_GOAL
        else:
            objective = target.position if target else CENTER

        if actor.hp < actor.maximum * (.27 if actor.style == "press" else .42) and target is not None:
            objective = actor.start
        if actor.style == "flank" and target and math.dist(position, target.position) > TILE * 3:
            sign = -1 if position[0] < target.position[0] else 1
            objective = (objective[0] + sign * TILE * 1.4, objective[1])
        if target and (self.mode != BALL or self.carrier is not actor):
            ready = actor.charge >= 1 and not actor.profile.super.utility and actor.profile.super.aim != "self"
            ability = actor.profile.super if ready else actor.profile.attack
            dist = math.dist(position, target.position)
            if dist < TILE * ability.reach and (ability.pierces or ability.aim in {"jump", "lob"} or self.projectile(position, target.position)):
                if actor.style == "cover" and dist <= TILE * ability.reach * .68:
                    objective = None
                return Decision("Pressão de rival", objective, "super" if ready else "attack", target.position, ability)
        if self.mode == HEIST and objective in {BLUE_GOAL, RED_GOAL} and math.dist(position, objective) < actor.profile.attack.reach * TILE:
            return Decision("Ataque ao cofre", action="attack", target=objective, ability=actor.profile.attack, target_is_box=True)
        return Decision("Movimento de rival", objective)

    def _move(self, actor, decision):
        before = actor.position
        if decision.move is None:
            actor.velocity = (0, 0)
            return
        destination = decision.move
        shared = actor is self.hero and self.adaptation is not None and self.adaptation.wall_route is not None
        legacy_walk = not shared and (actor is not self.hero or self.adaptation is None or "movement" not in self.adaptation.features)
        if legacy_walk and actor is self.hero and self.route and self.tick < self.route[1] and not decision.retreat:
            destination = self.route[0]
        speed = actor.profile.speed * TILE * STEP_SECONDS * .70
        if actor.hyper_until > self.tick:
            speed *= 1 + actor.profile.hypercharge.speed / 100
        point = _walk(before, destination, speed)
        if shared and not self.passable(before, point):
            point = before
        elif not self.passable(before, point):
            dx, dy = point[0] - before[0], point[1] - before[1]
            options = ((before[0] + sign * dy, before[1] - sign * dx) for sign in (1, -1))
            point = next((item for item in options if self.passable(before, item)), before)
            if legacy_walk and actor is self.hero and point != before:
                self.route = point, self.tick + max(1, round(self.tuning.route_ms / (1000 * STEP_SECONDS)))
        velocity = tuple((end - start) / STEP_SECONDS for start, end in zip(before, point))
        if sum(a * b for a, b in zip(velocity, actor.velocity)) < -160:
            actor.last_turn = self.tick
        actor.velocity = velocity
        actor.position = point
        if actor is self.hero and actor.velocity != (0, 0):
            if self.previous_heading and sum(a * b for a, b in zip(actor.velocity, self.previous_heading)) < -100:
                self.turns += 1
            self.previous_heading = actor.velocity

    def _cast(self, actor, decision, roll):
        action, target = decision.action, decision.target
        if action == "hold" or target is None:
            return None, False
        if action == "hypercharge":
            if actor.level >= 11 and actor.profile.hypercharge and actor.hyper_meter >= 1:
                actor.hyper_meter, actor.hyper_until = 0, self.tick + 7
                return action, False
            return None, False
        if action == "gadget":
            return self._gadget(actor, target), False
        is_super = action in {"super", "super_kick"}
        if (is_super and actor.charge < 1) or (not is_super and actor.ammo < 1):
            return None, False
        if action in {"kick", "super_kick"} and actor is self.carrier:
            if not self.projectile(actor.position, target):
                return None, True
            goal = RED_GOAL if actor.side == 0 else BLUE_GOAL
            defenders = [other for other in self.actors if other.hp > 0 and other.side != actor.side]
            on_goal = abs(target[0] - goal[0]) <= GOAL_SPAN / 2 - 8 and abs(target[1] - goal[1]) < 18
            danger = min((math.dist(other.position, goal) for other in defenders), default=150)
            gap, _, interception = min(((self._ball_interception_gap(actor.position, target, other), i, other)
                                        for i, other in enumerate(defenders)), default=(math.inf, 0, None))
            if gap < 17:
                self.ball = interception.position
            elif on_goal and roll < min(.96, .52 + .004 * danger):
                self.score[actor.side] += 1
                self.goals += actor is self.hero
                self.ball = CENTER
            else:
                self.ball = _walk(actor.position, target, TILE * (6 if is_super else 4.6))
            self.carrier = None
        else:
            active_hyper = actor.profile.hypercharge if actor.hyper_until > self.tick else None
            ability = active_hyper.super if active_hyper and is_super and active_hyper.super else decision.ability
            if ability is None:
                return None, False
            damaging_utility = self.portfolio and (ability.damage or ability.percent_current or ability.percent_max)
            through = ability.pierces or ability.aim in {"lob", "jump", "self"}
            if not through and not self.projectile(actor.position, target):
                return None, True
            distance = math.dist(actor.position, target) / TILE
            if distance > ability.reach + .28:
                return None, False
            if decision.target_is_box and self.mode == TRIO and (box := self._nearest_box(target)):
                self.boxes[box] -= ability.per_hit(actor.level, distance, self.boxes[box], 2100) * ability.impacts
                if self.boxes[box] <= 0:
                    del self.boxes[box]
                    self.pickups.append(box)
            elif decision.target_is_box and self.mode == HEIST:
                damage = ability.per_hit(actor.level, distance, 8400, 8400) * ability.impacts * .52
                self._damage_safe(actor, damage * self._boost(actor))
            elif (ground := GROUND_EFFECTS.get((actor.profile.name.casefold(), is_super))) is not None:
                radius, seconds = ground
                damage = ability.per_hit(actor.level, distance, 7200, 7200) * .48 * (1 + actor.cubes / 10)
                self.ground.append((actor, Area(target, radius * TILE), self.tick + math.ceil(seconds / STEP_SECONDS),
                                    damage))
            elif ability.heal or ability.aim == "self" or (ability.utility and not damaging_utility):
                if (is_super and ability.utility and actor.profile.name.casefold() in {"jessie", "8-bit"}
                        and self.passable(target, target)):
                    self.deployments = [entry for entry in self.deployments if entry[0] is not actor]
                    self.deployments.append((actor, target, self.tick + 11))
                for other in self.actors:
                    if other.side == actor.side and other.hp > 0 and math.dist(other.position, target) < TILE * 1.8:
                        other.hp = min(other.maximum, other.hp + max(0, ability.heal) * .7)
                if ability.aim == "jump" and self.passable(target, target):
                    actor.position = target
            else:
                rivals = [other for other in self.actors if other.hp > 0 and other.side != actor.side]
                victim = min(rivals, key=lambda other: math.dist(other.position, target), default=None)
                if victim is not None:
                    flight_time = min(.44, distance / max(1, ability.speed) + ability.windup + self.delay / 1000)
                    future = tuple(p + v * flight_time for p, v in zip(victim.position, victim.velocity))
                    error = math.dist(future, target) / TILE
                    tap = (actor is self.hero and action == "attack" and ability.aim == "line" and not ability.variable
                           and distance <= min(2.45, ability.reach - .18) and
                           math.dist(victim.position, target) / TILE < .39 + self.tuning.quick_margin / 100
                           and sum(math.dist(other.position, actor.position) < TILE * 2.8 for other in rivals) == 1)
                    if roll < max(.08, .96 - error * (.32 if tap else .44)):
                        share = .44 if distance > ability.reach * .7 else .74
                        injury = ability.per_hit(actor.level, distance, victim.hp, victim.maximum) * ability.impacts * share
                        if active_hyper:
                            injury *= 1 + active_hyper.damage / 100
                        self._damage(victim, injury * (1 + actor.cubes / 10) * self._boost(actor), actor)
                        if actor is self.hero:
                            self.hero_attack_hit = True
                        actor.charge = min(1.35, actor.charge + .25)
                        actor.hyper_meter = min(1, actor.hyper_meter + .18)
                    elif self.adaptation is not None and actor is self.hero and (
                            victim.track_id == decision.track_id and math.hypot(*victim.velocity) >= TILE * .65):
                        relative = tuple(pos - aim for pos, aim in zip(future, target))
                        speed = sum(v * v for v in victim.velocity)
                        self.adaptation.feedback(victim.track_id, ability.aim,
                                                 sum(a * b for a, b in zip(relative, victim.velocity)) / speed)
                    if is_super and ability.aim == "jump" and self.passable(target, target):
                        actor.position = target
                    if tap:
                        action = "quick_shot"
        if is_super:
            actor.charge = 0
        elif action != "kick" or actor.profile.name.casefold() != "carl":
            actor.ammo -= 1
        return action, False

    def _gadget(self, actor, target):
        name = actor.gadget
        if not name or self.tick < actor.gadget_at:
            return None
        actor.gadget_at = self.tick + 16
        if name in {"Hardcore", "Tuning Fork", "Herbal Tonic", "Chill Pill", "T-Bone Missile"}:
            actor.hp = min(actor.maximum, actor.hp + actor.maximum * .15)
        elif name == "Speedloader":
            actor.ammo = actor.profile.ammo
        elif name == "Lets Fly":
            actor.charge = min(1.35, actor.charge + .5)
        elif name in {"Fast Forward", "Flying Hook"}:
            destination = _walk(actor.position, target, TILE * 1.6)
            if self.passable(actor.position, destination):
                actor.position = destination
        else:
            victim = next((other for other in self.actors if other.side != actor.side and other.hp > 0
                           and math.dist(other.position, target) < TILE), None)
            if victim is not None:
                self._damage(victim, victim.maximum * .10, actor)
        return "gadget"

    def _nearest_box(self, target):
        return next((point for point in self.boxes if math.dist(point, target) < 12), None)

    def _boost(self, actor):
        return 1.25 if any(owner.side == actor.side and owner.profile.name.casefold() == "8-bit"
                           and math.dist(actor.position, point) <= TILE * 3.4
                           for owner, point, until in self.deployments if until > self.tick) else 1

    def _damage_safe(self, actor, amount):
        index = 1 - actor.side
        damage = min(self.safes[index], amount)
        self.safes[index] -= damage
        if actor is self.hero:
            self.safe_damage += damage

    def _tick_deployments(self):
        self.deployments = [entry for entry in self.deployments if entry[2] > self.tick]
        if self.tick % 2:
            return
        for actor, point, _ in self.deployments:
            if actor.profile.name.casefold() != "jessie":
                continue
            enemies = [(math.dist(point, rival.position), index, rival) for index, rival in enumerate(self.actors)
                       if rival.hp > 0 and rival.side != actor.side
                       and math.dist(point, rival.position) <= TILE * 4.5 and self.projectile(point, rival.position)]
            injury = max(200, at_power(actor.profile.super.damage, actor.level) * .37)
            goal = RED_GOAL if actor.side == 0 else BLUE_GOAL
            safe_distance = math.dist(point, goal)
            if (self.mode == HEIST and safe_distance <= TILE * 4.5 and self.projectile(point, goal)
                    and (not enemies or safe_distance < min(enemies)[0])):
                self._damage_safe(actor, injury)
            elif enemies:
                self._damage(min(enemies)[2], injury, actor)

    def _damage(self, actor, amount, attacker=None):
        if actor.hyper_until > self.tick:
            amount *= 1 - actor.profile.hypercharge.shield / 100
        actor.hp = max(0, actor.hp - amount)
        actor.last_hit = self.tick
        if actor.hp > 0:
            return
        self.deaths += actor is self.hero
        if actor is self.hero and self.adaptation is not None:
            self.adaptation.reset()
        self.kills += attacker is self.hero
        if actor is self.carrier:
            self.carrier, self.ball = None, actor.position
        if self.mode == GEMS:
            self.pickups.extend([actor.position] * actor.gems)
            actor.gems = 0
        if self.mode == TRIO and actor.cubes:
            self.pickups.append(actor.position)
        if self.mode == BOUNTY and attacker is not None:
            self.score[attacker.side] += actor.stars
            attacker.stars = min(7, attacker.stars + 1)
        if self.mode != KNOCKOUT:
            actor.respawn = self.tick + (8 if self.mode == TRIO else 5)
        actor.cubes = 0

    def _objectives(self):
        alive = [actor for actor in self.actors if actor.hp > 0]
        if self.mode == BALL and self.carrier is None:
            self.carrier = next((actor for actor in alive if math.dist(actor.position, self.ball) < 20), None)
        if self.mode in {GEMS, TRIO}:
            if self.mode == GEMS and self.tick % 6 == 0:
                self.pickups.append((CENTER[0] + (self.tick % 5 - 2) * 18, CENTER[1]))
            for actor in alive:
                pickup = next((point for point in self.pickups if math.dist(actor.position, point) < 19), None)
                if pickup is not None:
                    self.pickups.remove(pickup)
                    if self.mode == GEMS:
                        actor.gems += 1
                        self.gems += actor is self.hero
                    else:
                        actor.cubes += 1
                        actor.hp += 400
            if self.mode == GEMS:
                self.score = [sum(actor.gems for actor in alive if actor.side == side) for side in range(2)]
                for side in range(2):
                    if self.score[side] >= 10 and self.score[side] > self.score[1 - side]:
                        self.gem_countdown[side] += 1
                    else:
                        self.gem_countdown[side] = 0
                if self.hero.gems and any(actor is not self.hero and actor.side == 0
                                          and math.dist(actor.position, self.hero.position) < TILE * 3.5 for actor in alive):
                    self.support += 1
        if self.mode == ZONE:
            for zone in self.zones:
                owners = {actor.side for actor in alive if math.dist(actor.position, zone) < 41}
                if len(owners) == 1:
                    self.score[owners.pop()] += 1
                if self.hero.hp > 0 and math.dist(self.hero.position, zone) < 41:
                    self.zone_ticks += 1
        if self.mode == TRIO:
            for actor in alive:
                if math.dist(actor.position, CENTER) > self.gas_radius():
                    self._damage(actor, actor.maximum * .16)
        sides = {actor.side for actor in self.actors if actor.hp > 0}
        if self.mode == TRIO and 0 not in sides:
            self.trio_placement = max(2, min(4, len(sides) + 1))
        if self.mode == KNOCKOUT and (len(sides) <= 1 or (self.tick + 1) % 18 == 0):
            life = [sum(actor.hp / actor.maximum for actor in self.actors if actor.side == side) for side in range(2)]
            for side in range(2):
                self.rounds[side] += life[side] > life[1 - side]
            if max(self.rounds) < 2 and self.tick + 1 < self.limit:
                for actor in self.actors:
                    actor.reset()
        else:
            for actor in self.actors:
                if actor.respawn is not None and self.tick >= actor.respawn and actor.side in sides:
                    actor.reset()
            if self.mode not in {TRIO, KNOCKOUT}:
                for actor in self.actors:
                    if actor.respawn is not None and self.tick >= actor.respawn:
                        actor.reset()
        self.done = (self.tick + 1 >= self.limit or self.mode == BALL and max(self.score) >= 2
                     or self.mode == TRIO and (len(sides) <= 1 or 0 not in sides)
                     or self.mode == GEMS and max(self.gem_countdown) >= math.ceil(15 / STEP_SECONDS)
                     or self.mode == HEIST and min(self.safes) <= 0
                     or self.mode == KNOCKOUT and max(self.rounds) >= 2)

    def step(self, action, *, team_actions=None):
        if self.done:
            raise RuntimeError("Reinicie a arena para processar outro episódio.")
        rolls = [self.rng.random() for _ in self.actors]
        actions = [action]
        for index, actor in enumerate(self.actors[1:], 1):
            if actor.hp <= 0:
                actions.append(Decision("Fora da rodada"))
            elif team_actions and index in team_actions:
                actions.append(team_actions[index])
            elif self.rival_tuning is not None and index % 3 == 1:
                actions.append(self.decision(actor, self.rival_tuning))
            else:
                actions.append(self._rival(actor))
        previous = self.hero.position
        target = None
        if (self.adaptation is not None and RELEASE_AIM in self.adaptation.features and action.action == "attack"
                and not action.target_is_box and action.ability is not None and action.ability.aim in {"line", "lob"}):
            original = self.view()
            tracked = target_for(original, action, TILE)
            target = tracked.track_id if tracked is not None else None
        sent, blocked = None, False
        order = list(zip(self.actors, actions, rolls))
        first = self.tick % len(order)
        for actor, decision, roll in order[first:] + order[:first]:
            if actor.hp <= 0:
                continue
            self.hero_attack_hit = False
            if actor is self.hero and target is not None:
                now = self.tick * STEP_SECONDS + self.delay / 1000
                ready = round(now * 1_000_000_000)
                frame = SimpleNamespace(number=self.tick, ready_ns=ready)
                snapshot = AimSnapshot(frame, self.view(), (0,), (0, 0), now, self.projectile, None, TILE)
                adjusted = resolve_aim(decision, target, snapshot, snapshot, now_ns=ready, now=now)
                decision = adjusted.action if adjusted is not None else replace(decision, action="hold", target=None)
            executed, missed = self._cast(actor, decision, roll)
            if actor is self.hero:
                sent, blocked = executed, missed
                self.blocked += missed
                if self.adaptation is not None:
                    if decision.action in SHOT_ACTIONS and (sent or missed) and not decision.target_is_box:
                        self.combat_shots += 1
                        self.combat_hits += self.hero_attack_hit
                    vector = (tuple(end - start for start, end in zip(actor.position, decision.move))
                              if decision.move is not None else None)
                    self.adaptation.motion.sent(vector, actor.position, self.tick * STEP_SECONDS, TILE)
                    x, y = actor.position
                    dx, dy = vector or (0, 0)
                    self.motion_samples.append(((x / 960, y / 456), (round(self.tick * STEP_SECONDS * 1000), dx, dy, 0, 0)))
            self._move(actor, decision)
            actor.ammo = min(actor.profile.ammo, actor.ammo + STEP_SECONDS / max(.46, actor.profile.reload or 1.5))
            if self.tick - actor.last_hit >= 4:
                actor.hp = min(actor.maximum, actor.hp + actor.maximum * .047)
        self._tick_ground()
        self._tick_deployments()
        self._objectives()
        self.tick += 1
        latency = self.delay - 29 if sent == "quick_shot" else self.delay
        if sent:
            self.reactions.append(latency)
        return {"executed": sent, "line_blocked": blocked, "movement": previous != self.hero.position,
                "latency_ms": latency if sent else -1}

    def _tick_ground(self):
        self.ground = [entry for entry in self.ground if entry[2] > self.tick]
        if not self.ground:
            return
        exposed = False
        for actor in self.actors:
            hits = {}
            for owner, area, _, damage in self.ground:
                if actor.hp > 0 and owner.side != actor.side and math.dist(area.center, actor.position) < area.radius:
                    previous = hits.get(id(owner))
                    if previous is None or damage > previous[1]:
                        hits[id(owner)] = owner, damage
            if hits and actor is self.hero:
                exposed = True
            for owner, damage in hits.values():
                self._damage(actor, damage, owner)
                if actor.hp <= 0:
                    self.area_deaths += actor is self.hero
                    break
                owner.charge = min(1.35, owner.charge + .08)
        if exposed:
            self.area_exposure_ms += round(STEP_SECONDS * 1000)

    def outcome(self):
        placement_confirmed = True
        if self.mode == TRIO:
            alive = {actor.side for actor in self.actors if actor.hp > 0}
            placement = self.trio_placement
            placement_confirmed = placement is not None or alive == {0}
            if placement is None:
                life = {side: sum(actor.hp / actor.maximum for actor in self.actors if actor.side == side) for side in alive}
                placement = 1 + sum(life[other] >= life.get(0, 0) for other in alive - {0})
            result = ("1st", "2nd", "3rd", "4th")[placement - 1]
            won = result == "1st"
        elif self.mode == KNOCKOUT:
            won = self.rounds[0] >= 2
        elif self.mode == HEIST:
            won = self.safes[0] > self.safes[1]
        else:
            won = self.score[0] > self.score[1]
        if self.mode != TRIO:
            result = "victory" if won else "defeat"
        row = {"confirmed": True, "result": result,
               "own_goals": self.goals, "own_gems_collected": self.gems, "gems_confirmed": True,
               "gem_support": self.support > 0, "statistics": {"eliminations": self.kills, "deaths": self.deaths},
               "statistics_confirmed": True}
        contribution = self.support + max(0, self.score[0] - self.score[1])
        latencies = sorted(self.reactions)
        p95 = latencies[math.ceil(len(latencies) * .95) - 1] if latencies else self.delay
        objectives = {ZONE: self.zone_ticks, HEIST: round(self.safe_damage), KNOCKOUT: self.rounds[0]}
        motion = trajectory_motion(self.motion_samples) if self.motion_samples else None
        return Outcome(won, not qualifying_failure(self.mode, row), self.kills, self.deaths, self.goals, self.gems,
                       contribution, self.blocked, self.turns, p95, self.area_exposure_ms, self.area_deaths,
                       result=result, objective_value=objectives.get(self.mode, 0), combat_shots=self.combat_shots,
                       combat_hits=self.combat_hits, combat_active_ms=motion["observed_ms"] if motion else 0,
                       combat_stalled_ms=motion["stalled_ms"] if motion else 0,
                       combat_command_ms=motion["command_ms"] if motion else 0, placement_confirmed=placement_confirmed)


def simulate_match(mode, brawler, tuning, seed, *, frame_delay_ms=125, recorder=None, heldout=False, rival_tuning=None,
                   case=None, combat_features=(), measure_combat=False, portfolio=False, coached=False, coach_model=None,
                   coach_trace=None):
    settings = {"frame_delay_ms": frame_delay_ms, "heldout": heldout, "case": case}
    teams = None
    if rival_tuning is not None and not (combat_features or measure_combat or portfolio):
        try:
            teams = make_parallel_env(mode, brawler, tuning, **settings)
            arena = teams.begin(seed)
        except ImportError:
            teams = None
    if teams is None:
        arena = Arena(mode, brawler, tuning, seed, rival_tuning=rival_tuning,
                      combat_features=combat_features, measure_combat=measure_combat, portfolio=portfolio,
                      coached=coached, coach_model=coach_model, coach_trace=coach_trace, **settings)
    while not arena.done:
        action = arena.decision() if arena.hero.hp > 0 else Decision("Fora da rodada")
        view = arena.view() if recorder is not None else None
        hazards = arena.hazards(arena.hero) if recorder is not None else ()
        info = teams.policy_step(action, rival_tuning) if teams is not None else arena.step(action)
        if recorder is not None:
            recorder.sample(view, action, (arena.tick - 1) * STEP_SECONDS, sent=bool(info["executed"]),
                            movement=info["movement"], latency=info["latency_ms"], executed=info["executed"],
                            frame_id=arena.tick, line_blocked=info["line_blocked"], hazards=hazards,
                            area_step=action.reason == "Saindo de dano em área")
    if recorder is not None:
        recorder.sample(arena.view(), Decision("Fim do episódio"), arena.tick * STEP_SECONDS,
                        sent=False, movement=False, latency=-1, frame_id=arena.tick + 1)
    return arena.outcome()


def make_env(mode, brawler, tuning, *, heldout=False, frame_delay_ms=125):
    """Expose the same transition loop to Gymnasium without loading it on the phone path."""
    import gymnasium as gym
    import numpy as np

    class CircuitEnv(gym.Env):
        metadata = {"render_modes": []}
        observation_space = gym.spaces.Box(-np.inf, np.inf, (OBSERVATION_SIZE,), dtype=np.float32)
        action_space = gym.spaces.Box(
            np.array([0, -1, -1, -1, -1, 0, 0, 0], dtype=np.float32),
            np.array([8, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32),
        )

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.arena = Arena(mode, brawler, tuning, int(self.np_random.integers(0, 1 << 48)),
                               frame_delay_ms=frame_delay_ms, heldout=heldout)
            return np.asarray(observation(self.arena.view()), dtype=np.float32), {"layout": self.arena.layout}

        def step(self, action):
            kind = ACTION_NAMES[int(np.clip(round(float(action[0])), 0, KINDS["hypercharge"]))]
            x, y = self.arena.hero.position
            move = (x + float(action[1]) * 960, y + float(action[2]) * 456) if action[6] >= .5 else None
            target = (x + float(action[3]) * 960, y + float(action[4]) * 456)
            ability = self.arena.hero.profile.super if kind.startswith("super") else self.arena.hero.profile.attack
            info = self.arena.step(Decision("Ação da arena", move, kind, target, ability, retreat=action[7] >= .5))
            result = self.arena.outcome() if self.arena.done else None
            reward = float(result.score) / 100 if result else 0.0
            return np.asarray(observation(self.arena.view()), dtype=np.float32), reward, self.arena.done, False, info

    return CircuitEnv()


def make_parallel_env(mode, brawler, tuning, **settings):
    """PettingZoo wrapper for simultaneous, independently controlled fighters."""
    from gymnasium import spaces
    import numpy as np
    from pettingzoo import ParallelEnv

    class CircuitTeams(ParallelEnv):
        metadata = {"name": "borabrawl_circuit_v1", "render_modes": []}
        possible_agents = [f"brawler_{index}" for index in range(12 if mode == TRIO else 6)]
        _observations = spaces.Box(-np.inf, np.inf, (OBSERVATION_SIZE,), dtype=np.float32)
        _actions = spaces.Box(np.asarray([0, -1, -1, -1, -1, 0, 0, 0], dtype=np.float32),
                              np.asarray([9, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32))

        def begin(self, seed):
            self.arena = Arena(mode, brawler, tuning, seed, **settings)
            self.agents = self.possible_agents.copy()
            return self.arena

        def observation_space(self, agent):
            return self._observations

        def action_space(self, agent):
            return self._actions

        def observe(self, agent):
            index = self.possible_agents.index(agent)
            return np.asarray(observation(self.arena.view(self.arena.actors[index])), dtype=np.float32)

        def reset(self, seed=None, options=None):
            self.begin(seed if seed is not None else Random().randrange(1 << 48))
            return {agent: self.observe(agent) for agent in self.agents}, {agent: {} for agent in self.agents}

        def policy_step(self, action, rival):
            choices = {index: self.arena.decision(actor, rival)
                       for index, actor in enumerate(self.arena.actors[1:], 1) if actor.hp > 0 and index % 3 == 1}
            return self.arena.step(action, team_actions=choices)

        def step(self, actions):
            decisions = {}
            for agent, action in actions.items():
                index = self.possible_agents.index(agent)
                actor = self.arena.actors[index]
                kind = ACTION_NAMES[int(np.clip(round(float(action[0])), 0, len(ACTION_NAMES) - 1))]
                x, y = actor.position
                move = (x + float(action[1]) * 960, y + float(action[2]) * 456) if action[6] >= .5 else None
                target = (x + float(action[3]) * 960, y + float(action[4]) * 456)
                ability = actor.profile.super if kind.startswith("super") else actor.profile.attack
                decisions[index] = Decision("Ação do brawler", move, kind, target, ability, retreat=action[7] >= .5)
            info = self.arena.step(decisions.pop(0, Decision("Aguardando")), team_actions=decisions)
            agents = self.agents
            done = self.arena.done
            score = self.arena.outcome().score / 100 if done else 0.0
            observations = {agent: self.observe(agent) for agent in agents}
            if done:
                self.agents = []
            return (observations, {agent: score if index < 3 else -score for index, agent in enumerate(agents)},
                    dict.fromkeys(agents, done), dict.fromkeys(agents, False), {agent: dict(info) for agent in agents})

    return CircuitTeams()
