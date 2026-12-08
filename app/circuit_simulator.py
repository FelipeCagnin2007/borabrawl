"""A deterministic, headless model of the decisions the circuit needs to test."""

from dataclasses import dataclass, replace
import math
from random import Random

from brawl_ball import BallPlan
from brawl_ball_catalog import at_power, load_catalog
from brawl_ball_combat import decide
from brawl_ball_vision import CombatFrame, Fighter
from circuit_objectives import Objective, team_decision
from circuit_rules import BALL, BOUNTY, GEMS, HEIST, KNOCKOUT, TRIO, ZONE, qualifying_failure
from showdown_trio import decide_trio


TILE = 32
GOAL = (480, 70)
START = (466, 330)
OUR_SAFE, THEIR_SAFE = (478, 375), (481, 100)
ZONES = ((426, 220), (557, 211))
TICK = 0.48


@dataclass(frozen=True)
class Opponent:
    profile: object
    position: tuple
    life: float
    velocity: tuple = (0.0, 0.0)
    wounded_at: int = 0


@dataclass(frozen=True)
class Outcome:
    won: bool
    qualified: bool
    kills: int
    deaths: int
    goals: int
    gems: int
    contributions: int
    blocked: int
    turns: int
    reaction_ms: int
    area_exposure_ms: int = 0
    area_deaths: int = 0
    result: str | None = None
    objective_value: int = 0
    combat_shots: int = 0
    combat_hits: int = 0
    combat_active_ms: int = 0
    combat_stalled_ms: int = 0
    combat_command_ms: int = 0
    placement_confirmed: bool = True

    @property
    def score(self):
        return (70 * self.qualified + 30 * self.won + 10 * self.goals + 3 * min(3, self.gems)
                + 4 * self.kills - 13 * self.deaths + min(12, self.contributions) - 4 * self.blocked - self.turns)


def _walk(origin, target, length):
    distance = math.dist(origin, target)
    step = min(1, length / max(distance, 0.01))
    return (origin[0] + (target[0] - origin[0]) * step, origin[1] + (target[1] - origin[1]) * step)


def _clear(origin, target, walls, padding=0):
    ox, oy = origin
    tx, ty = target
    dx, dy = tx - ox, ty - oy
    near_x, far_x = (ox, tx) if dx >= 0 else (tx, ox)
    near_y, far_y = (oy, ty) if dy >= 0 else (ty, oy)
    for x, y, w, h in walls:
        left, right, top, bottom = x - padding, x + w + padding, y - padding, y + h + padding
        if left > far_x or right < near_x or top > far_y or bottom < near_y:
            continue
        lower, upper = 0.0, 1.0
        if dx > 0:
            lower, upper = max(lower, (left - ox) / dx), min(upper, (right - ox) / dx)
        elif dx < 0:
            lower, upper = max(lower, (right - ox) / dx), min(upper, (left - ox) / dx)
        if dy > 0:
            lower, upper = max(lower, (top - oy) / dy), min(upper, (bottom - oy) / dy)
        elif dy < 0:
            lower, upper = max(lower, (bottom - oy) / dy), min(upper, (top - oy) / dy)
        if lower <= upper:
            return False
    return True


def _geometry(pattern):
    return (
        ((338, 221, 38, 40), (566, 242, 56, 34)),
        ((414, 228, 37, 37), (529, 155, 36, 35), (346, 160, 40, 31)),
        ((432, 158, 41, 23), (491, 267, 49, 34), (568, 200, 39, 30)),
        (),
        ((367, 170, 70, 26), (516, 241, 36, 26)),
        ((400, 204, 46, 24), (526, 270, 42, 31), (470, 126, 31, 34)),
        ((315, 204, 48, 33), (503, 212, 39, 27), (572, 143, 41, 22)),
        ((427, 251, 41, 27),),
    )[pattern]


def _rivals(catalog, profiles, rng):
    return [Opponent(catalog.get(name), (418 + index * 111, 149 + rng.randrange(28)),
                     at_power(catalog.get(name).health, 8) * (0.52 + .21 * rng.random()))
            for index, name in enumerate(profiles)]


def simulate_match(mode, brawler, tuning, seed, *, frame_delay_ms=125, recorder=None, heldout=False):
    rng = Random(seed)
    catalog = load_catalog()
    profile = catalog.get(brawler)
    if profile is None:
        raise ValueError(f"Brawler ausente do catálogo · {brawler}")
    enemy_names = ("colt", "shelly", "ash", "carl", "8bit", "barley")
    pattern = seed % 4 + (4 if heldout else 0)
    walls = _geometry(pattern)

    def clear(origin, target):
        return _clear(origin, target, walls)

    def passable(origin, target):
        return 196 < target[0] < 765 and 45 < target[1] < 415 and _clear(origin, target, walls, padding=10)

    position = (START[0] + rng.randint(-28, 28), START[1])
    allies = ((378 + rng.randrange(31), 279), (575 + rng.randrange(25), 268))
    enemy_profiles = rng.sample(enemy_names, 2)
    rivals = _rivals(catalog, enemy_profiles, rng)
    own_max = at_power(profile.health, 9)
    life = own_max * rng.uniform(0.61, 1)
    ammo, charge = float(profile.ammo), 0.4
    kills = deaths = goals = gems = guarded = blocked = turns = 0
    our_score = their_score = round_wins = round_losses = 0
    safe_life = [9600.0, 9600.0]
    route = last_heading = None
    ball_position = (470 + rng.randrange(28), 237 + rng.randrange(21))
    holding = False
    pickups = [(433, 240), (494, 219), (516, 255)]
    steps = 42 if mode != KNOCKOUT else 48
    local_delay = max(0.07, (frame_delay_ms + tuning.lead_ms) / 1000)
    effective_age = frame_delay_ms
    for tick in range(steps):
        before, before_ammo, before_charge = position, ammo, charge
        movement_noise, ally_impact, rival_impact, contact = (rng.random() for _ in range(4))
        direction = -1 if tick % 14 < 7 else 1
        updated = []
        for rival in rivals:
            if rival.life <= 0:
                updated.append(rival)
                continue
            target = _walk(rival.position, (position[0] + direction * 43, position[1] - 26), 10 + movement_noise * 11)
            if not passable(rival.position, target):
                target = rival.position
            velocity = tuple((new - old) / TICK for new, old in zip(target, rival.position))
            updated.append(replace(rival, position=target, velocity=velocity))
        rivals = updated
        visible = tuple(Fighter(r.position, (r.profile,), (8,), (r.life, r.life),
                                r.life / at_power(r.profile.health, 8), (1, 2),
                                "ready" if (tick + seed) % 18 >= 15 else "unready", r.velocity)
                        for r in rivals if r.life > 0)
        own = Fighter(position, (profile,), (9,), (life, life), life / own_max,
                      (int(ammo), int(ammo)), "ready" if charge >= 1 else "unready")
        teammates = tuple(Fighter(p, fraction=.72 if tick % 5 else .41) for p in allies)
        seconds = round((steps - tick) * TICK)
        view = CombatFrame(own, visible, teammates, (int(our_score), int(their_score)), seconds)
        timing = {"input_delay": local_delay, "can_probe": False}
        if mode == BALL:
            target = GOAL if holding else ball_position
            can_score = holding and math.dist(position, GOAL) <= TILE * (6.1 if charge >= 1 else 4.6) and clear(position, GOAL)
            ball = BallPlan("Finalizando" if can_score else "Conduzindo" if holding else "Disputando a bola",
                            target, holding=holding, kick=can_score, objective="goal" if can_score else "advance" if holding else "collect")
            decision = decide(view, ball, TILE, clear, passable, retreat_percent=tuning.retreat_percent, **timing)
        elif mode == TRIO:
            escape = (481, 229) if tick >= 24 and math.dist(position, (480, 219)) > 162 else None
            decision = decide_trio(view, TILE, clear, passable, cubes={"boxes": (), "drops": tuple(pickups)},
                                   escape=escape, retreat_percent=tuning.retreat_percent, **timing)
        else:
            score = tuple(round(value) for value in safe_life) if mode == HEIST else view.score
            objective = Objective(tuple(pickups), ZONES, OUR_SAFE, THEIR_SAFE, score, seconds, gems)
            decision = team_decision(mode, view, objective, TILE, clear, passable, tuning=tuning, **timing)

        if decision.move is not None:
            move = _walk(position, decision.move, 27)
            if not passable(position, move):
                move = position
                for sign in (1, -1):
                    sideways = (position[0] + sign * 22, position[1] - 8)
                    if passable(position, sideways):
                        if route is None or route[1] <= tick * TICK:
                            route = (sideways, tick * TICK + tuning.route_ms / 1000)
                        move = route[0] if passable(position, route[0]) else sideways
                        break
            heading = move[0] - position[0], move[1] - position[1]
            if last_heading and sum(a * b for a, b in zip(heading, last_heading)) < -58:
                turns += 1
            last_heading = heading
            position = move
        if mode == BALL and not holding and math.dist(position, ball_position) <= 25:
            holding = True
        if mode == BALL and decision.action in {"kick", "super_kick"} and holding:
            lane = clear(position, GOAL)
            contest = min((math.dist(r.position, GOAL) for r in rivals if r.life > 0), default=170)
            if lane and contact < min(.96, .56 + .003 * contest):
                goals += 1
                our_score += 1
            holding = False
            ball_position = (480, 223)
            ammo = max(0, ammo - 1)
            if decision.action == "super_kick":
                charge = 0
        if mode in {GEMS, TRIO}:
            caught = next((point for point in pickups if math.dist(position, point) <= 18), None)
            if caught is not None:
                pickups.remove(caught)
                gems += 1
                our_score += 1
                guarded += int(any(math.dist(ally, position) < 145 for ally in allies))
            elif mode == GEMS and gems and any(math.dist(ally, position) < 108 for ally in allies):
                guarded += 1

        ability = decision.ability
        if ability and decision.target and decision.action in {"attack", "charge", "stream", "super"}:
            super_action = decision.action == "super"
            if super_action or ammo >= 1:
                allowed = ability.pierces or ability.aim in {"jump", "lob"} or clear(position, decision.target)
                if not allowed:
                    blocked += 1
                elif mode == HEIST and decision.target_is_box:
                    safe_life[1] -= at_power(ability.damage, 9) * max(1, ability.impacts) * .64
                    guarded += 1
                elif ability.heal:
                    life = min(own_max, life + at_power(ability.heal, 9) * .55)
                    guarded += 1
                else:
                    live = [i for i, rival in enumerate(rivals) if rival.life > 0]
                    if live:
                        index = min(live, key=lambda i: math.dist(decision.target, rivals[i].position))
                        enemy = rivals[index]
                        distance = math.dist(position, enemy.position)
                        target = tuple(v + d * frame_delay_ms / 1000 for v, d in zip(enemy.position, enemy.velocity))
                        aim_error = math.dist(decision.target, target) / TILE
                        quick = distance < TILE * 2.45 and aim_error <= .39 + tuning.quick_margin / 100 and len(live) == 1
                        effective_age = frame_delay_ms - 26 if quick else frame_delay_ms
                        if contact < max(.12, .94 - aim_error * (.34 if quick else .47)):
                            hit = at_power(ability.damage, 9) * max(1, ability.impacts) * (.72 if distance < TILE * 4 else .53)
                            rivals[index] = replace(enemy, life=max(0, enemy.life - hit), wounded_at=tick)
                            charge = min(1.2, charge + .26)
                            if enemy.life <= hit:
                                kills += 1
                                if mode == BOUNTY:
                                    our_score += 2
                        if super_action and ability.aim == "jump" and passable(decision.target, decision.target):
                            position = decision.target
                if super_action:
                    charge = 0
                else:
                    ammo = max(0, ammo - 1)

        if recorder is not None:
            sent = ammo < before_ammo or charge < before_charge
            recorder.sample(view, decision, tick * TICK, sent=sent, movement=position != before,
                            latency=effective_age if sent else -1)

        for enemy in rivals:
            if enemy.life <= 0:
                continue
            distance = math.dist(position, enemy.position)
            attack = enemy.profile.attack
            if (distance < attack.reach * TILE and (clear(position, enemy.position) or attack.aim == "lob")
                    and rival_impact < (.20 if decision.retreat else .32)):
                life -= at_power(attack.damage, 8) * max(1, attack.impacts) * (.47 if distance < 68 else .34)
            if mode == HEIST and math.dist(enemy.position, OUR_SAFE) < TILE * attack.reach and clear(enemy.position, OUR_SAFE):
                safe_life[0] -= 80 + int(rival_impact * 114)
        if mode == ZONE:
            our_score += sum(math.dist(zone, position) < 37 for zone in ZONES)
            their_score += sum(enemy.life > 0 and any(math.dist(zone, enemy.position) < 38 for zone in ZONES) for enemy in rivals)
        if life <= 0:
            deaths += 1
            if mode in {TRIO, KNOCKOUT}:
                break
            life = own_max
            position = START
            holding = False
            if mode == BOUNTY:
                their_score += 2
            if mode == GEMS:
                their_score += min(2, gems)
        elif rival_impact > .26:
            life = min(own_max, life + own_max * .034)
        ammo = min(profile.ammo, ammo + TICK / max(0.45, profile.reload or 1.5))

        survivors = sum(enemy.life > 0 for enemy in rivals)
        if mode == KNOCKOUT and (not survivors or (tick + 1) % 16 == 0):
            if not survivors or ally_impact < .37 + .15 * (2 - survivors):
                round_wins += 1
            else:
                round_losses += 1
            if max(round_wins, round_losses) >= 2:
                break
            rivals = _rivals(catalog, enemy_profiles, rng)
            life, position = own_max, START
        elif mode not in {TRIO, KNOCKOUT} and not survivors and tick % 7 == 0:
            rivals = _rivals(catalog, enemy_profiles, rng)
        if mode == HEIST and tick % 4 == 0:
            safe_life[1] -= 310 * ally_impact
        if mode == BALL and tick % 13 == 0:
            our_score += int(ally_impact > .78)
            their_score += int(rival_impact > .84 and not holding)
        if mode == BALL and max(our_score, their_score) >= 2 or mode == HEIST and min(safe_life) <= 0:
            break

    if mode == KNOCKOUT:
        win = round_wins >= 2 and not deaths
    elif mode == TRIO:
        win = not deaths and (kills >= 2 or kills >= 1 and gems >= 1 or all(r.life <= 0 for r in rivals))
    elif mode == HEIST:
        win = safe_life[0] > safe_life[1]
    else:
        win = our_score > their_score
    row = {"confirmed": True, "result": "1st" if mode == TRIO and win else "victory" if win else "defeat",
           "own_goals": goals, "own_gems_collected": gems, "gems_confirmed": True, "gem_support": guarded > 0,
           "statistics": {"eliminations": kills, "deaths": deaths}, "statistics_confirmed": True}
    qualified = not qualifying_failure(mode, row)
    score = max(0, int(our_score - their_score)) if mode != HEIST else max(0, int((safe_life[0] - safe_life[1]) / 600))
    return Outcome(win, qualified, kills, deaths, goals, gems, score + guarded, blocked, turns, effective_age)
