"""Make one combat decision from a screen observation and the ball objective."""

from dataclasses import dataclass, replace
import math

from brawl_ball import _point_distance_to_path
from brawler_tactics import Tactics, fighter_tactics, prefers_close_combat


APPROACH_FOR_ATTACK = "Avançando para o alcance do ataque"
HEAL_WITH_ATTACK = "Curando aliado com o ataque"
_ATTACK_RANGE_MARGIN = 0.10


@dataclass(frozen=True)
class Decision:
    reason: str
    move: tuple[float, float] | None = None
    action: str = "hold"
    target: tuple[float, float] | None = None
    ability: object = None
    retreat: bool = False
    target_is_box: bool = False
    relative_move: bool = False
    aim_origin: tuple[float, float] | None = None
    objective_priority: bool = False
    track_id: int | None = None


@dataclass(frozen=True)
class Shot:
    target: tuple[float, float]
    damage: float
    kill_time: float = math.inf


def _at_distance(origin, target, length):
    distance = math.dist(origin, target)
    scale = min(1.0, length / max(distance, 0.01))
    return tuple(start + (end - start) * scale for start, end in zip(origin, target))


def _hit_share(ability, distance, moving, *, optimistic=False):
    if ability.spread and ability.impacts > 1:
        half_width = distance * math.tan(math.radians(min(80, ability.spread / 2)))
        width = 0.88 if optimistic else 0.52
        minimum = 1.55 if optimistic else 1
        return min(1.0, max(minimum / ability.impacts, width / max(0.01, half_width)))
    if optimistic:
        return 1.0
    if ability.aim == "lob":
        return 0.64 if moving else 0.84
    if ability.aim in {"area", "dash", "jump"} and distance < ability.reach * 0.76:
        return 0.96
    if ability.impacts > 1:
        return 0.53 if moving else 0.78
    return 0.72 if moving else 0.95


def forecast(ability, origin, enemy, level, ammo, tile, clear, *, horizon=1.4, charge=1.0, optimistic=False,
             damage_multiplier=1.0, input_delay=0.10, settling=True):
    if settling and not optimistic and (ability.aim in {"lob", "jump"} or ability.variable_distance):
        # The USB controller gives distance-sensitive gestures 75 ms more time to settle.
        input_delay += 0.075
    velocity = enemy.velocity
    distance = math.dist(origin, enemy.position) / tile
    travel = distance / ability.speed if ability.speed else 0.04
    radial_speed = 0.0
    if not optimistic and distance > 0.5:
        direction = tuple((value - start) / (distance * tile) for value, start in zip(enemy.position, origin))
        radial_speed = sum(speed * axis for speed, axis in zip(velocity, direction))
        if ability.speed and abs(radial_speed) >= tile * 0.25:
            # A rival entering range has a shorter impact time than one moving away.
            relative_speed = max(ability.speed * 0.45, ability.speed - radial_speed / tile)
            distance_at_release = max(0, distance + radial_speed * (input_delay + ability.windup) / tile)
            corrected = distance_at_release / relative_speed
            travel = max(0, travel - 0.22, min(travel + 0.26, corrected))
    lead_time = min(0.52, travel + ability.windup) + input_delay
    projected = tuple(value + speed * lead_time for value, speed in zip(enemy.position, velocity))
    lead_limit = 1.35
    if (not optimistic and distance > 0.5 and ability.aim == "line" and ability.reach >= 6
            and ability.impacts >= 3 and ability.interval >= 0.35 and ability.spread <= 14):
        # Aim near the middle of a narrow burst if the opponent is crossing its line.
        burst_time = min(0.24, ability.interval * 0.4)
        projected = tuple(value + (speed - radial_speed * axis) * burst_time
                          for value, speed, axis in zip(projected, velocity, direction))
        lead_limit = 1.65
    target = _at_distance(enemy.position, projected, tile * lead_limit)
    if ability.aim == "area":
        target = enemy.position
    distance = math.dist(origin, target) / tile
    allowed = ability.reach + (0.20 if optimistic else -_ATTACK_RANGE_MARGIN)
    through = ability.pierces or ability.aim in {"lob", "jump"}
    if (ammo <= 0 or distance > allowed or (not through and not clear(origin, target))
            or ability.aim in {"self", "unknown"}):
        return Shot(target, 0.0)
    if enemy.shield and not optimistic:
        return Shot(target, 0.0)
    first = ability.windup + travel + input_delay
    next_shot = max(0.18 if ability.stream else 0.35, ability.interval)
    shots = min(math.floor(ammo), max(0, 1 + math.floor((horizon - first) / next_shot)))
    moving = math.hypot(*velocity) >= tile * 0.65
    share = _hit_share(ability, distance, moving, optimistic=optimistic)
    if ability.variable and not optimistic:
        share = min(share, 1 / ability.impacts)
    hp = (enemy.health or (1000, 24000))[0 if optimistic else 1]
    max_hp = max((enemy.maximum_health(p, enemy.levels[-1]) for p in enemy.profiles), default=hp)
    if optimistic and enemy.fraction and enemy.health:
        max_hp = max(max_hp, enemy.health[1] / max(0.12, enemy.fraction))
    remaining = hp
    total, kill_time = 0.0, math.inf
    for index in range(shots):
        value = ability.per_hit(level, max(0, distance), remaining, max_hp, charge)
        total += value * ability.impacts * share * damage_multiplier
        remaining = max(0, hp - total)
        if enemy.health and not remaining:
            kill_time = first + next_shot * index
            break
    return Shot(target, total, kill_time)


def _effective_hp(fighter):
    if fighter.health:
        return max(1.0, fighter.health[0])
    if fighter.fraction is not None and fighter.profiles:
        return max(1.0, fighter.fraction * min(fighter.maximum_health(p, fighter.levels[0]) for p in fighter.profiles))
    return 4200.0


def _enemy_position_after(enemy, tile, elapsed):
    speed = math.hypot(*enemy.velocity)
    if speed < tile * 0.65:
        return enemy.position
    step = min(elapsed, tile * 1.1 / speed)
    return tuple(position + velocity * step for position, velocity in zip(enemy.position, enemy.velocity))


def _danger(position, own, enemies, tile, clear, *, seconds=0.90):
    incoming, super_threat = 0.0, False
    target = replace(own, position=position, velocity=(0, 0))
    for enemy in enemies:
        base_distance = math.dist(position, enemy.position) / tile
        if base_distance > 14:
            continue
        origin = enemy.position
        base_clear = unobstructed = clear(position, origin)
        distance = base_distance
        lookahead = min(0.30, seconds * 0.40)
        approaching = _enemy_position_after(enemy, tile, lookahead)
        if approaching != origin:
            near_distance = math.dist(position, approaching) / tile
            if near_distance <= base_distance - 0.18 and clear(origin, approaching):
                near_clear = clear(position, approaching)
                if near_clear or not base_clear:
                    origin, distance, unobstructed = approaching, near_distance, near_clear
        charge_visible = enemy.super in {"ready", "aiming"}
        if not enemy.profiles:
            if unobstructed and distance <= 9:
                incoming += (1900 if distance <= 3 else 1000 if distance <= 6 else 520) * seconds
            if charge_visible and distance <= 7.0:
                incoming += 1600 if unobstructed or distance < 3.1 else 520
                super_threat = True
            elif enemy.super == "unknown" and distance <= 5.5 and (unobstructed or distance < 2.1):
                incoming += 410
            continue
        estimate, special = 0.0, 0.0
        for profile in enemy.profiles:
            attack = profile.attack
            available = enemy.ammo[1] if enemy.ammo is not None else profile.ammo
            delay = 0.0
            if enemy.last_attack_age is not None:
                delay = max(0.0, attack.interval - enemy.last_attack_age - 0.12)
            if origin != enemy.position and (base_distance > attack.reach + 0.2 or (
                    not base_clear and not attack.pierces and attack.aim not in {"lob", "jump"})):
                delay = max(delay, lookahead)
            attacks = forecast(attack, origin, target, enemy.levels[-1], available, tile,
                               clear, horizon=seconds - delay, optimistic=True, damage_multiplier=enemy.damage_multiplier)
            estimate = max(estimate, attacks.damage)
            ability = profile.super
            if enemy.super == "unready" or distance > ability.reach + 0.5:
                continue
            if unobstructed or ability.pierces or ability.aim in {"lob", "dash", "jump"}:
                damage = forecast(ability, origin, target, enemy.levels[-1], 1, tile,
                                  clear, horizon=max(1.1, seconds), optimistic=True,
                                  damage_multiplier=enemy.damage_multiplier).damage
                # Displacement and stuns threaten possession even when their direct damage is low.
                if ability.control or ability.aim in {"dash", "jump"}:
                    damage = max(damage, 1800.0)
                special = max(special, damage * (1.0 if charge_visible else 0.30))
        incoming += estimate + special
        super_threat |= charge_visible and special > 0
    return incoming, super_threat


def _on_field(point):
    return 165 <= point[0] <= 795 and 49 <= point[1] <= 513


def _protected_position(view, tile, clear, path_clear, goal, *, under_fire=False):
    own, enemies, allies = view.own, view.enemies, view.allies
    x, y = own.position
    candidates = [own.position]
    for step in (1.05, 2.45):
        for index in range(12):
            angle = index * math.tau / 12
            point = (x + step * tile * math.cos(angle), y + step * tile * math.sin(angle))
            if _on_field(point) and path_clear(own.position, point):
                candidates.append(point)
    if goal and path_clear(own.position, goal):
        candidates.append(_at_distance(own.position, goal, 2.45 * tile))

    def cost(point):
        danger, charged = _danger(point, own, enemies, tile, clear)
        support = min((math.dist(point, ally.position) / tile for ally in allies), default=4)
        minimum = min((math.dist(point, enemy.position) / tile for enemy in enemies), default=8)
        direction = math.dist(point, goal) / tile if goal else (y - point[1]) / tile
        return danger + 140 * charged + 27 * min(support, 8) + 55 * max(0, 4.5 - minimum) + 29 * direction

    stay = cost(own.position)
    best, danger = min(((point, cost(point)) for point in candidates[1:]), key=lambda item: item[1],
                       default=(own.position, stay))
    if danger < stay or (under_fire and danger <= stay + _effective_hp(own) * 0.09):
        return best if best != own.position else None
    return None


def _own_abilities(fighter):
    if not fighter.profiles:
        return None, None
    profile = fighter.profiles[0]
    if len(fighter.profiles) == 1:
        return profile.attack, profile.super
    # Only bet on damage common to the plausible forms. A confirmed form collapses this set.
    attack = min((form.attack for form in fighter.profiles), key=lambda a: (a.reach, a.damage * a.impacts))
    super_ability = profile.super if all(form.super == profile.super for form in fighter.profiles) else None
    return attack, super_ability


def _available_ammo(own, can_probe):
    if own.ammo is None:
        return int(can_probe)
    low, high = own.ammo
    return int(low) or int(can_probe and high >= 1)


def _close_attack_position(view, enemy, attack, tile, clear, path_clear, hp, preferred_range=0):
    """Keep a healthy short-range brawler within reach during a favorable trade."""
    origin = view.own.position
    distance = math.dist(origin, enemy.position)
    if not preferred_range:
        preferred_range = attack.reach * (0.50 if attack.spread and attack.impacts > 1 else 0.74)
    preferred = min(preferred_range, attack.reach * 0.88) * tile
    if distance <= preferred + tile * 0.40:
        return origin
    target = _enemy_position_after(enemy, tile, 0.25)
    if target != enemy.position and not path_clear(enemy.position, target):
        target = enemy.position
    step = _at_distance(origin, target, min(distance - preferred, tile * 1.5))
    if path_clear(origin, step):
        pressure, charged = _danger(step, view.own, view.enemies, tile, clear)
        if not charged and pressure < hp * 0.42:
            return step
    return None


def _jump_engagement(view, attack, ability, tile, clear, path_clear, hp, *, objective=None, follow_up_floor=0.55):
    """Find an isolated rival the brawler can safely reach and follow up on."""
    own = view.own
    best = None
    for enemy in view.enemies:
        distance = math.dist(own.position, enemy.position) / tile
        helps_objective = objective is not None and math.dist(enemy.position, objective) <= tile * 3.5
        if ((enemy.health is None and not helps_objective) or enemy.shield or enemy.super in {"ready", "aiming"}
                or not attack.reach + 0.4 <= distance <= ability.reach - 0.35):
            continue
        special = forecast(ability, own.position, enemy, own.levels[0], 1, tile, clear, horizon=1.8,
                           damage_multiplier=own.damage_multiplier)
        landing = _at_distance(own.position, special.target, math.dist(own.position, special.target) - tile * 0.55)
        travel = math.dist(own.position, landing) / tile
        if not (_on_field(landing) and 1.25 <= travel < ability.reach - 0.15):
            continue
        if not path_clear(landing, landing) or any(
                rival is not enemy and math.dist(landing, rival.position) <= tile * 4.5 for rival in view.enemies):
            continue
        projected = replace(enemy, position=special.target, velocity=(0, 0))
        rivals = tuple(projected if rival is enemy else rival for rival in view.enemies)
        pressure, charged = _danger(landing, own, rivals, tile, clear)
        if charged or pressure >= hp * 0.45:
            continue
        follow_up = forecast(attack, landing, projected, own.levels[0], own.ammo[0], tile, clear, horizon=1.6,
                             damage_multiplier=own.damage_multiplier)
        threshold = follow_up_floor if helps_objective else max(0.80, follow_up_floor)
        opponent_hp = enemy.health[1] if enemy.health else 6200
        value = (follow_up.damage + (special.damage if helps_objective else 0)) / max(1, opponent_hp)
        if value >= threshold and (best is None or value > best[0]):
            best = value, landing
    return best[1] if best else None


def _dash_engagement(view, attack, ability, tile, clear, path_clear, hp):
    own = view.own
    reach = ability.reach * tile
    for enemy in view.enemies:
        if enemy.health is None or enemy.shield or enemy.super != "unready":
            continue
        special = forecast(ability, own.position, enemy, own.levels[0], 1, tile, clear,
                           horizon=1.7, damage_multiplier=own.damage_multiplier)
        distance = math.dist(own.position, special.target)
        if special.damage <= 0 or not max(tile, reach - tile * 1.5) <= distance <= reach:
            continue
        landing = tuple(start + (value - start) * reach / distance for start, value in zip(own.position, special.target))
        if (not _on_field(landing) or not path_clear(own.position, landing)
                or not any((ally.fraction or 0) >= 0.40 and math.dist(landing, ally.position) <= tile * 6
                           for ally in view.allies)
                or any(other is not enemy and math.dist(landing, other.position) <= tile * 4.5 for other in view.enemies)):
            continue
        projected = replace(enemy, position=special.target, velocity=(0, 0))
        rivals = tuple(projected if other is enemy else other for other in view.enemies)
        pressure, charged = _danger(landing, own, rivals, tile, clear)
        if charged or pressure >= hp * 0.36:
            continue
        follow_up = forecast(attack, landing, projected, own.levels[0], own.ammo[0], tile, clear,
                             horizon=1.15, damage_multiplier=own.damage_multiplier)
        if special.damage + follow_up.damage >= enemy.health[1]:
            return special.target
    return None


def escape_super(view, ability, tile, clear, path_clear, target):
    if view.own.super != "ready" or ability is None or ability.aim not in {"jump", "dash"} or target is None:
        return None
    origin = view.own.position
    reach = ability.reach * tile
    if ability.aim == "dash" and not ability.variable_distance:
        distance = math.dist(origin, target)
        if not distance:
            return None
        landing = tuple(value + (goal - value) * reach / distance for value, goal in zip(origin, target))
    else:
        landing = _at_distance(origin, target, reach * 0.87)
    if math.dist(origin, landing) < tile * 1.7 or not _on_field(landing) or not path_clear(landing, landing):
        return None
    if ability.aim == "dash" and not path_clear(origin, landing):
        return None
    before, _ = _danger(origin, view.own, view.enemies, tile, clear)
    after, charged = _danger(landing, view.own, view.enemies, tile, clear)
    if charged or after >= _effective_hp(view.own) * 0.35 or (before > 0 and after >= before * 0.70):
        return None
    return Decision("Usando Super para sair do perigo", action="super", target=landing, ability=ability, retreat=True)


def _ally_pressure(ally, enemy, tile, clear):
    if ally.fraction is not None and ally.fraction < 0.35 or ally.ammo is not None and ally.ammo[1] < 1:
        return False
    distance = math.dist(ally.position, enemy.position) / tile
    if not ally.profiles:
        return distance < 3 and clear(ally.position, enemy.position)
    return any(distance < profile.attack.reach * 0.8
               and (profile.attack.aim == "lob" or profile.attack.pierces
                    or clear(ally.position, enemy.position)) for profile in ally.profiles)


def _team_deployment(view, owner, tile, clear, path_clear, hp):
    own, enemies, allies = view.own, view.enemies, view.allies
    if not allies or (own.fraction or 0) < 0.56:
        return None
    x, y = own.position
    positions = ((x, y + tile), (x - tile * 1.7, y + tile * 0.55), (x + tile * 1.7, y + tile * 0.55))
    options = []
    for point in positions:
        if not _on_field(point) or not path_clear(own.position, point):
            continue
        pressure, enemy_super = _danger(point, own, enemies, tile, clear)
        if enemy_super or pressure >= hp * 0.29:
            continue
        supported = sum(math.dist(point, ally.position) <= tile * 4.1 for ally in allies)
        targets = sum(math.dist(point, enemy.position) <= tile * 8 and clear(point, enemy.position)
                      for enemy in enemies if not enemy.shield)
        if supported and (targets or owner == "8-bit" and pressure > 0):
            score = 2.0 * supported + targets - pressure / hp
            options.append((score, point))
    return max(options)[1] if options else None


def _heal_ally_with_attack(own, allies, attack, tile, clear):
    if (not attack or not attack.heal or not attack.damage or (own.fraction or 0) < 0.72
            or own.ammo is None or own.ammo[0] < 2):
        return None
    wounded = [ally for ally in allies if ally.fraction is not None and ally.fraction <= 0.52
               and math.dist(own.position, ally.position) <= tile * (attack.reach - _ATTACK_RANGE_MARGIN)
               and (attack.pierces or clear(own.position, ally.position))]
    if not wounded:
        return None
    target = min(wounded, key=lambda ally: ally.fraction).position
    return Decision(HEAL_WITH_ATTACK, action="attack", target=target, ability=attack)


def _safe_carry_step(view, target, tile, clear, path_clear, hp):
    own = view.own
    if ((own.fraction or 0) < 0.65 or target[1] >= own.position[1] - tile
            or not path_clear(own.position, target)):
        return None
    current_danger, current_charged = _danger(own.position, own, view.enemies, tile, clear)
    if current_charged or current_danger >= hp * 0.30:
        return None
    distance = math.dist(own.position, target)
    limit = min(hp * 0.42, current_danger + hp * 0.15)
    for length in (tile * 2, tile * 1.25):
        # Avoid returning a short step that ends immediately at another forced retreat.
        if length + tile >= distance:
            continue
        step = _at_distance(own.position, target, length)
        if _on_field(step):
            danger, charged = _danger(step, own, view.enemies, tile, clear)
            if not charged and danger < limit:
                ahead = _at_distance(own.position, target, length + tile)
                next_danger, next_charged = _danger(ahead, own, view.enemies, tile, clear)
                if not next_charged and next_danger < hp * 0.45:
                    return step
    return None


def _covered_pass(view, ball, tile, clear):
    own = view.own
    if not own.ammo or own.ammo[0] < 1:
        return None
    origin = ball.aim_origin or own.position
    choices = []
    for ally in view.allies:
        distance = math.dist(origin, ally.position)
        if not (tile * 1.3 <= distance <= tile * 4.6 and (ally.fraction or 0) >= .48
                and clear(origin, ally.position) and clear(own.position, ally.position)):
            continue
        pressure, charged = _danger(ally.position, ally, view.enemies, tile, clear)
        if charged or pressure >= _effective_hp(ally) * .25:
            continue
        # A successful pass needs a clear corridor, including rivals moving into its path.
        if any(any(_point_distance_to_path(point, origin, ally.position) < tile * 1.2 for point in
                   (enemy.position, _enemy_position_after(enemy, tile, .28))) for enemy in view.enemies):
            continue
        progress = math.dist(own.position, ball.target) - math.dist(ally.position, ball.target)
        if progress >= tile * .15:
            choices.append((pressure - progress * 2, ally.position))
    return min(choices)[1] if choices else None


def decide(view, ball, tile, clear, path_clear, *, time_holding=0, can_probe=True, candidate=True, mode="brawl-ball",
           input_delay=0.10, retreat_percent=None, objective_play=False):
    own, enemies, allies = view.own, view.enemies, view.allies
    tactics = fighter_tactics(own, mode) if candidate else Tactics()
    attack, super_ability = _own_abilities(own)
    moving_to = ball.target if ball else None
    role = ball.objective if ball else ""
    if ball and ball.holding:
        if ball.kick and ball.super_kick:
            if own.super == "ready":
                return Decision(ball.label, action="super_kick", target=ball.target, aim_origin=ball.aim_origin)
            return Decision("Guardando a posse para chutar")
        if ball.kick and _available_ammo(own, can_probe):
            return Decision(ball.label, action="kick", target=ball.target, aim_origin=ball.aim_origin)
        if ball.kick and own.super == "ready" and role in {"goal", "clear"}:
            return Decision("Chutando com o Super", action="super_kick", target=ball.target, aim_origin=ball.aim_origin)
        if role == "advance":
            hp = _effective_hp(own)
            danger, charged = _danger(moving_to, own, enemies, tile, clear)
            if charged or danger >= hp * 0.62:
                # A borderline risk at the end of a lane can leave a safe entrance.
                # Carry only as far as the next safe step, then reassess on the next frame.
                if candidate and not charged and danger < hp * 0.67:
                    step = _safe_carry_step(view, moving_to, tile, clear, path_clear, hp)
                    if step is not None:
                        return Decision("Conduzindo até o próximo trecho seguro", step, relative_move=True)
                if objective_play and (outlet := _covered_pass(view, ball, tile, clear)) is not None:
                    return Decision("Passando para um aliado protegido", action="kick", target=outlet,
                                    aim_origin=ball.aim_origin)
                return Decision("Protegendo a posse", _protected_position(view, tile, clear, path_clear, None),
                                retreat=True)
        return Decision("Guardando a bola para recarregar" if ball.kick else ball.label,
                        None if ball.kick else moving_to)

    if not enemies:
        if candidate and own.super == "ready" and super_ability is not None and super_ability.heal:
            wounded = [ally for ally in allies if ally.fraction is not None and ally.fraction <= 0.38
                       and math.dist(own.position, ally.position) <= tile * super_ability.reach
                       and (super_ability.pierces or clear(own.position, ally.position))]
            if len(wounded) >= 2:
                target = min(wounded, key=lambda ally: ally.fraction).position
                return Decision("Usando Super para recuperar a equipe", moving_to, "super", target, super_ability)
        if candidate and ball is None and (heal := _heal_ally_with_attack(own, allies, attack, tile, clear)):
            return heal
        if ball is None and allies:
            # Keep a separate lane and stay close enough to support the forward ally.
            teammate = min(allies, key=lambda ally: ally.position[1]).position
            side = -1 if own.position[0] < teammate[0] else 1
            spacing = tactics.team_spacing if candidate else 2.0
            ready_to_advance = (candidate and mode == "brawl-ball" and (own.fraction or 0) >= 0.68
                                and own.ammo and own.ammo[0] >= 1)
            depths = (-0.70, 0.80) if ready_to_advance else (0.80,)
            for depth in depths:
                lane = (min(758, max(203, teammate[0] + side * tile * spacing)),
                        min(506, max(42, teammate[1] + tile * depth)))
                if math.dist(own.position, lane) > tile and path_clear(own.position, lane):
                    moving_to = lane
                    break
        return Decision(ball.label if ball else "Mantendo faixa com a equipe", moving_to,
                        relative_move=ball is None and moving_to is not None)

    hp = _effective_hp(own)
    pressure, charge_threat = _danger(own.position, own, enemies, tile, clear)
    disengage = tactics.disengage_health
    if retreat_percent is not None:
        disengage = max(0.12, min(0.53, disengage + (retreat_percent - 28) / 100))
    health_low = own.fraction is not None and own.fraction <= disengage
    support = sum(math.dist(own.position, ally.position) <= tile * tactics.support_distance for ally in allies)
    close_rivals = sum(math.dist(own.position, enemy.position) <= tile * 5.5 for enemy in enemies)
    late = view.seconds is not None and view.seconds <= 22 and view.score is not None
    behind = late and view.score[0] < view.score[1]
    ahead = late and view.score[0] > view.score[1]
    emergency = role == "defend" and ball.defensive
    risky = pressure >= hp * (0.70 if behind else 0.48 if ahead else tactics.danger_limit)
    under_fire = candidate and own.taking_damage and (own.fraction is None or own.fraction <= 0.61)
    reloading_under_fire = (candidate and own.ammo == (0, 0) and pressure > hp * 0.24
                            and any(not enemy.shield and math.dist(own.position, enemy.position) <= tile * 2.25
                                    and clear(own.position, enemy.position) for enemy in enemies))
    recovering = role == "recover" or (health_low and pressure > 0.20 * hp) or reloading_under_fire or under_fire
    collecting_safely = False
    lob_from_cover = False
    if role == "collect":
        to_ball = math.dist(own.position, moving_to)
        rival_to_ball = min(math.dist(enemy.position, moving_to) for enemy in enemies)
        collecting_safely = (path_clear(own.position, moving_to) and rival_to_ball > tile * 3
                             and (to_ball <= tile * 1.75 or ((own.fraction or 0) >= 0.65 and to_ball <= tile * 5
                                                            and rival_to_ball >= to_ball + tile * 1.2)))
        if candidate and attack and attack.aim == "lob" and to_ball >= tile * 2.6 and rival_to_ball < to_ball - tile * 0.65:
            lob_from_cover = not any(math.dist(ally.position, moving_to) <= tile * 2 for ally in allies)
    ammo = max(0, _available_ammo(own, can_probe) - (tactics.ball_ammo if collecting_safely else 0))
    min_level = own.levels[0]
    ready = own.super == "ready" and super_ability is not None
    short_range = attack is not None and all(prefers_close_combat(attack, profile.role) for profile in own.profiles)
    can_close = (short_range and own.fraction is not None and own.fraction >= tactics.approach_health
                 and own.ammo is not None and own.ammo[0] >= tactics.approach_ammo and not charge_threat
                 and not (ball and (ball.defensive or role == "defend"))
                 and close_rivals <= min(2, support + 1))

    options = []
    for enemy in enemies:
        distance = math.dist(own.position, enemy.position)
        if attack:
            charge = min(1.0, time_holding / attack.charge) if attack.charge and time_holding else 1.0
            shot = forecast(attack, own.position, enemy, min_level, ammo, tile, clear, charge=charge,
                            damage_multiplier=own.damage_multiplier, input_delay=input_delay)
            if shot.damage > 0:
                best = "charge" if attack.charge else "stream" if attack.stream else "attack"
                options.append((enemy, shot, best, attack))
        if ready:
            special = forecast(super_ability, own.position, enemy, min_level, 1, tile, clear, horizon=1.7,
                               damage_multiplier=own.damage_multiplier, input_delay=input_delay)
            if special.damage >= 1 or (emergency and super_ability.control and distance <= tile * super_ability.reach
                                       and (super_ability.pierces or super_ability.aim in {"lob", "jump"}
                                            or clear(own.position, enemy.position))):
                is_jump = super_ability.aim == "jump"
                if is_jump and not (emergency or math.isfinite(special.kill_time)):
                    continue
                if is_jump or super_ability.variable_distance:
                    landing = special.target
                    if not _on_field(landing) or not path_clear(landing, landing):
                        continue
                    landing_pressure, landing_super = _danger(landing, own, enemies, tile, clear)
                    if landing_super or landing_pressure >= hp * (0.45 if is_jump else 0.55):
                        continue
                options.append((enemy, special, "super", super_ability))
    if ready and super_ability.heal and not emergency:
        self_heal = own.fraction is not None and own.fraction <= 0.37
        shares_heal = self_heal and bool(own.profiles) and all(profile.id == 16000013 for profile in own.profiles)
        heal_threshold = 0.78 if shares_heal else 0.56
        wounded = [ally for ally in allies if ally.fraction is not None and ally.fraction < heal_threshold
                   and math.dist(own.position, ally.position) <= tile * super_ability.reach
                   and (super_ability.pierces or clear(own.position, ally.position))]
        if wounded or self_heal:
            target = min(wounded, key=lambda ally: ally.fraction).position if wounded else own.position
            move = _protected_position(view, tile, clear, path_clear, moving_to) if risky else moving_to
            return Decision("Usando Super para curar", move, "super", target, super_ability)

    if emergency:
        if options:
            enemy, shot, action, ability = max(options, key=lambda item: (
                -math.dist(item[0].position, ball.carrier or ball.target) / tile
                + (1.1 if item[2] == "super" and item[3].control else 0)
                + (0.7 if math.isfinite(item[1].kill_time) else 0)))
            return Decision("Cortando o ataque ao gol", moving_to, action, shot.target, ability)
        return Decision("Cobrindo o gol", moving_to)

    if len(enemies) == 1 and (recovering or risky) and not charge_threat and not collecting_safely:
        for _, shot, action, ability in options:
            if action != "attack" or not own.ammo or own.ammo[0] < 1 or shot.kill_time > 0.55:
                continue
            before_shot, threatened = _danger(own.position, own, enemies, tile, clear, seconds=shot.kill_time)
            if not threatened and before_shot < hp * 0.45:
                return Decision("Finalizando defensor isolado", moving_to if role == "defend" else None,
                                action, shot.target, ability)

    if ((candidate or recovering) and collecting_safely and own.fraction is not None and own.fraction >= 0.45
            and not risky and not charge_threat and pressure < hp * 0.32):
        pickup_pressure, pickup_super = _danger(ball.target, own, enemies, tile, clear)
        if not pickup_super and pickup_pressure < hp * 0.28:
            return Decision("Recolhendo a bola livre", moving_to)

    if recovering or (risky and close_rivals > support + 1):
        target = _protected_position(view, tile, clear, path_clear, None if reloading_under_fire else moving_to,
                                     under_fire=under_fire or risky or reloading_under_fire)
        if (candidate and ready and super_ability.utility and super_ability.aim == "self"
                and own.fraction is not None and own.fraction <= 0.42
                and (pressure > hp * 0.20 or charge_threat)):
            return Decision("Usando Super defensivo para recuar", target, "super", own.position, super_ability, retreat=True)
        if candidate and ready and health_low and (risky or charge_threat or under_fire) and target:
            escape = _at_distance(own.position, (2 * target[0] - own.position[0],
                                                2 * target[1] - own.position[1]), tile * 5)
            if (choice := escape_super(view, super_ability, tile, clear, path_clear, escape)) is not None:
                return choice
        close = [item for item in options if math.dist(own.position, item[0].position) <= tile * 2.4
                 and (item[2] == "attack" or (item[2] == "super" and item[3].control))
                 and item[3].aim not in {"dash", "jump"}]
        if close:
            _, shot, action, ability = max(close, key=lambda item: item[1].damage)
            return Decision("Recuando e defendendo", target, action, shot.target, ability, retreat=True)
        if reloading_under_fire and not charge_threat:
            return Decision("Recuando para recarregar", target, retreat=True)
        reason = "Recuando por Super rival" if charge_threat else "Recuando para curar" if recovering else "Saindo do fogo cruzado"
        return Decision(reason, target, retreat=True)

    lethal = [item for item in options if math.isfinite(item[1].kill_time)
              and (item[2] == "super" or (own.ammo is not None and own.ammo[0] >= 1))
              and (item[2] != "charge" or time_holding >= item[3].charge * 0.75)
              and (not risky or pressure * (item[1].kill_time / 0.90) < hp * 0.55)]
    if lethal:
        _, shot, action, ability = min(lethal, key=lambda item: (item[1].kill_time + (0.18 if item[2] == "super" else 0)))
        return Decision("Finalizando alvo dentro do alcance", moving_to if role == "support" else None, action, shot.target, ability)

    if risky:
        return Decision("Fora do alcance do Super rival" if charge_threat else "Mudando para uma faixa protegida",
                        _protected_position(view, tile, clear, path_clear, moving_to, under_fire=True), retreat=True)

    contest = candidate and role in {"collect", "support"} and not collecting_safely
    can_jump = (role in {"", "hint"} and not options) or (contest and support > 0)
    if can_close and ready and super_ability.aim == "jump" and can_jump:
        target = (ball.carrier or moving_to) if contest else None
        landing = _jump_engagement(view, attack, super_ability, tile, clear, path_clear, hp,
                                   objective=target, follow_up_floor=tactics.jump_follow_up)
        if landing is not None:
            reason = "Usando Super para disputar espaço" if contest else "Usando Super para aproximar"
            return Decision(reason, action="super", target=landing, ability=super_ability)
    if (candidate and can_close and ready and own.fraction >= 0.74 and support
            and super_ability.aim == "dash" and super_ability.control and not super_ability.variable_distance):
        target = _dash_engagement(view, attack, super_ability, tile, clear, path_clear, hp)
        if target is not None:
            return Decision("Usando Super para aproximar e finalizar", action="super", target=target, ability=super_ability)

    owners = {profile.name.casefold() for profile in own.profiles} if ready else set()
    deploys = candidate and len(owners) == 1 and bool(owners & {"8-bit", "jessie"})
    if deploys and super_ability.utility and super_ability.aim == "lob":
        deployment = _team_deployment(view, next(iter(owners)), tile, clear, path_clear, hp)
        if deployment:
            return Decision("Posicionando o Super para apoiar a equipe", moving_to, "super", deployment, super_ability)

    if candidate and owners == {"ash"} and own.ammo == (0, 0) and not own.shield and super_ability.aim == "lob":
        reach = tile * (super_ability.reach - 0.2)
        targets = []
        for enemy in enemies:
            distance = math.dist(own.position, enemy.position)
            if enemy.shield or distance > reach + tile * 1.25:
                continue
            # The rats pursue on foot after landing. Use the near side of the
            # throw limit when there is a short, clear path to the rival.
            landing = _at_distance(own.position, enemy.position, reach)
            if (_on_field(landing) and path_clear(landing, landing)
                    and (landing == enemy.position or path_clear(landing, enemy.position))):
                targets.append((distance, landing))
        if targets:
            _, target = min(targets)
            return Decision("Usando os ratos do Ash durante a recarga", moving_to, "super", target, super_ability)

    if candidate and ready and not deploys and super_ability.utility and super_ability.aim in {"lob", "line"}:
        zone = max(1.3, super_ability.blast) * tile
        for enemy in enemies:
            target = enemy.position
            group = sum(math.dist(target, rival.position) <= zone for rival in enemies if not rival.shield)
            near_objective = contest and math.dist(moving_to, target) <= zone
            if (group >= 2 or (near_objective and support > 0)) and math.dist(own.position, target) <= tile * (super_ability.reach - 0.2):
                if super_ability.aim == "lob" or super_ability.pierces or clear(own.position, target):
                    return Decision("Usando Super para controlar a rota", moving_to, "super", target, super_ability)

    if (not candidate and ready and super_ability.utility and super_ability.aim == "self"
            and own.fraction is not None and own.fraction <= 0.42):
        return Decision("Usando Super defensivo", moving_to, "super", own.position, super_ability)

    usable = [item for item in options if item[2] != "super" or (
        item[3].control and (close_rivals >= 2 or (
            contest and support and ball.carrier and math.dist(item[0].position, ball.carrier) < tile
        ))
    )]
    if usable:
        def attack_value(option):
            enemy, shot, kind, ability = option
            damage_share = shot.damage / max(1, (enemy.health or (0, 8000))[1])
            on_carrier = candidate and ball and ball.carrier and math.dist(enemy.position, ball.carrier) < tile
            joining = candidate and any(_ally_pressure(ally, enemy, tile, clear) for ally in allies)
            chain = candidate and kind == "attack" and ability.chain_reach > 0 and any(
                other is not enemy and not other.shield
                and math.dist(shot.target, other.position) <= tile * (ability.chain_reach - 0.45)
                and clear(shot.target, other.position) for other in enemies)
            return (damage_share + (tactics.carrier_weight if on_carrier else 0) + 0.18 * joining
                    + 0.20 * chain - (0.16 if kind == "super" else 0))

        enemy, shot, action, ability = max(usable, key=attack_value)
        if lob_from_cover:
            cover = _protected_position(view, tile, clear, path_clear, None)
            return Decision("Arremessando antes de disputar a bola", cover, action, shot.target, ability,
                            track_id=enemy.track_id)
        move = moving_to if role in {"collect", "support", "hint"} else None
        supports_target = (candidate and role == "support" and ball.carrier
                           and math.dist(enemy.position, ball.carrier) <= tile * 1.5)
        if (move is None or supports_target) and can_close and action != "super" and enemy.super not in {"ready", "aiming"}:
            position = _close_attack_position(view, enemy, attack, tile, clear, path_clear, hp, tactics.preferred_range)
            if position is not None:
                move = position if position != own.position else None
                return Decision("Pressionando a curta distância", move, action, shot.target, ability,
                                track_id=enemy.track_id)
        if move is None and pressure > 0.10 * hp and ability.aim in {"line", "lob"}:
            move = _protected_position(view, tile, clear, path_clear, ball.target if ball else None)
        return Decision("Pressionando para abrir espaço", move, action, shot.target, ability,
                        track_id=enemy.track_id)

    if (candidate and ball is None and not charge_threat and pressure < hp * 0.16
            and (heal := _heal_ally_with_attack(own, allies, attack, tile, clear))):
        return heal

    if candidate and role == "support" and ball.carrier and can_close and support:
        carrier = min(enemies, key=lambda enemy: math.dist(ball.carrier, enemy.position))
        if math.dist(ball.carrier, carrier.position) <= tile:
            approach = _close_attack_position(view, carrier, attack, tile, clear, path_clear, hp, tactics.preferred_range)
            if approach and approach != own.position:
                return Decision("Avançando para pressionar o portador", approach)
    if lob_from_cover:
        cover = _protected_position(view, tile, clear, path_clear, None)
        return Decision("Esperando cobertura para disputar a bola", cover)
    if moving_to:
        return Decision(ball.label, moving_to)
    if own.ammo is not None and own.ammo[0] < 1:
        return Decision("Recarregando atrás da equipe", _protected_position(view, tile, clear, path_clear, None),
                        relative_move=True)
    nearest = min(enemies, key=lambda enemy: math.dist(own.position, enemy.position))
    distance = math.dist(own.position, nearest.position) / tile
    isolated_advance = can_close and distance <= attack.reach + 3 and nearest.super not in {"ready", "aiming"}
    forward_ally = (candidate and mode == "brawl-ball" and (own.fraction or 0) >= 0.64 and own.ammo and own.ammo[0] >= 1
                    and any(ally.position[1] < own.position[1] - tile * 0.7
                            and math.dist(own.position, ally.position) <= tile * (tactics.support_distance + 2)
                            for ally in allies))
    if attack and distance > attack.reach - _ATTACK_RANGE_MARGIN and (support or behind or isolated_advance or forward_ally):
        x, y = own.position
        aim = math.atan2(nearest.position[1] - y, nearest.position[0] - x)
        turns = (0, -0.63, 0.63) if candidate else (0,)
        step = min(distance, 2.05 if candidate else 2.0) * tile
        if candidate and can_close and mode == "showdown-trio":
            # Enter attack range without stepping farther than necessary from the team.
            step = min(step, max(0.70, distance - attack.reach + 0.45) * tile)
        for turn in turns:
            approach = x + math.cos(aim + turn) * step, y + math.sin(aim + turn) * step
            if (candidate and not _on_field(approach)) or not path_clear(own.position, approach):
                continue
            next_pressure, next_super = _danger(approach, own, enemies, tile, clear)
            if next_pressure < hp * 0.40 and (not next_super or (not candidate and not isolated_advance)):
                return Decision(APPROACH_FOR_ATTACK, approach, relative_move=True)
    return Decision("Controlando espaço com a equipe", _protected_position(view, tile, clear, path_clear, None),
                    relative_move=True)
