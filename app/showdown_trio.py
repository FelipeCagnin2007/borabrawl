"""Trio objectives built on the combat forecasts shared with Fute-Brawl."""

from dataclasses import replace
import math

import cv2

from brawl_ball_combat import (
    APPROACH_FOR_ATTACK, Decision, _at_distance, _danger, _effective_hp, _on_field, _own_abilities, decide,
    escape_super, forecast,
)
from brawl_ball_vision import Fighter
from brawler_tactics import fighter_tactics


def visible_cubes(frame, *, partial_boxes=False, light_drops=False):
    """Find dropped cubes and intact boxes in the same Trio frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (64, 155, 165), (89, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cubes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if not (12 <= width <= 35 and 14 <= height <= 40 and 165 <= x <= 778 and 54 <= y <= 470):
            continue
        if cv2.contourArea(contour) < width * height * 0.41:
            continue
        center = hsv[y + height // 4:y + height * 3 // 4, x + width // 4:x + width * 3 // 4]
        mark = cv2.inRange(center, (13, 0, 205), (105, 155, 255))
        if 0.08 <= cv2.countNonZero(mark) / mark.size <= 0.62:
            cubes.append((x + width / 2, y + height * 0.78))
    if light_drops:
        for point in _visible_light_cube_drops(hsv):
            if all(math.dist(point, cube) > 18 for cube in cubes):
                cubes.append(point)
    return {"drops": tuple(cubes), "boxes": _visible_cube_boxes(hsv, partial=partial_boxes)}


def _visible_light_cube_drops(hsv):
    mask = cv2.inRange(hsv, (49, 90, 136), (86, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if not (14 <= width <= 31 and 17 <= height <= 37 and 165 <= x <= 778 and 54 <= y <= 470):
            continue
        if not 0.57 <= width / height <= 1.25 or cv2.contourArea(contour) < width * height * 0.38:
            continue
        center = hsv[y + height // 5:y + height - height // 5, x + width // 5:x + width - width // 5]
        # The stripe and the cool green face distinguish a dropped cube from pale gas.
        stripe = cv2.inRange(center, (21, 97, 122), (49, 255, 255))
        green_face = cv2.inRange(center, (62, 95, 122), (88, 255, 255))
        if (cv2.countNonZero(stripe) >= stripe.size * 0.12 and stripe.any(axis=1).mean() >= 0.52
                and cv2.countNonZero(green_face) >= green_face.size * 0.11):
            yield x + width / 2, y + height * 0.78


def _visible_cube_boxes(hsv, *, partial=False):
    shade = (7, 104, 135) if partial else (9, 121, 141)
    min_width, max_top = (28, 477) if partial else (40, 459)
    min_rim, min_wood, min_health = (0.42, 0.23, 0.72) if partial else (0.65, 0.29, 0.64)
    yellow = cv2.inRange(hsv, shade, (38, 255, 255))
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        center = x + width / 2, y + height * 0.65
        if not (min_width <= width <= 60 and 24 <= height <= 54 and _on_field(center) and y <= max_top):
            continue
        # An intact box has a yellow footprint under a wooden body and red HP bar.
        rim = yellow[y + round(height * 0.70):y + height, x + width // 5:x + width - width // 5]
        if cv2.countNonZero(rim) < rim.size * min_rim:
            continue
        patch = hsv[max(0, y - round(height * 0.80)):y + height, x:x + width]
        body = patch[round(height * 0.48):round(height * 1.35), round(width * 0.30):round(width * 0.70)]
        wood = cv2.inRange(body, (3, 96, 68), (26, 255, 196))
        if cv2.countNonZero(wood) < wood.size * min_wood:
            continue
        header = patch[:round(height * 0.82), width // 8:width - width // 8]
        health = cv2.bitwise_or(cv2.inRange(header, (0, 132, 90), (8, 255, 255)),
                                cv2.inRange(header, (161, 132, 90), (179, 255, 255)))
        digits = cv2.inRange(header[:round(height * 0.67)], (0, 0, 165), (179, 74, 255))
        if (health != 0).mean(axis=1).max() >= min_health and cv2.countNonZero(digits) >= digits.size * 0.035:
            boxes.append(center)
    return tuple(boxes)


def _safe_box_action(view, boxes, tile, clear, path_clear, tactics):
    own, enemies, allies = view.own, view.enemies, view.allies
    attack, _ = _own_abilities(own)
    reserve = min(2, min((profile.ammo for profile in own.profiles), default=2)) if tactics.partial_cube_boxes else 2
    if not attack or not own.ammo or own.ammo[0] < reserve or (own.fraction or 0) < 0.74:
        return None
    incoming, charged = _danger(own.position, own, enemies, tile, clear)
    if charged or incoming >= _effective_hp(own) * 0.18:
        return None
    for target in sorted(boxes, key=lambda point: math.dist(own.position, point)):
        distance = math.dist(own.position, target)
        if distance > tile * max(tactics.cube_radius, attack.reach):
            continue
        if any(math.dist(target, enemy.position) <= tile * 4
               or math.dist(own.position, enemy.position) < tile * 8 for enemy in enemies):
            continue
        # The box itself can appear in the wall detector. Check the corridor up to its near edge.
        def clear_to_box(origin, point):
            near_edge = _at_distance(origin, point, max(0, math.dist(origin, point) - tile * 0.68))
            return clear(origin, near_edge)

        shot = forecast(attack, own.position, Fighter(target), own.levels[0], 1, tile, clear_to_box,
                        damage_multiplier=own.damage_multiplier)
        if shot.damage > 0:
            action = "charge" if attack.charge else "stream" if attack.stream else "attack"
            return Decision("Abrindo caixa de cubo", action=action, target=shot.target, ability=attack, target_is_box=True)
        reach = tile * max(1.20, tactics.preferred_range)
        approach = _at_distance(own.position, target, max(0, distance - reach))
        if (approach != own.position and _on_field(approach) and path_clear(own.position, approach)
                and (not allies or any(math.dist(approach, ally.position) <= tile * (tactics.support_distance + 1)
                                       for ally in allies))):
            danger, charged = _danger(approach, own, enemies, tile, clear)
            if not charged and danger < _effective_hp(own) * 0.20:
                return Decision("Aproximando da caixa de cubo com cobertura", approach)
    return None


def _team_position(view, tile, clear, path_clear, tactics, shot=None):
    own, allies = view.own, view.allies
    teammate = min(allies, key=lambda ally: math.dist(own.position, ally.position)).position
    target = shot.target if shot else teammate
    rival = min(view.enemies, key=lambda enemy: math.dist(target, enemy.position), default=None)
    x, y = teammate
    spacing = tactics.team_spacing
    points = (own.position, *((x + math.cos(i * math.tau / 8) * tile * spacing,
                              y + math.sin(i * math.tau / 8) * tile * spacing) for i in range(8)))
    passing = [p for p in points if _on_field(p) and path_clear(own.position, p)]
    if not passing:
        return None

    def cost(point):
        damage, charged = _danger(point, own, view.enemies, tile, clear)
        distance = math.dist(point, teammate) / tile
        clustered = sum(max(0.0, 1.75 - math.dist(point, ally.position) / tile) for ally in allies)
        angle_cost = 0
        if rival:
            enemy = rival.position
            angle = math.atan2(point[1] - enemy[1], point[0] - enemy[0])
            ally_angle = math.atan2(y - enemy[1], x - enemy[0])
            angle_cost = max(0.0, 0.8 - abs(math.remainder(angle - ally_angle, math.tau)))
        loses_shot = bool(shot and (math.dist(point, shot.target) > tile * shot.ability.reach
                                   or (not shot.ability.pierces and shot.ability.aim != "lob"
                                       and not clear(point, shot.target))))
        return (damage / _effective_hp(own) + 0.45 * charged + abs(distance - spacing) * 0.22
                + 0.30 * clustered + angle_cost * tactics.crossfire_weight + math.dist(point, own.position) / tile * 0.04
                + 0.60 * loses_shot)

    return min(passing, key=cost)


def _jump_from_crossfire(view, tile, clear, path_clear, walking):
    own, enemies = view.own, view.enemies
    ability = _own_abilities(own)[1]
    if own.super != "ready" or own.shield or not ability or ability.aim != "jump":
        return None
    hp = _effective_hp(own)
    incoming, charged = _danger(own.position, own, enemies, tile, clear)
    if incoming < hp * (0.42 if charged else 0.70):
        return None
    if walking is not None:
        foot_danger, foot_charged = _danger(walking, own, enemies, tile, clear)
        if not foot_charged and foot_danger < min(hp * 0.40, incoming * 0.56):
            return None

    x, y = own.position
    healthy_allies = [ally for ally in view.allies if (ally.fraction or 0) >= 0.38]
    choices = []
    for distance in (3.65, 4.75):
        for index in range(16):
            angle = index * math.tau / 16
            point = (x + distance * tile * math.cos(angle), y + distance * tile * math.sin(angle))
            choice = escape_super(view, ability, tile, clear, path_clear, point)
            if choice is None:
                continue
            landing = choice.target
            separation = min(math.dist(landing, enemy.position) / tile for enemy in enemies)
            if separation < 3.25:
                continue
            danger, _ = _danger(landing, own, enemies, tile, clear)
            support = min((math.dist(landing, ally.position) / tile for ally in healthy_allies), default=8)
            cost = danger + 40 * min(support, 8) - 25 * min(separation, 8)
            choices.append((cost, choice))
    return min(choices, key=lambda item: item[0])[1] if choices else None


def _supported_finish(view, combat, tile, clear, path_clear, input_delay):
    own = view.own
    if (combat.reason != APPROACH_FOR_ATTACK or not combat.move or not view.allies or len(view.enemies) != 1
            or (own.fraction or 0) < .68 or not own.ammo or own.ammo[0] < 1):
        return None
    rival = view.enemies[0]
    attack, _ = _own_abilities(own)
    if not attack or rival.shield or rival.health is None or rival.super != "unready":
        return None
    if not any((ally.fraction or 0) >= .50 and math.dist(ally.position, own.position) < tile * 4.5 for ally in view.allies):
        return None
    point = _at_distance(own.position, combat.move, tile * 1.35)
    if not path_clear(own.position, point):
        return None
    pressure, charged = _danger(point, own, view.enemies, tile, clear)
    if charged or pressure >= _effective_hp(own) * .30:
        return None
    shot = forecast(attack, point, rival, own.levels[0], own.ammo[0], tile, clear, horizon=.86,
                    damage_multiplier=own.damage_multiplier, input_delay=input_delay)
    if not math.isfinite(shot.kill_time):
        return None
    return replace(combat, reason="Encurtando para finalizar com cobertura", move=point)


def decide_trio(view, tile, clear, path_clear, *, cubes=(), escape=None, time_holding=0, can_probe=True, input_delay=0.10,
                retreat_percent=None, objective_play=False):
    own, allies, enemies = view.own, view.allies, view.enemies
    tactics = fighter_tactics(own, "showdown-trio")
    if escape is not None:
        ability = _own_abilities(own)[1]
        movement = _at_distance(own.position, escape, tile * 5)
        if objective_play and not path_clear(own.position, movement):
            dx, dy = movement[0] - own.position[0], movement[1] - own.position[1]
            openings = ((own.position[0] + dx * .60 - side * dy * .35,
                         own.position[1] + dy * .60 + side * dx * .35) for side in (-1, 1))
            movement = min((point for point in openings if path_clear(own.position, point)),
                           key=lambda point: math.dist(point, escape), default=movement)
        ability_escape = escape_super(view, ability, tile, clear, path_clear, movement)
        return ability_escape or Decision("Girando para fora do gás", movement, retreat=True)

    combat = decide(view, None, tile, clear, path_clear, time_holding=time_holding, can_probe=can_probe,
                    mode="showdown-trio", input_delay=input_delay, retreat_percent=retreat_percent)
    if tactics.jump_from_crossfire and combat.retreat and combat.action == "hold":
        jump = _jump_from_crossfire(view, tile, clear, path_clear, combat.move)
        if jump:
            return jump
    if combat.retreat or combat.action in {"super", "charge", "stream"}:
        return combat
    support = any(math.dist(own.position, ally.position) <= tile * (tactics.support_distance + 1) for ally in allies)
    if combat.action in {"hold", "attack"} and (support or not enemies) and (own.fraction or 0) >= 0.50:
        drops, boxes = (cubes["drops"], cubes["boxes"]) if isinstance(cubes, dict) else (cubes, ())
        for cube in sorted(drops, key=lambda point: math.dist(own.position, point)):
            distance = math.dist(own.position, cube)
            radius = tactics.cube_radius
            if not enemies and any((ally.fraction or 0) >= 0.40
                                   and math.dist(ally.position, cube) <= tile * 2.6 for ally in allies):
                radius += 1.25
            if distance > tile * radius or not path_clear(own.position, cube):
                continue
            danger, charged = _danger(cube, own, enemies, tile, clear)
            if (not charged and danger < _effective_hp(own) * 0.22
                    and all(math.dist(cube, enemy.position) > distance + tile * 1.25 for enemy in enemies)):
                if objective_play and own.taking_damage and distance > tile * 2.5:
                    midpoint = _at_distance(own.position, cube, distance * .5)
                    crossing, super_threat = _danger(midpoint, own, enemies, tile, clear)
                    if super_threat or crossing >= _effective_hp(own) * .27:
                        continue
                if combat.action == "hold" or (distance <= tile * 1.3 and not combat.reason.startswith("Finalizando")):
                    return replace(combat, reason="Recolhendo cubo com segurança", move=cube)
        if combat.action == "hold" and boxes and (box_action := _safe_box_action(view, boxes, tile, clear, path_clear, tactics)):
            return box_action
    if (combat.reason == APPROACH_FOR_ATTACK and combat.move
            and (own.fraction or 0) >= tactics.approach_health and own.ammo and own.ammo[0] >= tactics.approach_ammo
            and any((ally.fraction or 0) >= 0.40
                    and math.dist(combat.move, ally.position) <= tile * tactics.support_distance for ally in allies)):
        return combat
    if retreat_percent is not None:
        finish = _supported_finish(view, combat, tile, clear, path_clear, input_delay)
        if finish:
            return finish
    if allies and (combat.action == "hold" or combat.move is None) and not combat.reason.startswith("Finalizando"):
        target = _team_position(view, tile, clear, path_clear, tactics, combat if combat.action == "attack" else None)
        return replace(combat, move=target, relative_move=target is not None,
                       reason=combat.reason if combat.action != "hold" else "Dando cobertura à equipe")
    if enemies and not allies and combat.move:
        if any(math.dist(combat.move, enemy.position) < math.dist(own.position, enemy.position) - tile for enemy in enemies):
            if len(enemies) == 1 and own.ammo and own.ammo[0] >= 1 and (own.fraction or 0) >= 0.70:
                rival = enemies[0]
                new_pressure, charged = _danger(combat.move, own, enemies, tile, clear)
                if (not rival.shield and not charged and new_pressure < _effective_hp(own) * 0.27
                        and path_clear(own.position, combat.move)):
                    if rival.fraction is not None and rival.fraction < 0.47:
                        return combat
                    attack, _ = _own_abilities(own)
                    if attack is not None and rival.health is not None and rival.super == "unready":
                        finish = forecast(attack, combat.move, rival, own.levels[0], own.ammo[0], tile, clear,
                                          horizon=0.90, damage_multiplier=own.damage_multiplier, input_delay=input_delay)
                        if math.isfinite(finish.kill_time):
                            return combat
            return replace(combat, move=None, reason="Mantendo cobertura até a equipe voltar")
    return combat
