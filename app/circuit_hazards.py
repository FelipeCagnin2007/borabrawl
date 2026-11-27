"""Observe persistent enemy areas and choose exits shared by the phone and arena."""

from dataclasses import dataclass, replace
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Area:
    center: tuple[float, float]
    radius: float
    confidence: float = 1.0
    kind: str = "hostile"


# Conservative footprints used for simulated ground effects. Live footprints
# come from the image, independently of the brawler's skin and power level.
GROUND_EFFECTS = {
    ("barley", False): (1.30, 2.0),
    ("barley", True): (2.35, 3.2),
    ("berry", False): (1.15, 3.0),
    ("spike", True): (1.65, 3.8),
}
AREA_BRAWLERS = {name for name, _ in GROUND_EFFECTS}


def _contains(area, point, margin=0.0):
    return math.dist(area.center, point) < area.radius + margin


def _crosses(area, origin, target, margin):
    dx, dy = target[0] - origin[0], target[1] - origin[1]
    length_squared = dx * dx + dy * dy
    if not length_squared:
        return _contains(area, origin, margin)
    x, y = area.center[0] - origin[0], area.center[1] - origin[1]
    relative = min(1., max(0., (x * dx + y * dy) / length_squared))
    return _contains(area, (origin[0] + relative * dx, origin[1] + relative * dy), margin)


def _approaches(area, origin, target):
    away_x, away_y = origin[0] - area.center[0], origin[1] - area.center[1]
    return (target[0] - origin[0]) * away_x + (target[1] - origin[1]) * away_y < 0


def _red_areas(frame, position, tile, corroborated):
    """Find red ground outlines near a walking route, with support inside the outline."""
    height, width = frame.shape[:2]
    reach = 6.4 * tile
    x0, x1 = max(0, round(position[0] - reach)), min(width, round(position[0] + reach))
    y0 = max(round(height * .125), round(position[1] - reach))
    y1 = min(round(height * .88), round(position[1] + reach))
    if x1 <= x0 or y1 <= y0:
        return ()
    scale = .5
    sample = cv2.resize(frame[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sample, cv2.COLOR_RGB2HSV)
    red = cv2.inRange(hsv, (0, 115, 127), (13, 255, 255))
    red |= cv2.inRange(hsv, (164, 112, 127), (179, 255, 255))
    if corroborated:
        red |= cv2.inRange(hsv, (145, 128, 135), (163, 255, 255))
    mask = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    units = tile * scale
    areas = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (.95 * units <= w <= 6.2 * units and .62 * units <= h <= 5.5 * units
                and .52 <= h / w <= 1.26 and 0 < x < x + w < mask.shape[1] and 0 < y < y + h < mask.shape[0]):
            continue
        if cv2.contourArea(contour) < w * h * .48:
            continue
        # An outline must have support around the footprint. A solid red
        # sprite, solid patch of terrain, or rectangular HUD box is insufficient.
        rx, ry = w / 2, h / 2
        cx, cy = x + rx, y + ry
        dy, dx = np.ogrid[y:y + h, x:x + w]
        r = ((dx - cx) / rx) ** 2 + ((dy - cy) / ry) ** 2
        patch = red[y:y + h, x:x + w] > 0
        edge, middle = (r >= .64) & (r <= 1.23), r <= .40
        sectors = (patch & edge).sum() / max(1, edge.sum())
        inside = (patch & middle).sum() / max(1, middle.sum())
        if sectors < .25 or inside > .74 or sectors <= inside + .08:
            continue
        center = (x0 + cx / scale, y0 + cy / scale)
        areas.append(Area(center, max(rx * .86, ry) / scale, min(.96, .57 + sectors * .37)))
    return tuple(sorted(areas, key=lambda area: math.dist(area.center, position))[:6])


class AreaVision:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last_at = float("-inf")
        self.pending = ()
        self.areas = ()
        self.offset = (0., 0.)

    def observe(self, frame, view, tile, now, *, offset=(0., 0.)):
        if now - self.last_at < .11:
            return self.areas
        tracked = self.pending if now - self.last_at <= .38 else ()
        shift_x, shift_y = (after - before for after, before in zip(offset, self.offset))
        tracked = tuple(replace(area, center=(area.center[0] + shift_x, area.center[1] + shift_y)) for area in tracked)
        self.offset = offset
        self.last_at = now
        area_enemy = any(profile.name.casefold() in AREA_BRAWLERS for enemy in view.enemies for profile in enemy.profiles)
        damage = view.own.taking_damage
        self.pending = _red_areas(frame, view.own.position, tile, area_enemy or damage)
        self.areas = tuple(area for area in self.pending
                           if damage and area.confidence >= .72 and _contains(area, view.own.position)
                           or any(abs(area.radius - old.radius) <= tile * .6
                                  and math.dist(area.center, old.center) <= tile * 1.05 for old in tracked))
        return self.areas


class AreaExit:
    def __init__(self):
        self.reset()

    def reset(self):
        self.heading = None
        self.until = 0.

    def choose(self, action, origin, zones, tile, traversable, now, margin_percent=28, *, can_fight=False):
        """Return a reachable step or detour, preserving the escape heading briefly."""
        if not zones or margin_percent < 0:
            self.reset()
            return action, False
        margin = tile * margin_percent / 100
        occupied = tuple(zone for zone in zones if _contains(zone, origin, min(margin, .18 * tile)))
        target = action.move
        if not occupied:
            if target is None:
                return action, False
            horizon = min(1., 1.6 * tile / max(1., math.dist(origin, target)))
            next_step = tuple(start + (end - start) * horizon for start, end in zip(origin, target))
            if not any(_crosses(area, origin, next_step, min(margin, .18 * tile)) for area in zones):
                return action, False
        preferred = self.heading if occupied and now < self.until else None
        closest = min(occupied or zones, key=lambda area: math.dist(origin, area.center))
        base = (math.atan2(origin[1] - closest.center[1], origin[0] - closest.center[0]) if occupied else
                math.atan2(target[1] - origin[1], target[0] - origin[0]))
        candidates = []
        for offset in (0, .393, -.393, .785, -.785, 1.178, -1.178, 1.571, -1.571, 2.094, -2.094, math.pi):
            angle = base + offset
            dx, dy = math.cos(angle), math.sin(angle)
            for step in (1., 1.7, 2.5, 3.5) if occupied else (1.25, 2.25):
                point = (origin[0] + dx * step * tile, origin[1] + dy * step * tile)
                if not traversable(origin, point):
                    continue
                if any(_crosses(zone, origin, point, margin) and
                       (not _contains(zone, origin, margin) or _approaches(zone, origin, point))
                       for zone in zones if zone not in occupied):
                    continue
                risk = sum(max(0., zone.radius + margin - math.dist(zone.center, point)) for zone in occupied)
                if occupied and risk >= sum(zone.radius + margin - math.dist(zone.center, origin)
                                            for zone in occupied) - .05 * tile:
                    continue
                course_cost = (1 - (dx * preferred[0] + dy * preferred[1])) * .85 if preferred else 0.
                goal_cost = 0. if target is None else math.dist(point, target) / tile
                if occupied and target is not None:
                    goal_cost = (math.dist(point, target) - math.dist(origin, target)) / tile * .21
                candidates.append((risk / tile * 8 + step * .24 + course_cost + goal_cost, point, (dx, dy)))
        if not candidates:
            return (action if occupied else replace(action, move=None)), False
        _, point, heading = min(candidates, key=lambda row: row[0])
        if occupied:
            self.heading, self.until = heading, now + .45
            # Movement is sent first on the Samsung. A ready shot or kick can
            # still be taken while leaving, unless the ability repositions us.
            if action.action in {"kick", "super_kick"} or (can_fight and action.action in {"attack", "super"}
                    and action.ability is not None and action.ability.aim not in {"dash", "jump"}):
                return replace(action, move=point, relative_move=True, reason="Saindo de dano em área"), True
            return replace(action, reason="Saindo de dano em área", action="hold", target=None, aim_origin=None,
                           move=point, retreat=True, relative_move=True), True
        return replace(action, move=point, relative_move=True, reason="Contornando dano em área"), False


class AreaExposure:
    def __init__(self):
        self.last_at = None
        self.last_inside = None
        self.detected_at = None
        self.health = None
        self.present = False
        self.counts = {"encounters": 0, "exposure_ms": 0, "health_loss_permille": 0, "deaths": 0, "escape_ms": []}

    def observe(self, now, inside, health):
        if self.last_at is not None and self.present:
            if inside and now - self.last_at <= .45:
                self.counts["exposure_ms"] += round((now - self.last_at) * 1000)
            if inside and health is not None and self.health is not None:
                self.counts["health_loss_permille"] += max(0, round((self.health - health) * 1000))
        if inside:
            if not self.present:
                self.counts["encounters"] += 1
                self.detected_at = now
            self.last_inside = now
        else:
            self.detected_at = None
        self.present = inside
        self.last_at, self.health = now, health

    def moved(self, now):
        if self.detected_at is None:
            return
        self.counts["escape_ms"].append(max(0, round((now - self.detected_at) * 1000)))
        self.detected_at = None

    def death(self, now):
        if self.last_inside is not None and 0 <= now - self.last_inside <= .65:
            self.counts["deaths"] += 1
        self.last_inside = self.detected_at = self.last_at = self.health = None
        self.present = False
