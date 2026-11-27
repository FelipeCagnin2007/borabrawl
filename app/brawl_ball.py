"""Visual ball tracking and objective play for the USB Brawl Ball view."""

from dataclasses import dataclass
from itertools import combinations
import math

import cv2
import numpy as np


WIDTH, HEIGHT = 960, 456
# Keep a margin from the kick distances measured on the USB field.
_NORMAL_KICK_REACH = 220
_SUPER_KICK_REACH = 330
_axis = np.arange(-11, 12)
_ball_core = _axis[:, None] ** 2 + _axis ** 2 <= 121
_color_axis = np.arange(-30, 31)
_color_radius_sq = _color_axis[:, None] ** 2 + _color_axis ** 2
_color_core = _color_radius_sq <= 12**2
_color_rim = (13**2 <= _color_radius_sq) & (_color_radius_sq <= 20**2)
_color_arc = (18**2 <= _color_radius_sq) & (_color_radius_sq <= 29**2)
_color_sectors = (np.arctan2(_color_axis[:, None], _color_axis) * (18 / np.pi) + 18).astype(int) % 36
_color_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_color_arc_window = np.ones(9, dtype=int)
_hint_axis = np.arange(-21, 22)
_hint_radius_sq = _hint_axis[:, None] ** 2 + _hint_axis ** 2
_hint_black_ring = (14**2 <= _hint_radius_sq) & (_hint_radius_sq <= 18**2) & (_hint_axis[:, None] > -10)
_hint_team_ring = (16**2 <= _hint_radius_sq) & (_hint_radius_sq <= 21**2) & (_hint_axis[:, None] > -10)
_post_kernel = np.ones((23, 3), dtype=np.uint8)
_wall_kernel = np.ones((4, 4), dtype=np.uint8)
_tile_kernel = np.ones((7, 7), dtype=np.uint8)
_barrel_kernel = np.ones((3, 3), dtype=np.uint8)
_pale_wall_kernel = np.ones((4, 5), dtype=np.uint8)
_goal_board_kernel = np.ones((1, 17), dtype=np.uint8)
_crate_base_rows = np.full(5, 0.2)


def has_brawl_ball_scoreboard(frame, *, bgr=False):
    height, width = frame.shape[:2]
    conversion = cv2.COLOR_BGR2HSV if bgr else cv2.COLOR_RGB2HSV

    def crop(left, top, right, bottom):
        return cv2.cvtColor(frame[round(top * height / HEIGHT):round(bottom * height / HEIGHT),
                                  round(left * width / WIDTH):round(right * width / WIDTH)], conversion)

    blue = cv2.inRange(crop(42, 11, 100, 38), (97, 100, 55), (135, 255, 255))
    red_hsv = crop(844, 9, 916, 37)
    red = cv2.bitwise_or(cv2.inRange(red_hsv, (0, 130, 40), (12, 255, 255)),
                         cv2.inRange(red_hsv, (157, 130, 40), (179, 255, 255)))
    clock_hsv = crop(481, 15, 528, 31)
    clock_dark = cv2.inRange(clock_hsv, (0, 0, 0), (179, 255, 94))
    clock_white = cv2.inRange(clock_hsv, (0, 0, 178), (179, 66, 255))
    return (cv2.countNonZero(blue) > blue.size * 0.64
            and cv2.countNonZero(red) > red.size * 0.64
            and cv2.countNonZero(clock_dark) > clock_dark.size * 0.12
            and cv2.countNonZero(clock_white) > clock_white.size * 0.11)


def shows_own_possession(view):
    """Detect the blue or cyan border shown to the ball carrier."""
    if not has_brawl_ball_scoreboard(view):
        return False

    def glow(region, upper_hue):
        return cv2.inRange(region, (82, 55, 205), (upper_hue, 255, 255)) != 0

    bottom = tuple(cv2.cvtColor(view[427:453, left:right], cv2.COLOR_RGB2HSV)
                   for left, right in ((170, 380), (680, 860)))
    cyan = [glow(region, 106).mean() for region in bottom]
    if min(cyan) >= 0.20:
        return True
    cyan_visible = max(cyan) >= 0.24
    blue_visible = max(glow(region, 114).mean() for region in bottom) >= 0.34
    if not (cyan_visible or blue_visible):
        return False
    edges = tuple(cv2.cvtColor(border, cv2.COLOR_RGB2HSV)
                  for border in (view[64:421, :47], view[64:421, -47:][:, ::-1]))

    def fades_inward(upper_hue, minimum, gradient):
        for edge in edges:
            mask = glow(edge, upper_hue)
            coverage = mask[:, :11].mean()
            if coverage < minimum or coverage - mask[:, 26:].mean() < gradient:
                return False
        return True

    # Blue signs and map scenery can fill the bottom without lighting both sides.
    return (cyan_visible and fades_inward(106, 0.075, 0.035)
            or blue_visible and fades_inward(114, 0.16, 0.10))


def read_own_health(view, player):
    """Use the combat HUD's health reading for decisions about the ball."""
    from brawl_ball_vision import read_fighter_hud

    hud = read_fighter_hud(view, player, "own")
    return hud.health if hud else None


def _opponent_overlaps_carrier(view, player):
    from brawl_ball_vision import read_enemy_super, read_fighter_hud

    x, y = player
    for point in ((x, y), (x - 10, y), (x + 10, y)):
        if read_enemy_super(view, point) != "unknown" and read_fighter_hud(view, point, "enemy") is not None:
            return True
    return False


def locate_ball(frame):
    # The match HUD uses the corners. Match the colored ball before looking
    # for the neutral design, whose paired arcs can resemble field effects.
    left, top = 143, 42
    colored_top = 24  # The center ball can sit just below the clock at kickoff.
    colored = _locate_colored_ball(frame, frame[colored_top:410, left:816], left, colored_top)
    if colored is not None:
        return colored
    field = frame[top:410, left:816]
    white = cv2.inRange(field, (200, 200, 200), (255, 255, 255))
    count, _, stats, centers = cv2.connectedComponentsWithStats(white, connectivity=8)
    arcs = [(stats[i], centers[i]) for i in range(1, count)
            if 27 <= stats[i, 4] <= 275 and 4 <= stats[i, 2] <= 45 and 4 <= stats[i, 3] <= 39]
    best = None
    best_score = 0.62
    for (a, (ax, ay)), (b, (bx, by)) in combinations(arcs, 2):
        dx, dy = ax - bx, ay - by
        separation = math.hypot(dx, dy)
        size_ratio = min(a[4], b[4]) / max(a[4], b[4])
        if not 30 <= separation <= 55 or size_ratio < 0.29:
            continue
        x, y = round((ax + bx) / 2) + left, round((ay + by) / 2) + top
        if not 175 <= x <= 796 or 623 <= x <= 711 and 295 <= y <= 365:
            continue
        width, height = a[2] + b[2], a[3] + b[3]
        tangent = height / width if abs(dx) > abs(dy) else width / height
        if tangent < 0.82:
            continue
        patch = frame[y - 11:y + 12, x - 11:x + 12]
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)[_ball_core]
        pixels = patch[_ball_core]
        neutral = np.mean(np.ptp(pixels, axis=1) < 76)
        white_core = np.mean(pixels.min(axis=1) >= 200)
        dark, light = np.mean(gray < 78), np.mean(gray >= 115)
        if not (0.20 <= dark <= 0.70 and light >= 0.24 and neutral >= 0.77 and white_core < 0.11):
            continue
        score = (dark * 0.30 + light * 0.20 + neutral * 0.30
                 + (1 - abs(separation - 43) / 25) * 0.08 + min(2, tangent) * 0.025 + size_ratio * 0.07)
        if score > best_score:
            best, best_score = (x, y), score
    return best


def _locate_colored_ball(frame, field, left, top):
    """Match a colored ball with its white outer arc, including partial occlusion."""
    pink_min, pink_max = (138, 75, 90), (168, 255, 245)
    paint = cv2.inRange(cv2.cvtColor(field, cv2.COLOR_RGB2HSV), pink_min, pink_max)
    paint = cv2.morphologyEx(paint, cv2.MORPH_OPEN, _color_kernel)
    count, _, stats, centers = cv2.connectedComponentsWithStats(paint, connectivity=8)
    matches = []
    for i in range(1, count):
        _, _, width, height, area = stats[i]
        if not (17 <= width <= 42 and 17 <= height <= 43 and area >= max(180, 0.40 * width * height)
                and 0.53 <= width / height <= 1.61):
            continue
        x, y = round(centers[i, 0]) + left, round(centers[i, 1]) + top
        if not 175 <= x <= 796 or 623 <= x <= 711 and 295 <= y <= 365:
            continue
        for dx, dy in ((0, 0), (-4, 0), (4, 0), (0, -4), (0, 4)):
            cx, cy = x + dx, y + dy
            patch = frame[cy - 30:cy + 31, cx - 30:cx + 31]
            if patch.shape[:2] != _color_core.shape:
                continue
            white = (cv2.inRange(patch, (210, 210, 210), (255, 255, 255)) > 0) & _color_arc
            if np.count_nonzero(white) < 80:
                continue
            votes = np.bincount(_color_sectors[white], minlength=36) >= 4
            if np.convolve(np.r_[votes, votes[:8]], _color_arc_window, mode="valid").max() < 5:
                continue
            _, labels, arcs, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8))
            arc = 1 + np.argmax(arcs[1:, 4])
            arc_area = arcs[arc, 4]
            if arc_area < 80:
                continue
            # A straight white health bar can cross the same ring.
            curve = cv2.moments((labels == arc).astype(np.uint8), binaryImage=True)
            spread = curve["mu20"] + curve["mu02"]
            curvature = (spread - math.hypot(curve["mu20"] - curve["mu02"], 2 * curve["mu11"])) / arc_area
            if curvature < 4.8:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
            core = (cv2.inRange(hsv, pink_min, pink_max)[_color_core] > 0).mean()
            dark = (hsv[..., 2] < 116) & _color_rim
            dark_along_arc = np.bincount(_color_sectors[dark], minlength=36)[votes].mean()
            # A carrier's ring can light the dark rim while leaving the ball and outer arc intact.
            visible_ball = core >= 0.88 and arc_area >= 128 and curvature >= 7
            if core < 0.50 or dark_along_arc < (3.8 if visible_ball else 6):
                continue
            score = arc_area + 3 * dark_along_arc + 30 * core
            matches.append((score, (cx, cy)))
            break
    matches.sort(reverse=True)
    if not matches or (len(matches) > 1 and matches[0][0] - matches[1][0] < 20):
        return None
    return matches[0][1]


def _locate_carried_ball(view, player):
    """Locate a partially obscured ball within reach of the player."""
    x, y = map(round, player)
    left, top = max(0, x - 49), max(0, y - 57)
    local = cv2.cvtColor(view[top:y + 31, left:x + 50], cv2.COLOR_RGB2HSV)
    ball_color = (134, 56, 82), (172, 255, 255)
    paint = cv2.morphologyEx(cv2.inRange(local, *ball_color), cv2.MORPH_OPEN, _color_kernel)
    _, _, components, centers = cv2.connectedComponentsWithStats(paint)
    for (_, _, width, height, area), (cx, cy) in zip(components[1:], centers[1:]):
        cx, cy = round(cx) + left, round(cy) + top
        if not (17 <= width <= 42 and 18 <= height <= 43 and area >= 185
                and math.dist(player, (cx, cy)) <= 35):
            continue
        patch = view[cy - 30:cy + 31, cx - 30:cx + 31]
        if patch.shape[:2] != _color_core.shape:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        core = cv2.inRange(hsv, *ball_color)[_color_core] != 0
        light = (hsv[..., 1] <= 85) & (hsv[..., 2] >= 200)
        if core.mean() < 0.39 or light[_color_core].mean() < 0.11:
            continue
        arc = light & _color_arc
        if np.count_nonzero(arc) >= 108:
            sectors = np.bincount(_color_sectors[arc], minlength=36) >= 3
            if np.convolve(np.r_[sectors, sectors[:8]], _color_arc_window, mode="valid").max() >= 5:
                return cx, cy
    return None


def locate_pitch_walls(frame, *, coordinate_shape=None):
    if not has_brawl_ball_scoreboard(frame):
        return []
    height, width = coordinate_shape or frame.shape[:2]
    view = frame if frame.shape[:2] == (HEIGHT, WIDTH) else cv2.resize(
        frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR
    )
    top, left = 45, 162
    pale_top = 24  # Pale tiles can still block the goal below the top HUD.
    hsv_field = cv2.cvtColor(view[pale_top:423, left:798], cv2.COLOR_RGB2HSV)
    hsv = hsv_field[top - pale_top:]
    mask = cv2.inRange(hsv, (12, 115, 178), (36, 255, 255))
    mask[296 - top:366 - top, 630 - left:704 - left] = 0  # Super button
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _wall_kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = [(x, y, bw, bh) for x, y, bw, bh, area in stats[1:count]
               if 17 <= bw <= 195 and 10 <= bh <= 125 and area >= 260 and area >= 0.35 * bw * bh]
    rails = cv2.inRange(hsv, (154, 160, 112), (177, 255, 255))
    rails = cv2.morphologyEx(rails, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (12, 5)))
    _, _, rail_stats, _ = cv2.connectedComponentsWithStats(rails, connectivity=8)
    regions.extend((x, y, bw, bh) for x, y, bw, bh, area in rail_stats[1:]
                   if 62 <= bw <= 245 and 6 <= bh <= 31 and bw >= 3 * bh and area >= 0.53 * bw * bh)
    sx, sy = width / WIDTH, height / HEIGHT
    walls = []
    for x, y, bw, bh in regions:
        center = left + x + bw / 2
        if 54 <= bw <= 112 and bh <= 24 and bw >= 3.3 * bh and 393 <= center <= 567:
            goal = locate_away_goal(view, include_span=True)
            if (goal and abs(center - goal[0]) <= 20 and bw + 22 < goal[2]
                    and goal[1] - 48 <= top + y + bh <= goal[1] + 7):
                # The floor chevron and its colored trim inside the goal have no wall body.
                continue
        walls.append((round((left + x) * sx), round((top + y) * sy),
                      round((left + x + bw) * sx), round((top + y + bh) * sy)))
    for x, y, bw, bh in _star_wall_tiles(hsv):
        walls.append((round((left + x - 6) * sx), round((top + y - 5) * sy),
                      round((left + x + bw + 6) * sx), round((top + y + bh + 18) * sy)))
    for x, y, bw, bh in _barrel_wall_tiles(hsv):
        walls.append((round((left + x - 7) * sx), round((top + y - 15) * sy),
                      round((left + x + bw + 6) * sx), round((top + y + bh) * sy)))
    for x, y, bw, bh in _pale_wall_tiles(hsv_field):
        walls.append((round((left + x - 2) * sx), round((pale_top + y - 1) * sy),
                      round((left + x + bw + 2) * sx), round((pale_top + y + bh + 18) * sy)))
    return walls


def _star_wall_tiles(hsv):
    warm = cv2.inRange(hsv, (0, 126, 110), (39, 255, 255))
    warm = cv2.morphologyEx(warm, cv2.MORPH_OPEN, _tile_kernel)
    _, _, components, _ = cv2.connectedComponentsWithStats(warm)
    for x, y, width, height, area in components[1:]:
        if not (12 <= width <= 22 and 13 <= height <= 23 and area >= 0.61 * width * height):
            continue
        top = hsv[y:y + height, x:x + width]
        base = hsv[y + height:y + height + 16, max(0, x - 4):x + width + 4]
        if not base.size:
            continue
        gold = cv2.inRange(top, (14, 130, 170), (39, 255, 255))
        lower_red = cv2.inRange(base, (0, 118, 53), (14, 255, 255))
        upper_red = cv2.inRange(base, (158, 118, 53), (179, 255, 255))
        if gold.mean() >= 0.39 * 255 and cv2.bitwise_or(lower_red, upper_red).mean() >= 0.57 * 255:
            yield x, y, width, height
            # A visible crate can anchor the row when the player HUD covers
            # its neighbors. Match only bases at the same height and spacing.
            if _crate_base_coverage(hsv, x, y + height, width) >= 0.61:
                for side in (-1, 1):
                    for step, minimum in ((32, 0.55), (64, 0.42)):
                        neighbor = x + step * side
                        if _crate_base_coverage(hsv, neighbor, y + height, width) < minimum:
                            break
                        yield neighbor, y, width, height


def _crate_base_coverage(hsv, x, top, width):
    if x < 4 or x + width + 4 > hsv.shape[1] or top + 9 > hsv.shape[0]:
        return 0.0
    face = hsv[max(0, top - 14):top + 10, x:x + width]
    grass = cv2.inRange(face, (72, 110, 75), (109, 255, 200))
    if grass.mean() >= 0.62 * 255:
        return 0.0
    patch = hsv[top + 4:top + 21, x - 4:x + width + 4]
    amber = cv2.inRange(patch, (8, 112, 60), (44, 255, 255))
    return np.convolve((amber != 0).mean(axis=1), _crate_base_rows, mode="valid").max()


def _barrel_wall_tiles(hsv):
    """Find the rounded bases and red caps of star barrels, including pairs."""
    body = cv2.inRange(hsv, (6, 130, 66), (40, 255, 190))
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, _barrel_kernel)
    _, _, components, _ = cv2.connectedComponentsWithStats(body)
    for x, y, width, height, area in components[1:]:
        if not (y >= 30 and x > 1 and x + width < hsv.shape[1] - 1
                and 23 <= width <= 68 and 12 <= height <= 25 and 0.42 <= area / (width * height) <= 0.69):
            continue
        cap = hsv[y - 15:y + 4, x:x + width]
        magenta = cv2.inRange(cap, (160, 118, 83), (179, 255, 236))
        red = cv2.inRange(cap, (0, 133, 84), (7, 255, 215))
        ring = cv2.bitwise_or(magenta, red).mean() / 255
        gold = cv2.inRange(cap, (13, 110, 143), (40, 255, 255)).mean() / 255
        if ring >= 0.17 and gold >= 0.13:
            yield x, y, width, height
        elif width >= 48 and ring >= 0.085 and gold >= 0.06:
            # A health bar may hide most of both barrel tops while leaving the bases visible.
            hud = hsv[y - 30:y, x:x + width]
            health = cv2.inRange(hud, (38, 96, 125), (95, 255, 255))
            if health.mean(axis=1).max() >= 0.65 * 255:
                yield x, y, width, height


def _pale_wall_tiles(hsv):
    """Recognize the pale solid tiles that can block part of a goal opening."""
    pale = cv2.inRange(hsv, (112, 15, 180), (156, 115, 255))
    pale = cv2.morphologyEx(pale, cv2.MORPH_OPEN, _pale_wall_kernel)
    _, _, components, _ = cv2.connectedComponentsWithStats(pale)
    for x, y, width, height, area in components[1:]:
        bottom = y + height
        if not (27 <= width <= 74 and 16 <= height <= 31 and area >= width * height * 0.70
                and bottom + 18 <= hsv.shape[0] and pale[y:y + 6, x:x + width].mean() >= 0.65 * 255):
            continue
        base = cv2.inRange(hsv[bottom:bottom + 18, x:x + width], (94, 54, 50), (156, 255, 190))
        wing = width // 3
        # A brawler or projectile can obscure one side of the base.
        if max(base[:, :wing].mean(), base[:, -wing:].mean()) >= 0.64 * 255:
            yield x, y, width, height


def locate_away_goal(frame, *, include_span=False):
    """Use the two red posts when the far goal is in view."""
    top = 35
    sides = []
    for left, right in ((340, 390), (577, 615)):
        region = frame[top:237, left:right]
        hsv = cv2.cvtColor(region, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (0, 135, 100), (12, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _post_kernel)
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        sides.append([(left + centers[i, 0], top + centers[i, 1], stats[i, 3])
                      for i in range(1, count) if 30 <= stats[i, 3] <= 138 and stats[i, 4] >= 135])
    scores = []
    for lx, ly, lh in sides[0]:
        for rx, ry, rh in sides[1]:
            if 192 <= rx - lx <= 282 and abs(ly - ry) <= 21 and min(lh, rh) >= 0.50 * max(lh, rh):
                span = rx - lx
                scores.append((abs(ly - ry) + abs(span - 239) / 6, (lx + rx) / 2, (ly + ry) / 2, span))
    goal = min(scores)[1:] if scores else (_goal_between_visible_wings(frame) or _goal_between_boards(frame))
    return goal if include_span or goal is None else goal[:2]


def _own_goal_mouth(frame):
    """Find a lane between the two blue scoreboards at the team's end."""
    top, left = 152, 90
    band = cv2.cvtColor(frame[top:387, left:869], cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(band, (100, 150, 150), (133, 255, 255)) != 0
    paired_rows = (blue[:, :270].mean(axis=1) > 0.73) & (blue[:, 500:].mean(axis=1) > 0.68)
    rows = np.flatnonzero(np.convolve(paired_rows, np.ones(7, dtype=int), mode="valid") == 7)
    if not rows.size:
        return None
    row = int(rows[0])
    columns = blue[row:row + 11].mean(axis=0) > 0.60
    left_columns = np.flatnonzero(columns[:310])
    right_columns = np.flatnonzero(columns[475:])
    if not left_columns.size or not right_columns.size:
        return None
    left_edge = int(left_columns[-1]) + left
    right_edge = int(right_columns[0]) + left + 475
    gap = right_edge - left_edge
    if 178 <= gap <= 253:
        return (left_edge + right_edge) / 2, top + row
    return None


def _blue_goal_frame(frame):
    """Find the blue crossbar and both uprights when the scoreboards are off screen."""
    top, left = 120, 245
    pitch = cv2.cvtColor(frame[top:390, left:715], cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(pitch, (92, 108, 50), (136, 255, 255))
    bars = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((2, 115), np.uint8))
    _, _, parts, _ = cv2.connectedComponentsWithStats(bars)
    for x, y, width, height, area in parts[1:]:
        center = left + x + width / 2
        if (not (205 <= width <= 360 and 3 <= height <= 16 and 415 <= center <= 545
                 and area >= width * height * .55)
                or y + height + 50 >= blue.shape[0]):
            continue
        top_post = y + height + 4
        bottom_post = top_post + 46
        inside = pitch[top_post:bottom_post, x + 34:x + width - 34]
        left_post = blue[top_post:bottom_post, max(0, x - 5):x + 20]
        right_post = blue[top_post:bottom_post, x + width - 23:x + width + 4]
        grass_in_goal = cv2.inRange(inside, (38, 65, 52), (93, 255, 255))
        if min(left_post.mean(), right_post.mean()) >= .34 * 255 and grass_in_goal.mean() >= .24 * 255:
            return center, top + y + height
    return None


def _goal_between_boards(frame):
    top, left = 30, 140
    hsv = cv2.cvtColor(frame[top:263, left:820], cv2.COLOR_RGB2HSV)
    pink = cv2.inRange(hsv, (147, 148, 90), (179, 255, 255))
    pink = cv2.morphologyEx(pink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5)))
    _, _, components, _ = cv2.connectedComponentsWithStats(pink)
    gold = cv2.inRange(hsv, (11, 135, 135), (42, 255, 255))
    boards = []
    for x, y, width, height, area in components[1:]:
        if width < 84 or not 39 <= height <= 96 or area < width * height * 0.38 or y < 22:
            continue
        crown = gold[y - 22:y + 2, x:x + width]
        if cv2.countNonZero(crown) >= 0.22 * crown.size:
            boards.append((x, y, width, height))
    matches = []
    for x1, y1, w1, h1 in boards:
        for x2, y2, w2, h2 in boards:
            gap = x2 - (x1 + w1)
            center = left + (x2 + x1 + w1) / 2
            if 91 < gap < 253 and 293 <= center <= 667 and abs(y1 - y2) <= 16 and abs(h1 - h2) <= 28:
                y = top + (y1 + h1 + y2 + h2) / 2 + 7
                matches.append((abs(y1 - y2) + abs(gap - 162) / 6, center, y, gap))
    return min(matches)[1:] if matches else _goal_between_joined_boards(frame)


def _goal_between_joined_boards(frame):
    """Read the wall of the far goal when its two pink boards join on screen."""
    left = 140
    hsv = cv2.cvtColor(frame[:185, left:820], cv2.COLOR_RGB2HSV)
    gold = cv2.inRange(hsv, (11, 135, 135), (42, 255, 255))
    gold = cv2.morphologyEx(gold, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 6)))
    _, _, components, _ = cv2.connectedComponentsWithStats(gold)
    pink = cv2.inRange(hsv, (147, 148, 90), (179, 255, 255))
    panels = []
    for x, y, width, height, area in components[1:]:
        bottom = y + height
        if not (y <= 18 and 92 <= width <= 235 and 28 <= height <= 92 and area >= 0.40 * width * height):
            continue
        board = pink[bottom - 5:bottom + 24, x:x + width]
        if cv2.countNonZero(board) >= 0.56 * board.size:
            panels.append((x, bottom, width))
    matches = []
    for x1, bottom1, width1 in panels:
        for x2, bottom2, width2 in panels:
            gap = x2 - x1 - width1
            center = (x1 + width1 + x2) // 2
            bottom = (bottom1 + bottom2) // 2
            if not (133 <= gap <= 245 and 286 <= left + center <= 674 and abs(bottom1 - bottom2) <= 13
                    and min(width1, width2) >= 0.66 * max(width1, width2)):
                continue
            mouth = pink[bottom:bottom + 38, center - 65:center + 65]
            marker = cv2.inRange(hsv[bottom + 9:bottom + 36, center - 31:center + 31],
                                 (11, 120, 92), (45, 255, 255))
            visible_mouth = (cv2.countNonZero(mouth) >= 0.27 * mouth.size
                             and cv2.countNonZero(marker) >= 0.16 * marker.size)
            if not visible_mouth:
                # An effect can cover the bottom of the goal as the gold boards leave the top of the view.
                if not (bottom <= 60 and 430 <= left + center <= 530 and min(width1, width2) >= 135
                        and abs(width1 - width2) <= 24 and abs(bottom1 - bottom2) <= 6):
                    continue
                upper = slice(max(0, bottom - 34), bottom + 7)
                stripe = pink[upper, center - 61:center + 61]
                trim = cv2.inRange(hsv[upper, center - 61:center + 61], (11, 120, 92), (45, 255, 255))
                if cv2.countNonZero(stripe) < 0.27 * stripe.size or cv2.countNonZero(trim) < 0.075 * trim.size:
                    continue
            score = abs(gap - 209) + abs(bottom1 - bottom2)
            matches.append((score, left + center, bottom + 30, gap))
    return min(matches)[1:] if matches else None


def _goal_between_visible_wings(frame):
    """Find the goal opening from the two long boards beside it."""
    hsv = cv2.cvtColor(frame[:219], cv2.COLOR_RGB2HSV)
    pink = cv2.inRange(hsv, (143, 115, 70), (179, 255, 255)) != 0
    gold = cv2.inRange(hsv, (8, 85, 115), (48, 255, 255)) != 0
    left, right = slice(176, 356), slice(611, 789)
    rows = (pink[:, left].mean(axis=1) > 0.57) & (pink[:, right].mean(axis=1) > 0.57)
    bands = np.flatnonzero(np.diff(np.r_[False, rows, False])).reshape(-1, 2)
    for top, bottom in bands:
        if bottom - top < 12 or not 55 <= bottom <= 211:
            continue
        close = bottom > 151
        crown = gold[max(0, bottom - (68 if close else 40)):bottom]
        side_gold = min(crown[:, left].mean(), crown[:, right].mean())
        if side_gold < (0.23 if close else 0.07):
            continue
        if close and (bottom - top < 24 or crown[:, 411:551].mean() > 0.72 * side_gold):
            # At this scale we can see the larger gold panels on both sides
            # above the pink boards, with less gold across the goal opening.
            continue
        ink = (pink[bottom - 12:bottom, 137:830].mean(axis=0) > 0.55).astype(np.uint8)
        ink = cv2.morphologyEx(ink.reshape(1, -1), cv2.MORPH_CLOSE, _goal_board_kernel)[0]
        spans = np.flatnonzero(np.diff(np.r_[0, ink, 0])).reshape(-1, 2) + 137
        left_edge = next((end for start, end in spans if end - start >= 150 and 351 <= end <= 398), None)
        right_edge = next((start for start, end in spans if end - start >= 150 and 558 <= start <= 611), None)
        if left_edge is not None and right_edge is not None and 171 <= right_edge - left_edge <= 247:
            return (left_edge + right_edge) / 2, bottom + 5, right_edge - left_edge
    return None


def locate_forward_ball_hint(frame):
    return _locate_offscreen_ball_pin(frame)


def locate_rear_ball_hint(frame):
    pin = _locate_offscreen_ball_pin(frame[::-1])
    return (pin[0], HEIGHT - 1 - pin[1]) if pin else None


def _red_ball_pin_tip(frame, x, y):
    tip = cv2.cvtColor(frame[y - 34:y - 19, x - 16:x + 17], cv2.COLOR_RGB2HSV)
    h, s, v = np.moveaxis(tip, -1, 0)
    red = ((h < 8) | (h > 165)) & (s >= 170) & (v >= 120)
    widths = red.sum(axis=1)
    narrow, wide = np.median(widths[:5]), np.median(widths[-5:])
    return 3 <= narrow <= 15 and wide >= narrow + 8 and red[-5:, 8:25].mean() >= 0.76


def _locate_offscreen_ball_pin(frame):
    """Recognize the brown ball with a neutral, friendly, or hostile rim above the field."""
    top, left = 27, 150
    hsv = cv2.cvtColor(frame[top:73, left:815], cv2.COLOR_RGB2HSV)
    brown = cv2.inRange(hsv, (7, 116, 85), (32, 255, 193))
    count, _, stats, _ = cv2.connectedComponentsWithStats(brown, connectivity=8)
    markers = []
    for i in range(1, count):
        x, y, width, height, area = stats[i]
        if not (24 <= width <= 34 and 23 <= height <= 34 and area >= width * height * 0.52):
            continue
        center_x = left + x + (width - 1) // 2
        center_y = top + y + (height - 1) // 2
        if not 38 <= center_y <= 55:
            continue
        patch = cv2.cvtColor(frame[center_y - 21:center_y + 22, center_x - 21:center_x + 22], cv2.COLOR_RGB2HSV)
        rim = np.mean(patch[..., 2][_hint_black_ring] <= 75)
        hue, saturation, value = patch[_hint_team_ring].T
        red = ((hue < 8) | (hue > 165)) & (saturation >= 170) & (value >= 120)
        blue = (93 <= hue) & (hue <= 117) & (saturation >= 155) & (value >= 128)
        white = (saturation <= 52) & (value >= 205)
        red_coverage = red.mean()
        if (rim >= 0.24 and max(red_coverage, blue.mean(), white.mean()) >= 0.35
                or red_coverage >= 0.55 and _red_ball_pin_tip(frame, center_x, center_y)):
            markers.append((center_x, center_y))
    return markers[0] if len(markers) == 1 else None


def _point_distance_to_path(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return math.dist(point, start)
    projection = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared
    fraction = max(0.0, min(1.0, projection))
    return math.dist(point, (start[0] + dx * fraction, start[1] + dy * fraction))


def _route_between_wall_corners(start, target, walls, blocked, on_field, margin):
    """Keep the corners of separate walls usable when their combined bounds close a path."""
    corners = {(x, y) for left, top, right, bottom, *_ in walls
               for x in (left - margin, right + margin) for y in (top - margin, bottom + margin)}
    direct = math.dist(start, target)
    nearby = sorted((math.dist(start, point) + math.dist(point, target), point) for point in corners if on_field(point))
    points = {}
    for length, point in nearby:
        if length > direct + 205 or len(points) == 24:
            break
        if not blocked(point, point, walls):
            points.setdefault((round(point[0] / 16), round(point[1] / 16)), point)
    starts = [(math.dist(start, point), point) for point in points.values() if not blocked(start, point, walls)]
    ends = [(math.dist(point, target), point) for point in points.values() if not blocked(point, target, walls)]
    routes = sorted((first + math.dist(a, b) + last, a, b) for first, a in starts for last, b in ends)
    return next((a for _, a, b in routes if not blocked(a, b, walls)), None)


def ball_waypoint(start, target, walls, blocked, frame_shape, margin):
    """Find a clear route around the first cluster of solid tiles in the way."""
    if not blocked(start, target, walls):
        return target
    boxes = [tuple(wall[:4]) for wall in walls]
    first = min(
        (box for box in boxes if blocked(start, target, [box])),
        key=lambda box: math.dist(start, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)),
        default=None,
    )
    if first is None:
        return target
    left, top, right, bottom = first
    boxes.remove(first)
    # Adjacent wall tiles usually form a single obstacle for a whole brawler.
    while True:
        attached = [box for box in boxes if (left - margin <= box[2] and box[0] <= right + margin
                                             and top - margin <= box[3] and box[1] <= bottom + margin)]
        if not attached:
            break
        left = min(left, *(box[0] for box in attached))
        top = min(top, *(box[1] for box in attached))
        right = max(right, *(box[2] for box in attached))
        bottom = max(bottom, *(box[3] for box in attached))
        boxes = [box for box in boxes if box not in attached]

    corners = [(left - margin, top - margin), (right + margin, top - margin),
               (right + margin, bottom + margin), (left - margin, bottom + margin)]
    height, width = frame_shape[:2]

    def on_field(point):
        return width * 0.13 < point[0] < width * 0.87 and height * 0.05 < point[1] < height * 0.94

    routes = []
    for index, corner in enumerate(corners):
        if not on_field(corner) or blocked(start, corner, walls):
            continue
        if not blocked(corner, target, walls):
            routes.append((math.dist(start, corner) + math.dist(corner, target), corner))
        for other in (corners[(index - 1) % 4], corners[(index + 1) % 4]):
            if on_field(other) and not blocked(corner, other, walls) and not blocked(other, target, walls):
                routes.append((math.dist(start, corner) + math.dist(corner, other) + math.dist(other, target), corner))
    if routes:
        return min(routes)[1]
    target_in_wall = blocked(target, target, walls)
    if not target_in_wall:
        alternate = _route_between_wall_corners(start, target, walls, blocked, on_field, margin)
        if alternate is not None:
            return alternate

    def closest_reachable(positions):
        return min((point for point in positions if on_field(point) and not blocked(start, point, walls)),
                   key=lambda point: math.dist(point, target) + 0.22 * math.dist(start, point), default=None)

    nearby = closest_reachable((target[0] + spread * math.cos(angle), target[1] + spread * math.sin(angle))
                               for spread in (20, 34, 49) for angle in (index * math.pi / 4 for index in range(8)))
    if nearby is None and target_in_wall:
        # Wide boards near a goal can leave only a narrow lateral opening.
        nearby = closest_reachable((target[0] + dx, target[1] + dy)
                                   for dx in (-80, -56, 56, 80) for dy in (-48, -24, 0, 24, 48))
    return nearby if nearby is not None else target


@dataclass(frozen=True)
class BallPlan:
    label: str
    target: tuple[float, float]
    holding: bool = False
    kick: bool = False
    defensive: bool = False
    suppress_combat: bool = False
    objective: str = ""
    carrier: tuple[float, float] | None = None
    super_kick: bool = False
    aim_origin: tuple[float, float] | None = None


def goal_kick_targets(goal, span, origin, *, extra=False):
    reach = min(82, span / 2 - 14)
    angles = (-0.25, 0.25, -0.65, 0.65) if extra else (0, -0.5, 0.5, -0.78, 0.78, -1, 1)
    for fraction in angles:
        x = goal[0] + reach * fraction
        # A close cross-goal kick has to cross the mouth instead of skimming the front of the boards.
        shallow = abs(origin[0] - x) >= 110 and origin[1] - goal[1] < 105
        yield x, max(30, goal[1] - 12) if shallow else goal[1]


def goal_shot_value(player, goal, target, opponent_gap, teammate_gap):
    return (min(75, opponent_gap) - abs(target[0] - goal[0]) * 0.14 - math.dist(player, target) * 0.035
            - max(0, 47 - teammate_gap) * 0.65)


def choose_goal_shot(targets, extra_targets, score, wide_shot_clear):
    shots = [(value, target) for target in targets if (value := score(target)) is not None]
    if not shots and wide_shot_clear is not None:
        shots = [(value, target) for target in extra_targets
                 if wide_shot_clear(target) and (value := score(target)) is not None]
    return max(shots, key=lambda shot: shot[0])[1] if shots else None


def safer_position(player, teammates, enemies, clear, walk):
    """Choose a reachable spot with cover, distance and room around teammates."""
    nearby = [enemy for enemy in enemies if math.dist(player, enemy) < 300]
    if not nearby:
        return player
    px, py = player
    candidates = [player]
    for step in (54, 96):
        for degrees in (0, 45, 90, 135, 180, 225, 270, 315):
            angle = math.radians(degrees)
            target = px + step * math.cos(angle), py + step * math.sin(angle)
            if 164 < target[0] < 796 and 43 < target[1] < 417 and walk(player, target):
                candidates.append(target)

    def cost(target):
        enemy_risk = 0.0
        for enemy in nearby:
            distance = math.dist(target, enemy)
            exposure = 1.0 if clear(target, enemy) else 0.16
            enemy_risk += exposure * max(0.0, 226 - distance) + max(0.0, 74 - distance)
        friendly_distance = min((math.dist(target, ally) for ally in teammates), default=136)
        team_spacing = max(0.0, friendly_distance - 112) * 0.20 + max(0.0, 46 - friendly_distance) * 0.45
        forward = max(0.0, py - target[1]) * 0.25
        return enemy_risk + team_spacing + forward + math.dist(player, target) * 0.28

    return min(candidates, key=cost)


class BrawlBallStrategy:
    def __init__(self):
        self._last_ball = None
        self._last_ball_at = 0.0
        self._last_self_candidate = False
        self._last_self_candidate_at = 0.0
        self._last_kick_at = 0.0
        self._carry_detour = None
        self._goal_exit_offset = None
        self.health = None
        self._health_seen_at = 0.0
        self._recovering = False

    def update_health(self, view, player, now):
        health = read_own_health(view, player)
        if health is not None:
            self.health = health
            self._health_seen_at = now
            if health <= 0.57:
                self._recovering = True
            elif health >= 0.79:
                self._recovering = False
        elif now - self._health_seen_at > 2.0:
            self.health = None
            self._recovering = False

    def _goal_exit_target(self, player, mouth, walk):
        center, line = mouth
        previous_offset = self._goal_exit_offset
        minimum_depth = 21 if previous_offset is None else -8
        if player[1] < line + minimum_depth or abs(player[0] - center) > 136:
            return None

        # Align inside the goal before cutting across a board at its edge.
        centered = (center, player[1])
        if previous_offset is None and abs(player[0] - center) >= 29 and walk(player, centered):
            return centered

        # A barrel or tile can close the center just in front of the boards.
        # Keep the chosen opening as the player and camera move through it.
        offsets = sorted((0, -48, 48, -64, 64, -80, 80),
                         key=lambda offset: (abs(offset - (previous_offset or 0)), abs(center + offset - player[0])))
        for depth in (48, 18):
            for offset in offsets:
                target = (center + offset, line - depth)
                if math.dist(player, target) >= 14 and walk(player, target):
                    self._goal_exit_offset = offset
                    return target
        return None

    def decide(self, frame, player, teammates, enemies, path_clear, now, *,
               attacks_over_walls=False, coordinate_shape=None, enemy_motion=(), projectile_clear=None,
               movement_clear=None, can_super_kick=False, recent_shot=False, wide_shot_clear=None):
        height, width = coordinate_shape or frame.shape[:2]
        view = frame if frame.shape[:2] == (HEIGHT, WIDTH) else cv2.resize(
            frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR
        )
        sx, sy = width / WIDTH, height / HEIGHT

        def to_view(point):
            return point[0] / sx, point[1] / sy

        def from_view(point):
            return point[0] * sx, point[1] * sy

        player = to_view(player)
        teammates = [to_view(point) for point in teammates]
        enemies = [to_view(point) for point in enemies]
        self.update_health(view, player, now)

        def clear(start, end):
            return path_clear(from_view(start), from_view(end))

        def walk(start, end):
            check = movement_clear or path_clear
            return check(from_view(start), from_view(end))

        def open_lane(ball_position, y, offset, *, receive=False):
            targets = [(min(745, max(215, ball_position[0] + side * offset)), y) for side in (-1, 1)]
            targets = [target for target in targets
                       if (clear(ball_position, target) if receive else walk(player, target))]
            if not targets:
                return None

            def cost(target):
                crowding = sum(max(0, 68 - math.dist(target, ally)) for ally in teammates)
                exposure = sum(max(0, 88 - math.dist(target, enemy)) for enemy in enemies if clear(enemy, target))
                detour = receive and not walk(player, target)
                return detour, math.dist(player, target) + crowding * 3 + exposure * 1.2

            return min(targets, key=cost)

        threats = [enemy for enemy in enemies if math.dist(player, enemy) <= 218 and clear(player, enemy)]
        support = [ally for ally in teammates if math.dist(player, ally) <= 128]
        close_threat = min((math.dist(player, enemy) for enemy in threats), default=math.inf)
        exposed = len(threats) >= 2 and (
            len(threats) > len(support) + 1 or close_threat < 94 or (self.health is not None and self.health < 0.73)
        )

        def cover_plan():
            target = from_view(safer_position(player, teammates, enemies, clear, walk))
            if self._recovering:
                return BallPlan("Recuando para curar", target, defensive=True, suppress_combat=close_threat > 61,
                                objective="recover")
            return BallPlan("Procurando cobertura contra dois adversários", target, defensive=True, objective="cover")

        def ranged_cover_plan():
            hostile_distances = [math.dist(player, enemy) for enemy in enemies]
            if any(distance < 105 for distance in hostile_distances):
                target = from_view(safer_position(player, teammates, enemies, clear, walk))
                return BallPlan("Mantendo distância para arremessar", target, defensive=True)
            if any(distance <= 204 and not clear(player, enemy)
                   for distance, enemy in zip(hostile_distances, enemies)):
                return BallPlan("Arremessando por cima da parede", from_view(player), defensive=True)
            return None

        ball = locate_ball(view)
        native_possession = shows_own_possession(view)
        carried_ball = None
        hint = None
        rear_hint = locate_rear_ball_hint(view)
        if rear_hint:
            ball = self._last_ball = None
            native_possession = False
        elif native_possession:
            # Glow from the arena or nearby effects can look like the carrier border.
            # When a second brawler overlaps us, corroborate it before allowing kicks.
            near_other = any(math.dist(player, point) < 37 for point in (*teammates, *enemies))
            separated_ball = ball is not None and math.dist(player, ball) > 43
            if separated_ball or ball is None:
                carried_ball = _locate_carried_ball(view, player)
                if carried_ball is not None and separated_ball:
                    ball = None
                elif carried_ball is None and (separated_ball or near_other):
                    native_possession = False
        if recent_shot and ball is not None and not native_possession and math.dist(player, ball) <= 28:
            # The brawler's muzzle flash can briefly resemble a nearby ball.
            ball = None
        elif ball is not None and not native_possession and player[1] > 150 and math.dist(player, ball) <= 25:
            hint = locate_forward_ball_hint(view)
            if hint:
                # A shield or effect next to the brawler can resemble the ball.
                # The game shows the forward marker only when the ball is off screen.
                ball = self._last_ball = None
        ball_is_visible = ball is not None
        if ball_is_visible:
            self._last_ball, self._last_ball_at = ball, now
        elif now - self._last_ball_at <= 0.34:
            ball = self._last_ball
        if (not native_possession and not rear_hint and player[1] >= 173 and close_threat >= 105
                and (ball is None or ball[1] < player[1] - 42)):
            mouth = _own_goal_mouth(view)
            if mouth and (exit_point := self._goal_exit_target(player, mouth, walk)) is not None:
                self._last_self_candidate = False
                return BallPlan("Saindo pela abertura do próprio gol", from_view(exit_point), objective="hint")
        if ball is None and not native_possession:
            self._goal_exit_offset = None
            self._last_self_candidate = False
            self._carry_detour = None
            if self._recovering or exposed:
                return cover_plan()
            if rear_hint and close_threat >= 135:
                target = rear_hint
                vertical = max(1.0, rear_hint[1] - player[1])
                # The marker gives a direction. It can overlap a solid tile at the edge of the view.
                for limit in (110, 72):
                    depth = min(limit, vertical)
                    point = (player[0] + (rear_hint[0] - player[0]) * depth / vertical, player[1] + depth)
                    lane = point if walk(player, point) else open_lane(point, point[1], 52)
                    if lane is not None:
                        target = lane
                        break
                return BallPlan("Voltando à bola fora da tela", from_view(target), objective="hint")
            if player[1] > 150:
                hint = hint or locate_forward_ball_hint(view)
                if hint and close_threat >= 135:
                    return BallPlan("Voltando à jogada", from_view(hint), objective="hint")
            if attacks_over_walls:
                return ranged_cover_plan()
            return None
        ball = ball if ball is not None else player
        player_distance = math.dist(ball, player)
        enemy_distance = min((math.dist(ball, point) for point in enemies), default=math.inf)
        nearest_teammate = min(teammates, key=lambda point: math.dist(ball, point), default=None)
        teammate_distance = math.dist(ball, nearest_teammate) if nearest_teammate is not None else math.inf
        self_candidate = native_possession or (
            ball_is_visible and player_distance <= 25
            and player_distance + 8 < min(enemy_distance, teammate_distance)
            and not _opponent_overlaps_carrier(view, player)
        )
        confirmed_now = (native_possession and ball_is_visible and player_distance <= 36
                         and player_distance + 8 < min(enemy_distance, teammate_distance))
        holding = confirmed_now or (
            self_candidate and self._last_self_candidate and now - self._last_self_candidate_at < 0.6
        )
        if not holding:
            self._goal_exit_offset = None
            self._carry_detour = None
        self._last_self_candidate = self_candidate
        self._last_self_candidate_at = now

        def carrying_distance(point):
            # Entity positions mark the feet. A carried ball sits above and to
            # the side of that point, and can be partly hidden by its owner.
            return math.dist(ball, (point[0], point[1] - 12))

        nearest_rival = min(enemies, key=carrying_distance, default=None)
        enemy_carrying = carrying_distance(nearest_rival) if nearest_rival is not None else math.inf
        rival_to_ball = math.dist(ball, nearest_rival) if nearest_rival is not None else math.inf
        friendly_carrying = min((carrying_distance(point) for point in teammates), default=math.inf)
        opponent_has_ball = ball_is_visible and enemy_carrying <= 34 and enemy_carrying + 5 < friendly_carrying
        teammate_has_ball = ball_is_visible and friendly_carrying <= 34 and friendly_carrying + 5 < enemy_carrying
        opponent_reaching_ball = (
            ball_is_visible and not (opponent_has_ball or teammate_has_ball)
            and 34 < rival_to_ball <= 106 and rival_to_ball + 21 < min(player_distance, teammate_distance)
            and walk(nearest_rival, ball)
        )
        if opponent_reaching_ball:
            movements = [to_view(velocity) for position, velocity in enemy_motion
                         if math.dist(to_view(position), nearest_rival) < 34]
            if len(movements) == 1:
                next_position = tuple(value + speed * 0.27 for value, speed in zip(nearest_rival, movements[0]))
                if math.dist(next_position, ball) > rival_to_ball + 12:
                    opponent_reaching_ball = False
        defenders = [ally for ally in teammates if ally[1] >= ball[1] and math.dist(ally, ball) <= 140
                     and walk(ally, ball)]
        has_cover = bool(defenders)
        last_defender = ball[1] >= 235 and ball[1] >= player[1] - 65 and not has_cover
        closest_defender = (player[1] >= ball[1] - 10
                            and player_distance <= min((math.dist(ally, ball) for ally in defenders), default=math.inf))
        keeper_emergency = ((opponent_has_ball or opponent_reaching_ball and ball[1] > 292) and 242 < ball[0] < 718
                            and (last_defender or (ball[1] > 288 and (not has_cover or closest_defender))))

        if self_candidate and not holding:
            return BallPlan("Confirmando posse", from_view(player if native_possession else ball),
                            holding=True, objective="confirm")
        if holding:
            observations = [(to_view(position), to_view(velocity)) for position, velocity in enemy_motion]
            # A hit effect or bush edge can hide a nearby rival for a frame.
            # Keep that recent position in the carrier's route and shot checks.
            occluded = [point for point, _ in observations if math.dist(player, point) <= 210
                        and all(math.dist(point, enemy) > 40 for enemy in enemies)]
            enemies += occluded
            closest_threat = min((math.dist(player, point) for point in enemies), default=math.inf)
            near_occluded = min((math.dist(player, point) for point in occluded if clear(player, point)),
                                default=math.inf)
            protect_ball = exposed or (self._recovering and min(close_threat, near_occluded) < 166)
            goal_geometry = locate_away_goal(view, include_span=True)
            goal = goal_geometry[:2] if goal_geometry else None
            if goal is None and player[1] >= 173 and close_threat >= 105:
                home = _own_goal_mouth(view) or _blue_goal_frame(view)
                if home and (exit_point := self._goal_exit_target(player, home, walk)) is not None:
                    self._carry_detour = None
                    return BallPlan("Saindo pela abertura do próprio gol com a bola", from_view(exit_point),
                                    holding=True, objective="advance")
            self._goal_exit_offset = None
            toward_goal = goal or (480, 32)
            goal_span = goal_geometry[2] if goal_geometry and len(goal_geometry) > 2 else 156
            goal_front = goal[1] + 16 if goal else 0

            def enters_goal_opening(start, target):
                if goal is None or target[1] >= goal_front:
                    return True
                # A ball coming from the side must clear the front of the boards.
                progress = max(0, start[1] - goal_front) / max(1, start[1] - target[1])
                entry = start[0] + (target[0] - start[0]) * progress
                edge = goal_span / 2 - 8
                return max(abs(entry - goal[0]), abs(target[0] - goal[0])) <= edge

            aim_ball = ball if ball_is_visible else carried_ball
            ball_origin = aim_ball if aim_ball is not None and 5 <= math.dist(player, aim_ball) <= 36 else None
            aim_origin = from_view(ball_origin) if ball_origin else None

            def shot_path(start, target, origin=None):
                return (enters_goal_opening(start, target) and clear(start, target)
                        and (origin is None or projectile_clear is None
                             or (enters_goal_opening(origin, target)
                                 and projectile_clear(from_view(origin), from_view(target)))))

            def rival_clearance(target, start=player):
                return min((_point_distance_to_path(point, start, target) for point in enemies), default=90)

            moving_rivals = []
            for enemy in enemies:
                matches = sorted(((math.dist(enemy, position), velocity) for position, velocity in observations),
                                 key=lambda row: row[0])
                if matches and matches[0][0] <= 30 and (len(matches) == 1 or matches[1][0] - matches[0][0] >= 10):
                    velocity = matches[0][1]
                    if math.hypot(*velocity) >= 25:
                        moving_rivals.append((enemy, velocity))

            def goal_clearance(target, start=player, delay=0.16):
                clearance = rival_clearance(target, start)
                length = math.dist(start, target)
                if length < 1:
                    return clearance
                dx, dy = (target[0] - start[0]) / length, (target[1] - start[1]) / length
                for enemy, velocity in moving_rivals:
                    along = (enemy[0] - start[0]) * dx + (enemy[1] - start[1]) * dy
                    if not 0 <= along <= length + 24:
                        continue
                    arrival = delay + min(0.70, min(along, length) / 238)
                    step = min(arrival, 70 / math.hypot(*velocity))
                    projected = enemy[0] + velocity[0] * step, enemy[1] + velocity[1] * step
                    future = _point_distance_to_path(projected, start, target)
                    if future + 2 < _point_distance_to_path(enemy, start, target) and walk(enemy, projected):
                        clearance = min(clearance, future - min(14, arrival * 19))
                return clearance

            def kick_clear(target):
                return (shot_path(player, target, ball_origin)
                        and min(rival_clearance(target), rival_clearance(target, ball_origin or player)) >= 29)

            def lane_value(target):
                space = min((math.dist(target, enemy) for enemy in enemies), default=190)
                room = min(space, 290 if protect_ball else 180)
                return (player[1] - target[1]) + room * 0.58 + (30 if clear(target, toward_goal) else 0)

            def advance_is_clear(target):
                if not enters_goal_opening(player, target) or not walk(player, target):
                    return False
                return not protect_ball or (
                    closest_threat >= 132
                    and all(math.dist(target, enemy) >= 140 and _point_distance_to_path(enemy, player, target) >= 112
                            for enemy in enemies)
                )

            def safe_detour(target, min_step=24):
                return (abs(target[0] - player[0]) >= min_step and advance_is_clear(target)
                        and all(math.dist(target, enemy) >= 105
                                and _point_distance_to_path(enemy, player, target) >= 72 for enemy in enemies))

            if goal and 0 <= player[1] - goal[1] <= 53 and (self.health or 0) >= 0.70:
                edge = min(67, goal_span / 2 - 18)
                x = min(goal[0] + edge, max(goal[0] - edge, player[0]))
                y = max(32, goal[1] - 15)
                options = ((lane, y) for lane in (x, goal[0], x - 32, x + 32)
                           if abs(lane - goal[0]) <= edge)
                carry = min((target for target in options if math.dist(player, target) <= 90
                             and advance_is_clear(target) and rival_clearance(target) >= 37),
                            key=lambda target: math.dist(player, target), default=None)
                if carry is not None:
                    return BallPlan("Conduzindo para dentro do gol", from_view(carry), holding=True, objective="advance")

            advancing_lane = None
            if not protect_ball or closest_threat >= 132:
                lane = min(690, max(270, player[0] + (toward_goal[0] - player[0]) * 0.22))
                routes = ((min(747, max(213, lane + offset)), max(33, player[1] - advance))
                          for advance in (115, 65) for offset in (0, -68, 68))
                advancing_lane = max((target for target in routes if advance_is_clear(target)),
                                     key=lane_value, default=None)
                if protect_ball and advancing_lane is None:
                    # A short advance across the field can keep possession outside a cluster of defenders.
                    outlets = [(min(747, max(213, player[0] + offset)), max(33, player[1] - 38))
                               for offset in (-144, 144)]
                    advancing_lane = max((target for target in outlets if advance_is_clear(target)),
                                         key=lane_value, default=None)
            protect_ball = protect_ball and advancing_lane is None

            if now - self._last_kick_at >= 0.85:
                maximum_reach = _SUPER_KICK_REACH if can_super_kick else _NORMAL_KICK_REACH
                if goal and 28 < player[1] - goal[1] <= maximum_reach:
                    origin = ball_origin or player
                    targets = tuple(goal_kick_targets(goal, goal_span, origin))
                    extra_targets = tuple(goal_kick_targets(goal, goal_span, origin, extra=True))

                    def teammate_clearance(target):
                        return min((_point_distance_to_path(ally, player, target)
                                    for ally in teammates), default=90)

                    def wide_shot(target):
                        return (wide_shot_clear(from_view(player), from_view(target))
                                and (ball_origin is None or wide_shot_clear(aim_origin, from_view(target))))

                    def shot_score(target, *, long=False):
                        distance = math.dist(player, target)
                        limit = _SUPER_KICK_REACH if long else _NORMAL_KICK_REACH
                        if (distance > limit or long and distance <= _NORMAL_KICK_REACH
                                or math.dist(origin, target) > limit or not shot_path(player, target, ball_origin)):
                            return None
                        delay = 0.235 if long else 0.16
                        opponent = goal_clearance(target, delay=delay)
                        friendly = teammate_clearance(target)
                        if (min(opponent, goal_clearance(target, origin, delay=delay)) < (40 if long else 29)
                                or long and friendly < 38):
                            return None
                        return goal_shot_value(player, goal, target, goal_clearance(target) if long else opponent, friendly)

                    wide = wide_shot if wide_shot_clear is not None else None
                    target = choose_goal_shot(targets, extra_targets, shot_score, wide)
                    if target is not None:
                        distance = math.dist(player, target)
                        if distance > 189 and closest_threat >= 165 and (self.health or 0) >= 0.72:
                            approach = tuple(start + (end - start) * (1 - 158 / distance)
                                             for start, end in zip(player, target))
                            if advance_is_clear(approach) and all(math.dist(approach, rival) >= 144 for rival in enemies):
                                return BallPlan("Aproximando para finalizar", from_view(approach),
                                                holding=True, objective="advance")
                        return BallPlan("Chute ao gol", from_view(target), holding=True, kick=True, objective="goal",
                                        aim_origin=aim_origin)
                    if can_super_kick:
                        target = choose_goal_shot(targets, extra_targets, lambda point: shot_score(point, long=True), wide)
                        if target is not None:
                            return BallPlan("Chute longo ao gol com o Super", from_view(target),
                                            holding=True, kick=True, objective="goal", super_kick=True,
                                            aim_origin=aim_origin)
                    if closest_threat >= 125 and (self.health or 0) >= 0.72:
                        for depth in (52, 68, 86):
                            if player[1] - depth <= goal[1] + 30:
                                break
                            for offset in (0, -32, 32):
                                step = (min(747, max(213, player[0] + offset)), player[1] - depth)
                                if not advance_is_clear(step) or rival_clearance(step) < 74:
                                    continue
                                if any(math.dist(step, target) <= 184 and shot_path(step, target)
                                       and goal_clearance(target, step) >= 32 for target in targets):
                                    return BallPlan("Abrindo ângulo para o chute", from_view(step), holding=True,
                                                    objective="advance")
                passes = []
                safe_advance = (advancing_lane is not None and player[1] - advancing_lane[1] >= 50
                                and (self.health is None or self.health >= 0.45) and closest_threat >= 132)
                for target in teammates:
                    distance = math.dist(player, target)
                    if not 35 <= distance <= 182 or not kick_clear(target):
                        continue
                    advance = player[1] - target[1]
                    receiver_space = min((math.dist(target, point) for point in enemies), default=math.inf)
                    forward = advance >= 48 and receiver_space >= 48
                    if forward and safe_advance:
                        forward = bool(goal and advance >= 105 and receiver_space >= 82
                                       and math.dist(target, goal) <= 165 and clear(target, goal))
                    relief = (
                        closest_threat < 105 and advance >= -35
                        and receiver_space >= max(60, closest_threat + 32)
                    )
                    switch = False
                    if goal and not safe_advance and advance >= -26 and receiver_space >= 82:
                        far_post = (target[0] - goal[0]) * (player[0] - goal[0]) < 0
                        if far_post and abs(target[0] - player[0]) >= 92 and 35 <= target[1] - goal[1] <= 148:
                            shot = (goal[0] + math.copysign(36, target[0] - goal[0]), goal[1])
                            switch = shot_path(target, shot) and goal_clearance(shot, target) >= 36
                    if forward or relief or switch:
                        value = advance + min(receiver_space, 130) * 0.35 - distance * 0.12
                        passes.append((value + 34 * switch, target, switch))
                if passes:
                    _, target, switch = max(passes)
                    label = "Passe para o segundo poste" if switch else "Passe para aliado"
                    return BallPlan(label, from_view(target), holding=True, kick=True, objective="pass",
                                    aim_origin=aim_origin)
                if protect_ball:
                    relief = [(min(756, max(204, player[0] + offset)), max(42, player[1] - 86))
                              for offset in (-142, 142)]
                    safe_lanes = [(min((math.dist(target, enemy) for enemy in enemies), default=190), target)
                                  for target in relief if math.dist(player, target) >= 84 and kick_clear(target)]
                    if safe_lanes and max(safe_lanes)[0] >= 84:
                        return BallPlan("Aliviando pela lateral", from_view(max(safe_lanes)[1]),
                                        holding=True, kick=True, objective="clear", aim_origin=aim_origin)
            if protect_ball:
                self._carry_detour = None
                return BallPlan("Protegendo a posse", from_view(safer_position(player, teammates, enemies, clear, walk)),
                                holding=True, defensive=True)
            if self._carry_detour is not None:
                x, offset_y, until = self._carry_detour
                target = (x, min(416, max(34, player[1] + offset_y)))
                if now < until and safe_detour(target):
                    return BallPlan("Contornando a parede com a bola", from_view(target), holding=True,
                                    objective="advance")
                self._carry_detour = None
            if advancing_lane is not None:
                return BallPlan("Conduzindo por uma faixa aberta", from_view(advancing_lane), holding=True,
                                objective="advance")
            # At a wall's edge, a small forward component can close both lateral routes.
            offsets_y = (0, 18) if goal and player[1] - goal[1] < 55 else (-12, 0, 18)
            for offset_y in offsets_y:
                y = min(416, max(34, player[1] + offset_y))
                sideways = [(min(747, max(213, player[0] + dx)), y) for dx in (-148, 148, -96, 96)]
                nearby_openings = []
                for point in set(sideways):
                    if not 26 <= abs(point[0] - player[0]) < 54 or not safe_detour(point):
                        continue
                    forward = (point[0], point[1] - 65)
                    if (forward[1] >= 34 and enters_goal_opening(point, forward) and walk(point, forward)
                            and rival_clearance(forward, point) >= 72):
                        nearby_openings.append(point)
                usable = nearby_openings or [point for point in sideways if safe_detour(point, min_step=54)]
                if usable:
                    target = max(usable, key=lane_value)
                    self._carry_detour = (target[0], offset_y, now + 1.25)
                    return BallPlan("Contornando a parede com a bola", from_view(target), holding=True,
                                    objective="advance")
            return BallPlan("Mantendo a posse atrás da cobertura", from_view(player), holding=True)

        if (ball_is_visible and not (teammate_has_ball or opponent_has_ball) and (self.health or 0) >= 0.49
                and player_distance <= 138 and enemy_distance >= max(126, player_distance + 48)
                and teammate_distance >= max(32, player_distance - 8) and walk(player, ball)):
            return BallPlan("Recolhendo a bola livre", from_view(ball), objective="collect")
        if (self._recovering or exposed) and not keeper_emergency:
            return cover_plan()
        if attacks_over_walls and opponent_reaching_ball and not keeper_emergency:
            if launch_from_cover := ranged_cover_plan():
                return launch_from_cover
        if opponent_has_ball or opponent_reaching_ball:
            carrier = from_view(nearest_rival)
            if has_cover and not keeper_emergency and player_distance <= 220:
                target = open_lane(ball, min(player[1], ball[1] + 17), 81)
                if target:
                    return BallPlan("Pressionando o portador com cobertura", from_view(target),
                                    objective="support", carrier=carrier)
            if (not has_cover or keeper_emergency) and ball[1] >= player[1] - 65:
                x = ball[0] * 0.78 + WIDTH * 0.11
                y = min(405, ball[1] + 65)
                label = "Fechando a rota antes da posse rival" if opponent_reaching_ball else "Cobrindo o gol"
                return BallPlan(label, from_view((x, y)), defensive=keeper_emergency,
                                objective="defend", carrier=carrier)
        teammate_reaching_ball = (
            ball_is_visible and not opponent_has_ball and teammate_distance <= 122
            and teammate_distance + 28 < player_distance and teammate_distance + 12 < enemy_distance
            and walk(nearest_teammate, ball)
        )
        if (teammate_has_ball or teammate_reaching_ball) and player_distance <= 245:
            if min((math.dist(player, point) for point in enemies), default=math.inf) >= 85:
                goal = locate_away_goal(view, include_span=True) if teammate_has_ball else None
                if goal and 36 <= ball[1] - goal[1] <= 155:
                    side = 1 if ball[0] <= goal[0] else -1
                    span = goal[2] if len(goal) == 3 else 156
                    receiver = (goal[0] + side * (span / 2 - 18), max(goal[1] + 46, ball[1] - 12))
                    shot = (goal[0] + side * 36, goal[1])
                    if (68 <= math.dist(ball, receiver) <= 194 and walk(player, receiver)
                            and clear(ball, receiver) and clear(receiver, shot)
                            and all(math.dist(receiver, enemy) >= 70
                                    and _point_distance_to_path(enemy, ball, receiver) >= 35
                                    and _point_distance_to_path(enemy, receiver, shot) >= 33 for enemy in enemies)):
                        return BallPlan("Abrindo no segundo poste para receber", from_view(receiver),
                                        objective="support")
                for depth in (62, 31):
                    target = open_lane(ball, max(34, ball[1] - depth), 78, receive=True)
                    if target and (teammate_has_ball or all(math.dist(target, enemy) >= 64 for enemy in enemies)):
                        return BallPlan("Abrindo linha de passe", from_view(target), objective="support")
        clear_long_race = (ball_is_visible and 228 < player_distance <= 278 and (self.health or 0) >= 0.65
                           and not (teammate_has_ball or opponent_has_ball) and enemy_distance >= player_distance - 12
                           and walk(player, ball))
        in_race = player_distance <= 228 or clear_long_race
        teammate_race = teammate_distance
        if (in_race and teammate_distance + 28 < player_distance and ball_is_visible
                and not (teammate_has_ball or opponent_has_ball) and walk(player, ball)):
            paths = []
            for ally in teammates:
                distance = math.dist(ally, ball)
                if not walk(ally, ball):
                    distance += 60
                if clear_long_race and distance >= 130 and any(
                    math.dist(ally, enemy) <= 70 and clear(ally, enemy) for enemy in enemies
                ):
                    distance += 32
                paths.append(distance)
            teammate_race = min(paths)
        if (not teammate_has_ball and in_race
                and player_distance <= min(teammate_race + 28, enemy_distance + 32)):
            ball_threats = sum(
                math.dist(ball, enemy) <= 134 and (math.dist(ball, enemy) <= 76 or clear(ball, enemy))
                for enemy in enemies
            )
            ball_support = sum(math.dist(ball, ally) <= 114 for ally in teammates)
            if ball_threats > max(1, ball_support + 1):
                return BallPlan("Guardando a faixa contra a pressão",
                                from_view(safer_position(player, teammates, enemies, clear, walk)), defensive=True)
            return BallPlan("Buscando a bola", from_view(ball), objective="collect")
        if attacks_over_walls and not keeper_emergency:
            return ranged_cover_plan()
        return None

    def record_kick(self, now):
        self._last_kick_at = now
        self._last_ball = None
        self._last_self_candidate = False
        self._carry_detour = None
