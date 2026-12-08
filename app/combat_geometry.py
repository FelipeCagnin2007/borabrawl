"""One camera-aligned obstacle scan and one persistent route for USB combat."""

from dataclasses import dataclass
import math

from brawl_ball import ball_waypoint


SHARED_GEOMETRY = "shared_geometry"
MAX_WALL_AGE = .56
_DIRECTIONS = tuple((math.cos(i * math.tau / 12), math.sin(i * math.tau / 12)) for i in range(12))


def shift(point, offset):
    return point[0] + offset[0], point[1] + offset[1]


def _subtract(point, offset):
    return point[0] - offset[0], point[1] - offset[1]


def _translate(box, offset):
    return (*shift(box[:2], offset), *shift(box[2:4], offset))


@dataclass(frozen=True)
class MapScan:
    number: int
    stamp: float
    epoch: tuple
    objects: dict


class LatestWallScan:
    """Keep at most one inference in flight, including across resets."""

    def __init__(self):
        self.pending = None
        self.scan = None
        self.next_at = 0.0
        self.carry = {}
        self.failed = 0

    def invalidate(self):
        self.scan = None
        self.carry.clear()
        self.next_at = 0.0

    def update(self, frame, offset, epoch, *, executor, detect, interval):
        now = frame.timestamp
        if self.scan is not None and self.scan.epoch != epoch:
            self.invalidate()
        if self.pending is not None and self.pending[0].done():
            job, number, stamp, frame_epoch, old_offset = self.pending
            self.pending = None
            try:
                objects = job.result()
            except Exception:
                self.failed += 1
            else:
                if objects and frame_epoch == epoch and 0 <= now - stamp <= MAX_WALL_AGE:
                    old = self.scan
                    dx, dy = old_offset
                    objects = {kind: tuple(_translate(box, (-dx, -dy)) for box in boxes)
                               for kind, boxes in objects.items()}
                    # A single detector miss should not open a route through a solid obstacle.
                    self.carry = {kind: tuple(box for box in boxes if not any(
                        max(abs(a - b) for a, b in zip(box, other)) <= 11 for other in objects.get(kind, ())))
                        for kind, boxes in (old.objects.items() if old else ())}
                    self.scan = MapScan(number, stamp, epoch, objects)
        if self.pending is None and now >= self.next_at:
            self.next_at = now + interval
            self.pending = executor.submit(detect, frame.game), frame.number, now, epoch, offset
        return self.project(offset, epoch, now)

    def project(self, offset, epoch, now):
        scan = self.scan
        if scan is None or scan.epoch != epoch or not 0 <= now - scan.stamp <= MAX_WALL_AGE:
            return {}, None
        objects = {kind: tuple(_translate(box, offset) for box in (*scan.objects.get(kind, ()), *self.carry.get(kind, ())))
                   for kind in scan.objects.keys() | self.carry.keys()}
        return objects, (scan.number, scan.stamp)


class WallRoute:
    def __init__(self):
        self.reset()

    def reset(self):
        self.waypoint = None
        self.avoid = None

    def choose(self, origin, goal, offset, tile, now, *, walls, blocked, walk, shape, motion, risk):
        if goal is None or math.dist(origin, goal) < tile * .36:
            self.waypoint = None
            return None
        position, target = _subtract(origin, offset), _subtract(goal, offset)
        height, width = shape[:2]
        if motion.stalled and motion.heading is not None:
            self.avoid = position, motion.heading, now + 2.0
            self.waypoint = None
            motion.clear()

        def valid(point):
            size = math.dist(origin, point)
            if (size < tile * .36 or not (.06 * width < point[0] < .94 * width
                    and .07 * height < point[1] < .94 * height) or not walk(origin, point)):
                return False
            if self.avoid is not None:
                near, heading, until = self.avoid
                if now < until and math.dist(position, near) <= tile * 1.3:
                    if sum((end - start) / size * axis for start, end, axis in zip(origin, point, heading)) > .80:
                        return False
            return True

        if self.waypoint is not None:
            intended, location = self.waypoint
            point = shift(location, offset)
            if math.dist(intended, target) < 2 * tile and valid(point):
                return point
            self.waypoint = None
        to_goal = math.dist(origin, goal)
        stride = min(1, tile * 1.65 / to_goal)
        direct = tuple(start + (end - start) * stride for start, end in zip(origin, goal))
        if valid(direct):
            return goal
        corner = ball_waypoint(origin, goal, walls, blocked, shape, max(12, round(tile * .69)))
        options = [corner] if corner is not None and valid(corner) else []
        for dx, dy in _DIRECTIONS:
            point = origin[0] + dx * tile * 1.25, origin[1] + dy * tile * 1.25
            if valid(point):
                options.append(point)
        if not options:
            return None

        def score(point):
            remaining = math.dist(point, goal)
            if not walk(point, goal):
                remaining += tile
            return remaining + .25 * math.dist(origin, point) + tile * risk(point)

        point = min(options, key=score)
        self.waypoint = target, _subtract(point, offset)
        return point
