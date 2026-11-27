"""Apply adaptive Fute-Brawl choices at the USB frame boundary."""

from collections import Counter
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from statistics import median
import time

import cv2

from brawl_ball import HEIGHT, WIDTH, has_brawl_ball_scoreboard
from brawl_ball_catalog import load_catalog
from brawl_ball_combat import HEAL_WITH_ATTACK, _at_distance, _danger, _effective_hp, decide
from brawl_ball_vision import CombatVision, has_respawn_countdown
from brawler_tactics import tactics_for
from circuit_hazards import AreaExit, AreaExposure, AreaVision
from circuit_rules import GEMS, TEAM_MODES
from gameplay_review import BALL, TRIO
from phone_goals import GoalObserver
from phone_powers import PhonePowers, gadget_use, preload_powers
from phone_super import READY, UNKNOWN, SuperCharge, read_super_button, read_super_charges
from showdown_trio import decide_trio, visible_cubes
from state_finder import PHONE_CONNECTION_STATES


MODES = ("legacy", "shadow", "active")
DEFAULT_MODE = "shadow"


class BallControl:
    def __init__(self):
        self.vision = CombatVision(load_catalog())
        self.mode = DEFAULT_MODE
        self.in_match = False
        self.frame_seen = 0
        self.geometry = None
        self.profile_name = None
        self.charge_at = None
        self.held_kind = None
        self.shot_at = float("-inf")
        self.shot_interval = 0.0
        self.spent = 0
        self.super_at = float("-inf")
        self.latest = None
        self.reason = ""
        self.round_score = None
        self.last_live_score = None
        self.started = None
        self.last_death = float("-inf")
        self.deaths = 0
        self.death_pending = False
        self.death_counted = False
        self.retreat_target = None
        self.retreat_until = 0
        self.game_mode = BALL
        self.policy = None
        self.super_charge = SuperCharge()
        self.last_phone_frame = None
        self.counts = Counter()
        self.examples = {}
        self.progress = None
        self.route = None
        self.heading = None
        self.last_objective = ""
        self.last_ball = None
        self.last_possession_at = float("-inf")
        self.goal_shot = None
        self.scene_geometry = {}
        self.last_team_action = float("-inf")
        self.goals = GoalObserver()
        self.input_ages = []
        self.powers = PhonePowers()
        self.power_intent = None
        self.circuit_tuning = None
        self.circuit_vision = None
        self.circuit_episode = None
        self.areas = AreaVision()
        self.area_exit = AreaExit()
        self.area_exposure = AreaExposure()
        self.hazard_step = False

    def configure_match(self, mode, policy, brawler, *, tuning=None):
        if self.vision.catalog.get(brawler) is None:
            raise RuntimeError(f"Não há um perfil de combate para {brawler} no catálogo da sessão.")
        self.game_mode, self.policy = mode, policy
        self.circuit_tuning = tuning
        self.circuit_vision = None
        self.circuit_episode = None
        if tuning is not None:
            from circuit_episodes import EpisodeRecorder

            self.circuit_episode = EpisodeRecorder()
        if tuning is not None and mode in TEAM_MODES - {BALL}:
            from circuit_vision import CircuitVision

            self.circuit_vision = CircuitVision()

    def can_plan_super_kick(self, play, frame):
        return (self.mode == "active" and self.in_match and frame is not None
                and self.super_charge.may_cast(frame.timestamp, play.super_cooldown)
                and read_super_button(frame.raw) == READY)

    def finish_match(self, play):
        self.in_match = False
        self.started = self.last_phone_frame = None
        self.reset_round(play, keep_roster=False)

    def _example(self, event, phone_frame, *, target=None, reason=None):
        if self.policy is None or phone_frame is None or self.started is None or event in self.examples:
            return
        if (event != "hypercharge_ready" and not event.startswith("goal-shot")
                and sum(not label.startswith("goal-shot") for label in self.examples) >= 12):
            return
        self.examples[event] = (phone_frame.raw, {
            "seconds": round(max(0, phone_frame.timestamp - self.started), 2),
            "super": self.super_charge.state,
            "reason": reason or self.reason,
            "target": target,
            "observation": asdict(self.latest) if self.latest else None,
            "ball": asdict(self.last_ball) if self.last_ball else None,
            "geometry": self.scene_geometry,
        })

    def reset_round(self, play, *, keep_roster):
        if self.mode == "active" and self.charge_at is not None:
            play.window_controller.release_combat_aim(cancel=True)
        self.vision.reset(keep_roster=keep_roster)
        self.charge_at = None
        self.held_kind = None
        self.shot_at = self.super_at = float("-inf")
        self.shot_interval = 0.0
        self.spent = 0
        self.latest = None
        self.reason = ""
        self.retreat_target = None
        self.retreat_until = 0
        self.progress = None
        self.route = self.heading = None
        self.last_possession_at = float("-inf")
        self.goal_shot = None
        self.super_charge.interrupt()
        self.areas.reset()
        self.area_exit.reset()
        self.hazard_step = False

    def update_state(self, play, phone_frame, state, brawler, config):
        if phone_frame is None or self.frame_seen == phone_frame.number:
            return False
        self.frame_seen = phone_frame.number
        view = cv2.resize(phone_frame.raw, (WIDTH, HEIGHT))
        scoreboard = has_brawl_ball_scoreboard(view)
        on_pitch = state == "match" and (scoreboard if self.game_mode == BALL else self.circuit_vision is not None or not scoreboard)
        now = phone_frame.timestamp
        changed = self.profile_name != brawler or self.geometry != phone_frame.geometry
        if changed:
            self.profile_name, self.geometry = brawler, phone_frame.geometry
            self.reset_round(play, keep_roster=False)
        if on_pitch and not self.in_match:
            if self.policy:
                use_reference = self.game_mode == TRIO and self.policy == "reference"
                self.mode = "shadow" if use_reference else "active"
            else:
                self.vision.catalog = load_catalog()
                requested = config().get("brawl_ball_combat_mode", DEFAULT_MODE)
                self.mode = requested if requested in MODES else DEFAULT_MODE
            self.in_match = True
            self.started, self.deaths, self.last_death = now, 0, float("-inf")
            self.death_pending = False
            self.death_counted = False
            self.round_score = self.last_live_score = None
            self.reason = ""
            self.super_charge = SuperCharge()
            self.counts.clear()
            self.area_exposure = AreaExposure()
            self.examples.clear()
            self.input_ages.clear()
            self.last_objective = ""
            self.last_ball = None
            self.last_team_action = float("-inf")
            self.goals = GoalObserver(getattr(play.window_controller, "lobby_player", "") or "")
            self.powers = PhonePowers(preload_powers(self.vision.catalog.get(brawler))) if self.policy else PhonePowers()
        elif not on_pitch and state not in ("match", None) and state not in PHONE_CONNECTION_STATES:
            if self.in_match:
                self.in_match = False
                self.reset_round(play, keep_roster=False)
            if self.mode != "legacy":
                self.vision.observe_intro(phone_frame.raw, now)
        if self.game_mode == BALL and self.policy and self.started is not None:
            self.goals.observe(phone_frame, view, scoreboard)
        return on_pitch

    def no_player(self, play, phone_frame):
        """Cancel held gestures on death and count a visible respawn banner once."""
        if self.mode == "active":
            if self.charge_at is not None:
                play.window_controller.release_combat_aim(cancel=True)
                self.charge_at = None
                self.held_kind = None
            play.window_controller.release_movement()
        visible = has_respawn_countdown(cv2.resize(phone_frame.raw, (WIDTH, HEIGHT)))
        now = phone_frame.timestamp
        if visible and self.death_pending and not self.death_counted and now - self.last_death >= 3.0:
            self.deaths += 1
            self.area_exposure.death(now)
            self.last_death = now
            self.death_counted = True
            self._example("respawn", phone_frame)
            self.reset_round(play, keep_roster=True)
        self.death_pending = visible

    def evaluate(self, play, data, ball, phone_frame):
        if self.mode == "legacy" or phone_frame is None or not self.in_match:
            return None
        position = play.get_player_pos(data["player"][0])
        enemies = tuple(play.get_player_pos(box) for box in data["enemy"])
        allies = tuple(play.get_player_pos(box) for box in data["teammate"])
        own_profile = self.vision.catalog.get(play.current_brawler)
        power = play.window_controller.brawler_power_level
        now = phone_frame.timestamp
        self.last_phone_frame = phone_frame
        self.power_intent = None
        for consumed in self.powers.observe(phone_frame, power):
            self._example(f"{consumed}_consumed", phone_frame)
            play._log_combat_action(f"{consumed} confirmado pelo HUD")
        observed_super = read_super_button(phone_frame.raw)
        stocks = (read_super_charges(phone_frame.raw, own_profile.super_charges)
                  if observed_super == READY and own_profile is not None else None)
        previous_charges = self.super_charge.counts["charges"]
        confirmed = self.super_charge.observe(observed_super, now, stocks=stocks)
        play.is_super_ready = self.super_charge.may_cast(now, play.super_cooldown)
        if confirmed is not None and confirmed.action == "super_kick" and play.brawl_ball is not None:
            play.brawl_ball.record_kick(now)
            self.counts["super_kicks"] += 1
        own_super = READY if play.is_super_ready else UNKNOWN if observed_super == UNKNOWN else "unready"
        view = self.vision.observe(phone_frame, position, enemies, allies, own_profile, power, own_super,
                                   trio=self.game_mode == TRIO)
        if view is None:
            return None
        tuning = self.circuit_tuning
        if self.circuit_vision is not None:
            view = replace(view, score=None, seconds=None)
        if self.powers.hyper_since is not None and now - self.powers.hyper_since <= 4.2:
            profiles = []
            for profile in view.own.profiles:
                boost = profile.hypercharge
                if boost is not None:
                    attack = replace(profile.attack, damage=profile.attack.damage * (1 + boost.damage / 100))
                    profile = replace(profile, attack=attack, super=boost.super or profile.super)
                profiles.append(profile)
            view = replace(view, own=replace(view.own, profiles=tuple(profiles)))
        if view.score is not None:
            if self.round_score is not None and view.score != self.round_score:
                self.reset_round(play, keep_roster=True)
                self.round_score = self.last_live_score = view.score
                return None
            self.round_score = self.last_live_score = view.score
        if view.own.fraction is not None:
            self.death_pending = self.death_counted = False
        if view.own.ammo is not None and self.vision.ammo_seen <= self.shot_at:
            low, high = view.own.ammo
            view = replace(view, own=replace(view.own, ammo=(max(0, low - self.spent), max(0, high - self.spent))))
        walls = data.get("ball_walls", data.get("wall", ()))
        sight = data.setdefault("projectile_walls", data.get("line_of_sight_wall", walls))
        fog = play._build_trusted_fog_mask(play.frame, position, 270) if self.game_mode == TRIO else None
        if fog is not None:
            data["fog_mask"] = fog

        def clear(origin, target):
            return not self._projectile_blocked(play, origin, target, sight)

        def path_clear(origin, target):
            if play.walls_block_swept_circle(origin, target, 13, walls):
                return False
            if fog:
                mask, (x0, y0) = fog
                x, y = int(target[0] - x0), int(target[1] - y0)
                if 0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and mask[y, x]:
                    return False
            return True

        tile = play.window_controller.width * 32.0 / 960
        since_charge = now - self.charge_at if self.charge_at is not None else 0
        can_probe = now - self.shot_at >= max(0.60, self.shot_interval)
        frame_age = time.time() - now
        # Most aimed casts need 65 ms of drag and 15 ms to settle the direction.
        input_delay = min(0.26, max(0.10, frame_age + 0.08)) if 0 <= frame_age <= 0.35 else 0.10
        if tuning is not None:
            input_delay = min(0.29, max(0.07, input_delay + tuning.lead_ms / 1000))
        retreat_percent = tuning.retreat_percent if tuning is not None else None
        escape, cubes, objective = None, (), None
        relative_move = bool(ball and (ball.holding or ball.objective in {"hint", "support"}))
        if self.game_mode == TRIO:
            escape_angle = play.detect_fog_direction_escape(play.frame, position)
            if escape_angle is None:
                escape_angle = play.detect_fog_threat(play.frame, position)
            if escape_angle is not None:
                dx, dy = play.vector_from_angle(escape_angle, tile * 5)
                escape = (position[0] + dx, position[1] + dy)
            tactics = tactics_for(own_profile, TRIO)
            cubes = visible_cubes(play.frame, partial_boxes=tactics.partial_cube_boxes,
                                  light_drops=tactics.light_cube_drops)
            if tactics.partial_cube_boxes and cubes["boxes"]:
                enemies = tuple(enemy for enemy in view.enemies if enemy.profiles or enemy.super in {"ready", "aiming"}
                                or all(math.dist(enemy.position, box) > tile * 0.65 for box in cubes["boxes"]))
                view = replace(view, enemies=enemies)
            action = decide_trio(view, tile, clear, path_clear, cubes=cubes, escape=escape,
                                 time_holding=since_charge, can_probe=can_probe, input_delay=input_delay,
                                 retreat_percent=retreat_percent)
            if escape is None and action.action == "hold" and not allies and not enemies:
                marker = play.find_teammate_alive_marker(play.frame)
                if marker:
                    distance = max(1.0, math.dist(position, marker))
                    step = min(1.0, tile * 2.5 / distance)
                    target = tuple(value + (hint - value) * step for value, hint in zip(position, marker))
                    if path_clear(position, target):
                        action = replace(action, move=target, reason="Reagrupando com um aliado fora da tela")
                        relative_move = True
            self._observe_team_action(view, tile, clear, now)
        elif self.circuit_vision is not None:
            from circuit_objectives import team_decision

            objective = self.circuit_vision.observe(self.game_mode, phone_frame, position, allies, enemies)
            action = team_decision(self.game_mode, view, objective, tile, clear, path_clear,
                                   time_holding=since_charge, can_probe=can_probe, input_delay=input_delay, tuning=tuning)
            self._observe_team_action(view, tile, clear, now)
        else:
            action = decide(view, ball, tile, clear, path_clear, time_holding=since_charge,
                            can_probe=can_probe, candidate=self.policy != "reference", input_delay=input_delay,
                            retreat_percent=retreat_percent)
        gathering_gem = self.game_mode == GEMS and objective is not None and action.move in objective.pickups
        if not gathering_gem and own_profile and not own_profile.attack.pierces and own_profile.attack.aim != "lob":
            flank = self._open_fire_lane(action, view, ball, tile, own_profile.attack.reach, clear, path_clear)
            if flank is not action:
                action = flank
                relative_move = True
        if action.retreat and action.move:
            previous = self.retreat_target
            if previous and now <= self.retreat_until and math.dist(position, previous) > 22 and path_clear(position, previous):
                action = replace(action, move=previous)
            else:
                self.retreat_target, self.retreat_until = action.move, now + 0.42
        else:
            self.retreat_target = None
        self.latest = view
        self.reason = action.reason
        self.last_ball = ball
        self.last_objective = ball.objective if ball else ""
        self.scene_geometry = {"tile": tile, "walls": walls, "sight": sight, "escape": escape, "cubes": cubes,
                               "time_holding": since_charge, "can_probe": can_probe, "input_delay": input_delay}
        if tuning is not None:
            self.scene_geometry["tuning"] = asdict(tuning)
        if objective is not None:
            self.scene_geometry["objective"] = asdict(objective)
        if self.goal_shot:
            sent_at, target, label = self.goal_shot
            elapsed = now - sent_at
            if 0.25 <= elapsed <= 0.60:
                self._example(f"{label}-release", phone_frame, target=target)
            elif elapsed > 0.60:
                if elapsed <= 1.25:
                    self._example(f"{label}-flight", phone_frame, target=target)
                self.goal_shot = None
        if ball and ball.holding and ball.objective != "confirm":
            if now - self.last_possession_at >= 0.75:
                self.counts["possessions"] += 1
                self._example("possession", phone_frame, target=ball.target)
            self.last_possession_at = now
        if confirmed is not None:
            self._example("super_consumed", phone_frame, target=confirmed.target, reason=confirmed.reason)
            play._log_combat_action("super confirmado")
        if self.super_charge.counts["charges"] > previous_charges:
            self._example("super_ready", phone_frame, target=action.target, reason=action.reason)
        if action.action not in {"super", "super_kick"} and self.super_charge.held is None:
            self.super_charge.hold(action.reason)
            if self.super_charge.held:
                self._example("super_held", phone_frame, reason=action.reason)
        if self.policy != "reference":
            action = self._check_progress(action, position, now, tile, path_clear,
                                          relative_move=relative_move or action.relative_move)
        self.hazard_step = False
        if tuning is not None:
            # Fighter and movement coordinates use the normalized Android
            # frame, which can have a different height from the raw capture.
            areas = self.areas.observe(phone_frame.game, view, tile, now, offset=self.vision.field_offset)
            touching = any(math.dist(position, zone.center) < zone.radius for zone in areas)
            self.area_exposure.observe(now, touching, view.own.fraction)
            if areas:
                height, width = phone_frame.game.shape[:2]

                def walk(origin, target):
                    return (.06 * width < target[0] < .94 * width and .13 * height < target[1] < .86 * height
                            and path_clear(origin, target))

                action, self.hazard_step = self.area_exit.choose(action, position, areas, tile, walk, now,
                                                                tuning.hazard_margin,
                                                                can_fight=(view.own.fraction or 0) >= .45)
                self.scene_geometry["hazards"] = [asdict(zone) for zone in areas]
                if self.hazard_step:
                    self._example("area-escape", phone_frame, target=action.move, reason=action.reason)
            else:
                self.area_exit.reset()
        self.reason = action.reason
        hypercharge = self.powers.ready("hypercharge")
        if hypercharge:
            self._example("hypercharge_ready", phone_frame)
        if self.charge_at is None and not self.hazard_step and not (ball and ball.holding):
            gadget = self.powers.ready("gadget")
            if action.action == "super" and not (ball and ball.defensive):
                self.power_intent = hypercharge
            elif gadget and gadget_use(gadget.name, view, action, tile, clear, path_clear):
                self.power_intent = gadget
        return action

    def _open_fire_lane(self, action, view, ball, tile, reach, clear, path_clear):
        if (action.action != "hold" or action.retreat or (view.own.fraction or 0) < 0.62
                or view.own.ammo == (0, 0) or ball and (ball.holding or ball.defensive or ball.objective == "collect")):
            return action
        origin = view.own.position
        opponent = min(view.enemies, key=lambda fighter: math.dist(origin, fighter.position), default=None)
        if opponent is None or opponent.shield or opponent.super in {"ready", "aiming"}:
            return action
        destination = opponent.position
        distance = math.dist(origin, destination)
        if not tile * 0.90 <= distance <= tile * (reach + 0.85) or clear(origin, destination):
            return action
        dx, dy = (destination[0] - origin[0]) / distance, (destination[1] - origin[1]) / distance
        openings = []
        for side in (-1.65, 1.65):
            point = (origin[0] + tile * (dx * 0.20 - dy * side), origin[1] + tile * (dy * 0.20 + dx * side))
            if not (168 <= point[0] <= 792 and 45 <= point[1] <= 500 and path_clear(origin, point)
                    and clear(point, destination)):
                continue
            danger, charged = _danger(point, view.own, view.enemies, tile, clear)
            if not charged and danger < _effective_hp(view.own) * 0.27:
                openings.append((danger, point))
        if openings:
            self.counts["wall_flanks"] += 1
            return replace(action, reason="Contornando a parede para abrir linha de tiro", move=min(openings)[1])
        return action

    @staticmethod
    def _projectile_blocked(play, origin, target, walls):
        distance = math.dist(origin, target)
        if distance < 2 or not walls:
            return False
        shift = min(7, distance * 0.18) / distance
        start = tuple(value + (end - value) * shift for value, end in zip(origin, target))
        return (play.walls_block_line_of_sight(start, target, walls)
                or play.walls_block_swept_circle(start, target, 7, walls))

    def _observe_team_action(self, view, tile, clear, now):
        attack_reach = min((profile.attack.reach for profile in view.own.profiles), default=0) * tile
        if now - self.last_team_action < 1.5 or attack_reach <= 0 or view.own.ammo == (0, 0):
            return
        allies = [ally for ally in view.allies if tile <= math.dist(ally.position, view.own.position) <= tile * 5.5]
        for enemy in view.enemies:
            if (math.dist(enemy.position, view.own.position) <= attack_reach and clear(view.own.position, enemy.position)
                    and any(math.dist(ally.position, enemy.position) <= tile * 6 for ally in allies)):
                self.counts["team_actions"] += 1
                self.last_team_action = now
                return

    def _check_progress(self, action, position, now, tile, path_clear, *, relative_move=False):
        target = action.move
        if action.retreat or target is None or (self.last_ball and self.last_ball.defensive):
            self.progress = None
            self.route = self.heading = None
            return action
        distance = math.dist(position, target)
        if distance < tile * 0.7:
            self.progress = self.route = self.heading = None
            return action
        goal = action.reason
        if self.circuit_tuning is not None and action.action == "hold" and self.game_mode != GEMS:
            goal = (self.game_mode, self.last_ball.objective if self.last_ball else "navigation")
        dx, dy = (target[0] - position[0]) / distance, (target[1] - position[1]) / distance
        if self.route:
            reason, rx, ry, until = self.route
            point = position[0] + tile * rx, position[1] + tile * ry
            if reason == goal and now < until and path_clear(position, point):
                return replace(action, move=point)
            self.route = None
        previous = self.heading
        reversals = 0
        if previous and previous[0] == goal and now - previous[3] < 0.5:
            reversals = previous[4] + 1 if dx * previous[1] + dy * previous[2] < -0.35 else max(0, previous[4] - 0.1)
        self.heading = (goal, dx, dy, now, reversals)
        old = self.progress
        if old is None or old[0] != goal or distance < old[1] - tile * 0.40:
            self.progress = (goal, distance, now)
        # A target tied to the camera or a moving teammate can stay at the same distance.
        stalled = not relative_move and now - self.progress[2] >= 1.55
        if reversals >= 2 or stalled:
            self.progress = (goal, distance, now)
            openings = []
            for side in (1, -1):
                rx, ry = dx - 1.45 * dy * side, dy + 1.45 * dx * side
                point = position[0] + tile * rx, position[1] + tile * ry
                if 165 < point[0] < 795 and 49 < point[1] < 508 and path_clear(position, point):
                    openings.append((point, rx, ry))
            if openings:
                def exposure(option):
                    point = option[0]
                    enemies = self.latest.enemies if self.latest is not None else ()
                    return sum(1 / max(tile, math.dist(point, enemy.position)) for enemy in enemies)

                point, rx, ry = min(openings, key=exposure)
                hold = self.circuit_tuning.route_ms / 1000 if self.circuit_tuning is not None else 0.72
                self.route = goal, rx, ry, now + hold
                self.heading = None
                self.counts["route_changes"] += 1
                self._example("route_change", self.last_phone_frame, target=point)
                return replace(action, move=point)
        return action

    def _quick_shot_target(self, action, tile, walls, play):
        ability = action.ability
        if (action.action != "attack" or action.target is None or action.target_is_box or ability is None
                or ability.aim != "line" or ability.variable or ability.variable_distance
                or ability.windup > 0.15 or action.reason == HEAL_WITH_ATTACK):
            return None
        origin = self.latest.own.position
        closest = min(self.latest.enemies, key=lambda enemy: math.dist(origin, enemy.position), default=None)
        if closest is None or closest.shield:
            return None
        point = closest.position
        distance = math.dist(origin, point)
        spread_shot = ability.spread >= 22 and ability.impacts > 1
        tap_range = min(ability.reach - 0.18, 3.0 if spread_shot else 2.45) * tile
        if distance > tap_range or self._projectile_blocked(play, origin, point, walls):
            return None
        aim_offset = math.dist(point, action.target)
        if aim_offset > tile * 0.95 or any(
                enemy is not closest and (math.dist(origin, enemy.position) <= distance + tile * 0.35
                                          or math.dist(action.target, enemy.position) < aim_offset)
                for enemy in self.latest.enemies):
            return None
        cubes = self.scene_geometry.get("cubes")
        if isinstance(cubes, dict) and any(math.dist(origin, box) < distance + tile * 0.45 for box in cubes.get("boxes", ())):
            return None
        dx, dy = point[0] - origin[0], point[1] - origin[1]
        tx, ty = action.target[0] - origin[0], action.target[1] - origin[1]
        lateral = abs(dx * ty - dy * tx) / max(distance, tile * 0.35)
        margin = self.circuit_tuning.quick_margin / 100 if self.circuit_tuning is not None else 0
        return point if lateral <= tile * ((0.62 if spread_shot else 0.39) + margin) else None

    def perform(self, play, action, data, now):
        """Apply the movement and cast for the active USB combat decision."""
        controller = play.window_controller
        executed = None
        origin = self.latest.own.position
        movement = None
        if action.move is None or math.dist(origin, action.move) < 12:
            controller.stop_joystick()
        else:
            movement = play.adaptive_ball_movement(origin, action.move, data)
            if movement is not None:
                play.do_movement(movement)
                if self.hazard_step:
                    self.area_exposure.moved(time.time())
        target = action.target or origin
        distance = math.dist(origin, target)
        aim_origin = action.aim_origin or origin
        angle = play.angle_from_direction(target[0] - aim_origin[0], target[1] - aim_origin[1])
        ability = action.ability
        kind = action.action
        aimed_distance = ability is not None and (ability.aim in {"lob", "jump"} or ability.variable_distance)
        tile = controller.width * 32.0 / 960
        strength = min(1.0, distance / max(1.0, ability.reach * tile)) if aimed_distance else 1.0
        needs_clear = kind in {"kick", "super_kick"} or (
            ability is not None and not ability.pierces and ability.aim not in {"lob", "jump", "self"}
        )
        clear_target = _at_distance(origin, target, max(0, distance - tile * 0.68)) if action.target_is_box else target
        walls = data.get("projectile_walls", ())
        blocked = needs_clear and (self._projectile_blocked(play, origin, clear_target, walls)
                                   or action.aim_origin is not None
                                   and self._projectile_blocked(play, action.aim_origin, target, walls))
        if blocked:
            self.counts["shots_held_for_wall"] += 1
            self._example("wall_blocked", self.last_phone_frame, target=target)
            kind = "hold"
        quick_target = None
        if kind == "attack" and self.last_phone_frame is not None and 0 <= time.time() - now <= 0.27:
            quick_target = self._quick_shot_target(action, tile, walls, play)
        minimum = 0.24 if quick_target is not None and self.circuit_tuning is not None else max(.32, play.attack_min_interval)
        can_fire = now - self.shot_at >= max(minimum, self.shot_interval)
        if self.charge_at is not None and kind != self.held_kind:
            controller.release_combat_aim(cancel=True)
            self.charge_at = self.held_kind = None
        if self.power_intent is not None and kind == action.action and self.powers.cast(controller, self.power_intent):
            executed = self.power_intent.key
            self._record_input_age(now)
            self._example(f"{self.power_intent.key}_gesture", self.last_phone_frame, target=target,
                          reason=self.power_intent.name or action.reason)
            play._log_combat_action(f"{self.power_intent.key} enviado")
        elif kind == "super" and self.powers.waiting_for_hypercharge(now):
            pass
        elif self.charge_at is not None:
            hold_time = ability.charge * 0.82 if kind == "charge" else 0.48
            if now - self.charge_at >= hold_time:
                if controller.release_combat_aim(angle=angle):
                    executed = kind
                    self._record_input_age(now)
                    spent = 1 if kind == "charge" else max(1, round((now - self.charge_at) / max(0.12, ability.interval)))
                    self._record_shot(play, now, spent, interval=ability.interval)
                    self._example("attack", self.last_phone_frame, target=target)
                self.charge_at = self.held_kind = None
            else:
                controller.adjust_combat_aim(angle)
        elif kind in {"attack", "stream", "charge", "kick"} and can_fire:
            lob = ability is not None and ability.aim == "lob"
            held = kind in {"charge", "stream"}
            if quick_target is not None:
                angle = play.angle_from_direction(quick_target[0] - origin[0], quick_target[1] - origin[1])
            native_aim = quick_target is not None
            if lob and self.policy != "candidate" and kind == "attack":
                closest = min(self.latest.enemies, key=lambda enemy: math.dist(enemy.position, origin), default=None)
                native_aim = closest is not None and math.dist(closest.position, target) < tile * 0.85
            direct = distance < 1 or native_aim or (ability is not None and ability.aim in {"area", "self"})
            sent = controller.cast_combat(angle, strength=strength, tap=direct, hold=held, settle_aim=aimed_distance,
                                          follow_up=kind != "kick", follow_up_origin=origin,
                                          camera=self.vision.field_offset)
            if sent:
                executed = "quick_shot" if quick_target is not None else kind
                self._record_input_age(now)
            if sent and held:
                self.charge_at, self.held_kind = now, kind
            elif sent:
                # Carl's kick leaves his single pickaxe slot charged.
                spent = 0 if kind == "kick" and self.profile_name == "carl" else 1
                self._record_shot(play, now, spent, interval=ability.interval if ability else 0.0)
                if kind == "kick":
                    play.brawl_ball.record_kick(now)
                    self.counts["kicks"] += 1
                    if self.last_objective in {"goal", "pass", "clear"}:
                        self.counts[f"ball_{self.last_objective}"] += 1
                    self._example("kick", self.last_phone_frame, target=action.target)
                    self._record_goal_shot(action, now)
                elif self.last_objective in {"defend", "support"}:
                    self.counts["objective_attacks"] += 1
                if kind != "kick":
                    if action.reason == HEAL_WITH_ATTACK:
                        self.counts["healing_attacks"] += 1
                        self._example("healing_attack", self.last_phone_frame, target=target)
                    self._example("attack", self.last_phone_frame, target=target)
                if quick_target is not None:
                    self.counts["quick_shots"] += 1
                    self._example("quick_shot", self.last_phone_frame, target=quick_target)
        elif kind in {"super", "super_kick"}:
            tap = kind != "super_kick" and (distance < 1 or ability.aim in {"area", "self"})
            settle = aimed_distance or (kind == "super_kick" and self.last_ball and self.last_ball.super_kick)
            if self.send_super(play, action, now, angle=angle, strength=strength, tap=tap, settle_aim=bool(settle)):
                executed = kind
        if self.circuit_episode is not None:
            self.circuit_episode.sample(self.latest, action, now, sent=executed is not None,
                                        movement=movement is not None,
                                        latency=self.input_ages[-1] if executed else -1, executed=executed,
                                        frame_id=self.last_phone_frame.number if self.last_phone_frame else -1,
                                        line_blocked=blocked, hazards=self.areas.areas, area_step=self.hazard_step)
        return movement

    def send_super(self, play, action, now, *, angle=0.0, strength=1.0, tap=True, settle_aim=False):
        if not self.super_charge.may_cast(now, play.super_cooldown):
            return False
        accepted = play.window_controller.cast_combat(angle, super_button=True, strength=strength,
                                                      tap=tap, settle_aim=settle_aim)
        self.super_charge.sent(time.time() if self.last_phone_frame is not None else now, action, accepted)
        self._example("super_gesture", self.last_phone_frame, target=action.target, reason=action.reason)
        play.is_super_ready = False
        if accepted:
            self._record_input_age(now)
            self.super_at = play.last_super_time = now
            if action.action == "super_kick":
                self._record_goal_shot(action, now)
            play._log_combat_action("super enviado")
        return bool(accepted)

    def _record_goal_shot(self, action, now):
        if self.last_objective != "goal":
            return
        label = "goal-shot-latest" if "goal-shot" in self.examples else "goal-shot"
        for suffix in ("", "-release", "-flight"):
            self.examples.pop(label + suffix, None)
        self._example(label, self.last_phone_frame, target=action.target)
        if label in self.examples:
            self.goal_shot = (now, action.target, label)

    def _record_shot(self, play, now, spent=1, *, interval=0.0):
        self.spent = self.spent + spent if self.vision.ammo_seen <= self.shot_at else spent
        self.shot_at = max(now, time.time())
        self.shot_interval = interval
        self.counts["attacks"] += 1
        play._log_combat_action("attack")

    def _record_input_age(self, frame_at):
        self.input_ages.append(round(max(0, time.time() - frame_at) * 1000))
        del self.input_ages[:-512]

    def review(self):
        self.super_charge.interrupt()
        own_goals = self.goals.count() if self.game_mode == BALL else None
        last_score = self.last_live_score
        observed = self.goals.score if self.game_mode == BALL else None
        if observed is not None and (last_score is None or all(new >= old for new, old in zip(observed, last_score))):
            last_score = observed
        for index, (score, proof) in enumerate(self.goals.evidence.items(), 1):
            self.examples[f"goal-{index}"] = proof
            for frame_index, before in enumerate(self.goals.before_goal.get(score, ()), 1):
                self.examples[f"goal-{index}-before-{frame_index}"] = before
        for index, (score, banner) in enumerate(self.goals.banners.items(), 1):
            if score not in self.goals.evidence:
                self.examples[f"goal-banner-{index}"] = banner
        latency = sorted(self.input_ages)
        review = {
            "combat": dict(self.counts), "supers": dict(self.super_charge.counts),
            "area_hazard": dict(self.area_exposure.counts),
            "powers": dict(self.powers.counts), "equipped_gadget": self.powers.equipped_gadget,
            "respawns_seen": self.deaths, "last_visible_score": last_score,
            "catalog": self.vision.catalog.version,
            "own_goals": own_goals,
            "gesture_ms": ({"p50": round(median(latency)), "p95": latency[math.ceil(len(latency) * 0.95) - 1],
                            "samples": len(latency)} if latency else None),
            "seconds": round(time.time() - self.started, 1) if self.started else None,
            "useful_actions": (self.counts["kicks"] + self.counts["objective_attacks"]
                               + self.counts["team_actions"] + self.super_charge.counts["consumed"]),
        }
        if self.game_mode == GEMS and self.circuit_vision is not None:
            vision = self.circuit_vision
            review.update(own_gems_collected=vision.collected, gems_confirmed=vision.evidence_frame is not None,
                          gem_support=vision.support)
            if vision.evidence_frame is not None:
                self.examples["gem-pickup"] = (vision.evidence_frame, {"collected": vision.collected})
        return review

    def record_result(self, record, power):
        if self.started is None or not record or self.game_mode != BALL:
            return
        from utils import resolve_project_path

        ended = time.time()
        entry = {**record, "completed_at": ended, "seconds": round(ended - self.started, 1),
                 "strategy": self.mode, "power": power, "catalog": self.vision.catalog.version,
                 "last_visible_score": self.last_live_score, "respawns_seen": self.deaths}
        self.started = None
        path = Path(resolve_project_path("logs/fute_brawl_trials.jsonl"))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as exc:
            import runtime_log

            runtime_log.log_warn("brawl_ball", f"Falha ao salvar resultado do ensaio: {exc}")
