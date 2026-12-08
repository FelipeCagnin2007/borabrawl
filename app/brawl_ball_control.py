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
from combat_adaptation import CombatAdaptation, RELEASE_AIM, requires_clear, screen, shot_end, world
from combat_aim import AimSnapshot, LatestAim
from combat_geometry import MAX_WALL_AGE
from combat_timing import CombatTiming
from combat_trace import CombatTrace
from circuit_rules import BOUNTY, GEMS, HEIST, TEAM_MODES
from gameplay_review import BALL, TRIO
from phone_goals import GoalObserver
from phone_powers import PhonePowers, gadget_use, preload_powers
from phone_secondary_attack import secondary_attack_timing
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
        self.continue_moving_until = 0.0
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
        self.timing = CombatTiming()
        self.powers = PhonePowers()
        self.power_intent = None
        self.circuit_tuning = None
        self.circuit_vision = None
        self.circuit_episode = None
        self.areas = AreaVision()
        self.area_exit = AreaExit()
        self.area_exposure = AreaExposure()
        self.hazard_step = False
        self.adaptation = self.combat_trace = None
        self.wall_route = None
        self.wall_seen = None
        self.late_aim = self.aim_completed = None
        self._combat_risk, self._next_risk_read = None, 0.0
        self.coaching = None
        self.tactical_snapshot = None
        self.tactical_samples = []
        self._tactical_next = 0.0
        self._tactical_option = self._tactical_pending = None

    def configure_coaching(self, model, *, enabled, version=None):
        self.coaching = model, enabled, version
        self.tactical_snapshot = None
        self.tactical_samples = []
        self._tactical_next = 0.0
        self._tactical_option = self._tactical_pending = None

    def _score_alternative(self, view, baseline, option, tile, clear, walk, now, *, protected, escape):
        from tactical_policy import MIN_SCORE, eligible, features

        model, enabled, version = self.coaching
        usable = option != baseline and eligible(self.game_mode, view, option, baseline, tile, clear, walk,
                                                   escape=escape, protected=protected)
        vector = features(self.game_mode, view, baseline, option, tile) if usable else None
        chance = model.score(vector) if model is not None and vector is not None else None
        choose = usable and enabled and (chance is None or chance >= MIN_SCORE)
        self._tactical_option = (baseline, option, usable, chance, choose, vector, version)
        pending = self._tactical_pending
        if pending and now - pending[0] >= .52:
            _, track, hp, rival_hp, candidate, recorded = pending
            rival = next((enemy for enemy in view.enemies if enemy.track_id == track and enemy.fraction is not None), None)
            if (rival is not None and view.own.fraction is not None and now - pending[0] < 1.25
                    and len(self.tactical_samples) < 32):
                effect = int(rival_hp - rival.fraction >= .04 and hp - view.own.fraction <= .15)
                self.tactical_samples.append({"features": recorded, "candidate": candidate, "effect": effect})
            self._tactical_pending = None
        return option if choose else baseline

    def _show_tactical(self, action, executed, blocked, now):
        if self.coaching is None or now < self._tactical_next or self.latest is None or self.last_phone_frame is None:
            return
        self._tactical_next = now + .25
        view = self.latest
        height, width = self.last_phone_frame.game.shape[:2]
        point = lambda p: [round(p[0] / width, 3), round(p[1] / height, 3)] if p is not None else None
        model, enabled, _ = self.coaching
        if self._tactical_option is not None:
            base, option, usable, chance, choose, vector, version = self._tactical_option
            options = [{"action": base.reason, "score": round(1 - chance, 2) if chance is not None else None}]
            if usable:
                options.append({"action": option.reason, "score": round(chance, 2) if chance is not None else None})
            candidate = option.reason if chance is not None and chance >= .58 else base.reason
            if (usable and vector is not None and executed in {"attack", "quick_shot", "super"} and not blocked
                    and action.reason in {base.reason, option.reason} and view.own.fraction is not None
                    and self._tactical_pending is None and action.target and view.enemies):
                rival = min(view.enemies, key=lambda enemy: math.dist(enemy.position, action.target))
                if (rival.track_id is not None and rival.fraction is not None
                        and math.dist(rival.position, action.target) <= width * .06):
                    self._tactical_pending = (now, rival.track_id, view.own.fraction, rival.fraction,
                                              bool(choose), vector.tolist())
        else:
            options, candidate, version = [{"action": action.reason, "score": None}], None, None
        self.tactical_snapshot = {"frame": self.last_phone_frame.number, "at": now, "mode": self.game_mode,
                                  "brawler": self.profile_name, "own": point(view.own.position),
                                  "allies": [point(item.position) for item in view.allies[:4]],
                                  "enemies": [point(item.position) for item in view.enemies[:8]],
                                  "target": point(action.target), "move": point(action.move),
                                  "options": options, "suggestion": candidate, "action": action.reason,
                                  "executed": executed, "blocked": bool(blocked),
                                  "latency_ms": self.input_ages[-1] if self.input_ages else None,
                                  "model": model.version if model else None, "policy": version,
                                  "evaluation": bool(enabled)}

    def configure_match(self, mode, policy, brawler, *, tuning=None, combat_features=()):
        if self.vision.catalog.get(brawler) is None:
            raise RuntimeError(f"Não há um perfil de combate para {brawler} no catálogo da sessão.")
        self.game_mode, self.policy = mode, policy
        self.circuit_tuning = tuning
        self.circuit_vision = None
        self.circuit_episode = None
        self.coaching = None
        self.tactical_snapshot = None
        self.adaptation = CombatAdaptation(combat_features) if tuning is not None else None
        self.combat_trace = CombatTrace(self.adaptation) if self.adaptation is not None else None
        self.wall_route = self.adaptation.wall_route if self.adaptation is not None else None
        self.late_aim = LatestAim() if self.wall_route is not None and RELEASE_AIM in combat_features else None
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
        self.cancel_aim(play)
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
        self.wall_seen = None
        self.aim_completed = None
        self.last_possession_at = float("-inf")
        self.goal_shot = None
        self.continue_moving_until = 0.0
        self.super_charge.interrupt()
        self.areas.reset()
        self.area_exit.reset()
        self.hazard_step = False
        self.timing.pending_ammo = None
        if self.adaptation is not None:
            self.adaptation.reset()
            self.combat_trace.break_round()
        self._combat_risk, self._next_risk_read = None, 0.0

    def update_state(self, play, phone_frame, state, brawler, config):
        if phone_frame is None or self.frame_seen == phone_frame.number:
            return False
        self.frame_seen = phone_frame.number
        ball_mode = self.game_mode == BALL
        on_pitch = state == "match"
        if ball_mode or (on_pitch and self.circuit_vision is None):
            view = cv2.resize(phone_frame.raw, (WIDTH, HEIGHT))
            scoreboard = has_brawl_ball_scoreboard(view)
            on_pitch = on_pitch and (scoreboard if ball_mode else not scoreboard)
        elif on_pitch and self.game_mode in {HEIST, BOUNTY} and not self.in_match:
            from circuit_vision import _visible_heist_hud, has_bounty_hud

            # Fusion may draw the arena and its scoreboard before accepting gestures.
            if read_super_button(phone_frame.raw) == UNKNOWN:
                on_pitch = False
            elif self.game_mode == BOUNTY:
                on_pitch = has_bounty_hud(phone_frame.raw)
            else:
                view = cv2.resize(phone_frame.raw, (WIDTH, HEIGHT))
                on_pitch = _visible_heist_hud(cv2.cvtColor(view, cv2.COLOR_RGB2HSV))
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
            self.timing = CombatTiming()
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
        if ball_mode and self.policy and self.started is not None:
            self.goals.observe(phone_frame, view, scoreboard)
        return on_pitch

    def no_player(self, play, phone_frame, *, bridge_detection_gap=False):
        """Cancel held gestures on death and count a visible respawn banner once."""
        visible = has_respawn_countdown(cv2.resize(phone_frame.raw, (WIDTH, HEIGHT)))
        now = phone_frame.timestamp
        if self.mode == "active":
            self.cancel_aim(play)
            if self.charge_at is not None:
                play.window_controller.release_combat_aim(cancel=True)
                self.charge_at = None
                self.held_kind = None
            bridge = (bridge_detection_gap and not visible and not self.death_pending
                      and self.geometry == phone_frame.geometry
                      and time.time() < self.continue_moving_until
                      and read_super_button(phone_frame.raw) != UNKNOWN)
            if bridge_detection_gap and not visible:
                self.counts["player_detection_gaps"] += 1
                if bridge:
                    self.counts["movement_gap_frames_bridged"] += 1
            if not bridge:
                self.continue_moving_until = 0.0
                play.window_controller.release_movement()
        if self.combat_trace is not None:
            self.combat_trace.observe_image(phone_frame)
        if visible and self.death_pending and not self.death_counted and now - self.last_death >= 3.0:
            self.deaths += 1
            self.area_exposure.death(now)
            self.last_death = now
            self.death_counted = True
            if self.combat_trace is not None:
                self.combat_trace.death(phone_frame)
            self._example("respawn", phone_frame)
            if self.game_mode == GEMS and self.circuit_vision is not None:
                self.circuit_vision.gem_carrier_respawned()
            self.reset_round(play, keep_roster=True)
        self.death_pending = visible

    def evaluate(self, play, data, ball, phone_frame):
        if self.mode == "legacy" or phone_frame is None or not self.in_match:
            return None
        self.flush_aim(play)
        self.timing.inference_done(phone_frame)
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
            self.cancel_aim(play)
            return None
        if self.vision.ammo_seen == phone_frame.timestamp:
            self.timing.observe_ammo(phone_frame, view.own.ammo)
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
        tile = play.window_controller.width * 32.0 / 960
        aligned_sight, fresh = sight, False
        aligned = data.get("camera_aligned_walls") or data.get("shared_geometry")
        sample, stamp = data.get("wall_capture") or (None, None)
        if aligned:
            fresh = sample is not None and stamp is not None and 0 <= now - stamp <= MAX_WALL_AGE
            self.wall_seen = stamp if fresh else None
            data["combat_wall_fresh"] = fresh
        if self.adaptation is not None:
            camera = self.vision.field_offset
            if not aligned and (sample == phone_frame.number or self.adaptation.geometry.sample == sample):
                aligned_walls, aligned_sight, fresh = self.adaptation.geometry.update(
                    sample, stamp, camera, walls, sight, now)
            elif not aligned:
                aligned_walls, aligned_sight, fresh = self.adaptation.geometry.update(
                    None, now, camera, (), (), now)
            if not aligned and fresh and "walls" in self.adaptation.features:
                walls, sight = aligned_walls, aligned_sight
                data["ball_walls"], data["projectile_walls"] = walls, sight
            data["combat_wall_fresh"] = fresh
            data["combat_trace_walls"] = aligned_sight if fresh else ()
            self.adaptation.observe(view, now, camera, tile)
            self.combat_trace.observe(view, phone_frame, camera, tile,
                                      lambda a, b: fresh and self._projectile_blocked(
                                          play, screen(a, camera), screen(b, camera), aligned_sight))
        fog = play._build_trusted_fog_mask(play.frame, position, 270) if self.game_mode == TRIO else None
        if fog is not None:
            data["fog_mask"] = fog

        def clear(origin, target):
            return not self._projectile_blocked(play, origin, target, sight)

        def path_clear(origin, target):
            if play.walls_block_swept_circle(origin, target, data.get("wall_radius", 13), walls):
                return False
            if fog:
                mask, (x0, y0) = fog
                x, y = int(target[0] - x0), int(target[1] - y0)
                if 0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and mask[y, x]:
                    return False
            return True

        since_charge = now - self.charge_at if self.charge_at is not None else 0
        can_probe = now - self.shot_at >= max(0.60, self.shot_interval)
        frame_age = time.time() - now
        # Most aimed casts need 65 ms of drag and 15 ms to settle the direction.
        input_delay = min(0.26, max(0.10, frame_age + 0.08)) if 0 <= frame_age <= 0.35 else 0.10
        if tuning is not None:
            input_delay = min(0.29, max(0.07, input_delay + tuning.lead_ms / 1000))
        retreat_percent = tuning.retreat_percent if tuning is not None else None
        objective_play = bool(tuning and tuning.objective_play)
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
                                 retreat_percent=retreat_percent, objective_play=objective_play)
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
            if self.game_mode == HEIST and observed_super != UNKNOWN:
                objective = replace(objective, hud_visible=True)
            view = replace(view, score=objective.score, seconds=objective.seconds)
            action = team_decision(self.game_mode, view, objective, tile, clear, path_clear,
                                   time_holding=since_charge, can_probe=can_probe, input_delay=input_delay, tuning=tuning)
            if (action.action == "hold" and action.move is None and action.reason == "Mantendo faixa com a equipe"
                    and not allies and not enemies and (view.own.fraction or 0) >= .48):
                marker = play.find_teammate_alive_marker(play.frame)
                if marker is not None and math.dist(position, marker) >= tile:
                    target = _at_distance(position, marker, tile * 1.8)
                    if path_clear(position, target):
                        action = replace(action, move=target, reason="Reagrupando com o aliado sinalizado no HUD",
                                         relative_move=True)
            self._observe_team_action(view, tile, clear, now)
        else:
            action = decide(view, ball, tile, clear, path_clear, time_holding=since_charge,
                            can_probe=can_probe, candidate=self.policy != "reference", input_delay=input_delay,
                            retreat_percent=retreat_percent, objective_play=objective_play)
        role_decision = None
        if tuning and (tuning.role_play or self.coaching is not None):
            from circuit_tactics import specialize

            baseline = action
            options = {"ball": ball, "objective": objective, "cubes": cubes, "escape": escape}
            if tuning.role_play:
                action = specialize(self.game_mode, self.profile_name, view, action, tile, clear, path_clear, **options)
            if self.coaching is not None and (self.coaching[1] or now >= self._tactical_next):
                alternative = specialize(self.game_mode, self.profile_name, view, baseline, tile, clear, path_clear,
                                         include_roster=True, **options)
                action = self._score_alternative(view, action, alternative, tile, clear, path_clear, now,
                                                 protected=bool(ball and (ball.holding or ball.defensive)), escape=escape)
            if action is not baseline:
                self.counts["role_decisions"] += 1
                role_decision = action
        gathering_gem = self.game_mode == GEMS and objective is not None and action.move in objective.pickups
        if (not gathering_gem and not action.objective_priority and own_profile
                and not own_profile.attack.pierces and own_profile.attack.aim != "lob"):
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
        if role_decision is not None:
            self._example("role-decision", phone_frame, target=role_decision.target or role_decision.move,
                          reason=role_decision.reason)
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
        if (self.policy != "reference" and not data.get("shared_geometry")
                and (self.adaptation is None or "movement" not in self.adaptation.features)):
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
        if self.adaptation is not None:
            if can_probe and view.own.ammo and view.own.ammo[0] >= 1:
                self.combat_trace.opportunity(action.action, now)
            protected = bool(action.objective_priority or ball and (ball.defensive or ball.holding))
            action = self.adaptation.choose(
                view, action, mode=self.game_mode, tile=tile, clear=clear, walk=path_clear, now=now,
                offset=self.vision.field_offset, delay=input_delay, emergency=self.hazard_step or escape is not None,
                protect=protected, geometry_fresh=fresh, objective=objective, ball=ball, hazards=self.areas.areas)
            if self.wall_route is not None and data.get("shared_geometry"):
                action = self.adaptation.final_route(
                    view, action, mode=self.game_mode, tile=tile, clear=clear, walk=path_clear, now=now,
                    walls=walls, blocked=lambda a, b, boxes: play.walls_block_swept_circle(a, b, data["wall_radius"], boxes),
                    shape=phone_frame.game.shape, offset=self.vision.field_offset, delay=input_delay, geometry_fresh=fresh,
                    protect=protected, emergency=self.hazard_step or escape is not None,
                    ball=ball, objective=objective, hazards=self.areas.areas)
            if now >= self._next_risk_read:
                step = _at_distance(position, action.move or position, tile * 1.65)
                danger, _ = _danger(step, view.own, view.enemies, tile, clear)
                self._combat_risk = danger / _effective_hp(view.own)
                self._next_risk_read = now + .45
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
        if self.late_aim is not None:
            self._update_aim_snapshot(play, data, action, self.adaptation.motion.heading)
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
        if action.objective_priority:
            self.progress = self.route = self.heading = None
            return action
        if action.retreat or target is None or (self.last_ball and self.last_ball.defensive):
            self.progress = None
            self.route = self.heading = None
            return action
        distance = math.dist(position, target)
        if distance < tile * 0.7:
            self.progress = self.route = self.heading = None
            return action
        role = self.last_ball.objective if self.last_ball else ""
        goal = action.reason
        if self.circuit_tuning is not None and action.action == "hold" and self.game_mode != GEMS:
            goal = (self.game_mode, role)
        route_key = (action.action, action.reason, role)
        dx, dy = (target[0] - position[0]) / distance, (target[1] - position[1]) / distance
        if self.route:
            key, rx, ry, until = self.route
            point = position[0] + tile * rx, position[1] + tile * ry
            if now < until:
                if key == route_key and dx * rx + dy * ry > 0 and path_clear(position, point):
                    return replace(action, move=point)
                self.progress = self.heading = None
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
                self.route = route_key, rx, ry, now + hold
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
        if (self.adaptation is not None and "aim" in self.adaptation.features
                and action.track_id is not None and closest.track_id != action.track_id):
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

    @classmethod
    def _contact_wall(cls, play, start, end, walls, offset, tile):
        candidates = (box for box in walls if cls._projectile_blocked(play, start, end, (box,)))
        box = min(candidates, key=lambda rect: math.dist(start, ((rect[0] + rect[2]) * .5, (rect[1] + rect[3]) * .5)),
                  default=None)
        if box is None:
            return None
        return tuple(round(point / tile) for point in (
            box[0] - offset[0], box[1] - offset[1], box[2] - offset[0], box[3] - offset[1]))

    def _update_aim_snapshot(self, play, data, action, movement):
        aim = self.late_aim
        pending = aim.pending is not None
        if pending and (self.hazard_step or action.retreat or action.action in {"kick", "super_kick", "super"}):
            self.cancel_aim(play)
            return False
        frame = self.last_phone_frame
        epoch = data.get("geometry_epoch")
        if epoch is not None and getattr(frame, "ready_ns", 0):
            walls = tuple(data.get("projectile_walls", ()))
            aim.publish(AimSnapshot(frame, self.latest, epoch, self.vision.field_offset, self.wall_seen,
                                    lambda a, b: not self._projectile_blocked(play, a, b, walls), movement,
                                    play.window_controller.width * 32.0 / 960))
        return pending

    def perform(self, play, action, data, now):
        """Apply the movement and cast for the active USB combat decision."""
        controller = play.window_controller
        timing = self.timing.decision(self.last_phone_frame, self.latest.own.ammo)
        previous_up = getattr(controller, "attack_up_ns", 0)
        executed = None
        origin = self.latest.own.position
        tile = controller.width * 32.0 / 960
        camera = self.vision.field_offset
        features = self.adaptation.features if self.adaptation is not None else ()
        shared = data.get("shared_geometry", False)
        aligned = shared or data.get("camera_aligned_walls")
        enforce_walls = "walls" in features or aligned
        movement = None
        sent_movement = None
        self.continue_moving_until = 0.0
        if action.move is None or math.dist(origin, action.move) < 12:
            controller.stop_joystick()
        else:
            movement = play.adaptive_ball_movement(origin, action.move, data)
            if movement is not None:
                if "movement" in features or shared:
                    controller.move(*movement)
                else:
                    play.do_movement(movement)
                if getattr(controller, "are_we_moving", False):
                    self.continue_moving_until = now + .30
                if self.hazard_step:
                    self.area_exposure.moved(time.time())
        if self.adaptation is not None:
            sent_movement = movement if getattr(controller, "are_we_moving", False) else None
            if sent_movement is not None and (point := getattr(controller, "last_joystick_pos", None)):
                if point[0] is not None and getattr(controller, "joystick_x", None) is not None:
                    sent_movement = point[0] - controller.joystick_x, point[1] - controller.joystick_y
            self.adaptation.motion.sent(sent_movement, world(origin, camera), now, tile)
        target = action.target or origin
        distance = math.dist(origin, target)
        aim_origin = action.aim_origin or origin
        when_moving = aim_origin
        heading = sent_movement if self.adaptation is not None else movement
        if enforce_walls and action.aim_origin is None and heading is not None:
            length = max(1, math.hypot(*heading))
            speed = self.latest.own.profiles[0].speed if self.latest.own.profiles else 2.5
            delta = min(.29, speed * .095) * tile
            when_moving = tuple(value + change * delta / length for value, change in zip(origin, heading))
        angle = play.angle_from_direction(target[0] - aim_origin[0], target[1] - aim_origin[1])
        ability = action.ability
        kind = action.action
        aimed_distance = ability is not None and (ability.aim in {"lob", "jump"} or ability.variable_distance)
        strength = min(1.0, distance / max(1.0, ability.reach * tile)) if aimed_distance else 1.0
        needs_clear = requires_clear(action)
        clear_target = shot_end(origin, target, action, tile)
        walls = data.get("projectile_walls", ())
        aim = self.late_aim
        defer_pending = aim is not None and self._update_aim_snapshot(play, data, action, sent_movement)
        cast_at = time.time()
        safe_wall_sample = data.get("combat_wall_fresh") and 0 <= cast_at - now <= .37
        if aligned and (capture := data.get("wall_capture")) is not None:
            safe_wall_sample = safe_wall_sample and 0 <= cast_at - capture[1] <= MAX_WALL_AGE
        uncertain = enforce_walls and needs_clear and not safe_wall_sample
        blocked = needs_clear and (self._projectile_blocked(play, origin, clear_target, walls)
                                   or action.aim_origin is not None
                                   and self._projectile_blocked(play, action.aim_origin, target, walls)
                                   or when_moving != aim_origin and self._projectile_blocked(
                                       play, when_moving, shot_end(when_moving, target, action, tile), walls))
        if needs_clear and not blocked and when_moving != aim_origin:
            # The joystick angle is fixed while the shot's origin moves with the brawler.
            release_target = tuple(end + after - before for end, after, before in zip(target, when_moving, aim_origin))
            blocked = self._projectile_blocked(
                play, when_moving, shot_end(when_moving, release_target, action, tile), walls)
        if blocked:
            self.counts["shots_held_for_wall"] += 1
            self._example("wall_blocked", self.last_phone_frame, target=target)
            kind = "hold"
        if uncertain:
            self.counts["shots_held_for_stale_wall"] += 1
            kind = "hold"
        if defer_pending:
            kind = "hold"
        quick_target = None
        if kind == "attack" and self.last_phone_frame is not None and 0 <= time.time() - now <= 0.27:
            quick_target = self._quick_shot_target(action, tile, walls, play)
            if quick_target is not None and self._projectile_blocked(play, when_moving, quick_target, walls):
                quick_target = None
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
            may_defer = (aim is not None and kind == "attack" and not direct and not action.target_is_box
                         and action.reason != HEAL_WITH_ATTACK and ability is not None and ability.aim in {"line", "lob"})
            if may_defer:
                aim.submit(controller, action, timing, angle=angle, strength=strength,
                           settling=aimed_distance, objective=self.last_objective)
                sent = False
            else:
                sent = controller.cast_combat(angle, strength=strength, tap=direct, hold=held, settle_aim=aimed_distance,
                                              follow_up=kind != "kick", follow_up_origin=origin, camera=self.vision.field_offset)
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
                    objective = self.last_objective
                    if action.reason == "Passando para um aliado protegido":
                        objective = "pass"
                    if objective in {"goal", "pass", "clear"}:
                        self.counts[f"ball_{objective}"] += 1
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
        if (executed is None and (aim is None or aim.pending is None)
                and self.charge_at is None and not self.hazard_step and self.last_phone_frame is not None
                and (not enforce_walls or safe_wall_sample)
                and self.policy == "candidate" and secondary_attack_timing(self.game_mode, self.profile_name)):
            movement_walls = data.get("ball_walls", data.get("wall", ()))
            followup = controller.try_secondary_attack(
                self.latest, now, clear=lambda a, b: not self._projectile_blocked(play, a, b, walls),
                walk=lambda a, b: not play.walls_block_swept_circle(a, b, 12, movement_walls),
                holding_ball=bool(self.last_ball and self.last_ball.holding), camera=self.vision.field_offset,
            )
            if followup is not None:
                executed, blocked = "secondary_attack", False
                self.counts["secondary_attacks"] += 1
                self._record_input_age(now)
                secondary_origin = getattr(controller, "secondary_origin", None)
                aim_origin = secondary_origin if isinstance(secondary_origin, tuple) else origin
                target, quick_target = followup, None
                action = replace(action, action=executed, target=followup, ability=None, track_id=None,
                                 aim_origin=aim_origin, reason="Direcionando a serpente da Nájia")
                self._example(executed, self.last_phone_frame, target=followup, reason=action.reason)
                play._log_combat_action("ataque secundário")
        if self.combat_trace is not None and executed is not None and self.charge_at is None:
            target = quick_target or target
            trace_walls = data.get("combat_trace_walls", ())
            recorded_action = replace(action, target=target)
            clear = lambda a, b: not self._projectile_blocked(play, a, b, trace_walls)
            obstacle = (self._contact_wall(play, aim_origin, target, trace_walls, camera, tile)
                        if requires_clear(recorded_action) and not clear(aim_origin, target) else None)
            self.combat_trace.record(self.latest, recorded_action, executed, aim_origin, target, tile, now,
                                     time.time(), camera, clear, obstacle=obstacle)
        up = getattr(controller, "attack_up_ns", 0)
        if executed and type(up) is int and type(previous_up) is int and up > previous_up:
            family = "attack_distance" if executed == "attack" and aimed_distance else executed
            self.timing.released(timing, family, getattr(controller, "attack_down_ns", 0), up,
                                 spend_ammo=executed in {"attack", "quick_shot", "charge", "stream"})
        if self.circuit_episode is not None:
            recorded = self.aim_completed if executed is None else None
            self.circuit_episode.sample(self.latest, recorded or action, now, sent=executed is not None or recorded is not None,
                                        movement=movement is not None,
                                        latency=self.input_ages[-1] if executed or recorded else -1,
                                        executed=executed or ("attack" if recorded else None),
                                        frame_id=self.last_phone_frame.number if self.last_phone_frame else -1,
                                        line_blocked=blocked, hazards=self.areas.areas, area_step=self.hazard_step,
                                        command=sent_movement, camera=camera,
                                        geometry_age_ms=self._geometry_age(now), risk=self._combat_risk)
        self.aim_completed = None
        self._show_tactical(action, executed, blocked or uncertain, now)
        return movement

    def cancel_aim(self, play):
        if self.late_aim is not None:
            self.late_aim.cancel(play.window_controller)

    def flush_aim(self, play):
        complete = self.late_aim.completed() if self.late_aim is not None else None
        if complete is None:
            return
        released, timing, objective = complete
        if released is None:
            self.counts["revalidated_aim_cancelled"] += 1
            return
        aim, down, up = released
        snapshot, action = aim.snapshot, aim.action
        released_at = time.time() - max(0, time.monotonic_ns() - up) / 1_000_000_000
        self._record_shot(play, released_at, interval=action.ability.interval, released_at=released_at)
        self.input_ages.append(round(max(0, up - timing.ready_ns) / 1_000_000))
        del self.input_ages[:-512]
        family = "attack_distance" if action.ability.aim == "lob" or action.ability.variable_distance else "attack"
        self.timing.released(timing, family, down, up, spend_ammo=True, aim_ready_ns=snapshot.frame.ready_ns)
        self.counts["revalidated_aim_released"] += 1
        if snapshot.frame.number > timing.frame_id:
            self.counts["revalidated_aim_refreshed"] += 1
        if objective in {"defend", "support"}:
            self.counts["objective_attacks"] += 1
        self.aim_completed = action
        self._example("attack", snapshot.frame, target=action.target)
        if self.combat_trace is not None:
            self.combat_trace.record(snapshot.view, action, "attack", aim.origin, action.target, snapshot.tile,
                                     snapshot.frame.timestamp, released_at, snapshot.camera, snapshot.clear)

    def _geometry_age(self, now):
        if self.wall_route is not None:
            return round((now - self.wall_seen) * 1000) if self.wall_seen is not None else -1
        return (round((now - self.adaptation.geometry.seen) * 1000)
                if self.adaptation is not None and math.isfinite(self.adaptation.geometry.seen) else -1)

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

    def _record_shot(self, play, now, spent=1, *, interval=0.0, released_at=None):
        self.spent = self.spent + spent if self.vision.ammo_seen <= self.shot_at else spent
        self.shot_at = max(now, time.time()) if released_at is None else released_at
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
        if self.circuit_vision is not None:
            review["objective_metrics"] = self.circuit_vision.metrics(self.game_mode)
        if self.combat_trace is not None:
            self.combat_trace.break_round()
            review["combat_diagnostics"] = self.combat_trace.metrics()
            review["combat_timing"] = self.timing.summary()
            self.examples.update(self.combat_trace.examples())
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
