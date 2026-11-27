import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from brawl_ball_control import BallControl
from brawl_ball import BallPlan, BrawlBallStrategy, _crate_base_coverage, locate_away_goal, locate_pitch_walls, shows_own_possession
from brawl_ball_catalog import load_catalog
from brawl_ball_combat import decide, forecast
from brawl_ball_vision import CombatFrame, CombatVision, Fighter, _cube_badge_digits, _score_digit
from gameplay_review import BALL, TRIO, quality_failure, queue_progress
from phone_dialog import dismiss_phone_dialog
from phone_goals import GoalObserver, _read_banner, goal_actor
from phone_trophies import (
    BallScoreReading, TrophyReading, _read_card_amount, _result_card_layout, read_brawl_ball_goal_statistics,
    read_brawl_ball_result_amounts, read_trophy_result,
)
from phone_powers import PhonePowers, Power, _hypercharge
from play import Play
from stage_manager import StageManager


class SecondValidationRoundTests(unittest.TestCase):
    def test_hypercharge_ignores_a_partially_lit_button(self):
        hsv = np.zeros((456, 960, 3), dtype=np.uint8)
        button = (597, 399)
        cv2.circle(hsv, button, 30, (134, 120, 200), -1)
        cv2.ellipse(hsv, button, (27, 27), 0, 0, 260, (145, 220, 226), 3)
        cv2.circle(hsv, button, 7, (129, 25, 244), -1)
        self.assertIsNone(_hypercharge(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)))

        cv2.circle(hsv, button, 30, (145, 220, 226), -1)
        cv2.circle(hsv, button, 7, (129, 25, 244), -1)
        self.assertEqual(_hypercharge(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)), Power("hypercharge", button))

    def test_power_readiness_and_consumption_require_fresh_hud_frames(self):
        powers = PhonePowers()
        screen = np.zeros((456, 960, 3), dtype=np.uint8)
        button = Power("hypercharge", (596, 399))

        def frame(number, timestamp):
            return SimpleNamespace(raw=screen, number=number, timestamp=timestamp)

        with patch("phone_powers._hypercharge", return_value=button):
            powers.observe(frame(1, 10), 11)
            powers.observe(frame(1, 10), 11)
            self.assertIsNone(powers.ready("hypercharge"))
            powers.observe(frame(2, 10.1), 11)
            self.assertEqual(powers.ready("hypercharge"), button)
        self.assertEqual(powers.counts["hypercharge_ready"], 1)
        self.assertEqual(powers.counts["hypercharge_consumed"], 0)

        powers.attempted["hypercharge"] = (10.3, True)
        with patch("phone_powers._hypercharge", return_value=None):
            powers.observe(frame(3, 10.2), 11)
            self.assertEqual(powers.observe(frame(4, 10.25), 11), ())
            self.assertEqual(powers.observe(frame(5, 10.4), 11), ("hypercharge",))

    def test_only_the_accounts_own_goal_qualifies_a_ball_win(self):
        self.assertEqual(goal_actor("BOT 2 marcou um gol!"), "bot2")
        self.assertEqual(goal_actor("BOT 2 marcouum goll!"), "bot2")
        self.assertEqual(goal_actor("BOT 2 marcowumgoll"), "bot2")
        self.assertEqual(goal_actor("Bot 20 scored!"), "bot20")
        self.assertEqual(goal_actor("Fim de jogo"), "")

        observer = GoalObserver("BOT 2")
        observer.score = (2, 0)
        frame = SimpleNamespace(raw=object(), number=7)
        for score, text in [((1, 0), "BOT 20 marcou um gol!"), ((2, 0), "BOT 2 marcou um gol!")]:
            observer.pending = (Mock(result=lambda: (goal_actor(text), text)), score, frame)
            observer._collect()
        self.assertEqual(observer.count(), 1)
        self.assertEqual(set(observer.evidence), {(2, 0)})
        result = {"mode": BALL, "result": "victory", "confirmed": True}
        self.assertTrue(quality_failure(result))
        self.assertTrue(quality_failure({**result, "own_goals": 0}))
        self.assertEqual(quality_failure({**result, "own_goals": 1}), "")
        self.assertTrue(quality_failure({**result, "own_goals": 1, "combat_mode": "shadow"}))

    def test_detailed_goal_statistics_use_the_named_column_and_team_result(self):
        screen = np.zeros((456, 960, 3), np.uint8)
        screen[11:46, 897:950] = (190, 22, 42)
        screen[19:33, 915:933] = (248, 244, 243)
        screen[7:23, 452:475] = (34, 122, 136)
        screen[380:402, 491:514] = (34, 122, 136)
        player = {"text": "BOT 2", "confidence": 0.9, "box": {"center": (327, 21)}}
        with (patch("brawl_ball_vision._score_digit", side_effect=(0, 1, 1, 1, 0, 0) * 3),
              patch("phone_trophies.extract_all_text_boxes", return_value=[player])):
            self.assertEqual(read_brawl_ball_goal_statistics(screen, "bot2", "victory"), BallScoreReading(1, (2, 1), 1))
            self.assertIsNone(read_brawl_ball_goal_statistics(screen, "bot20", "victory"))
            self.assertIsNone(read_brawl_ball_goal_statistics(screen, "bot2", "defeat"))

    def test_detailed_card_is_closed_and_repeated_frames_do_not_confirm_goals(self):
        stage = StageManager.__new__(StageManager)
        stage.match_statistics = {"healing": 76016}
        stage.window_controller = Mock(width=960, height=540, lobby_player="bot2")
        stage._sleep_interruptible = Mock(return_value=False)
        first = SimpleNamespace(number=45, raw=object())
        second = SimpleNamespace(number=46, raw=object())
        stage.window_controller.capture_frame.side_effect = (first, first, second)
        stage.window_controller.latest.return_value = second
        score = BallScoreReading(1, (2, 1), 1)
        amounts = {"damage": 10808, "healing": 16016}
        with (patch("stage_manager.read_brawl_ball_goal_statistics", return_value=score) as read,
              patch("stage_manager.read_brawl_ball_result_amounts", return_value=amounts) as detail,
              patch("stage_manager.result_detail_close_visible", return_value=True)):
            stage._collect_phone_goal_statistics("victory", lambda _: True)
        self.assertEqual(stage.match_goal_statistics, (score, second.raw))
        self.assertEqual(stage.match_statistics, amounts)
        detail.assert_called_once_with(second.raw, 1)
        self.assertEqual(read.call_count, 2)
        self.assertEqual([call.args for call in stage.window_controller.click.call_args_list], [(834, 30), (924, 32)])

    def test_detailed_amounts_require_agreement_between_masks(self):
        screen = np.full((456, 960, 3), 60, np.uint8)
        screen[292:304, 282:326] = 248
        screen[323:335, 282:326] = 248
        with patch("phone_trophies._recognize_mask", side_effect=("10808", "10808", "76016", "16016", "16018")):
            self.assertEqual(read_brawl_ball_result_amounts(screen, 1), {"damage": 10808})

    def test_trophy_road_recovers_the_bonus_above_the_trophy_bar(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        frame[187:205, 790:817] = (249, 183, 36)
        frame[170:181, 855:878] = (86, 219, 35)
        with (patch("phone_trophies._read_number", return_value="+10"),
              patch("phone_trophies._read_trophy_bar_total", return_value=253),
              patch("phone_trophies._recognize_mask", return_value="+13") as signed):
            self.assertEqual(read_trophy_result(frame, "victory"), TrophyReading(253, 13))
            self.assertEqual(signed.call_args.args[0].shape, (11, 23))
            frame[187:205, 790:817] = 0
            self.assertEqual(read_trophy_result(frame, "victory"), TrophyReading(253, 10))

    def test_trophy_road_can_read_the_bright_streak_bonus_with_context(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        frame[187:205, 790:817] = (249, 183, 36)
        frame[170:181, 850:875] = (86, 219, 35)
        with (patch("phone_trophies._read_number", return_value="+10"),
              patch("phone_trophies._read_trophy_bar_total", return_value=265),
              patch("phone_trophies._recognize_mask", side_effect=("430", "+20")) as signed):
            self.assertEqual(read_trophy_result(frame, "victory"), TrophyReading(265, 20))
        self.assertEqual(signed.call_args.args[0].shape, (18, 41))

    def test_loss_reader_ignores_large_glyphs_outside_the_signed_trophy_count(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        with (patch("phone_trophies._read_trophy_bar_total", return_value=481),
              patch("phone_trophies._read_number", return_value="-84"),
              patch("phone_trophies._read_dark_digits", side_effect=("-84", "-8")) as dark):
            self.assertEqual(read_trophy_result(frame, "defeat"), TrophyReading(481, -8))
        self.assertEqual(dark.call_args.args[0].shape, (28, 32, 3))

    def test_goal_reader_uses_tighter_banner_and_keeps_exact_account_attribution(self):
        crop = np.zeros((90, 699, 3), np.uint8)
        readings = [[{"text": "BOT 2 marcowumgoll", "confidence": 0.89}]]
        with patch("utils.extract_all_text_boxes", side_effect=readings) as read:
            self.assertEqual(_read_banner(crop, "bot2")[0], "bot2")
        self.assertEqual(read.call_args.args[0].shape[0], 54)

        readings = [[{"text": "BOT 20 marcou um gol", "confidence": 0.8}],
                    [{"text": "BOT 2 marcou umgol", "confidence": 0.82}]]
        with patch("utils.extract_all_text_boxes", side_effect=readings):
            self.assertEqual(_read_banner(crop, "bot2")[0], "bot2")

    def test_complete_banner_for_distinct_scorer_can_be_rechecked_on_next_frame(self):
        crop = np.zeros((90, 817, 3), np.uint8)
        readings = [{"text": "Pedro aleatorio marcou um", "confidence": 0.76},
                    {"text": "goll", "confidence": 0.94}]
        with patch("utils.extract_all_text_boxes", return_value=readings) as reader:
            self.assertEqual(_read_banner(crop, "bot2"), ("pedroaleatorio", "Pedro aleatorio marcou um goll"))
        reader.assert_called_once()

    def test_visible_goal_banner_can_be_read_without_searching_the_whole_region(self):
        crop = np.zeros((90, 817, 3), np.uint8)
        cv2.putText(crop, "BOT 2 marcou um gol", (168, 41), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (242, 242, 242), 3)
        recognizer = Mock()
        recognizer.recognize.return_value = [(None, "BOT 2 marcou um gol", 0.91)]
        with (patch("utils.get_ocr_reader", return_value=recognizer),
              patch("utils.extract_all_text_boxes") as area_reader):
            self.assertEqual(_read_banner(crop, "bot2"), ("bot2", "BOT 2 marcou um gol"))
        recognizer.recognize.assert_called_once()
        area_reader.assert_not_called()

    def test_score_change_reads_banner_even_when_animation_has_low_contrast(self):
        observer = GoalObserver("BOT 2")
        raw = np.full((540, 960, 3), 142, np.uint8)
        future = Mock(result=lambda: ("bot2", "BOT 2 marcou um gol!"))
        with (patch("phone_goals._score_digit", side_effect=(0, 0) * 6 + (1, 0) * 2),
              patch("phone_goals._OCR.submit", return_value=future) as read):
            for number in range(8):
                observer.observe(SimpleNamespace(raw=raw, number=number, timestamp=number * 0.25), raw, True)
        self.assertEqual(observer.count(), 1)
        self.assertEqual([info["frame"] for _, info in observer.before_goal[(1, 0)]], [1, 4])
        read.assert_called_once()

    def test_growing_first_goal_digit_remains_one(self):
        scoreboard = np.zeros((26, 40, 3), dtype=np.uint8)
        scoreboard[4:10, 23:33] = 235
        scoreboard[10:24, 27:33] = 235
        self.assertEqual(_score_digit(scoreboard), 1)
        scoreboard[20:24, 23:33] = 235
        self.assertEqual(_score_digit(scoreboard), 2)

    def test_two_result_frames_cannot_skip_the_first_goal(self):
        observer = GoalObserver("BOT 2")
        view = np.zeros((456, 960, 3), dtype=np.uint8)
        readings = [Mock(result=lambda: ("ally", "Ally marcou um gol!"))] * 2
        readings.append(Mock(result=lambda: ("bot2", "BOT 2 marcou um gol!")))
        with (patch("phone_goals._score_digit", side_effect=(0, 0, 0, 0, 2, 0, 2, 0, 1, 0, 1, 0, 2, 0, 2, 0)),
              patch("phone_goals._OCR.submit", side_effect=readings) as read):
            for number in range(8):
                observer.observe(SimpleNamespace(raw=view, number=number, timestamp=number / 3), view, True)
        self.assertEqual(read.call_count, 3)
        self.assertEqual(observer.count(), 1)
        self.assertEqual(set(observer.evidence), {(2, 0)})

    def test_clear_route_beats_nearer_ally_behind_a_wall(self):
        view = np.zeros((456, 960, 3), dtype=np.uint8)
        player, ally, ball = (460, 265), (529, 192), (480, 105)
        with patch("brawl_ball.locate_ball", return_value=ball):
            route = BrawlBallStrategy().decide(view, player, [ally], [], lambda start, end: start != ally, 1.0)
            no_wall = BrawlBallStrategy().decide(view, player, [ally], [], lambda *_: True, 1.0)
        self.assertEqual((route.objective, route.target), ("collect", ball))
        self.assertEqual(no_wall.objective, "support")
        self.assertLess(no_wall.target[1], ball[1])

    def test_later_goal_frame_can_resolve_a_misread_account_name(self):
        observer = GoalObserver("BOT 2")
        observer.score = observer.goal_score = (1, 0)
        observer.goal_at = 1.0
        view = np.zeros((456, 960, 3), dtype=np.uint8)
        texts = ("BOT Z marcou um gol!", "BOT Z marcou um gol!", "BOT 2 marcou um gol!")
        readings = [Mock(result=Mock(return_value=(goal_actor(text), text))) for text in texts]
        with patch("phone_goals._OCR.submit", side_effect=readings) as read:
            for number in range(3):
                observer.observe(SimpleNamespace(raw=view, number=number, timestamp=1.0 + number / 3), view, False)
        self.assertEqual(read.call_count, 3)
        self.assertEqual(observer.count(), 1)
        self.assertEqual(observer.evidence[(1, 0)][1]["frame"], 2)

    def test_trio_requires_a_verified_kill_and_no_death(self):
        result = {"mode": TRIO, "result": "1st", "confirmed": True,
                  "statistics": {"eliminations": 1, "deaths": 0}, "statistics_confirmed": True}
        self.assertEqual(quality_failure(result), "")
        for change in ({"result": "2nd"}, {"statistics_confirmed": False}, {"respawns_seen": 1},
                       {"statistics": {"eliminations": 0, "deaths": 0}},
                       {"statistics": {"eliminations": 2, "deaths": 1}}):
            self.assertTrue(quality_failure({**result, **change}))

    def test_result_card_totals_require_agreement_between_numeric_reads(self):
        region = np.zeros((26, 62, 3), np.uint8)
        records = [{"text": "11 264", "confidence": 0.83}]
        with (patch("phone_trophies._recognize_mask", side_effect=("11264", "7264")),
              patch("phone_trophies.extract_all_text_boxes", return_value=records),
              patch("phone_trophies._read_number", return_value="71264")):
            self.assertEqual(_read_card_amount(region), 11264)
            self.assertIsNone(_read_card_amount(region))

    def test_defeat_statistics_use_the_narrower_team_card_columns(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        frame[11:39, 796:875] = (22, 115, 232)
        frame[14:22, 805:853] = 255
        frame[14:53, 12:57] = (155, 0, 6)
        self.assertEqual(_result_card_layout(frame), ((109, 320), (232, 320), (354, 320)))
        frame[14:53, 12:57] = (13, 72, 232)
        self.assertEqual(_result_card_layout(frame), ((128, 314), (263, 314), (397, 314)))

    def test_trio_damage_uses_extra_health_and_damage_when_cubes_are_visible(self):
        view = np.zeros((456, 960, 3), np.uint8)
        position = (480, 233)
        cv2.fillConvexPoly(view, np.array([(466, 139), (473, 146), (466, 153), (459, 146)]), (226, 207, 68))
        view[141:151, 481:486] = (50, 238, 53)
        badge = _cube_badge_digits(view, position)
        self.assertIsNotNone(badge)
        vision = CombatVision(load_catalog())
        profile = vision.catalog.get("El Primo")
        vision.own.position, vision.own.profile = position, profile
        vision.own.full_hp, vision.own.fraction = 14_100, 1.0

        plain = vision._fighter(vision.own, 10, 9)
        boosted = vision._fighter(vision.own, 10, 9, cube_badge=badge)
        self.assertEqual((plain.maximum_health(profile, 9), plain.cubes), (11_700, 0))
        self.assertEqual((boosted.maximum_health(profile, 9), boosted.cubes), (14_100, 6))
        target = Fighter((480, 170))
        normal = forecast(profile.attack, position, target, 9, 1, 32, lambda *_: True)
        hit = forecast(profile.attack, position, target, 9, 1, 32, lambda *_: True,
                       damage_multiplier=boosted.damage_multiplier)
        self.assertAlmostEqual(hit.damage, normal.damage * 1.6)

        vision.own.full_hp = None
        for now, expected in ((11.0, 0), (12.0, 6)):
            future = Mock(result=Mock(return_value=({(0, "cubes"): 6}, None, None)))
            vision.pending = (vision.generation, "numbers", now, ((0, 1.0),), future)
            vision.collect(now)
            self.assertEqual(vision._fighter(vision.own, now, 9, cube_badge=badge).cubes, expected)

    def test_ash_can_send_the_super_to_a_reachable_enemy_when_ammo_is_empty(self):
        profile = load_catalog().get("Ash")
        own = Fighter((683, 267), (profile,), (5,), ammo=(0, 0), super="ready")
        rival = Fighter((695, 185), super="unready")
        field = CombatFrame(own, (rival,), (), (0, 0), 60)
        clear = lambda *_: True

        self.assertEqual(decide(field, None, 32, clear, clear).action, "super")
        blocked = lambda origin, target: origin != target
        self.assertNotEqual(decide(field, None, 32, clear, blocked).action, "super")

    def test_ash_drops_rats_short_when_they_can_reach_an_enemy_beyond_throw_range(self):
        profile = load_catalog().get("Ash")
        own = Fighter((616, 278), (profile,), (5,), fraction=0.80, ammo=(0, 0), super="ready")
        rival = Fighter((481, 163), super="unready")
        field = CombatFrame(own, (rival,), (), (0, 0), 60)
        clear = lambda *_: True
        chase_blocked = lambda origin, target: origin == target or target != rival.position

        action = decide(field, None, 32, clear, clear)
        self.assertEqual(action.action, "super")
        self.assertAlmostEqual(action.target[0], 499, delta=2)
        self.assertAlmostEqual(action.target[1], 178, delta=2)
        self.assertNotEqual(decide(field, None, 32, clear, chase_blocked).action, "super")

    def test_thrower_attacks_from_cover_if_the_rival_will_reach_the_ball_first(self):
        barley = load_catalog().get("Barley")
        own = Fighter((560, 270), (barley,), (2,), fraction=1.0, ammo=(3, 3))
        rival = Fighter((557, 107), super="unready")
        allies = (Fighter((318, 266)), Fighter((547, 276)))
        plan = BallPlan("Buscando a bola", (480, 167), objective="collect")
        field = CombatFrame(own, (rival,), allies, (0, 0), 148)
        clear = lambda *_: True

        action = decide(field, plan, 32, clear, clear)

        self.assertEqual(action.action, "attack")
        self.assertEqual(action.reason, "Arremessando antes de disputar a bola")
        self.assertNotEqual(action.move, plan.target)

    def test_trio_statistics_retries_a_blurry_card_and_requires_distinct_frames(self):
        stage = StageManager.__new__(StageManager)
        stage.runtime_control = SimpleNamespace(validation=True)
        stage.match_statistics = {}
        stage.match_statistics_confirmed = False
        stage.match_statistics_frame = None
        stage._sleep_interruptible = lambda _: False
        frames = [SimpleNamespace(raw=object(), game=object(), number=number) for number in (1, 2, 2, 3)]
        stage.window_controller = SimpleNamespace(capture_frame=Mock(side_effect=frames))
        expected = {"eliminations": 1, "deaths": 0}
        read = Mock(side_effect=({"deaths": 0}, expected, {**expected, "damage": 9657}))

        stage._collect_phone_match_statistics(read, lambda _: True)

        self.assertEqual(read.call_count, 3)
        self.assertEqual([call.args[1] for call in read.call_args_list],
                         [frames[index].raw for index in (0, 1, 3)])
        self.assertTrue(stage.match_statistics_confirmed)
        self.assertEqual(stage.match_statistics, {**expected, "damage": 9657})
        self.assertIs(stage.match_statistics_frame, frames[-1].raw)

    def test_queue_counts_net_trophies_and_only_first_places(self):
        goal = {"goal_id": "a", "goal_kind": "trophies-earned"}
        records = [{"goal_id": "a", "mode": TRIO, "confirmed": True, "trophy_delta": delta,
                    "result": place, "trophies_observed": True, "attempt_id": f"r{index}"}
                   for index, (place, delta) in enumerate([("1st", 12), ("2nd", 4), ("4th", -5)])]
        records.append({**records[-1], "attempt_id": "unread", "trophies_observed": False})
        self.assertEqual(queue_progress(goal, records, TRIO), (11, 1))
        self.assertEqual(queue_progress(goal, [*records, {"goal_id": "a", "mode": TRIO,
                                                         "trophy_adjusts": "unread", "trophy_delta": -5}], TRIO), (6, 0))
        self.assertEqual(queue_progress({**goal, "goal_kind": "wins"}, records, TRIO), (1, 0))
        self.assertEqual(queue_progress(goal, records, BALL), (0, 0))
        self.assertEqual(queue_progress({"type": "trophies", "trophies": 123}, records, TRIO), (123, 0))

    def test_usb_play_again_requires_the_label_on_the_yellow_button(self):
        class Usb:
            replay_button_region = (1240, 940, 302, 114)

        stage = StageManager.__new__(StageManager)
        stage.window_controller = Usb()
        frame = np.full((540, 960, 3), (246, 182, 18), dtype=np.uint8)
        with patch("stage_manager.extract_text_strings", return_value=["Jogar de Novo"]):
            self.assertTrue(stage.is_play_again_button_visually_available(frame))
        with patch("stage_manager.extract_text_strings", return_value=["Jogar de Novvo"]):
            self.assertTrue(stage.is_play_again_button_visually_available(frame))
        with patch("stage_manager.extract_text_strings", return_value=["Sair"]):
            self.assertFalse(stage.is_play_again_button_visually_available(frame))

    def test_solid_wall_intercepts_shot_and_bush_stays_off_projectile_layer(self):
        play = Play.__new__(Play)
        play.merge_wall_boxes = lambda boxes: boxes
        wall = (80, 40, 96, 72)
        bush = (42, 42, 65, 73)
        walls = play.map_object_boxes_for_classes({"wall": [wall], "bush": [bush]}, play.line_of_sight_map_object_classes())
        self.assertEqual(walls, [wall])
        self.assertTrue(BallControl._projectile_blocked(play, (20, 50), (105, 50), walls))
        self.assertFalse(BallControl._projectile_blocked(play, (20, 50), (67, 50), walls))

    def test_usb_wall_detection_overlaps_entities_only_when_no_player_crop_is_needed(self):
        class Usb:
            brawl_ball_vision = True

        play = Play.__new__(Play)
        play.window_controller = Usb()
        play.close_tile_detector_enabled = False
        frame = object()
        started_walls = threading.Event()
        result = {"player": [object()]}
        walls = {"wall": [object()]}

        def detect_entities(_frame):
            self.assertTrue(started_walls.wait(1))
            return result

        def detect_walls(_frame):
            started_walls.set()
            return walls

        play.get_main_data = detect_entities
        play.get_tile_data = detect_walls
        self.assertEqual(play._detect_entities_and_walls(frame), (result, walls))
        play.close_tile_detector_enabled = True
        play.get_tile_data = Mock(return_value=walls)
        self.assertEqual(play._detect_entities_and_walls(frame), (result, walls))
        play.get_tile_data.assert_called_once_with(frame, result["player"])

    def test_off_screen_ball_routes_through_own_goal_mouth_before_turning(self):
        view = np.zeros((456, 960, 3), np.uint8)
        view[203:336, 78:369] = (33, 104, 231)
        view[203:336, 592:880] = (33, 104, 231)
        wall = (369, 206, 432, 246)
        clear = lambda origin, destination: not Play.walls_block_swept_circle(origin, destination, 12, [wall])
        strategy = BrawlBallStrategy()
        hint = (309, 46)
        with patch("brawl_ball.locate_forward_ball_hint", return_value=hint):
            first = strategy.decide(view, (384, 275), [], [], clear, 4)
            second = strategy.decide(view, (480, 275), [], [], clear, 5)
            outside = strategy.decide(view, (480, 193), [], [], clear, 6)
        self.assertEqual(first.objective, "hint")
        self.assertEqual(first.target, (480, 275))
        self.assertEqual(second.target, (480, 155))
        self.assertEqual(outside.target, hint)

    def test_exit_uses_a_clear_side_and_keeps_it_until_through_the_goal(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        walls = [(459, 136, 532, 171), (526, 203, 595, 248)]
        clear = lambda origin, destination: not Play.walls_block_swept_circle(origin, destination, 13, walls)
        strategy = BrawlBallStrategy()
        hint = (376, 48)
        with (patch("brawl_ball._own_goal_mouth", side_effect=[(481, 204), (481, 217), (481, 217)]),
              patch("brawl_ball.locate_forward_ball_hint", return_value=hint)):
            before = strategy.decide(frame, (480, 301), [], [], clear, 4)
            walls.clear()  # A passing brawler can briefly obscure the barrel.
            in_opening = strategy.decide(frame, (453, 223), [], [], clear, 4.5)
            outside = strategy.decide(frame, (417, 201), [], [], clear, 5)

        self.assertEqual(before.target, (433, 156))
        self.assertEqual(in_opening.target, (433, 169))
        self.assertEqual(outside.target, hint)

    def test_after_respawning_can_leave_the_goal_without_a_ball_marker(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        wall = (514, 230, 558, 276)
        clear = lambda origin, destination: not Play.walls_block_swept_circle(origin, destination, 12, [wall])
        with (patch("brawl_ball._own_goal_mouth", return_value=(480, 203)),
              patch("brawl_ball.locate_ball", return_value=None),
              patch("brawl_ball.locate_forward_ball_hint", return_value=None)):
            plan = BrawlBallStrategy().decide(frame, (536, 305), [], [(499, 185)], clear, 4)
            threatened = BrawlBallStrategy().decide(frame, (536, 305), [], [(490, 305)], clear, 5)
        self.assertEqual(plan.target, (480, 305))
        self.assertEqual(plan.objective, "hint")
        self.assertIsNone(threatened)

    def test_native_ball_pixels_are_kept_with_stretched_control_coordinates(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        with patch("brawl_ball.locate_ball", return_value=(763, 202)) as detect:
            plan = BrawlBallStrategy().decide(
                frame, (725, 270), [], [], lambda *_: True, 4, coordinate_shape=(540, 960)
            )
        self.assertIs(detect.call_args.args[0], frame)
        self.assertEqual(plan.objective, "collect")
        self.assertEqual(plan.target[0], 763)
        self.assertAlmostEqual(plan.target[1], 202 * 540 / 456)

    def test_off_screen_marker_overrides_an_effect_that_looks_like_our_ball(self):
        view = np.zeros((456, 960, 3), np.uint8)
        player = (480, 250)
        hint = (350, 47)
        strategy = BrawlBallStrategy()
        with (patch("brawl_ball.locate_ball", return_value=(481, 248)),
              patch("brawl_ball.locate_forward_ball_hint", return_value=hint)):
            for now in (1.0, 1.3):
                plan = strategy.decide(view, player, [], [], lambda *_: True, now)
                self.assertFalse(plan.holding)
                self.assertEqual(plan.target, hint)

    def test_possession_border_survives_a_partly_covered_bottom_edge(self):
        view = np.zeros((456, 960, 3), np.uint8)
        glow = (82, 204, 255)
        view[427:453, 680:860] = glow
        view[220:338, :10] = glow
        view[221:339, -10:] = glow
        with patch("brawl_ball.has_brawl_ball_scoreboard", return_value=True):
            self.assertTrue(shows_own_possession(view))
            view[221:339, -10:] = 0
            self.assertFalse(shows_own_possession(view))

    def test_carrier_keeps_possession_while_healing_without_nearby_threats(self):
        view = np.zeros((456, 960, 3), np.uint8)
        player = (502, 238)
        strategy = BrawlBallStrategy()
        with (patch("brawl_ball.read_own_health", return_value=0.52),
              patch("brawl_ball.locate_ball", return_value=(508, 227)),
              patch("brawl_ball.shows_own_possession", return_value=True)):
            plan = strategy.decide(view, player, [], [], lambda *_: True, 4)
        self.assertTrue(plan.holding)
        self.assertFalse(plan.kick)
        self.assertLess(plan.target[1], player[1])

    def test_deeper_blue_possession_requires_falloff_on_both_screen_edges(self):
        view = np.zeros((456, 960, 3), np.uint8)
        blue = (73, 150, 250)
        view[427:453, 680:860] = blue
        view[155:322, :11] = blue
        view[160:325, -11:] = blue
        with patch("brawl_ball.has_brawl_ball_scoreboard", return_value=True):
            self.assertTrue(shows_own_possession(view))
            view[160:325, -47:-26] = blue
            self.assertFalse(shows_own_possession(view))

    def test_possession_border_needs_ball_evidence_when_brawlers_overlap(self):
        view = np.zeros((456, 960, 3), np.uint8)
        player, ally = (566, 225), (535, 236)
        with (patch("brawl_ball.locate_ball", return_value=None),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=(480, 72, 160))):
            strategy = BrawlBallStrategy()
            for now in (1.0, 1.3):
                plan = strategy.decide(view, player, [ally], [], lambda *_: True, now)
                self.assertFalse(plan and plan.holding)

            # The global tracker can miss a partially occluded sprite, while the
            # close match still sees its pink body, white glint and outer arc.
            ball = (558, 207)
            cv2.circle(view, ball, 14, (183, 74, 150), -1)
            cv2.circle(view, ball, 5, (240, 248, 255), -1)
            cv2.ellipse(view, ball, (24, 24), 0, 12, 142, (255, 255, 255), 4)
            for now in (1.6, 1.9):
                plan = strategy.decide(view, player, [ally], [], lambda *_: True, now)
                self.assertTrue(plan.holding)
            self.assertEqual(plan.objective, "goal")
            self.assertTrue(plan.kick)
            self.assertEqual(plan.aim_origin, ball)

    def test_carrier_uses_open_flank_instead_of_forced_pass_when_straight_lane_is_blocked(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        player = (489, 272)
        wall = (445, 117, 482, 164)
        clear = lambda origin, destination: not Play.walls_block_swept_circle(origin, destination, 12, [wall])
        self.assertFalse(clear(player, (489, 171)))
        with (patch("brawl_ball.read_own_health", return_value=0.95),
              patch("brawl_ball.locate_ball", return_value=(493, 225)),
              patch("brawl_ball.shows_own_possession", return_value=True)):
            plan = BrawlBallStrategy().decide(
                frame, player, [(567, 205), (606, 280)], [], clear, 4, coordinate_shape=(540, 960)
            )
        self.assertTrue(plan.holding)
        self.assertFalse(plan.kick)
        self.assertGreater(plan.target[0], player[0])
        self.assertLess(plan.target[1], 180)
        self.assertTrue(clear(player, plan.target))

    def test_goal_shot_uses_open_side_when_an_ally_is_near_the_center_line(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        player = (607.5, 228.4)
        goal = (476.5, 75, 210)
        teammates = [(475.5, 114.4), (492, 222.1)]
        with (patch("brawl_ball.locate_away_goal", return_value=goal),
              patch("brawl_ball.locate_ball", return_value=(592, 223)),
              patch("brawl_ball.shows_own_possession", return_value=True)):
            plan = BrawlBallStrategy().decide(frame, player, teammates, [], lambda *_: True, 4)
        self.assertEqual(plan.objective, "goal")
        self.assertGreater(plan.target[0], goal[0] + 25)

    def test_hurt_carrier_keeps_cover_when_a_recent_rival_is_briefly_hidden(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        player, ball, rival = (499, 230), (492, 221), (541, 118)
        with (patch("brawl_ball.read_own_health", return_value=0.46),
              patch("brawl_ball.locate_ball", return_value=ball),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=None)):
            ordinary = BrawlBallStrategy().decide(frame, player, [], [], lambda *_: True, 4)
            covered = BrawlBallStrategy().decide(frame, player, [], [], lambda *_: True, 4,
                                                 enemy_motion=((rival, (0, 0)),))
        self.assertEqual(ordinary.objective, "advance")
        self.assertTrue(covered.holding)
        self.assertTrue(covered.defensive or covered.objective == "clear")

    def test_pale_wall_blocks_a_goal_lane_and_the_adjacent_bush_does_not(self):
        for top in (35, 94):
            with self.subTest(top=top):
                view = np.full((456, 960, 3), (49, 43, 93), np.uint8)
                view[top:top + 24, 373:434] = (223, 211, 251)
                view[top + 24:top + 42, 373:434] = (64, 65, 122)
                view[top:top + 42, 524:587] = (36, 165, 177)
                with patch("brawl_ball.has_brawl_ball_scoreboard", return_value=True):
                    walls = locate_pitch_walls(view)
                self.assertTrue(Play.walls_block_swept_circle((389, 235), (398, top + 20), 12, walls))
                self.assertFalse(Play.walls_block_swept_circle((550, 235), (550, top + 20), 12, walls))

    def test_carrier_can_open_a_scoring_angle_when_walls_block_the_direct_shot(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        player, goal = (389, 236), (480, 125, 214)
        walls = [(371, 93, 436, 136), (427, 174, 502, 208)]
        opponents = [(530, 59), (463.5, 105)]
        clear = lambda start, end: not Play.walls_block_swept_circle(start, end, 12, walls)
        with (patch("brawl_ball.locate_away_goal", return_value=goal),
              patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.read_own_health", return_value=1.0)):
            plan = BrawlBallStrategy().decide(frame, player, [], opponents, clear, 4)
        self.assertEqual(plan.label, "Abrindo ângulo para o chute")
        self.assertTrue(clear(player, plan.target))
        self.assertTrue(clear(plan.target, (521, 125)))
        self.assertFalse(plan.kick)

    def test_shot_checks_where_a_crossing_defender_can_reach(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        player, goal = (315.5, 233), (479.5, 69, 210)
        rival = (352.5, 116)
        teammate = (393, 218)
        walls = [(429, 117, 502, 152)]
        clear = lambda start, end: not Play.walls_block_swept_circle(start, end, 11, walls)
        with (patch("brawl_ball.locate_away_goal", return_value=goal),
              patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True)):
            static = BrawlBallStrategy().decide(frame, player, [teammate], [rival], clear, 4)
            tracked = BrawlBallStrategy().decide(frame, player, [teammate], [rival], clear, 4,
                                                 enemy_motion=((rival, (42.7, -42.6)),))
        self.assertEqual((static.objective, static.target), ("goal", (438.5, 69)))
        self.assertFalse(tracked.kick)

    def test_long_goal_attempt_closes_the_distance_only_when_it_is_safe_to_advance(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        player = (480, 261)
        goal = (480, 63, 210)
        with (patch("brawl_ball.read_own_health", return_value=1.0),
              patch("brawl_ball.locate_away_goal", return_value=goal),
              patch("brawl_ball.locate_ball", return_value=(475, 248)),
              patch("brawl_ball.shows_own_possession", return_value=True)):
            unopposed = BrawlBallStrategy().decide(frame, player, [], [], lambda *_: True, 4)
            contested = BrawlBallStrategy().decide(frame, player, [], [(580, 241)], lambda *_: True, 4)
        self.assertEqual(unopposed.objective, "advance")
        self.assertAlmostEqual(unopposed.target[1], 221)
        self.assertEqual(contested.objective, "goal")
        self.assertTrue(contested.kick)

    def test_normal_kick_can_use_the_measured_range_when_pressed(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        player = (480, 270)
        with (patch("brawl_ball.read_own_health", return_value=0.85),
              patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=(480, 55, 210))):
            plan = BrawlBallStrategy().decide(frame, player, [], [(570, 260)], lambda *_: True, 4)
        self.assertEqual((plan.objective, plan.kick), ("goal", True))

    def test_long_goal_shot_requires_a_charged_super_and_open_projectile_path(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        player, goal = (480, 310), (480, 55, 210)
        with (patch("brawl_ball.read_own_health", return_value=0.85),
              patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=goal)):
            short = BrawlBallStrategy().decide(frame, player, [], [], lambda *_: True, 4)
            charged = BrawlBallStrategy().decide(frame, player, [], [], lambda *_: True, 4,
                                                movement_clear=lambda *_: False, can_super_kick=True)
            walled = BrawlBallStrategy().decide(frame, player, [], [], lambda *_: False, 4,
                                               can_super_kick=True)

        self.assertFalse(short.kick)
        self.assertEqual((charged.objective, charged.target, charged.super_kick), ("goal", goal[:2], True))
        self.assertFalse(walled.kick)

    def test_goal_can_be_identified_between_the_two_ornamental_boards(self):
        frame = np.zeros((540, 960, 3), np.uint8)
        frame[109:139, 175:371] = (249, 180, 30)
        frame[109:139, 572:790] = (249, 180, 30)
        frame[140:205, 175:371] = (179, 18, 98)
        frame[140:205, 572:790] = (179, 18, 98)
        frame[248:266, 450:630] = (179, 18, 98)
        goal = locate_away_goal(frame)
        self.assertIsNotNone(goal)
        self.assertAlmostEqual(goal[0], 472, delta=3)
        self.assertGreater(goal[1], 200)
        frame[109:139] = 0
        self.assertIsNone(locate_away_goal(frame))

    def test_joined_boards_keep_the_goal_visible_near_the_top_edge(self):
        frame = np.full((456, 960, 3), (64, 52, 106), dtype=np.uint8)
        frame[:66, 245:374] = (245, 167, 35)
        frame[:66, 591:720] = (245, 167, 35)
        frame[66:109, 245:720] = (179, 18, 98)
        frame[79:97, 452:513] = (191, 125, 24)

        goal = locate_away_goal(frame)
        self.assertIsNotNone(goal)
        self.assertAlmostEqual(goal[0], 483, delta=2)
        self.assertAlmostEqual(goal[1], 96, delta=2)
        frame[79:97, 452:513] = (179, 18, 98)
        self.assertIsNone(locate_away_goal(frame))

    def test_goal_keeps_its_center_when_a_puddle_covers_the_lower_marker(self):
        frame = np.full((456, 960, 3), (64, 52, 106), dtype=np.uint8)
        for left, right in ((225, 368), (592, 735)):
            frame[:35, left:right] = (245, 167, 35)
            frame[35:64, left:right] = (179, 18, 98)
        frame[:16, 419:541] = (179, 18, 98)
        frame[16:23, 433:527] = (191, 125, 24)
        frame[38:76, 416:545] = (47, 126, 215)

        goal = locate_away_goal(frame)
        self.assertIsNotNone(goal)
        self.assertEqual(goal[0], 480)
        self.assertAlmostEqual(goal[1], 65, delta=2)
        frame[:23, 419:541] = (64, 52, 106)
        self.assertIsNone(locate_away_goal(frame))

    def test_goal_wings_can_confirm_the_opening_when_the_center_is_covered(self):
        frame = np.full((456, 960, 3), (64, 52, 106), dtype=np.uint8)
        for left, right in ((167, 375), (585, 790)):
            frame[31:55, left:right] = (245, 167, 35)
            frame[55:87, left:right] = (179, 18, 98)
        self.assertEqual(locate_away_goal(frame, include_span=True), (480, 92, 210))
        frame[31:55, 585:790] = (64, 52, 106)
        self.assertIsNone(locate_away_goal(frame))

    def test_close_goal_keeps_the_full_opening_below_joined_boards(self):
        floor, gold, pink = (64, 52, 106), (245, 167, 35), (179, 18, 98)
        frame = np.full((456, 960, 3), floor, dtype=np.uint8)
        frame[92:105, 151:809] = gold
        frame[140:148, 151:809] = pink
        for left, right in ((151, 371), (589, 809)):
            frame[105:140, left:right] = gold
            frame[148:180, left:right] = pink

        self.assertEqual(locate_away_goal(frame, include_span=True), (480, 185, 218))
        frame[105:140, 371:589] = gold
        self.assertIsNone(locate_away_goal(frame))

    def test_ball_carrier_moves_sideways_in_front_of_the_goal_board(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        player = (213, 224)
        with (patch("brawl_ball.read_own_health", return_value=1.0),
              patch("brawl_ball.locate_ball", return_value=player),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=(480, 192, 220))):
            plan = BrawlBallStrategy().decide(frame, player, [], [], lambda *_: True, 4)

        self.assertTrue(plan.holding)
        self.assertFalse(plan.kick)
        self.assertGreater(plan.target[0], player[0] + 60)
        self.assertGreaterEqual(plan.target[1], 216)

    def test_goal_shot_checks_the_ball_side_of_a_nearby_barrel(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        player, ball, goal = (653, 227), (674, 216), (479.5, 64, 209)
        barrels = [(651, 166, 688, 194)]

        def movement_clear(start, end):
            return not Play.walls_block_swept_circle(start, end, 12, barrels)

        def projectile_clear(start, end):
            return not BallControl._projectile_blocked(Play, start, end, barrels)

        rivals = [(337.5, 87), (686.5, 96)]
        with (patch("brawl_ball.read_own_health", return_value=0.8),
              patch("brawl_ball.locate_ball", return_value=ball),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=goal)):
            center_only = BrawlBallStrategy().decide(frame, player, [], rivals, movement_clear, 4)
            guarded = BrawlBallStrategy().decide(frame, player, [], rivals, movement_clear, 4,
                                                 projectile_clear=projectile_clear)

        self.assertTrue(center_only.kick)
        self.assertFalse(projectile_clear(ball, center_only.target))
        self.assertTrue(guarded.holding)
        self.assertFalse(guarded.kick and not projectile_clear(ball, guarded.target))

    def test_side_goal_shot_aims_beyond_the_front_from_the_ball(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        player, ball, goal = (650, 239), (660, 255), (480, 180, 219)
        clear = lambda *_: True
        with (patch("brawl_ball.read_own_health", return_value=0.9),
              patch("brawl_ball.locate_ball", return_value=ball),
              patch("brawl_ball.shows_own_possession", return_value=True),
              patch("brawl_ball.locate_away_goal", return_value=goal)):
            plan = BrawlBallStrategy().decide(frame, player, [], [], clear, 4, projectile_clear=clear)

        self.assertTrue(plan.kick)
        self.assertEqual(plan.aim_origin, ball)
        self.assertEqual(plan.target[1], 168)
        scene = CombatFrame(Fighter(player, ammo=(1, 1)), (), (), None, None)
        action = decide(scene, plan, 32, clear, clear)
        self.assertEqual((action.action, action.aim_origin), ("kick", ball))
        controller = BallControl()
        controller.latest = scene
        play = Mock(attack_min_interval=0.32)
        play.window_controller.width = 960
        controller.perform(play, action, {}, 4)
        play.angle_from_direction.assert_called_once_with(plan.target[0] - ball[0], plan.target[1] - ball[1])

    def test_crate_base_blocks_trajectory_and_adjacent_bush_does_not(self):
        frame = np.zeros((540, 960, 3), np.uint8)
        frame[120:137, 443:462] = (245, 185, 32)
        frame[137:161, 438:467] = (165, 27, 75)
        frame[191:235, 438:490] = (16, 157, 154)
        with patch("brawl_ball.has_brawl_ball_scoreboard", return_value=True):
            walls = locate_pitch_walls(frame)
        self.assertTrue(BallControl._projectile_blocked(Play, (350, 151), (550, 151), walls))
        self.assertFalse(BallControl._projectile_blocked(Play, (350, 212), (550, 212), walls))

    def test_low_crate_base_is_ignored_when_the_visible_tile_is_grass(self):
        hsv = np.zeros((50, 70, 3), dtype=np.uint8)
        x, top, width = 22, 13, 16
        hsv[top + 17:top + 21, x - 4:x + width + 4] = (18, 190, 142)
        self.assertGreaterEqual(_crate_base_coverage(hsv, x, top, width), .75)

        hsv[:top + 10, x:x + width] = (88, 160, 170)
        self.assertEqual(_crate_base_coverage(hsv, x, top, width), 0)

    def test_floor_chevron_keeps_the_identified_goal_mouth_open(self):
        frame = np.full((456, 960, 3), (64, 52, 106), dtype=np.uint8)
        for left, right in ((175, 371), (572, 790)):
            frame[82:105, left:right] = (249, 180, 30)
            frame[105:178, left:right] = (179, 18, 98)
        frame[154:169, 447:517] = (244, 178, 41)
        frame[170:181, 447:517] = (179, 18, 98)
        self.assertIsNotNone(locate_away_goal(frame))
        with patch("brawl_ball.has_brawl_ball_scoreboard", return_value=True):
            walls = locate_pitch_walls(frame)
        self.assertFalse(Play.walls_block_swept_circle((480, 124), (480, 211), 12, walls))

    def test_small_visible_star_barrel_blocks_the_ball_but_not_the_neighboring_bush(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        frame[185:199, 475:487] = (245, 185, 32)
        frame[199:215, 471:491] = (165, 27, 75)
        frame[153:218, 506:549] = (16, 157, 154)
        with patch("brawl_ball.has_brawl_ball_scoreboard", return_value=True):
            walls = locate_pitch_walls(frame)
        self.assertTrue(Play.walls_block_swept_circle((454, 232), (466, 135), 12, walls))
        self.assertFalse(Play.walls_block_swept_circle((526, 232), (526, 135), 12, walls))

    def test_barrel_pair_remains_solid_when_health_bar_hides_its_caps(self):
        frame = np.full((456, 960, 3), (53, 44, 111), dtype=np.uint8)
        frame[193:199, 630:682] = (151, 101, 37)
        frame[188:203, 638:647] = (151, 101, 37)
        frame[188:203, 662:673] = (151, 101, 37)
        frame[178:187, 630:637] = (166, 31, 99)
        frame[178:187, 676:682] = (166, 31, 99)
        frame[178:184, 640:648] = (241, 176, 31)
        frame[178:184, 668:675] = (241, 176, 31)
        frame[170:175, 632:679] = (78, 240, 93)
        frame[156:248, 550:595] = (16, 157, 154)
        with patch("brawl_ball.has_brawl_ball_scoreboard", return_value=True):
            walls = locate_pitch_walls(frame)
        self.assertTrue(Play.walls_block_swept_circle((654, 233), (480, 72), 12, walls))
        self.assertFalse(Play.walls_block_swept_circle((572, 259), (572, 141), 12, walls))

    def test_crate_row_extends_under_the_player_hud_but_stops_at_a_bush(self):
        frame = np.zeros((456, 960, 3), np.uint8)
        frame[169:182, 472:489] = (245, 185, 32)
        frame[182:192, 468:493] = (165, 27, 75)
        frame[192:204, 473:489] = (148, 91, 30)
        frame[192:204, 441:458] = (148, 91, 30)
        frame[189:196, 409:423] = (148, 91, 30)
        frame[162:206, 349:387] = (16, 157, 154)
        with patch("brawl_ball.has_brawl_ball_scoreboard", return_value=True):
            walls = locate_pitch_walls(frame, coordinate_shape=(540, 960))
        self.assertTrue(BallControl._projectile_blocked(Play, (414, 267), (414, 172), walls))
        self.assertFalse(BallControl._projectile_blocked(Play, (370, 267), (370, 172), walls))

    def test_offscreen_ball_indicator_never_reaches_the_combat_decision(self):
        play = Play.__new__(Play)
        play.adaptive_phone_frame = object()
        play.window_controller = Mock(height=540)
        play.adaptive_ball = SimpleNamespace(mode="active", game_mode=BALL, evaluate=Mock(return_value=None))
        play._ball_plan = Mock(return_value=None)
        play.get_player_pos = lambda position: position
        data = {"enemy": [(482, 23), (650, 142)]}
        play.loop("8bit", data, 0.0)
        self.assertEqual(data["enemy"], [(650, 142)])
        self.assertEqual(play.adaptive_ball.evaluate.call_args.args[1]["enemy"], [(650, 142)])

    def test_reserved_match_does_not_use_legacy_controls_before_pitch_confirmation(self):
        play = Play.__new__(Play)
        play.window_controller = Mock()
        play.adaptive_ball = SimpleNamespace(mode="shadow", policy="candidate", charge_at=None,
                                            update_state=Mock(return_value=False))
        worker = SimpleNamespace(get_latest_state=lambda: "match", rotation=SimpleNamespace(in_flight=object()))
        play.main(object(), "dynamike", worker, phone_frame=object())
        self.assertIsNone(play.adaptive_phone_frame)
        play.window_controller.stop_joystick.assert_called_once()

    def test_invitation_only_declines_after_verified_mute_for_the_same_sender(self):
        screenshot = np.zeros((456, 960, 3), np.uint8)
        controller = Mock(screenshot=Mock(side_effect=(None, screenshot)))
        with (patch("phone_dialog.get_phone_rating_later_button", return_value=None),
              patch("phone_dialog.get_phone_team_decline_button", return_value=(429, 286)),
              patch("phone_dialog._mute_state", side_effect=("unchecked", "checked"))):
            self.assertTrue(dismiss_phone_dialog(controller, screenshot, lambda: False))
        self.assertEqual([call.args for call in controller.click.call_args_list], [(658, 339), (429, 286)])
        controller.reset_mock()
        controller.screenshot = Mock(return_value=screenshot)
        with (patch("phone_dialog.get_phone_rating_later_button", return_value=None),
              patch("phone_dialog.get_phone_team_decline_button", side_effect=((429, 286), None)),
              patch("phone_dialog._mute_state", return_value="unchecked")):
            self.assertFalse(dismiss_phone_dialog(controller, screenshot, lambda: False))
        self.assertEqual([call.args for call in controller.click.call_args_list], [(658, 339)])
