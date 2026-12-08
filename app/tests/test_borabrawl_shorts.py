import asyncio
import fcntl
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import av
import numpy as np

from borabrawl_web.circuit_training import CircuitTraining
from borabrawl_web.live_training import encoder_requested, encoder_reservation, group_stopped
from borabrawl_web.shorts import Job, Publisher, Uploads
from borabrawl_web.shorts_boletim import BoletimPublisher, EDITORIAL_BUSY, quota_day
from borabrawl_web.shorts_config import DEFAULTS, ShortsPaths, status, today, validate_settings, video_id
from borabrawl_web.shorts_match import ShortsMatch
from borabrawl_web.shorts_media import AUDIO, HEADER, KEYFRAME, META, VIDEO, Clip, ClipBuffer, MediaPacket, render
from borabrawl_web.shorts_panel import ShortsPanel
from borabrawl_web.shorts_text import metadata
from borabrawl_web.shorts_youtube import YouTubeError, identity, valid_session
from circuit_policy import save_json


DESTINATION = "UC" + "w" * 22
SOURCE = "z" * 11
VIDEO_ID = "y" * 11
MATCH = {"id": "match-a", "brawler": "edgar", "map": "Arena", "mode": "brawl-ball"}
GOAL = {"kind": "goal", "label": "Gol da equipe", "at": 1018., "weight": 90}
SESSION = "https://www.googleapis.com/upload/youtube/v3/videos?upload_id=fixture"


class TemporaryPaths(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.paths = ShortsPaths(state=root / "state", config=root / "config", runtime=root / "run")


class ConfigurationTests(TemporaryPaths):
    def test_url_settings_and_secret_redaction(self):
        self.assertEqual(video_id(f"https://youtu.be/{SOURCE}?feature=share"), SOURCE)
        self.assertEqual(video_id(f"https://www.youtube.com/live/{SOURCE}"), SOURCE)
        for url in (f"http://youtube.com/live/{SOURCE}", f"https://youtube.com@other.example/live/{SOURCE}"):
            with self.assertRaises(ValueError):
                video_id(url)
        for draft in ({"daily_limit": 31}, {"min_seconds": 35, "max_seconds": 14}, {"title_pattern": "{brawler.__class__}"}):
            with self.assertRaises(ValueError):
                validate_settings(draft)
        save_json(self.paths.oauth, {"channel": {"id": DESTINATION}, "refresh_token": "secret"})
        save_json(self.paths.ledger, {"key": {"day": today(), "state": "confirmed", "channel": DESTINATION,
                                            "video": VIDEO_ID, "title": "Short", "updated": time.time(), "session": SESSION}})
        visible = json.dumps(status(self.paths))
        self.assertNotIn(SESSION, visible)
        self.assertNotIn("secret", visible)
        self.assertEqual(self.paths.oauth.stat().st_mode & 0o777, 0o600)

    def test_test_required_and_public_enabled_by_confirmation(self):
        panel = ShortsPanel("http://127.0.0.1:8765", self.paths)
        save_json(self.paths.oauth, {"channel": {"id": DESTINATION}, "refresh_token": "secret"})
        save_json(self.paths.settings, {**DEFAULTS, "audience": False})
        with self.assertRaisesRegex(ValueError, "Short privado"):
            panel._publication("activate", {"channel": DESTINATION, "confirmed": True})
        panel._publication("test", {})
        self.assertTrue(status(self.paths)["test"]["pending"])
        self.assertFalse(self.paths.read()["enabled"])
        save_json(self.paths.ledger, {"a": {"state": "confirmed", "test": True, "day": today(), "channel": DESTINATION,
                                          "video": VIDEO_ID, "updated": time.time()}})
        with self.assertRaises(ValueError):
            panel._publication("activate", {"channel": "other", "confirmed": True})
        panel._publication("activate", {"channel": DESTINATION, "confirmed": True})
        self.assertTrue(self.paths.read()["enabled"])
        self.assertEqual(self.paths.read()["visibility"], "public")
        self.assertFalse(self.paths.test.exists())

    def test_existing_editorial_channel_rejected(self):
        row = {"id": DESTINATION, "snippet": {"title": "Outro nome", "customUrl": "@changed"}}
        with patch("borabrawl_web.shorts_youtube._get", side_effect=[[row], [{"id": DESTINATION}]]):
            with self.assertRaisesRegex(YouTubeError, "Boletim"):
                identity("test")
        self.assertTrue(valid_session(SESSION))
        self.assertFalse(valid_session(SESSION.replace("www.googleapis.com", "outside.example")))


class SharedPublisherTests(TemporaryPaths):
    def setUp(self):
        super().setUp()
        root = self.paths.config.parent
        self.editorial_oauth = root / "editor-oauth.json"
        self.editorial_lock = root / "operation.lock"
        self.editorial_lock.touch()
        self.client_id = "fixture-client.apps.googleusercontent.com"
        self.editorial = {"client_id": self.client_id, "client_secret": "fixture-secret", "refresh_token": "editor-grant"}
        self.grant = {"client_id": self.client_id, "provider": "boletim", "refresh_token": "brawl-grant",
                      "channel": {"id": DESTINATION}}
        save_json(self.editorial_oauth, self.editorial)
        save_json(self.paths.shared_publisher, {
            "source": str(root), "credentials": str(self.editorial_oauth), "lock": str(self.editorial_lock),
        })

    def test_priority_observes_editorial_lock_without_acquiring_it(self):
        publisher = BoletimPublisher.for_paths(self.paths)
        self.assertIsNone(publisher.wait_reason())
        with self.editorial_lock.open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual(publisher.wait_reason(), EDITORIAL_BUSY)
        self.assertIsNone(publisher.wait_reason())

    def test_shared_oauth_requires_new_grant_and_disconnect_affects_only_brawl(self):
        publisher = BoletimPublisher.for_paths(self.paths)
        panel = ShortsPanel("http://127.0.0.1:8765", self.paths)
        with patch("borabrawl_web.shorts_boletim.publisher_engine"), patch("borabrawl_web.shorts_panel.revoke") as revoke:
            self.assertNotIn("refresh_token", publisher.client())
            with self.assertRaisesRegex(YouTubeError, "separadamente"):
                publisher.client(self.editorial)
            save_json(self.paths.oauth, self.grant)
            view = panel._view()
            self.assertEqual(view["provider"], "boletim")
            self.assertEqual(view["channel"]["id"], DESTINATION)
            self.assertNotIn("fixture-secret", json.dumps(view))
            request = SimpleNamespace(can_read_body=False, match_info={"action": "disconnect"})
            self.assertEqual(asyncio.run(panel.short_action(request)).status, 200)
            revoke.assert_not_called()
        self.assertFalse(self.paths.oauth.exists())
        self.assertEqual(json.loads(self.editorial_oauth.read_text()), self.editorial)

    def test_shared_quota_counts_failed_inserts_and_survives_worker_restart(self):
        shared = BoletimPublisher.for_paths(self.paths)
        app = Publisher(self.paths)
        app.shared, app.settings = shared, {**DEFAULTS, "daily_limit": 2}
        app.uploads.set("a", state="rejected", project_day=quota_day())
        self.assertFalse(app._quota())
        app.uploads.set("b", state="rejected", project_day=quota_day())
        self.assertTrue(app._quota())
        app._block_quota()
        restarted = Publisher(self.paths)
        restarted.shared, restarted.settings = shared, DEFAULTS
        self.assertTrue(restarted._quota())
        with patch("borabrawl_web.shorts.quota_day", return_value="2100-01-01"):
            self.assertFalse(restarted._quota())


class PausingTests(TemporaryPaths):
    def test_encoder_waits_for_pool_and_manual_pause_survives(self):
        disk = patch("borabrawl_web.circuit_training.shutil.disk_usage", return_value=SimpleNamespace(free=6 * 1024**3))
        disk.start()
        self.addCleanup(disk.stop)
        runtime = CircuitTraining(self.paths.state, self.paths.state / "matches.jsonl",
                                  persistent=True, live_root=self.paths.state)
        command = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); print('ready', flush=True); time.sleep(60)"
        child = subprocess.Popen([sys.executable, "-c", command], start_new_session=True, stdout=subprocess.PIPE, text=True)
        error = []
        entered, exit_live = threading.Event(), threading.Event()

        def live():
            try:
                with encoder_reservation(self.paths.state, timeout=3):
                    entered.set()
                    exit_live.wait(3)
            except RuntimeError as exc:
                error.append(str(exc))

        thread = threading.Thread(target=live)
        try:
            self.assertEqual(child.stdout.readline().strip(), "ready")
            self.assertTrue(runtime._permit.acquire())
            runtime._process, runtime._workers, runtime._phase = child, 2, "training"
            thread.start()
            deadline = time.monotonic() + 2
            while not encoder_requested(self.paths.state) and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(encoder_requested(self.paths.state))
            self.assertFalse(entered.is_set())
            while not entered.is_set() and time.monotonic() < deadline:
                runtime.tick()
                entered.wait(.02)
            self.assertTrue(entered.is_set(), error)
            self.assertTrue(group_stopped(child.pid))
            self.assertEqual(runtime.runtime_status()["phase"], "paused-live")
            self.assertEqual(runtime.runtime_status()["workers"], 0)
            exit_live.set()
            thread.join(3)
            runtime.tick(paused=True)
            self.assertEqual(runtime.runtime_status()["phase"], "paused")
            self.assertTrue(group_stopped(child.pid))
            # Set the matching idle worker count so this tick resumes the same group.
            save_json(runtime.path / "worker_limits.json", {"idle": 2})
            runtime.tick()
            self.assertEqual(runtime.runtime_status()["phase"], "training")
            self.assertFalse(group_stopped(child.pid))
        finally:
            exit_live.set()
            if thread.ident:
                thread.join(3)
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
            runtime.close()
            child.stdout.close()


class CaptureTests(unittest.TestCase):
    def test_negative_scene_stops_positive_combat_evidence(self):
        scene = ShortsMatch()
        scene.start("brawl-ball", "edgar", "Arena")
        adaptive = SimpleNamespace(in_match=True, latest=SimpleNamespace(own=SimpleNamespace(fraction=.9)),
                                   goals=SimpleNamespace(score=(1, 0), goal_score=(1, 0), goal_at=1018., evidence={}))
        scene.observe(adaptive, 1018.2)
        self.assertEqual(scene.snapshot()["events"][0]["label"], "Gol da equipe")
        scene.gate("lobby", 1018.5)
        scene.observe(adaptive, 1018.3)
        self.assertEqual(scene.snapshot()["approved"], 0.)
        adaptive.goals.score = (2, 0)
        scene.observe(adaptive, 1018.7)
        self.assertEqual(scene.snapshot()["approved"], 0.)

    def test_only_verified_span_can_become_one_clip_per_match(self):
        clips = []
        buffer = ClipBuffer(clips.append)
        epoch = bytes(range(16))
        settings = {**DEFAULTS, "min_seconds": 10}
        seq = 0

        def send(kind, t, payload, stamp=0):
            nonlocal seq
            seq += 1
            buffer.accept(HEADER.pack(epoch, seq, kind, t, stamp) + payload, epoch.hex(), settings)

        def signal_state(allowed, events=(), result=None):
            send(META, 0., json.dumps({"allowed": allowed, "match": MATCH, "video": "01", "audio": "01",
                                      "events": events, "result": result}).encode())

        signal_state(False)
        send(KEYFRAME, 0., b"lobby", 1000.)
        signal_state(True)
        for t in range(1, 23):
            send(KEYFRAME if t % 2 else VIDEO, float(t), b"game", 1000. + t)
            send(AUDIO, t + .01, b"audio")
        signal_state(True, [GOAL])
        signal_state(False, [GOAL], {"match": "match-a", "victory": True, "at": 1023.})
        send(KEYFRAME, 24., b"rewards", 1024.)
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].event["kind"], "goal")
        self.assertEqual({p.data for p in clips[0].packets}, {b"game", b"audio"})
        self.assertLess(clips[0].end, 22.)

    def test_render_vertical_with_inline_h264_and_synchronized_internal_audio(self):
        packets = []
        video = av.CodecContext.create("libx264", "w")
        video.width, video.height, video.pix_fmt, video.time_base = 160, 90, "yuv420p", Fraction(1, 30)
        video.options = {"preset": "ultrafast", "tune": "zerolatency"}
        video.open()
        audio = av.CodecContext.create("aac", "w")
        audio.sample_rate, audio.layout, audio.format = 44100, "stereo", "fltp"
        audio.time_base = Fraction(1, 44100)
        audio.open()
        headers = video.extradata or b"", audio.extradata
        self.assertEqual(headers[0], b"")
        image = np.full((90, 160, 3), 165, np.uint8)
        tone = np.sin(np.arange(1024) * (2 * np.pi * 440 / 44100)) * .4
        samples = np.stack([tone, tone]).astype(np.float32)

        def capture(encoded, audio_packet):
            for packet in encoded:
                pts = float(packet.pts * packet.time_base)
                if pts >= 0:
                    kind = AUDIO if audio_packet else KEYFRAME if packet.is_keyframe else VIDEO
                    packets.append(MediaPacket(kind, pts, 1000 + pts, bytes(packet)))

        for index in range(30):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 30)
            capture(video.encode(frame), False)
        for index in range(43):
            frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="stereo")
            frame.sample_rate, frame.time_base, frame.pts = 44100, Fraction(1, 44100), index * 1024
            capture(audio.encode(frame), True)
        capture(video.encode(None), False)
        capture(audio.encode(None), True)
        self.assertTrue(packets[0].data.startswith(b"\x00\x00\x00\x01"))
        clip = Clip(MATCH, GOAL, None, tuple(sorted(packets, key=lambda p: p.pts)), *headers, 0., 1., "fixture")
        result = render(clip)
        with av.open(io.BytesIO(result)) as video_file:
            video, audio = video_file.streams.video[0], video_file.streams.audio[0]
            self.assertEqual((video.width, video.height), (720, 1280))
            self.assertLess(abs(float(video.duration * video.time_base - audio.duration * audio.time_base)), .07)
            frame = next(video_file.decode(video=0)).to_ndarray(format="rgb24")
            self.assertLess(frame[0, 360].max(), 3)
            self.assertGreater(frame[640, 360].min(), 155)
        with av.open(io.BytesIO(result)) as audio_file:
            self.assertGreater(max(np.abs(f.to_ndarray()).max() for f in audio_file.decode(audio=0)), .1)
        with patch("borabrawl_web.shorts_text.local_model", side_effect=ValueError):
            title, description, source = metadata(clip, f"https://www.youtube.com/watch?v={SOURCE}", DEFAULTS)
        self.assertIn("Gol da equipe", title)
        self.assertIn(SOURCE, description)
        self.assertEqual(source, "template")


class UploadTests(unittest.IsolatedAsyncioTestCase):
    async def test_interrupted_upload_continues_same_session(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = ShortsPaths(state=root / "state", config=root / "config", runtime=root / "run")
            app = Publisher(paths)
            app.settings = {**DEFAULTS, "enabled": True, "audience": False}
            app.healthy = True
            clip = Clip(MATCH, GOAL, None, (), b"", b"", 0, 15, "fixture")
            job = Job("clip", clip, SOURCE, DESTINATION, app.settings, None, time.time() + 50)
            youtube = Mock()
            youtube.channel = {"id": DESTINATION}
            youtube.begin.return_value = SESSION
            youtube.send.side_effect = [YouTubeError("network"), {"video": VIDEO_ID}]
            youtube.probe.return_value = {"offset": 10}
            youtube.verify.return_value = True
            app.youtube = youtube
            await app._send(job, youtube, b"x" * 24, "Lance", "Descrição")
            youtube.begin.assert_called_once()
            youtube.probe.assert_called_once_with(SESSION, 24)
            self.assertEqual([call.args[2] for call in youtube.send.call_args_list], [0, 10])
            self.assertEqual(app.uploads.rows["clip"]["state"], "confirmed")
            self.assertEqual(app.uploads.used(), 1)
            self.assertFalse(list(root.rglob("*.mp4")))

    async def test_quota_counts_reservations_and_final_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            book = Uploads(Path(folder) / "book.json")
            book.set("a", day=today(), state="sending")
            book.set("b", day=today(), state="confirmed")
            book.set("c", day=today(), state="expired")
            book.set("d", day="2000-01-01", state="confirmed")
            self.assertEqual(book.used(), 2)
