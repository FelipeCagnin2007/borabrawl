import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import cv2
import numpy as np

from borabrawl_web.live import AAC_RATE, FRAME_HEADER, GameFeed, LiveError, RTMPS_OPTIONS, YOUTUBE, load_key, publish, stream_to
from borabrawl_web.live_audio import AudioPipe, RATE, SAMPLES, SILENCE, silent_usb_audio


class LiveTests(unittest.TestCase):
    def test_key_file_must_be_private(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "key"
            path.write_text("demo-key-0000", encoding="ascii")
            path.chmod(0o644)
            with self.assertRaises(LiveError):
                load_key(path)
            path.chmod(0o600)
            self.assertEqual(load_key(path), "demo-key-0000")

    def test_feed_replaces_landscape_with_waiting_after_portrait(self):
        feed = GameFeed()
        feed.receive(FRAME_HEADER.pack(1, 960, 456) + b"landscape")
        self.assertEqual(feed.latest[1], b"landscape")
        feed.receive(FRAME_HEADER.pack(2, 456, 960) + b"portrait")
        self.assertIsNone(feed.latest)

    @patch("borabrawl_web.live.stream_to")
    @patch("borabrawl_web.live.av.open")
    def test_stream_name_goes_in_the_rtmps_path(self, open_output, encode):
        feed, stop = GameFeed(), threading.Event()
        publish(feed, stop, "demo-key-0000")

        open_output.assert_called_once_with(f"{YOUTUBE}/demo-key-0000", mode="w", format="fifo",
                                            options=RTMPS_OPTIONS)
        self.assertIs(encode.call_args.args[1], feed)

    def test_output_is_letterboxed_h264_with_silent_aac(self):
        feed, stop = GameFeed(), threading.Event()
        image = np.full((456, 960, 3), 120, np.uint8)
        _, jpeg = cv2.imencode(".jpg", image)
        feed.receive(FRAME_HEADER.pack(1, 960, 456) + jpeg.tobytes())
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "live.flv")
            with av.open(path, mode="w", format="flv") as output:
                stream_to(output, feed, stop, stop.set)
            with av.open(path) as recording:
                stream = recording.streams.video[0]
                self.assertEqual((stream.width, stream.height, stream.codec_context.name), (1280, 720, "h264"))
                pixels = next(recording.decode(video=0)).to_ndarray(format="bgr24")
                self.assertLess(pixels[0, 640].max(), 5)
                self.assertGreater(pixels[360, 640].min(), 100)
            with av.open(path) as recording:
                stream = recording.streams.audio[0]
                self.assertEqual((stream.codec_context.name, stream.codec_context.sample_rate), ("aac", AAC_RATE))
                self.assertEqual(np.abs(next(recording.decode(audio=0)).to_ndarray()).max(), 0)

    def test_aac_encodes_the_internal_audio_while_the_game_is_in_focus(self):
        feed, stop = GameFeed(), threading.Event()
        _, jpeg = cv2.imencode(".jpg", np.zeros((456, 960, 3), np.uint8))
        feed.receive(FRAME_HEADER.pack(1, 960, 456) + jpeg.tobytes())
        source = AudioPipe()
        source.latest_at = time.monotonic()
        tone = np.sin(np.arange(SAMPLES) * (2 * np.pi * 440 / RATE)) * 7000
        stereo = np.repeat(tone[:, None], 2, axis=1).astype("<i2").tobytes()
        source.pcm.extend([(source.latest_at, stereo)] * 12)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "live.flv")
            with av.open(path, mode="w", format="flv") as output:
                stream_to(output, feed, stop, stop.set, source)
            with av.open(path) as recording:
                self.assertGreater(max(np.abs(frame.to_ndarray()).max() for frame in recording.decode(audio=0)), 0.1)

    def test_audio_buffer_discards_samples_when_the_game_leaves_focus(self):
        source = AudioPipe()
        source.latest_at = time.monotonic()
        source.pcm.append((source.latest_at, b"\x03" * len(SILENCE)))
        self.assertEqual(source.block(False), SILENCE)
        self.assertEqual(source.block(True), SILENCE)

    def test_safe_usb_route_requires_muted_speaker_and_media_only_policy(self):
        audio = ("- STREAM_MUSIC:\n   Current: 1 (earpiece): 0\\0, 2 (speaker): 0\\0, "
                 "8000 (remote_submix): 15\\150\n   Devices: remote_submix\n- STREAM_ALARM:\n")
        policy = ("    mZenMode=ZEN_MODE_IMPORTANT_INTERRUPTIONS\n"
                  "    mConsolidatedPolicy=NotificationManager.Policy[priorityCategories=PRIORITY_CATEGORY_MEDIA,"
                  "priorityCallSenders=PRIORITY_SENDERS_STARRED,areChannelsBypassingDnd=false]\n")
        for stats, active_policy, expected in [
            (audio, policy, True),
            (audio.replace("(speaker): 0\\0", "(speaker): 3\\30"), policy, False),
            (audio.replace("Devices: remote_submix", "Devices: speaker"), policy, False),
            (audio, policy.replace("PRIORITY_CATEGORY_MEDIA,", "PRIORITY_CATEGORY_MEDIA,PRIORITY_CATEGORY_ALARMS,"), False),
        ]:
            with self.subTest(expected=expected, stats=stats, policy=active_policy):
                self.assertEqual(silent_usb_audio(lambda _, service, *args: stats if service == "audio" else active_policy),
                                 expected)
