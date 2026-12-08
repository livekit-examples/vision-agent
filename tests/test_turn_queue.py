import asyncio
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from livekit import api

from agent import open_public_turn
from caption_memory import CaptionMemory
from turn_queue import STANDARD, TurnQueue


class TestTurns(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.service = AsyncMock()
        self.room = SimpleNamespace(name="public", remote_participants={})
        self.stop = AsyncMock()
        self.queue = TurnQueue(
            self.room, self.service, AsyncMock(return_value=self.stop)
        )

    def join(self, identity, *, publisher=False):
        person = SimpleNamespace(
            identity=identity,
            sid="sid-" + identity,
            kind=STANDARD,
            attributes={},
            track_publications={},
            permissions=SimpleNamespace(
                can_publish=publisher, can_publish_data=publisher
            ),
        )
        self.room.remote_participants[identity] = person
        self.queue.join(person)
        return person

    def grants(self):
        return [
            (call.args[0].identity, call.args[0].permission.can_publish)
            for call in self.service.update_participant.await_args_list
        ]

    async def test_fifo_expiry_skip_disconnect_and_explicit_requeue(self):
        a = self.join("a")
        b = self.join("b")
        self.join("c")
        await self.queue.step()
        self.queue.request({"vision.queueRequest": "1"}, a)
        self.room.remote_participants.pop("b")
        self.queue.leave(b)
        self.queue.deadline = 0
        await self.queue.step()
        self.assertEqual(self.queue.active, "c")
        self.assertEqual(self.grants(), [("a", True), ("a", False), ("c", True)])
        self.stop.assert_awaited_once()
        self.queue.request({"vision.queueRequest": "2"}, a)
        self.queue.request({"vision.queueRequest": "3"}, a)
        self.room.remote_participants.pop("c")
        await self.queue.step()
        self.assertEqual(self.queue.active, "a")
        self.queue.deadline = 0
        await self.queue.step()
        self.assertFalse(self.queue.active)
        self.assertFalse(self.queue.waiting)

    async def test_pass_clears_captions_before_next_turn_in_same_room(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        db_path = Path(directory.name) / "memory.sqlite3"
        with patch.dict(os.environ, {"VISION_MEMORY_DB": str(db_path)}):
            memory = CaptionMemory()

            def record(room, caption):
                memory.record(
                    room=room,
                    caption=caption,
                    observed_at="2026-12-07T01:00:00+00:00",
                    frame=1,
                    track="camera",
                    model="gemma",
                    prompt="Describe.",
                )

            def captions(room):
                return [
                    row["caption"]
                    for row in memory.search(room, ["hat"], "latest")["matches"]
                ]

            record("public", "Hat left by a stopped worker")
            record("another-room", "Hat in another room")
            room = Mock(name="room", remote_participants=self.room.remote_participants)
            room.name = "public"
            room.isconnected.return_value = False
            session = Mock(start=AsyncMock(), aclose=AsyncMock())
            sessions = {True: session}
            self.queue.open_turn = lambda person, changed: open_public_turn(
                SimpleNamespace(room=room), person, sessions, changed
            )
            publisher = self.join("first")
            next_publisher = self.join("next")
            for person in (publisher, next_publisher):
                person.attributes["vision.input"] = "text"
            await self.queue.step()
            self.assertEqual(captions("public"), [])
            record("public", "Publisher wearing a hat")
            old_id = self.queue.turn_id
            self.queue.request({"vision.endTurn": old_id}, next_publisher)
            await self.queue.step()
            self.assertEqual(captions("public"), ["Publisher wearing a hat"])

            # Simulate a result already being saved when the first publisher passes.
            async def late_caption():
                await asyncio.sleep(0)
                await asyncio.to_thread(
                    record, "public", "Another hat from the first turn"
                )

            session.userdata.spawn(late_caption())
            self.queue.request({"vision.endTurn": old_id}, publisher)
            await self.queue.step()
            self.assertEqual(self.queue.active, "next")
            self.assertEqual(captions("public"), [])
            self.assertEqual(captions("another-room"), ["Hat in another room"])
            record("public", "New publisher with a hat")
            self.queue.request({"vision.endTurn": old_id}, next_publisher)
            await self.queue.step()
            self.assertEqual(captions("public"), ["New publisher with a hat"])
            self.queue.request({"vision.endTurn": self.queue.turn_id}, next_publisher)
            await self.queue.step()
            self.assertFalse(self.queue.active)
            self.assertEqual(captions("public"), [])

    async def test_interaction_grant_follows_publisher_video(self):
        first = self.join("first")
        second = self.join("second")
        second.attributes["vision.input"] = "text"
        await self.queue.step()
        video_changed = self.queue.open_turn.call_args.args[1]

        def current():
            permission = self.service.update_participant.await_args.args[0].permission
            return permission.can_publish_data, set(permission.can_publish_sources)

        video = {api.TrackSource.CAMERA, api.TrackSource.SCREEN_SHARE}
        self.assertEqual(current(), (False, video))
        video_changed(True)
        await self.queue.step()
        self.assertEqual(current(), (True, video | {api.TrackSource.MICROPHONE}))
        video_changed(False)
        self.service.update_participant.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            await self.queue.step()
        self.service.update_participant.side_effect = None
        await self.queue.step()
        self.assertEqual(current(), (False, video))
        self.assertEqual(self.queue.active, first.identity)
        self.queue.deadline = 0
        await self.queue.step()
        self.assertEqual(self.queue.active, second.identity)
        self.assertEqual(current(), (False, video))
        self.queue.open_turn.call_args.args[1](True)
        await self.queue.step()
        self.assertEqual(current(), (True, video))

    async def test_admin_waits_then_keeps_turn_until_yield(self):
        visitor = self.join("visitor")
        visitor.attributes["vision.admin"] = "true"
        admin = self.join("vision_admin_demo")
        viewer = self.join("viewer")
        await self.queue.step()
        self.assertEqual(self.queue.active, visitor.identity)
        self.assertIsNotNone(self.queue.deadline)
        self.queue.deadline = 0
        await self.queue.step()
        self.assertEqual(self.queue.active, admin.identity)
        self.assertIsNone(self.queue.deadline)
        self.assertEqual(self.queue.ends_at, 0)
        turn_id = self.queue.turn_id
        self.queue.request({"vision.endTurn": turn_id}, viewer)
        self.queue.request({"vision.endTurn": "previous-turn"}, admin)
        await self.queue.step()
        self.assertEqual(self.queue.active, admin.identity)
        self.queue.request({"vision.endTurn": turn_id}, admin)
        await self.queue.step()
        self.assertEqual(self.queue.active, viewer.identity)
        self.assertGreater(self.queue.deadline, asyncio.get_running_loop().time() + 119)
        self.assertNotIn(admin.identity, self.queue.waiting)

    async def test_admin_disconnect_promotes_next_publisher(self):
        admin = self.join("vision_admin_demo")
        viewer = self.join("viewer")
        await self.queue.step()
        self.room.remote_participants.pop(admin.identity)
        self.queue.leave(admin)
        await self.queue.step()
        self.assertEqual(self.queue.active, viewer.identity)
        self.stop.assert_awaited_once()
        self.assertEqual(
            self.grants(),
            [(admin.identity, True), (admin.identity, False), (viewer.identity, True)],
        )

    async def test_recover_old_grants_and_block_on_uncertain_revocation(self):
        self.join("a", publisher=True)
        self.join("b")
        await self.queue.step()
        self.queue.deadline = 0
        self.service.update_participant.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            await self.queue.step()
        self.assertNotIn(("b", True), self.grants())
        self.service.update_participant.side_effect = None
        await self.queue.step()
        self.assertEqual(
            self.grants(),
            [("a", False), ("a", True), ("a", False), ("a", False), ("b", True)],
        )

    async def test_lost_grant_reply_must_be_revoked_before_next_publisher(self):
        a = self.join("a")
        self.join("b")
        self.service.update_participant.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            await self.queue.step()
        self.room.remote_participants.pop("a")
        self.queue.leave(a)
        self.service.update_participant.side_effect = None
        await self.queue.step()
        self.assertEqual(self.grants(), [("a", True), ("a", False), ("b", True)])
