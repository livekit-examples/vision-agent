"""Room-scoped camera subscription, inference workers, and overlays for the web client."""

import asyncio
import io
import itertools
import json
import logging
import math
import os
import sqlite3
from collections.abc import Callable
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone

import aiohttp
from livekit import rtc
from PIL import Image

from caption_memory import CaptionMemory
from vlm import (
    MODELS,
    FrameRequest,
    FrameResult,
    GatewayError,
    Model,
    ModelRate,
    predictions,
)

logger = logging.getLogger("agent.vision")
TOPIC = "vision.overlay"
FRAME_TOPIC = "vision.frame"
MODELS_ATTRIBUTE = "vision.models"
CONFIGURE_RPC = "vision.configure"
CAMERA = rtc.TrackSource.SOURCE_CAMERA
TRACK_EVENTS = (
    "participant_connected",
    "participant_disconnected",
    "track_published",
    "track_subscribed",
    "track_unsubscribed",
    "track_unpublished",
    "track_muted",
    "track_unmuted",
)


def jpeg(event: rtc.VideoFrameEvent) -> bytes:
    frame = event.frame
    if frame.type != rtc.VideoBufferType.RGB24:
        frame = frame.convert(rtc.VideoBufferType.RGB24)
    image = Image.frombytes("RGB", (frame.width, frame.height), frame.data)
    image.thumbnail((960, 960))
    # RTC rotation describes the clockwise correction for display.
    if event.rotation:
        image = image.rotate(-90 * event.rotation, expand=True)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=78)
    return out.getvalue()


@dataclass
class ModelRun:
    prompt: str
    rate: ModelRate = field(default_factory=ModelRate)
    outstanding: int = 0
    sampled_at: float = -math.inf
    last_decision: dict | None = None
    state: str = "starting"
    error: str = ""
    frames: asyncio.Queue[FrameRequest] = field(
        default_factory=lambda: asyncio.Queue(maxsize=1)
    )
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None


class CameraVision:
    def __init__(self, room: rtc.Room, *, publisher: str = ""):
        self.memory = CaptionMemory()
        self.room = room
        self.caller = publisher
        self.broadcast = bool(publisher)
        self.on_video_changed: Callable[[bool], None] | None = None
        self.track: rtc.RemoteVideoTrack | None = None
        self.models: dict[Model, ModelRun] = {}
        self.capture: asyncio.Task | None = None
        self.tasks: set[asyncio.Task] = set()
        self.sequence = itertools.count(1)
        self.status_lock = asyncio.Lock()

    def start(self) -> None:
        for name in TRACK_EVENTS:
            self.room.on(name, self.refresh_camera)
        self.room.on("disconnected", self.clear_camera)
        self.room.on("reconnected", self.resync_camera)
        self.room.local_participant.register_rpc_method(
            CONFIGURE_RPC, self.configure_from_ui
        )
        self.resync_camera()

    def refresh_camera(self, *_) -> None:
        # Private sessions pin the first caller. The public queue supplies its owner.
        if not self.caller:
            self.caller = next(
                (
                    p.identity
                    for p in self.room.remote_participants.values()
                    if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD
                ),
                "",
            )
        caller = self.room.remote_participants.get(self.caller)
        pubs = caller.track_publications.values() if caller else ()
        camera = next(
            (
                p
                for source in (CAMERA, rtc.TrackSource.SOURCE_SCREENSHARE)
                for p in pubs
                if p.source == source
                and p.kind == rtc.TrackKind.KIND_VIDEO
                and not p.muted
            ),
            None,
        )
        if camera and not camera.subscribed:
            camera.set_subscribed(True)
        track = camera.track if camera else None
        if self.track is not track:
            self.clear_camera()
            self.track = track
            if track is not None and self.on_video_changed:
                self.on_video_changed(True)
            self.spawn(self.publish_model_status())

    def resync_camera(self, *_) -> None:
        previous = self.track
        self.refresh_camera()
        if self.track is previous:
            self.spawn(self.publish_model_status())

    async def configure_from_ui(self, data: rtc.RpcInvocationData) -> str:
        if not self.caller or data.caller_identity != self.caller:
            raise rtc.RpcError(1, "Only the video publisher can change models.")
        try:
            request = json.loads(data.payload)
        except ValueError as exc:
            raise rtc.RpcError(2, "Invalid model command.") from exc
        if (
            not isinstance(request, dict)
            or not self.track
            or request.get("track") != self.track.sid
        ):
            raise rtc.RpcError(
                3, "The video source has changed. Try again on the current source."
            )
        model, enabled, prompt = (
            request.get("model"),
            request.get("enabled"),
            request.get("prompt", ""),
        )
        if not isinstance(model, str) or model not in MODELS:
            raise rtc.RpcError(2, "Unknown video model.")
        if "fps" in request:
            run = self.models.get(model)
            if not run or run.state != "active":
                raise rtc.RpcError(2, "This model is no longer active.")
            fps = request["fps"]
            minimum = 1 if run.rate.maximum >= 2 else min(0.1, run.rate.maximum)
            if (
                type(fps) not in (int, float)
                or not minimum <= fps <= run.rate.maximum
                or (minimum == 1 and not float(fps).is_integer())
            ):
                raise rtc.RpcError(
                    2,
                    f"Choose a target between {minimum:g} and {run.rate.maximum:g} FPS.",
                )
            run.rate.requested = fps
            await self.publish_model_status()
            return ""
        if not isinstance(enabled, bool) or not isinstance(prompt, str):
            raise rtc.RpcError(2, "Invalid model command.")
        result = await self.configure(model, enabled, prompt)
        if "error" in result:
            raise rtc.RpcError(2, result["error"])
        return ""

    def clear_camera(self, *_) -> None:
        for run in self.models.values():
            if run.task:
                run.task.cancel()
        self.models.clear()
        if self.capture:
            self.capture.cancel()
            self.capture = None
        had_video = self.track is not None
        self.track = None
        if had_video and self.on_video_changed:
            self.on_video_changed(False)

    def spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self.task_finished)
        return task

    def task_finished(self, task: asyncio.Task) -> None:
        self.tasks.discard(task)
        if self.capture is task:
            self.capture = None
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("Camera task failed", exc_info=error)

    async def aclose(self) -> None:
        self.room.local_participant.unregister_rpc_method(CONFIGURE_RPC)
        for name in TRACK_EVENTS:
            self.room.off(name, self.refresh_camera)
        self.room.off("disconnected", self.clear_camera)
        self.room.off("reconnected", self.resync_camera)
        self.clear_camera()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        if self.broadcast:
            await self.publish_model_status()

    def status(self) -> dict:
        inputs = {name: run.prompt for name, run in self.models.items() if run.prompt}
        decision = self.models.get("decision")
        return {
            "camera": "on" if self.track else "off",
            "models": {
                name: run.error or run.state for name, run in self.models.items()
            },
            **({"inputs": inputs} if inputs else {}),
            **(
                {"last_decision": decision.last_decision}
                if decision
                and decision.state == "active"
                and decision.last_decision is not None
                else {}
            ),
        }

    async def publish_model_status(self) -> None:
        # Attributes give late subscribers the current state. Serialize writes
        # because independent models can start and stop at the same time.
        async with self.status_lock:
            if self.room.isconnected():
                snapshot = {
                    "track": self.track.sid if self.track else "",
                    "catalog": MODELS,
                    "models": {
                        name: {
                            "prompt": run.prompt,
                            "state": run.state,
                            "error": run.error,
                            "fps": run.rate.target,
                            "maxFps": run.rate.maximum,
                            "fpsLimitSource": run.rate.source,
                        }
                        for name, run in self.models.items()
                    },
                }
                await self.room.local_participant.set_attributes(
                    {MODELS_ATTRIBUTE: json.dumps(snapshot)}
                )

    async def configure(self, model: Model, enabled: bool, prompt: str) -> dict:
        run = self.models.get(model)
        if not enabled:
            if run:
                del self.models[model]
                run.task.cancel()
                self.stop_capture_if_idle()
                await self.emit(model, "off")
                await asyncio.gather(run.task, return_exceptions=True)
            return self.status()
        if not self.track:
            return {
                **self.status(),
                "error": "Start the camera, share a screen, or start Bloomberg TV, then ask again.",
            }
        if "input" in MODELS[model]:
            prompt = (prompt or "").strip() or (run.prompt if run else "")
            if len(prompt) > 1000:
                return {
                    **self.status(),
                    "error": "Use a prompt of up to 1000 characters.",
                }
            if model == "highlight" and not prompt:
                return {**self.status(), "error": "Which object should be highlighted?"}
            prompt = prompt or MODELS[model]["input"]["default"]
        else:
            prompt = ""
        if run and run.prompt == prompt and not run.error:
            return self.status()
        previous = run.task if run else None
        if previous:
            previous.cancel()
        rate = ModelRate(requested=run.rate.requested) if run else ModelRate()
        run = self.models[model] = ModelRun(prompt, rate=rate)
        run.task = self.spawn(self.infer(model, run, previous))
        if not self.capture:
            self.capture = self.spawn(self.sample(self.track))
        # Give fast handshakes time to confirm. Slow or queued models report their actual state.
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(run.ready.wait(), 2)
        return self.status()

    def stop_capture_if_idle(self) -> None:
        if self.capture and not any(not run.error for run in self.models.values()):
            self.capture.cancel()
            self.capture = None

    async def sample(self, track: rtc.RemoteVideoTrack) -> None:
        stream = rtc.VideoStream(track, capacity=1)
        loop = asyncio.get_running_loop()
        try:
            async for event in stream:
                now = loop.time()
                due = [
                    (model, run)
                    for model, run in self.models.items()
                    if run.state == "active"
                    and run.outstanding < run.rate.max_inflight
                    and not run.frames.full()
                    and now >= run.sampled_at + 1 / run.rate.target
                ]
                if not due:
                    continue
                observed_at = datetime.now(timezone.utc).isoformat(
                    timespec="milliseconds"
                )
                data = await asyncio.to_thread(jpeg, event)
                frame_id = next(self.sequence)
                dispatched = []
                for model, run in due:
                    if self.models.get(model) is not run or run.state != "active":
                        continue
                    result = loop.create_future()
                    # Keep the sampling clock independent of JPEG, socket and overlay
                    # delivery times. Skip missed ticks instead of building a backlog.
                    period = 1 / run.rate.target
                    run.sampled_at = (
                        now
                        if now >= run.sampled_at + 2 * period
                        else run.sampled_at + period
                    )
                    run.outstanding += 1
                    run.frames.put_nowait(FrameRequest(data, result))
                    self.spawn(
                        self.deliver(track, frame_id, model, run, result, observed_at)
                    )
                    dispatched.append(model)
                if dispatched:
                    # One sampled JPEG serves all models due on this source frame.
                    # Results arrive separately, with the same frame identifier.
                    try:
                        await self.room.local_participant.send_bytes(
                            data,
                            topic=FRAME_TOPIC,
                            mime_type="image/jpeg",
                            compress=False,
                            attributes={
                                "track": track.sid,
                                "frame": str(frame_id),
                                "models": json.dumps(dispatched),
                            },
                            destination_identities=None
                            if self.broadcast
                            else [self.caller],
                        )
                    except rtc.StreamError:
                        logger.debug(
                            "Dropped preview frame during delivery", exc_info=True
                        )
        finally:
            await stream.aclose()

    async def deliver(
        self,
        track: rtc.RemoteVideoTrack,
        frame_id: int,
        model: Model,
        run: ModelRun,
        future: asyncio.Future[FrameResult | None],
        observed_at: str,
    ) -> None:
        try:
            result = await future
            if self.track is not track or self.models.get(model) is not run:
                return
            if result is None:
                # A dropped sample completes only this model/frame, not the model run.
                # Older viewers ignore packets without a status sequence number.
                await self.room.local_participant.send_text(
                    json.dumps(
                        {
                            "track": track.sid,
                            "model": model,
                            "frame": frame_id,
                            "dropped": True,
                        }
                    ),
                    topic=TOPIC,
                    destination_identities=None if self.broadcast else [self.caller],
                )
                return
            if (
                model == "caption"
                and isinstance(result.content, str)
                and result.content.strip()
            ):
                try:
                    await asyncio.to_thread(
                        self.memory.record,
                        room=self.room.name,
                        observed_at=observed_at,
                        track=track.sid,
                        frame=frame_id,
                        model=MODELS[model]["id"],
                        prompt=run.prompt,
                        caption=result.content,
                    )
                except (OSError, sqlite3.Error):
                    logger.exception("Could not save a video caption")
            if model == "decision":
                run.last_decision = result.content
            if run.rate.observe(result.latency_ms):
                await self.publish_model_status()
            if self.models.get(model) is run and self.track is track:
                await self.emit(model, "active", result=result, frame_id=frame_id)
        except rtc.StreamError:
            logger.debug("Dropped model result during delivery", exc_info=True)
        finally:
            run.outstanding -= 1

    async def emit(
        self,
        model: Model,
        state: str,
        result: FrameResult | None = None,
        error: str = "",
        frame_id: int | None = None,
    ) -> None:
        packet = {
            "model": model,
            "state": state,
            "track": self.track.sid,
            "seq": next(self.sequence),
            "result": result.content if result is not None else None,
            "frame": frame_id,
            "error": error,
        }
        if result is None:
            await self.publish_model_status()
        else:
            packet["latencyMs"] = round(result.latency_ms, 1)
        await self.room.local_participant.send_text(
            json.dumps(packet, separators=(",", ":")),
            topic=TOPIC,
            destination_identities=None if self.broadcast else [self.caller],
        )

    async def infer(
        self, model: Model, run: ModelRun, previous: asyncio.Task | None
    ) -> None:
        try:
            await self.emit(model, "starting")
            if previous:
                await asyncio.gather(previous, return_exceptions=True)
            key = os.environ.get("VLMRUN_API_KEY") or "vlmrun"
            async with aclosing(
                predictions(model, run.prompt, key, run.frames, run.rate)
            ) as events:
                async for state in events:
                    run.state = state
                    run.last_decision = None
                    run.ready.set()
                    await self.emit(model, state)
        except Exception as exc:
            if self.models.get(model) is not run:
                return
            if isinstance(exc, GatewayError):
                run.error = str(exc)
            elif isinstance(exc, aiohttp.WSServerHandshakeError):
                run.error = f"VLM Run refused the connection (HTTP {exc.status})."
            elif isinstance(exc, asyncio.TimeoutError):
                run.error = "Timed out waiting for the camera or VLM Run."
            else:
                run.error = (
                    "Video inference was interrupted. Ask to enable the model again."
                )
            logger.warning(
                "%s inference failed (%s): %s", model, type(exc).__name__, run.error
            )
            run.state = "error"
            with suppress(rtc.StreamError):
                await self.emit(model, "error", error=run.error)
        finally:
            # Cancellation can also arrive between requests, during rate limiting.
            if not run.frames.empty():
                run.frames.get_nowait().finish()
            run.ready.set()
            self.stop_capture_if_idle()
