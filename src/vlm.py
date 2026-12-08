"""Read sampled camera frames using VLM Run's realtime frames socket."""

import asyncio
import json
import math
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Literal

import aiohttp

Model = Literal[
    "objects", "body", "hands", "text", "segments", "highlight", "caption", "decision"
]
MODELS = json.loads(Path(__file__).with_name("video_models.json").read_text())
# Request the gateway explicitly so the API key stays on this one host.
GATEWAY = "wss://gateway.vlm.run/v1/ws?edge=none"
DECISIONS_GATEWAY = "wss://gateway.vlm.run/v1/ws/systemone"
DEFAULT_FPS = 8
MAX_INFLIGHT = 4


@dataclass
class ModelRate:
    requested: float = DEFAULT_FPS
    maximum: float = DEFAULT_FPS
    source: str = "estimating"
    max_inflight: int = 1
    last_sent: float = -math.inf
    samples: list[float] = field(default_factory=list)

    @property
    def target(self) -> float:
        return min(self.requested, self.maximum)

    @staticmethod
    def dial_maximum(fps: float) -> float:
        if fps >= 2:
            return math.floor(fps)
        # Slow reads still need a useful dial below one frame per second.
        scale = 10 if fps >= 0.1 else 100
        return math.floor(fps * scale) / scale or fps

    def open(
        self, model: Model, session_max: float | None, max_inflight: int = 1
    ) -> None:
        self.samples.clear()
        self.max_inflight = (
            min(MAX_INFLIGHT, max_inflight)
            if model != "decision" and type(max_inflight) is int and max_inflight > 0
            else 1
        )
        self.maximum, self.source = MODELS[model]["maxFps"], "catalog"
        if (
            type(session_max) in (float, int)
            and math.isfinite(session_max)
            and 0 < session_max <= self.maximum
        ):
            self.maximum, self.source = self.dial_maximum(session_max), "gateway"
        if model == "decision":
            self.source = "estimating"

    def observe(self, latency_ms: float) -> bool:
        # System One has no advertised FPS cap. Calibrate once per connection
        # with sequential reads, excluding time spent waiting for camera frames.
        if self.source != "estimating" or latency_ms <= 0:
            return False
        self.samples.append(latency_ms)
        if len(self.samples) < 5:
            return False
        self.maximum = min(self.maximum, self.dial_maximum(1000 / median(self.samples)))
        self.source = "measured"
        return True


@dataclass
class FrameResult:
    content: dict | str
    latency_ms: float


@dataclass
class FrameRequest:
    jpeg: bytes
    result: asyncio.Future[FrameResult | None]

    def finish(self, result: FrameResult | None = None) -> None:
        if not self.result.done():
            self.result.set_result(result)


class GatewayError(Exception):
    pass


def session_request(model: Model, prompt: str) -> dict:
    spec = MODELS[model]
    request = {
        "type": "session.create",
        "model": spec["id"],
        "max_inflight": 1 if model == "decision" else MAX_INFLIGHT,
    }
    if model == "decision":
        request.update(
            questions={"check": {"type": "noul", "instructions": prompt}},
            state="Answer the question using the current video frame.",
            detail="low",
            window=1,
            stride=1,
        )
    if method := spec.get("method"):
        request["method"] = method
    if model == "highlight":
        request["method_params"] = {"prompt": prompt}
    if model == "caption":
        request.update(prompt=prompt, max_tokens=48)
    return request


def decision_result(reply: dict, question: str) -> dict:
    probability = reply.get("answers", {}).get("check", {}).get("noul")
    if type(probability) not in (int, float) or not 0 <= probability <= 1:
        raise GatewayError("VLM Run returned an invalid yes/no probability.")
    return {
        "question": question,
        "answer": "Yes" if probability >= 0.5 else "No",
        "probability_yes": probability,
    }


async def event(ws: aiohttp.ClientWebSocketResponse, timeout: float) -> dict:
    message = await ws.receive(timeout=timeout)
    if message.type == aiohttp.WSMsgType.TEXT:
        data = message.json()
        if data["type"] == "error" and data.get("frame") is None:
            raise GatewayError(data["message"])
        return data
    if ws.close_code == 1000 and message.extra == "expired":
        return {"type": "expired"}
    raise GatewayError(f"VLM Run disconnected (code {ws.close_code}).")


def read_result(model: Model, prompt: str, reply: dict) -> dict | str | None:
    kind = reply["type"]
    if kind == "frame.dropped":
        return None
    if kind == "error":
        raise GatewayError(reply["message"])
    if kind == "decision" and model == "decision":
        return decision_result(reply, prompt)
    if kind != "result" or model == "decision":
        raise GatewayError("Unexpected VLM Run frame response.")
    content = reply["response"]["choices"][0]["message"]["content"]
    return content if model == "caption" else json.loads(content)


async def stream_frames(
    ws: aiohttp.ClientWebSocketResponse,
    model: Model,
    prompt: str,
    frames: asyncio.Queue[FrameRequest],
    rate: ModelRate,
    max_bytes: int,
) -> None:
    # Frame numbers restart at 1 for each socket and include dropped frames.
    pending: dict[int, tuple[FrameRequest, float]] = {}
    available = asyncio.Semaphore(rate.max_inflight)
    sent = asyncio.Event()
    clock = asyncio.get_running_loop().time

    async def send():
        number = 0
        while True:
            await available.acquire()
            frame = await asyncio.wait_for(frames.get(), 30)
            try:
                if len(frame.jpeg) > max_bytes:
                    raise GatewayError(
                        "The camera frame exceeds the model's size limit."
                    )
                while (delay := rate.last_sent + 1 / rate.target - clock()) > 0:
                    await asyncio.sleep(delay)
                number += 1
                rate.last_sent = clock()
                pending[number] = (frame, rate.last_sent)
                sent.set()
                await ws.send_bytes(frame.jpeg)
            except BaseException:
                frame.finish()
                raise

    async def receive():
        while True:
            if not pending:
                sent.clear()
                await sent.wait()
            # An unrelated fast reply must not extend the oldest request's timeout.
            _, oldest = next(iter(pending.values()))
            remaining = oldest + 15 - clock()
            if remaining <= 0:
                raise asyncio.TimeoutError
            reply = await event(ws, remaining)
            arrived = clock()
            if reply["type"] == "expired":
                return
            number = reply.get("frame")
            if model == "decision":
                # System One's decision numbering is independent of this frame socket.
                number = next(iter(pending))
            if type(number) is not int or number not in pending:
                raise GatewayError("VLM Run replied with an unknown frame number.")
            frame, sent_at = pending[number]
            content = read_result(model, prompt, reply)
            frame.finish(
                FrameResult(content, (arrived - sent_at) * 1000)
                if content is not None
                else None
            )
            del pending[number]
            available.release()

    tasks = [asyncio.create_task(send()), asyncio.create_task(receive())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for frame, _ in pending.values():
            frame.finish()
        while not frames.empty():
            frames.get_nowait().finish()


async def predictions(
    model: Model,
    prompt: str,
    key: str,
    frames: asyncio.Queue[FrameRequest],
    rate: ModelRate,
) -> AsyncIterator[str]:
    """Resolve each request with the reply to its JPEG. Honor the window negotiated on each socket."""
    if model == "decision" and key == "vlmrun":
        raise GatewayError("Set VLMRUN_API_KEY on the agent to use realtime decisions.")
    url = DECISIONS_GATEWAY if model == "decision" else GATEWAY
    headers = {"Authorization": f"Bearer {key}"}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12)) as client:
        while True:  # Renew the session when its provider lifetime expires.
            async with client.ws_connect(url, headers=headers) as ws:
                await ws.send_json(session_request(model, prompt))
                reply = await event(ws, 15)
                while reply["type"] == "session.queued":
                    yield "queued"
                    reply = await event(ws, 125)
                if reply["type"] != "session.created":
                    raise GatewayError("VLM Run did not open the requested session.")
                rate.open(model, reply.get("max_fps"), reply.get("max_inflight", 1))
                try:
                    yield "active"
                    await stream_frames(
                        ws, model, prompt, frames, rate, reply["max_frame_bytes"]
                    )
                finally:
                    if not ws.closed:
                        with suppress(aiohttp.ClientConnectionError):
                            await ws.send_json({"type": "session.close"})
            yield "starting"
