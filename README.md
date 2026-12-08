<a href="https://livekit.io/">
  <img src="./.github/assets/livekit-mark.png" alt="LiveKit logo" width="100" height="100">
</a>

# LiveKit Agents starter for Python

A starter project for building voice AI apps with [LiveKit Agents for Python](https://github.com/livekit/agents) and [LiveKit Cloud](https://cloud.livekit.io/).

## Getting started

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), which manages Python and the project's dependencies.

1. Install the [LiveKit CLI](https://docs.livekit.io/intro/basics/cli/) and sign in to LiveKit Cloud:

   - **macOS:** `brew install livekit-cli`
   - **Linux:** `curl -sSL https://get.livekit.io/cli | bash`
   - **Windows:** `winget install LiveKit.LiveKitCLI`

   Sign up for a free [LiveKit Cloud](https://cloud.livekit.io/) account if you don't have one, then link it to the CLI:

   ```console
   lk cloud auth
   ```

1. Create your project from this starter:

   ```console
   lk agent init my-agent --template agent-starter-python
   ```

1. Talk to your agent. Run it in your terminal and speak into your microphone:

   ```console
   cd my-agent
   lk agent console
   ```

   If you didn't let `lk agent init` install dependencies, run `uv sync` first.

## What's included

The starter includes:

- A simple [voice AI assistant](https://docs.livekit.io/agents/start/voice-ai/) to extend and customize.
- A voice pipeline built on [LiveKit Inference](https://docs.livekit.io/agents/models/inference/), which gives you access to [models](https://docs.livekit.io/agents/models/) from top labs with no extra configuration:
  - The default LLM is Gemma 4 31B, an open-weight model [hosted by LiveKit](https://docs.livekit.io/agents/models/llm/livekit/) and tuned for voice AI.
  - The default TTS is [Fish Audio S2.1 Pro](https://docs.livekit.io/agents/models/tts/fishaudio/), an expressive and cost-effective voice.
  - More than 50 other models are available from OpenAI, Cartesia, Deepgram, and other providers.
  - [Realtime models](https://docs.livekit.io/agents/models/realtime/) such as OpenAI GPT-Live. Many other models are available through the [plugin ecosystem](https://docs.livekit.io/agents/models/#plugins).
- [Expressive mode](https://docs.livekit.io/agents/models/tts/expressive/), on by default, so your agent's voice carries emotion and pacing that fit the conversation.
- [Keyterms](https://docs.livekit.io/agents/models/stt/keyterms/), on by default, so speech recognition gets your names, brands, and jargon right, including names it picks up during the conversation, like a caller's.
- [LiveKit Turn Detector](https://docs.livekit.io/agents/logic/turns/turn-detector/), which knows when the user has finished speaking, in 14 languages.
- [Adaptive interruption handling](https://docs.livekit.io/agents/logic/turns/adaptive-interruption-handling/), which tells a real interruption from an "uh-huh" or background noise, so your agent doesn't stop talking when it shouldn't.
- [Background voice cancellation](https://docs.livekit.io/transport/media/noise-cancellation/).
- Session transcripts, traces, and recordings from LiveKit [Agent Observability](https://docs.livekit.io/testing/observability/).
- [Simulations](https://docs.livekit.io/testing/simulations/) that test full conversations with your agent, run in CI on every merge to `main`.
- A `Dockerfile` for [deploying to LiveKit Cloud](https://docs.livekit.io/deploy/agents/).

The starter works with any [custom web or mobile frontend](https://docs.livekit.io/frontends/) or with [telephony](https://docs.livekit.io/telephony/).

## Live video inference

Pair this worker with the sibling `agent-starter-react` app. Set
`AGENT_NAME=vision-agent` and `AGENT_DEPLOYMENT=dev` in the frontend's
`.env.local`. Use the same LiveKit project credentials in both apps.

```console
uv sync
lk agent dev --user-auth --deployment dev
```

Start the frontend with `pnpm dev`. Choose voice or text and join the queue. Each connected visitor gets a 120-second turn to share a camera, screen, or live TV source. The microphone, chat and model controls are available only while the turn holder is sharing video. Stopping video releases the microphone. The whole room receives the same media and model results. Any publisher can select **Pass turn** to stay and watch. A disconnect also ends a turn early, and the worker closes all active models before promoting the next visitor. Select **Join queue again** for another turn. Ask “Turn on text recognition,” or start
a model from **Video models**. You can combine object detection, body or hand
pose, OCR, object masks, prompted highlights, and scene captions. Stopping the
video source closes its inference sessions.

The companion frontend supports unlimited admin turns at `/admin#<uuid>` when its server-side `VISION_ADMIN_LINK_SHA256` is configured. Admins wait in the same queue and use the same media permissions. Selecting **Pass turn** or disconnecting hands off to the next person. The worker recognizes admins from the token issuer’s reserved `vision_admin_` identity prefix.

Set `VLMRUN_API_KEY` in the worker's `.env.local` or deployment secrets for
account-backed inference. An empty key uses anonymous access for one public
model at a time. Captions and realtime decisions require an account key.
Each enabled model uses one server-side WebSocket. Each active model has its own Target FPS dial. The worker starts at up to 8 FPS, shares one sampled JPEG among models due on the same frame, and overlaps up to four reads per model on that socket, subject to the gateway’s negotiated limit. It pairs each reply with its source frame by the gateway frame number. Live Preview captions and realtime decisions read one frame at a time. The maximum targets are 25 FPS for object detection and masks, 19 for OCR, 15 for body pose, hand pose and Highlight, 10 for captions and 5 for realtime decisions. A lower limit advertised by the gateway takes precedence. Decisions can lower their ceiling further after timing the first five round trips. Each row shows FPS and average model latency over the last five seconds. Latency measures the time from sending a JPEG to receiving its reply. The preview plays the live video with the latest boxes, masks, poses, or caption.

Select **Realtime decision**, enter a yes/no question (for example, “Is a person
visible?”), and press **Start**. The preview shows the answer and the probability
of **yes** for the latest analyzed frame. **Apply** changes the question. In chat or
voice, ask “Watch whether a person is visible,” then “What was the latest
decision?” The worker uses one System One read per sampled frame while enabled.
[Realtime Decisions API](https://docs.vlm.run/gateway/realtime-systemone)

[Realtime access and billing](https://docs.vlm.run/gateway/realtime)

### Search past captions

Start **Caption** under **Video models** while sharing video. The worker sends sampled JPEGs to `vlm-run/live-preview` with `audio: false` and reads caption text from `realtime.delta.v1alpha` events. [VLM Run Realtime Live](https://docs.vlm.run/gateway/realtime-live#example)

Each successful caption is saved to SQLite with the UTC time the worker sampled the frame, its track,
frame number, model ID, and caption prompt. For details such as clothing, try the
prompt “Describe the people and what they are wearing.”

Ask by voice or text, “At what time did we see a person wearing a hat?” The agent
searches the saved captions. In the public queue, stopping or switching
video preserves captions for the rest of your turn. Passing, timing out, or leaving
clears them. Each publisher starts fresh, including admins and returning publishers.

The default file is `data/vision-memory.sqlite3` under the worker's working directory.
Set `VISION_MEMORY_DB` to choose a different writable location. Workers with separate files have separate histories.
The database stores caption text and metadata only.

## Run the agent

The `lk agent console`, `lk agent dev`, and `lk agent debugger` commands run your agent on your own machine. To talk to it in your terminal:

```console
lk agent console
```

To connect it to LiveKit Cloud so a frontend, a phone call, or the [Agent Console](https://docs.livekit.io/testing/agent-console/) can reach it:

```console
lk agent dev
```

To let a coding agent or a script test it one text turn at a time, use the [agent debugger](https://docs.livekit.io/testing/debugger/). Each turn prints the agent's reply along with the tool calls and handoffs behind it:

```console
lk agent debugger start
lk agent debugger say "Hi, what can you do?"
lk agent debugger stop
```

In production, run the agent directly:

```console
uv run src/agent.py start
```

## Frontends and telephony

Pair the agent with a prebuilt frontend starter, or add telephony:

| Platform | Link | Description |
|----------|----------|-------------|
| **Web** | [`livekit-examples/agent-starter-react`](https://github.com/livekit-examples/agent-starter-react) | Web voice AI assistant with React & Next.js |
| **iOS/macOS** | [`livekit-examples/agent-starter-swift`](https://github.com/livekit-examples/agent-starter-swift) | Native iOS, macOS, and visionOS voice AI assistant |
| **Flutter** | [`livekit-examples/agent-starter-flutter`](https://github.com/livekit-examples/agent-starter-flutter) | Cross-platform voice AI assistant app |
| **React Native** | [`livekit-examples/voice-assistant-react-native`](https://github.com/livekit-examples/voice-assistant-react-native) | Native mobile app with React Native & Expo |
| **Android** | [`livekit-examples/agent-starter-android`](https://github.com/livekit-examples/agent-starter-android) | Native Android app with Kotlin & Jetpack Compose |
| **Web Embed** | [`livekit-examples/agent-starter-embed`](https://github.com/livekit-examples/agent-starter-embed) | Voice AI widget for any website |
| **Telephony** | [Documentation](https://docs.livekit.io/telephony/) | Add inbound or outbound calling to your agent |

For more options, see the [frontend guide](https://docs.livekit.io/frontends/).

## Testing and debugging

Simulations run full multi-turn conversations between a simulated user and your agent on LiveKit Cloud, then judge each transcript. The scenarios live in [`scenarios.yaml`](scenarios.yaml). Run them locally with the CLI:

```console
lk agent simulate text --scenarios scenarios.yaml
```

The `Simulations` workflow in [`.github/workflows/simulations.yml`](.github/workflows/simulations.yml) runs the same file on every merge to `main`, and on demand from the Actions tab. It doesn't run on every pull request push because each run uses real inference. See the [simulations guide](https://docs.livekit.io/testing/simulations/) for how to write scenarios and read results.

To check a change turn by turn without a live session, use the [agent debugger](https://docs.livekit.io/testing/debugger/) shown in [Run the agent](#run-the-agent).

To debug a running agent, open it in the [Agent Console](https://docs.livekit.io/testing/agent-console/). It shows events, tool calls, and model timing as you talk to the agent. To stream logs from a deployed agent, run `lk agent logs`.

## Using coding agents

This project works with coding agents like [Claude Code](https://claude.com/product/claude-code), [Cursor](https://www.cursor.com/), and [Codex](https://openai.com/codex/).

**Agent skills.** Install LiveKit's [agent skills](https://docs.livekit.io/reference/developer-tools/agent-skills/), which teach your coding agent to build, debug, test, and deploy LiveKit agents:

```console
lk skills install
```

To get the latest skills, run `lk skills update`.

**`AGENTS.md`.** Teaches your coding agent LiveKit's best practices for workflows, handoffs, and testing, and has it check its changes with the [agent debugger](https://docs.livekit.io/testing/debugger/).

For more, see the [coding agents guide](https://docs.livekit.io/intro/coding-agents/).

## Using this template for your own project

After you create your own project from this template:

- **Commit `uv.lock`.** The template doesn't track it, but your project should, for reproducible builds. If you deploy to LiveKit Cloud, commit `livekit.toml` too.
- **Commit the agent skills** and `skills-lock.json`, if you installed them in the project.
- **Add repository secrets.** Add `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET` as [repository secrets](https://docs.github.com/en/actions/how-tos/writing-workflows/choosing-what-your-workflow-does/using-secrets-in-github-actions) so the simulations can run in CI.

## Deploying to production

To deploy the agent to LiveKit Cloud, see the [deployment guide](https://docs.livekit.io/deploy/agents/).

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
