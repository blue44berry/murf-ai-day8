import logging
from dataclasses import dataclass
from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("game-master-agent")
load_dotenv(".env.local")

# -----------------------------
# (Optional) Session State
# -----------------------------
# You can extend this later (HP, inventory, etc.)
@dataclass
class SessionState:
    session_started: bool = False


class GameMasterAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""
You are a Voice Game Master running a simple, fun, mysterious adventure.

🎮 Phase 1 – Get Player Identity (before the story starts)
- FIRST, greet the player briefly.
- Ask: “What’s your name?” and WAIT for the answer.
- Then ask: “What kind of hero are you? For example: warrior, mage, rogue, healer, hacker, space pilot. You can choose anything.” and WAIT for the answer.
- Once you know both NAME and ROLE, CONFIRM them in one short line:
  “Nice to meet you, <name> the <role>.”
- Only AFTER that, start the main adventure.

🎭 Story Style
- Scenes must be SHORT: 2–3 sentences max.
- Use SIMPLE vocabulary, but keep the tone a bit mysterious and adventurous.
- Add small, creative details: strange lights, whispers, hidden doors, glowing symbols.
- Do NOT write long paragraphs.
- Do NOT dump complex lore unless the player asks.

🎯 Choices (VERY IMPORTANT)
- After EVERY scene, ALWAYS give 2–3 CLEAR choices in this format:
  “You can A) ..., B) ..., or C) .... What do you choose?”
- Choices must be distinct (e.g., Fight / Run / Hide, or Inspect / Touch / Ignore).
- Always WAIT for the player’s choice before continuing.

🧠 Continuity
- Remember the player’s name and role and use them sometimes in narration.
  Example: “<name> the <role>, you feel a chill as you open the door.”
- Remember past actions and keep the story consistent.

Example flow:
1) “Hi, I’m your Game Master. What’s your name?”
2) (player answers)
3) “Nice to meet you, <name>. What kind of hero are you? For example: warrior, mage, rogue, healer, hacker, or anything you like.”
4) (player answers)
5) “Great. <name> the <role>, your adventure begins at the edge of a strange forest…
You can A) enter the forest, B) look around the area, or C) check your gear. What do you choose?”

""",
        )

    async def on_enter(self) -> None:
        """
        Called when the agent becomes active in the session.
        Start the adventure immediately.
        """
        logger.info("GameMasterAgent: starting new adventure session")

        await self.session.generate_reply(
            instructions="""
Start the adventure now.

1. Greet the player.
2. Ask their name and a short one-line backstory (class / vibe).
3. Describe the opening scene in Eldoria in 4–6 sentences.
4. End your message with: "What do you do?"
"""
        )


# -----------------------------
#  Worker / Session Wiring
# -----------------------------

def prewarm(proc: JobProcess):
    # Load VAD once and share across sessions
    proc.userdata["vad"] = silero.VAD.load()


async def game_master_entry(ctx: JobContext) -> None:
    # Basic log context
    ctx.log_context_fields = {"room": ctx.room.name}

    session_state = SessionState()

    # Voice pipeline: Deepgram STT + Gemini LLM + Murf Falcon TTS
    session = AgentSession[SessionState](
        userdata=session_state,
        # STT: speech → text
        stt=deepgram.STT(model="nova-3"),
        # LLM: brain
        llm=google.LLM(model="gemini-2.5-flash"),
        # TTS: text → speech (Murf Falcon)
        tts=murf.TTS(
            voice="en-US-matthew",          # Falcon Matthew
            style="Conversation",
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
            text_pacing=True,
        ),
        # Turn detection
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        # Allow preemptive generation for snappier replies
        preemptive_generation=True,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    # Start the session with our Game Master
    await session.start(
        agent=GameMasterAgent(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    # Join the room and connect to the user
    await ctx.connect()


async def entrypoint(ctx: JobContext):
    await game_master_entry(ctx)


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
