from __future__ import annotations

from dotenv import load_dotenv
import os
import json
import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from livekit import agents
from livekit.agents import (
    Agent,
    AgentSession,
    ConversationItemAddedEvent,
    WorkerType,
    JobProcess,
    inference
)
from livekit.plugins import groq, silero, cartesia, openai
from idle_manager import IdleManager

load_dotenv(".env")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logging.getLogger("livekit").setLevel(logging.WARNING)
logging.getLogger("av").setLevel(logging.ERROR)
logger = logging.getLogger("hospital-agent")

# ---------------------------------------------------------------------------
# Hospital knowledge-base
# ---------------------------------------------------------------------------
HOSPITAL_NAME = "City General Hospital"
HOSPITAL_PHONE = "+1 (555) 987-6543"
HOSPITAL_ADDRESS = "100 Health Way, Med City, CA 90210"
HOSPITAL_WEBSITE = "www.citygeneral.hospital"

SUPPORTED_LANGUAGES = {"en", "hi", "ar"}

LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "ar": "Arabic",
}

LANGUAGE_SETTINGS = {
    "en": {
        "deepgram": "en",
        "cartesia": "en",
        "openai_tts_voice": os.getenv("OPENAI_TTS_VOICE_EN", "alloy"),
        "voice": os.getenv("CARTESIA_VOICE_ID_EN", "f786b574-daa5-4673-aa0c-cbe3e8534c02"),
        "greeting": "Welcome to City General Hospital! I'm Sophia. How may I help you today?",
        "farewell": "Thank you for contacting City General Hospital. Have a wonderful day. Goodbye.",
        "idle_disconnect": (
            "I have not heard from you for a while, so I will end this call now. "
            "Thank you for contacting City General Hospital. Goodbye."
        ),
        "followups": [
            "Hello? Are you still there?",
            "Are you still with me?",
            "Is anyone there?",
            "Just checking in. Are you still connected?",
            "I'm here whenever you're ready.",
        ],
    },
    "hi": {
        "deepgram": "hi",
        "cartesia": "hi",
        "openai_tts_voice": os.getenv("OPENAI_TTS_VOICE_HI", "alloy"),
        "voice": os.getenv("CARTESIA_VOICE_ID_HI", "faf0731e-dfb9-4cfc-8119-259a79b27e12"),
        "greeting": "City General Hospital me aapka swagat hai! Main Sophia hoon. Main aaj aapki kaise madad kar sakti hoon?",
        "farewell": "City General Hospital se sampark karne ke liye dhanyavaad. Aapka din shubh ho. Namaste.",
        "idle_disconnect": (
            "Maine kuch der se aapki awaaz nahi suni, isliye main ab call samaapt kar rahi hoon. "
            "City General Hospital se sampark karne ke liye dhanyavaad. Namaste."
        ),
        "followups": [
            "Namaste, kya aap abhi bhi line par hain?",
            "Kya aap mujhe sun pa rahe hain?",
            "Main aapke jawaab ka intezar kar rahi hoon.",
        ],
    },
    "ar": {
        "deepgram": "ar",
        "cartesia": "ar",
        "openai_tts_voice": os.getenv("OPENAI_TTS_VOICE_AR", "alloy"),
        "voice": os.getenv("CARTESIA_VOICE_ID_AR", "f786b574-daa5-4673-aa0c-cbe3e8534c02"),
        "greeting": "مرحباً بك في City General Hospital! أنا صوفيا. كيف يمكنني مساعدتك اليوم؟",
        "farewell": "شكراً للتواصل مع City General Hospital. نتمنى لك يوماً سعيداً. مع السلامة.",
        "idle_disconnect": (
            "لم أسمع صوتك منذ فترة، لذلك سأنهي المكالمة الآن. "
            "شكراً للتواصل مع City General Hospital. مع السلامة."
        ),
        "followups": [
            "مرحباً، هل ما زلت معنا؟",
            "هل تستطيع سماعي؟",
            "أنا هنا عندما تكون جاهزاً.",
        ],
    },
}


def normalize_language(raw_lang: str | None) -> str:
    lang = (raw_lang or "en").strip().lower()
    return lang if lang in SUPPORTED_LANGUAGES else "en"


def get_language_setting(lang: str) -> dict[str, Any]:
    return LANGUAGE_SETTINGS[normalize_language(lang)]


def extract_preferred_language(ctx: agents.JobContext) -> str:
    candidates: list[str | None] = []

    try:
        job_metadata = getattr(getattr(ctx, "job", None), "metadata", None)
        if job_metadata:
            parsed = json.loads(job_metadata) if isinstance(job_metadata, str) else job_metadata
            if isinstance(parsed, dict):
                candidates.append(parsed.get("preferred_language"))
    except Exception:
        pass

    try:
        for participant in ctx.room.remote_participants.values():
            metadata = getattr(participant, "metadata", None)
            if not metadata:
                continue
            parsed = json.loads(metadata) if isinstance(metadata, str) else metadata
            if isinstance(parsed, dict):
                candidates.append(parsed.get("preferred_language"))
    except Exception:
        pass

    for candidate in candidates:
        if candidate:
            return normalize_language(candidate)

    return "en"


# ---------------------------------------------------------------------------
# Session data
# ---------------------------------------------------------------------------
@dataclass
class SessionData:
    room_name: str | None = None
    end_reason: str = "unknown"
    tool_calls_log: list = field(default_factory=list)
    room: Any = None
    language: str = "en"
    tts_provider: str = "unknown"


# ---------------------------------------------------------------------------
# AGENT
# ---------------------------------------------------------------------------
class HospitalReceptionAgent(Agent):
    def __init__(self, session_data: SessionData):
        self.session_data = session_data
        lang = LANGUAGE_NAMES.get(session_data.language, "English")
        greeting = get_language_setting(session_data.language)["greeting"]

        super().__init__(
            instructions=(
                f"You are Sophia, the reception assistant at {HOSPITAL_NAME}. "
                f"Always respond in {lang}. "
                f"Be warm, polite, and concise. Max 80 words per reply. "
                f"You can help with hospital information, departments, timings, appointments, and general guidance. "
                f"Hospital phone: {HOSPITAL_PHONE}. "
                f"Hospital address: {HOSPITAL_ADDRESS}. "
                f"Hospital website: {HOSPITAL_WEBSITE}. "
                f'Opening greeting: "{greeting}"'
            )
        )


# ---------------------------------------------------------------------------
# Groq summary generator
# ---------------------------------------------------------------------------
def generate_summary_with_groq_sync(transcript_text: str) -> dict:
    transcript_text = transcript_text[-3000:] if len(transcript_text) > 3000 else transcript_text

    summary_prompt = f"""Analyze this voice agent conversation transcript.

Transcript:
{transcript_text}

Return ONLY a JSON object with this structure:
{{
  "tool_name": "voice_interactive_session",
  "context": "Brief paragraph of what happened.",
  "goal": "What should happen next.",
  "call_ended_naturally": true,
  "agent_initiated_end": false
}}"""

    try:
        from groq import Groq
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))

        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a conversation analysis assistant. Always respond with valid JSON only."
                },
                {"role": "user", "content": summary_prompt}
            ],
            model="llama-3.1-8b-instant",
            temperature=0.3,
            response_format={"type": "json_object"}
        )

        content = chat_completion.choices[0].message.content
        summary_json = json.loads(content)
        tokens_used = getattr(getattr(chat_completion, "usage", None), "total_tokens", None)

        return {
            "success": True,
            "summary": summary_json,
            "tokens_used": tokens_used,
            "model": "llama-3.1-8b-instant"
        }

    except json.JSONDecodeError as e:
        return {"success": False, "error": f"JSON parsing error: {str(e)}"}
    except Exception as e:
        import traceback
        return {"success": False, "error": str(e), "traceback": traceback.format_exc()}


# ---------------------------------------------------------------------------
# Save conversation summary
# ---------------------------------------------------------------------------
def save_conversation_summary_sync(
    log_path: str,
    room_name: str,
    end_reason: str = "unknown",
    tool_calls: list | None = None
):
    try:
        if not os.path.exists(log_path):
            print(f"⚠️ Log file not found: {log_path}")
            return

        with open(log_path, "r", encoding="utf-8") as f:
            transcript = f.read()

        if not transcript.strip():
            print("⚠️ Transcript is empty, skipping summary generation")
            return

        summary_result = generate_summary_with_groq_sync(transcript)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_room = room_name.translate(str.maketrans('/\\:*?"<>|', '_________'))
        summary_path = os.path.join("logs", f"summary_{safe_room}_{timestamp}.json")

        summary_output = summary_result.get("summary", {}) if summary_result.get("success") else {
            "tool_name": "voice_interactive_session",
            "context": "Error generating summary",
            "goal": "Retry summary generation",
        }

        summary_output["_metadata"] = {
            "room_name": room_name,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "end_reason": end_reason,
            "error": summary_result.get("error"),
        }

        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_output, f, ensure_ascii=False, indent=2)

        print(f"✅ Summary saved: {summary_path}")

    except Exception as e:
        print(f"❌ Error generating summary: {e}")


# ---------------------------------------------------------------------------
# TTS selection
# ---------------------------------------------------------------------------
def env_flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def build_tts(lang_cfg: dict[str, Any]) -> tuple[Any, str]:
    use_cartesia = env_flag("USE_CARTESIA_TTS", "true")
    use_openai_fallback = env_flag("USE_OPENAI_FALLBACK_TTS", "true")

    cartesia_key = os.getenv("CARTESIA_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if use_cartesia and cartesia_key:
        try:
            tts = cartesia.TTS(
                model="sonic-3",
                voice=lang_cfg["voice"],
                language=lang_cfg["cartesia"],
            )
            return tts, "cartesia"
        except Exception as e:
            logger.warning(f"Cartesia TTS init failed: {e}")

    if use_openai_fallback and openai_key:
        try:
            tts = openai.TTS(
                model="gpt-4o-mini-tts",
                voice=lang_cfg["openai_tts_voice"],
                instructions="Speak in a warm, polite, clear hospital receptionist tone.",
            )
            return tts, "openai"
        except Exception as e:
            logger.warning(f"OpenAI TTS init failed: {e}")

    raise RuntimeError(
        "No TTS provider available. Set CARTESIA_API_KEY or OPENAI_API_KEY in .env."
    )


# ---------------------------------------------------------------------------
# Prewarm
# ---------------------------------------------------------------------------
def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load(
        activation_threshold=0.6,
        min_speech_duration=0.25,
        min_silence_duration=0.45,
        prefix_padding_duration=0.15,
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
async def entrypoint(ctx: agents.JobContext):
    print(f"\n{'=' * 60}")
    print("🏥 Starting Hospital Reception Agent")
    print(f"{'=' * 60}\n")

    await ctx.connect()

    preferred_language = extract_preferred_language(ctx)
    lang_cfg = get_language_setting(preferred_language)
    print(f"🌐 Language: {preferred_language} ({LANGUAGE_NAMES.get(preferred_language, 'English')})")

    tts_plugin, tts_provider = build_tts(lang_cfg)
    print(f"🔊 TTS Provider: {tts_provider}")

    vad_instance = ctx.proc.userdata.get("vad")
    if vad_instance is None:
        vad_instance = silero.VAD.load(
            activation_threshold=0.6,
            min_speech_duration=0.25,
            min_silence_duration=0.45,
            prefix_padding_duration=0.15,
        )

    session = AgentSession(
        stt=inference.STT(
            model="cartesia/ink-whisper",
            language=lang_cfg["cartesia"],
        ),
        llm=groq.LLM(
            model="llama-3.1-8b-instant",
            temperature=0.3,
        ),
        tts=tts_plugin,
        vad=vad_instance,
        turn_detection="stt",
        min_endpointing_delay=0.4,
        max_endpointing_delay=3.0,
        allow_interruptions=True,
    )

    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_room = ctx.room.name.translate(str.maketrans('/\\:*?"<>|', '_________'))
    log_path = os.path.join("logs", f"companion_chat_{safe_room}_{timestamp}.log")

    session_data = SessionData(
        room_name=ctx.room.name,
        language=preferred_language,
        room=ctx.room,
        tts_provider=tts_provider,
    )

    idle_disconnect_triggered = False

    async def idle_disconnect():
        nonlocal idle_disconnect_triggered
        if idle_disconnect_triggered:
            return
        idle_disconnect_triggered = True
        session_data.end_reason = "idle_timeout"
        session.shutdown(drain=True)
        try:
            await ctx.room.disconnect()
        except Exception:
            pass

    idle = IdleManager(
        followup_messages=lang_cfg["followups"],
        disconnect_message=lang_cfg["idle_disconnect"],
        say_fn=session.say,
        disconnect_fn=idle_disconnect,
    )

    @session.on("conversation_item_added")
    def on_conversation_item_added(event: ConversationItemAddedEvent):
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                text = event.item.text_content or "[no text]"
                f.write(f"{datetime.now().isoformat()} [{event.item.role}] {text}\n")
        except Exception as e:
            print(f"❌ Log write error: {e}")

    @session.on("agent_state_changed")
    def on_agent_state_changed(ev):
        if idle_disconnect_triggered:
            idle.stop()
            return
        if ev.new_state == "speaking":
            idle.pause()
        elif ev.new_state == "listening":
            idle.start_timer()

    @session.on("user_state_changed")
    def on_user_state_changed(ev):
        if idle_disconnect_triggered:
            idle.stop()
            return
        if ev.new_state == "speaking":
            idle.reset_on_user_speech()

    async def on_shutdown():
        try:
            idle.stop()
            if os.path.exists(log_path):
                await asyncio.to_thread(
                    save_conversation_summary_sync,
                    log_path,
                    ctx.room.name,
                    session_data.end_reason,
                    [],
                )
        except Exception as e:
            print(f"❌ Shutdown error: {e}")

    ctx.add_shutdown_callback(on_shutdown)

    await session.start(
        room=ctx.room,
        agent=HospitalReceptionAgent(session_data),
    )

    await session.generate_reply(
        instructions=f"Say this exact greeting: '{lang_cfg['greeting']}'",
        allow_interruptions=False,
    )

    idle.enable()
    idle.start_timer()
    print("✅ Reception agent running\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    agents.cli.run_app(
        agents.WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="hospital-agent",
            worker_type=WorkerType.ROOM,
            prewarm_fnc=prewarm,
        )
    )