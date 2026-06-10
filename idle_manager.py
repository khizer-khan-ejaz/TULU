"""Idle silence manager for staged follow-up and automatic disconnect."""

import asyncio
import random
from typing import Awaitable, Callable, List, Optional

FOLLOWUP_MESSAGES = [
    "Hello? Are you still there?",
    "Are you still with me?",
    "Is anyone there?",
    "Just checking in - are you still connected?",
    "Let me know if you're still there.",
    "I'm here whenever you're ready.",
    "Please let me know if you can hear me.",
    "Still waiting for your response.",
    "Are you able to reply right now?",
]

# Timeline (seconds):
# Silence >= FOLLOWUP_AFTER  -> follow-up #1
# Silence >= HANGUP_AFTER_1  -> follow-up #2
# Silence >= HANGUP_AFTER_2  -> disconnect message + hangup
FOLLOWUP_AFTER = 10
HANGUP_AFTER_1 = 7
HANGUP_AFTER_2 = 5

_STAGE_WAITS = [FOLLOWUP_AFTER, HANGUP_AFTER_1, HANGUP_AFTER_2]


class IdleManager:
    """Tracks silence and triggers follow-ups then disconnect."""

    def __init__(
        self,
        followup_messages: List[str],
        disconnect_message: str,
        say_fn: Callable[[str], Awaitable[None]],
        disconnect_fn: Callable[[], Awaitable[None]],
    ):
        self.followup_messages = followup_messages
        self.disconnect_message = disconnect_message
        self._say = say_fn
        self._disconnect = disconnect_fn

        self.idle_count: int = 0
        self.enabled: bool = False
        self._task: Optional[asyncio.Task] = None

    def enable(self):
        """Enable idle checks."""
        self.enabled = True

    def start_timer(self):
        """Start or restart timer from current idle stage."""
        if not self.enabled:
            return
        self._cancel_task()
        self._task = asyncio.create_task(self._run_idle_sequence())

    def pause(self):
        """Pause idle timer while agent is speaking."""
        self._cancel_task()

    def reset_on_user_speech(self):
        """Reset silence stage when user speaks."""
        self.idle_count = 0
        self.start_timer()

    def stop(self):
        """Disable all idle behavior and cancel pending timer."""
        self.enabled = False
        self._cancel_task()

    def _cancel_task(self):
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = None

    async def _run_idle_sequence(self):
        stage = self.idle_count
        wait_time = _STAGE_WAITS[min(stage, len(_STAGE_WAITS) - 1)]

        try:
            await asyncio.sleep(wait_time)
        except asyncio.CancelledError:
            return

        if not self.enabled:
            return

        self.idle_count += 1
        self._task = None

        if self.idle_count <= 2:
            await self._say(random.choice(self.followup_messages))
        else:
            await self._say(self.disconnect_message)
            await asyncio.sleep(0.5)
            await self._disconnect()
