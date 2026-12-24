"""Per-chat concurrency coordinator: burst debounce, single-flight turns, epochs, and heavy guards.

Responsibility:
    Prevents overlapping LLM turns, out-of-order replies, screen clobbering when
    the user clicks menu buttons mid-turn, and duplicate heavy callback triggers
    (such as double-clicking test digest generation).

Invariants:
    - At most ONE active chat-agent turn executes per `chat_id` at any time.
    - Rapid consecutive text messages within `debounce_sec` are coalesced into
      a single newline-joined user turn.
    - Messages arriving while a turn is already in flight are buffered and
      processed immediately in the next sequential turn (seeing updated history).
    - Navigation events (`/start`, FSM entry, menu callbacks) bump `chat_epoch`
      so stale in-flight turns never overwrite an open menu or FSM screen.
    - Zero `Any`, zero `object`, zero global mutable state.

Dependencies:
    asyncio, collections.abc, contextlib.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

type ChatTurnCallback = Callable[[str, int], Awaitable[None]]


class _ChatSlot:
    """Mutable per-chat coordination state owned exclusively by `ChatCoordinator`."""

    __slots__ = ("debounce_task", "epoch", "pending_texts", "running")

    def __init__(self) -> None:
        self.epoch: int = 0
        self.pending_texts: list[str] = []
        self.running: bool = False
        self.debounce_task: asyncio.Task[None] | None = None


class ChatCoordinator:
    """Coordinates free-text chat turns, UI epochs, and heavy-action locks per chat."""

    def __init__(self, *, debounce_sec: float = 1.5) -> None:
        if debounce_sec < 0.0:
            msg = "debounce_sec must be non-negative"
            raise ValueError(msg)
        self._debounce_sec = debounce_sec
        self._slots: dict[int, _ChatSlot] = {}
        self._heavy_busy: set[int] = set()

    def _slot(self, chat_id: int) -> _ChatSlot:
        slot = self._slots.get(chat_id)
        if slot is None:
            slot = _ChatSlot()
            self._slots[chat_id] = slot
        return slot

    def get_epoch(self, chat_id: int) -> int:
        """Returns the current navigation epoch for `chat_id`."""
        return self._slot(chat_id).epoch

    def bump_epoch(self, chat_id: int) -> int:
        """Increments navigation epoch and cancels any pending debounce timer for `chat_id`."""
        slot = self._slot(chat_id)
        slot.epoch += 1
        if slot.debounce_task is not None and not slot.debounce_task.done():
            slot.debounce_task.cancel()
        return slot.epoch

    def is_epoch_current(self, chat_id: int, expected_epoch: int) -> bool:
        """Returns True iff no navigation event superseded `expected_epoch`."""
        return self._slot(chat_id).epoch == expected_epoch

    async def submit_message(
        self,
        *,
        chat_id: int,
        text: str,
        on_turn: ChatTurnCallback,
    ) -> None:
        """Buffers `text`, coalesces rapid bursts, and runs turns strictly sequentially."""
        slot = self._slot(chat_id)
        slot.pending_texts.append(text)

        if slot.running:
            return

        if slot.debounce_task is not None and not slot.debounce_task.done():
            slot.debounce_task.cancel()

        if self._debounce_sec > 0.0:
            ready = asyncio.Event()

            async def _wait_debounce() -> None:
                try:
                    await asyncio.sleep(self._debounce_sec)
                    ready.set()
                except asyncio.CancelledError:
                    return

            timer_task = asyncio.create_task(_wait_debounce())
            slot.debounce_task = timer_task
            await timer_task
            if not ready.is_set():
                return

        if slot.running or not slot.pending_texts:
            return

        slot.running = True
        try:
            while slot.pending_texts:
                batch = "\n".join(slot.pending_texts)
                slot.pending_texts.clear()
                turn_epoch = slot.epoch
                await on_turn(batch, turn_epoch)
        finally:
            slot.running = False

    def is_heavy_busy(self, user_id: int) -> bool:
        """Returns True if a heavy operation is already running for `user_id`."""
        return user_id in self._heavy_busy

    @asynccontextmanager
    async def heavy_guard(self, user_id: int) -> AsyncIterator[bool]:
        """Acquires a non-reentrant heavy-action guard for `user_id`."""
        if user_id in self._heavy_busy:
            yield False
            return
        self._heavy_busy.add(user_id)
        try:
            yield True
        finally:
            self._heavy_busy.discard(user_id)
