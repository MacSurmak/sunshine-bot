"""Unified slotless daily digest planner and Redis persistence store.

Responsibility:
    Plans an entire day of digests in advance across a single active window
    (e.g. `09:00-22:00`) with randomized message count (`daily_count`), guaranteed
    minimum inter-message spacing (`min_gap_minutes`), declarative placement rules
    (`first`, `after_first`, `last`, `any`), required guarantees, and weighted
    priority selection without any hardcoded modifier names.

Invariants:
    - Pure planning logic (`build_daily_plan`) is stateless and uses `secrets`
      for unbiased timing and weighted sampling.
    - Every `PlannedDigest` timestamp lies inside `[window_start, window_end]`
      with pairwise spacing `>= min_gap_minutes`.
    - `DailyPlanStore` persists today's plan in Redis (48h TTL) so container
      restarts preserve the exact planned times and modifiers.
    - Zero `Any`, zero `object`, zero hardcoded modifier IDs.

Dependencies:
    collections.abc, dataclasses, datetime, json, secrets, typing, zoneinfo,
    redis.asyncio, bot_core.config.settings.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Final
from zoneinfo import ZoneInfo

from redis.asyncio import Redis

from bot_core.config.settings import DigestModifierPolicy, DigestSettings, ModifierPlacement
from bot_core.domain.formatting import JsonValue

_PLAN_KEY_PREFIX: Final[str] = "sunshine:daily_plan:"
_PLAN_TTL_SEC: Final[int] = 48 * 3600
_WEIGHT_SCALE: Final[int] = 1000
_RECENT_REPEAT_FACTOR: Final[float] = 0.5


@dataclass(frozen=True)
class PlannedDigest:
    """Single pre-planned digest delivery inside a `DailyPlan`."""

    index: int
    run_at: datetime
    modifier_ids: tuple[str, ...]

    @property
    def slot_id(self) -> str:
        """Stable identifier for DB `digest_type` and APScheduler job IDs."""
        return f"plan_{self.index + 1}"

    @property
    def label(self) -> str:
        """Human-readable label for admin traces and logs."""
        return f"Выпуск #{self.index + 1} ({self.run_at.strftime('%H:%M')})"


@dataclass(frozen=True)
class DailyPlan:
    """Full day schedule of pre-planned digests."""

    plan_date: date
    entries: tuple[PlannedDigest, ...]


def _rand_inclusive(lo: int, hi: int) -> int:
    if lo >= hi:
        return lo
    return lo + secrets.randbelow(hi - lo + 1)


def _sample_spaced_minutes(
    *,
    start_min: int,
    end_min: int,
    count: int,
    min_gap: int,
) -> tuple[int, ...]:
    """Samples `count` sorted minute offsets in `[start_min, end_min]` with `>= min_gap` spacing."""
    if count <= 0:
        return ()
    if count == 1:
        return (_rand_inclusive(start_min, end_min),)
    total_span = end_min - start_min
    slack = max(0, total_span - min_gap * (count - 1))
    draws = sorted(secrets.randbelow(slack + 1) for _ in range(count))
    return tuple(start_min + draws[idx] + idx * min_gap for idx in range(count))


def _placement_matches(placement: ModifierPlacement, *, index: int, total: int) -> bool:
    if placement == ModifierPlacement.FIRST:
        return index == 0
    if placement == ModifierPlacement.LAST:
        return index == total - 1
    if placement == ModifierPlacement.AFTER_FIRST:
        return index > 0
    return True


def _weighted_pick(candidates: Sequence[tuple[str, float]]) -> str:
    scaled = [max(1, round(weight * _WEIGHT_SCALE)) for _, weight in candidates]
    total = sum(scaled)
    ticket = secrets.randbelow(total)
    acc = 0
    for (mod_id, _), weight_int in zip(candidates, scaled, strict=True):
        acc += weight_int
        if ticket < acc:
            return mod_id
    return candidates[-1][0]


def _effective_weight(
    mod_id: str,
    policy: DigestModifierPolicy,
    recent_set: frozenset[str],
) -> float:
    if mod_id in recent_set:
        return max(0.05, policy.weight * _RECENT_REPEAT_FACTOR)
    return policy.weight


def _place_required_modifiers(
    *,
    count: int,
    active_policies: dict[str, DigestModifierPolicy],
    buckets: list[list[str]],
    usage: dict[str, int],
) -> None:
    """Assigns all `required: true` modifiers according to their `placement` rule."""
    for mod_id, policy in active_policies.items():
        if not policy.required:
            continue
        if policy.placement == ModifierPlacement.FIRST:
            buckets[0].append(mod_id)
            usage[mod_id] += 1
        elif policy.placement == ModifierPlacement.LAST:
            buckets[count - 1].append(mod_id)
            usage[mod_id] += 1
        elif policy.placement == ModifierPlacement.AFTER_FIRST:
            for idx in range(1, count):
                buckets[idx].append(mod_id)
                usage[mod_id] += 1
        else:
            picks = min(policy.max_per_day, count)
            available_indices = list(range(count))
            for _ in range(picks):
                pos = secrets.randbelow(len(available_indices))
                chosen_idx = available_indices.pop(pos)
                buckets[chosen_idx].append(mod_id)
                usage[mod_id] += 1


def _fill_optional_modifiers(
    *,
    count: int,
    active_policies: dict[str, DigestModifierPolicy],
    buckets: list[list[str]],
    usage: dict[str, int],
    per_msg_bounds: tuple[int, int],
    recent_set: frozenset[str],
) -> None:
    """Fills remaining per-message content budgets using weighted random draw."""
    lo_mods, hi_mods = per_msg_bounds
    for idx in range(count):
        target_cost = _rand_inclusive(lo_mods, hi_mods)
        current_cost = sum(active_policies[m].slot_cost for m in buckets[idx])
        while current_cost < target_cost:
            remaining_budget = target_cost - current_cost
            eligible: list[tuple[str, float]] = []
            for mod_id, policy in active_policies.items():
                if policy.required:
                    continue
                if mod_id in buckets[idx]:
                    continue
                if usage[mod_id] >= policy.max_per_day:
                    continue
                if not _placement_matches(policy.placement, index=idx, total=count):
                    continue
                if policy.slot_cost > remaining_budget:
                    continue
                eligible.append((mod_id, _effective_weight(mod_id, policy, recent_set)))
            if not eligible:
                break
            chosen = _weighted_pick(eligible)
            buckets[idx].append(chosen)
            usage[chosen] += 1
            current_cost += active_policies[chosen].slot_cost


def _resolve_plan_count(
    *,
    settings: DigestSettings,
    start_min: int,
    end_min: int,
    count_override: int | None,
) -> int:
    lo_count, hi_count = settings.daily_count_bounds
    max_feasible = 1 + max(0, (end_min - start_min) // settings.min_gap_minutes)
    if count_override is not None:
        return min(count_override, max_feasible)
    return _rand_inclusive(min(lo_count, max_feasible), min(hi_count, max_feasible))


def build_daily_plan(
    *,
    plan_date: date,
    tz: ZoneInfo,
    settings: DigestSettings,
    registered_ids: frozenset[str],
    recent_sets: Sequence[frozenset[str]] = (),
    start_minute_override: int | None = None,
    count_override: int | None = None,
    index_offset: int = 0,
    allow_first_placement: bool = True,
) -> DailyPlan:
    """Builds a complete, spaced, priority-weighted daily plan for `plan_date`."""
    start_min = (
        max(settings.window_start_minutes, start_minute_override)
        if start_minute_override is not None
        else settings.window_start_minutes
    )
    end_min = settings.window_end_minutes
    if start_min > end_min:
        return DailyPlan(plan_date=plan_date, entries=())

    count = _resolve_plan_count(
        settings=settings,
        start_min=start_min,
        end_min=end_min,
        count_override=count_override,
    )
    if count <= 0:
        return DailyPlan(plan_date=plan_date, entries=())

    minutes = _sample_spaced_minutes(
        start_min=start_min,
        end_min=end_min,
        count=count,
        min_gap=settings.min_gap_minutes,
    )

    active_policies: dict[str, DigestModifierPolicy] = {}
    for mod_id, policy in settings.modifiers.items():
        if mod_id not in registered_ids:
            continue
        if not allow_first_placement and policy.placement == ModifierPlacement.FIRST:
            continue
        active_policies[mod_id] = policy

    buckets: list[list[str]] = [[] for _ in range(count)]
    usage: dict[str, int] = {mod_id: 0 for mod_id in active_policies}

    if allow_first_placement:
        _place_required_modifiers(
            count=count,
            active_policies=active_policies,
            buckets=buckets,
            usage=usage,
        )
    else:
        for mod_id, policy in active_policies.items():
            if not policy.required:
                continue
            if policy.placement == ModifierPlacement.AFTER_FIRST:
                for idx in range(count):
                    buckets[idx].append(mod_id)
                    usage[mod_id] += 1
            elif policy.placement == ModifierPlacement.LAST:
                buckets[count - 1].append(mod_id)
                usage[mod_id] += 1

    recent_union: frozenset[str] = (
        frozenset().union(*recent_sets[:2]) if recent_sets else frozenset()
    )
    _fill_optional_modifiers(
        count=count,
        active_policies=active_policies,
        buckets=buckets,
        usage=usage,
        per_msg_bounds=settings.modifiers_per_message_bounds,
        recent_set=recent_union,
    )

    entries: list[PlannedDigest] = []
    for idx, minute_of_day in enumerate(minutes):
        run_dt = datetime.combine(
            plan_date,
            time(hour=minute_of_day // 60, minute=minute_of_day % 60),
            tzinfo=tz,
        )
        entries.append(
            PlannedDigest(
                index=index_offset + idx,
                run_at=run_dt,
                modifier_ids=tuple(buckets[idx]),
            )
        )
    return DailyPlan(plan_date=plan_date, entries=tuple(entries))


def serialize_daily_plan(plan: DailyPlan) -> str:
    """Serializes a `DailyPlan` to compact JSON for Redis persistence."""
    payload = {
        "plan_date": plan.plan_date.isoformat(),
        "entries": [
            {
                "index": item.index,
                "run_at": item.run_at.isoformat(),
                "modifier_ids": list(item.modifier_ids),
            }
            for item in plan.entries
        ],
    }
    return json.dumps(payload, ensure_ascii=False)


def _parse_plan_entry(item: JsonValue, *, tz: ZoneInfo) -> PlannedDigest | None:
    if not isinstance(item, dict):
        return None
    idx = item.get("index")
    run_at_raw = item.get("run_at")
    mod_ids = item.get("modifier_ids")
    if (
        not isinstance(idx, int)
        or not isinstance(run_at_raw, str)
        or not isinstance(mod_ids, list)
        or not all(isinstance(m, str) for m in mod_ids)
    ):
        return None
    try:
        run_at = datetime.fromisoformat(run_at_raw).astimezone(tz)
    except ValueError:
        return None
    str_mods = tuple(m for m in mod_ids if isinstance(m, str))
    return PlannedDigest(index=idx, run_at=run_at, modifier_ids=str_mods)


def deserialize_daily_plan(raw: str, *, tz: ZoneInfo) -> DailyPlan | None:
    """Parses a Redis-stored JSON string back into a `DailyPlan`, returning None if invalid."""
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return None
        raw_date = parsed.get("plan_date")
        raw_entries = parsed.get("entries")
        if not isinstance(raw_date, str) or not isinstance(raw_entries, list):
            return None
        plan_date = date.fromisoformat(raw_date)
    except ValueError:
        return None

    entries: list[PlannedDigest] = []
    for item in raw_entries:
        parsed_entry = _parse_plan_entry(item, tz=tz)
        if parsed_entry is None:
            return None
        entries.append(parsed_entry)
    return DailyPlan(plan_date=plan_date, entries=tuple(entries))


class DailyPlanStore:
    """Redis-backed persistence for today's pre-planned digest schedule."""

    def __init__(self, redis_client: Redis, *, tz: ZoneInfo) -> None:
        self._redis = redis_client
        self._tz = tz

    def _key(self, plan_date: date) -> str:
        return f"{_PLAN_KEY_PREFIX}{plan_date.isoformat()}"

    async def get_plan(self, plan_date: date) -> DailyPlan | None:
        """Fetches the stored `DailyPlan` for `plan_date`, or None if absent."""
        raw = await self._redis.get(self._key(plan_date))
        if raw is None:
            return None
        text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        return deserialize_daily_plan(text, tz=self._tz)

    async def save_plan(self, plan: DailyPlan) -> None:
        """Persists `plan` into Redis with a 48-hour TTL."""
        await self._redis.set(
            self._key(plan.plan_date),
            serialize_daily_plan(plan),
            ex=_PLAN_TTL_SEC,
        )

    async def get_or_create_plan(
        self,
        *,
        plan_date: date,
        settings: DigestSettings,
        registered_ids: frozenset[str],
        recent_sets: Sequence[frozenset[str]] = (),
    ) -> DailyPlan:
        """Loads today's plan if already created, otherwise builds and persists a fresh one."""
        existing = await self.get_plan(plan_date)
        if existing is not None:
            return existing
        plan = build_daily_plan(
            plan_date=plan_date,
            tz=self._tz,
            settings=settings,
            registered_ids=registered_ids,
            recent_sets=recent_sets,
        )
        await self.save_plan(plan)
        return plan

    async def reroll_remaining_plan(
        self,
        *,
        now_local: datetime,
        settings: DigestSettings,
        registered_ids: frozenset[str],
        recent_sets: Sequence[frozenset[str]] = (),
    ) -> DailyPlan:
        """Keeps already-past entries for today and re-rolls all remaining future entries."""
        today = now_local.date()
        existing = await self.get_plan(today)
        past_entries = (
            tuple(item for item in existing.entries if item.run_at <= now_local)
            if existing is not None
            else ()
        )
        earliest_dt = now_local + timedelta(minutes=5)
        if earliest_dt.date() != today:
            updated = DailyPlan(plan_date=today, entries=past_entries)
            await self.save_plan(updated)
            return updated

        start_min = earliest_dt.hour * 60 + earliest_dt.minute
        lo_total, hi_total = settings.daily_count_bounds
        target_total = _rand_inclusive(lo_total, hi_total)
        remaining_count = max(1, target_total - len(past_entries))

        tail = build_daily_plan(
            plan_date=today,
            tz=self._tz,
            settings=settings,
            registered_ids=registered_ids,
            recent_sets=recent_sets,
            start_minute_override=start_min,
            count_override=remaining_count,
            index_offset=len(past_entries),
            allow_first_placement=not past_entries,
        )
        combined = DailyPlan(plan_date=today, entries=past_entries + tail.entries)
        await self.save_plan(combined)
        return combined
