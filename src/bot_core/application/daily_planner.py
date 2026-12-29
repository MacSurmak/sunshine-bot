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
import math
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Final
from zoneinfo import ZoneInfo

from redis.asyncio import Redis

from bot_core.application.note_service import parse_iso_time
from bot_core.config.settings import DigestModifierPolicy, DigestSettings, ModifierPlacement
from bot_core.domain.formatting import JsonValue

_PLAN_KEY_PREFIX: Final[str] = "sunshine:daily_plan:"
_PLAN_TTL_SEC: Final[int] = 48 * 3600
_WEIGHT_SCALE: Final[int] = 1000
_PROB_SCALE: Final[int] = 1_000_000_000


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


def _sample_uniform_spaced(
    *,
    start_min: int,
    end_min: int,
    count: int,
    min_gap: int,
) -> tuple[int, ...]:
    if count <= 0:
        return ()
    if count == 1:
        return (_rand_inclusive(start_min, end_min),)
    total_span = max(0, end_min - start_min)
    slack = max(0, total_span - min_gap * (count - 1))
    draws = sorted(secrets.randbelow(slack + 1) for _ in range(count))
    return tuple(start_min + draws[idx] + idx * min_gap for idx in range(count))


def _sample_single_minute(
    *,
    start_min: int,
    end_min: int,
    anchor_start: bool,
    anchor_end: bool,
    edge_jitter: int,
) -> int:
    if anchor_end and not anchor_start:
        return _rand_inclusive(max(start_min, end_min - edge_jitter), end_min)
    if anchor_start and not anchor_end:
        return _rand_inclusive(start_min, min(end_min, start_min + edge_jitter))
    return _rand_inclusive(start_min, end_min)


def _sample_spaced_minutes(
    *,
    start_min: int,
    end_min: int,
    count: int,
    min_gap: int,
    anchor_start: bool = True,
    anchor_end: bool = True,
    edge_jitter: int = 0,
) -> tuple[int, ...]:
    """Samples `count` sorted minute offsets with edge-anchored jitter and random interior."""
    if count <= 0:
        return ()
    if count == 1:
        return (
            _sample_single_minute(
                start_min=start_min,
                end_min=end_min,
                anchor_start=anchor_start,
                anchor_end=anchor_end,
                edge_jitter=edge_jitter,
            ),
        )
    if not anchor_start and not anchor_end:
        return _sample_uniform_spaced(
            start_min=start_min,
            end_min=end_min,
            count=count,
            min_gap=min_gap,
        )

    max_first = max(start_min, end_min - min_gap * (count - 1))
    if anchor_start and anchor_end:
        first = _rand_inclusive(start_min, min(start_min + edge_jitter, max_first))
        min_last = min(end_min, first + min_gap * (count - 1))
        last = _rand_inclusive(max(min_last, end_min - edge_jitter), end_min)
        interior = _sample_uniform_spaced(
            start_min=first + min_gap,
            end_min=last - min_gap,
            count=count - 2,
            min_gap=min_gap,
        )
        return (first, *interior, last)

    if anchor_end:
        min_last = min(end_min, start_min + min_gap * (count - 1))
        last = _rand_inclusive(max(min_last, end_min - edge_jitter), end_min)
        prefix = _sample_uniform_spaced(
            start_min=start_min,
            end_min=last - min_gap,
            count=count - 1,
            min_gap=min_gap,
        )
        return (*prefix, last)

    first = _rand_inclusive(start_min, min(start_min + edge_jitter, max_first))
    suffix = _sample_uniform_spaced(
        start_min=first + min_gap,
        end_min=end_min,
        count=count - 1,
        min_gap=min_gap,
    )
    return (first, *suffix)

def _placement_matches(placement: ModifierPlacement, *, index: int, total: int) -> bool:
    if placement == ModifierPlacement.FIRST:
        return index == 0
    if placement == ModifierPlacement.LAST:
        return index == total - 1
    if placement == ModifierPlacement.FIRST_AND_LAST:
        return index in (0, total - 1)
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


def _recency_distance(mod_id: str, recent_sets: Sequence[frozenset[str]]) -> int | None:
    """Returns 1-based digest distance since `mod_id` last appeared, or None if absent."""
    for distance, mod_set in enumerate(recent_sets, start=1):
        if mod_id in mod_set:
            return distance
    return None


def effective_weight(
    mod_id: str,
    policy: DigestModifierPolicy,
    *,
    total_optional_weight: float,
    recent_sets: Sequence[frozenset[str]],
) -> float:
    """Parameter-free exponential renewal weight: `w_m * (1 - exp(-p_m * d_m))`."""
    distance = _recency_distance(mod_id, recent_sets)
    if distance is None or total_optional_weight <= 0.0:
        return policy.weight
    rate = policy.weight / total_optional_weight
    return policy.weight * (1.0 - math.exp(-rate * distance))


def _bernoulli_sample(probability: float) -> bool:
    """Unbiased cryptographic Bernoulli trial with exact success rate `probability`."""
    if probability >= 1.0:
        return True
    if probability <= 0.0:
        return False
    return secrets.randbelow(_PROB_SCALE) < round(probability * _PROB_SCALE)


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
        elif policy.placement == ModifierPlacement.FIRST_AND_LAST:
            buckets[0].append(mod_id)
            usage[mod_id] += 1
            if count > 1:
                buckets[count - 1].append(mod_id)
                usage[mod_id] += 1
        elif policy.placement == ModifierPlacement.AFTER_FIRST:
            for idx in range(1, count):
                buckets[idx].append(mod_id)
                usage[mod_id] += 1
        elif policy.placement == ModifierPlacement.EVERY:
            for idx in range(count):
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


def _pick_optional_for_slot(
    *,
    idx: int,
    count: int,
    remaining_budget: int,
    active_policies: dict[str, DigestModifierPolicy],
    allowed_optional_ids: frozenset[str],
    total_optional_weight: float,
    buckets: list[list[str]],
    usage: dict[str, int],
    recent_sets: Sequence[frozenset[str]],
    require_positive_cost: bool = False,
) -> int | None:
    eligible: list[tuple[str, float]] = []
    for mod_id, policy in active_policies.items():
        if policy.required or mod_id not in allowed_optional_ids:
            continue
        if mod_id in buckets[idx] or usage[mod_id] >= policy.max_per_day:
            continue
        if not _placement_matches(policy.placement, index=idx, total=count):
            continue
        if require_positive_cost and policy.slot_cost <= 0:
            continue
        if policy.slot_cost > remaining_budget:
            continue
        eff = effective_weight(
            mod_id,
            policy,
            total_optional_weight=total_optional_weight,
            recent_sets=recent_sets,
        )
        eligible.append((mod_id, eff))
    if not eligible:
        return None
    chosen = _weighted_pick(eligible)
    buckets[idx].append(chosen)
    usage[chosen] += 1
    return active_policies[chosen].slot_cost


def _fill_optional_modifiers(
    *,
    count: int,
    active_policies: dict[str, DigestModifierPolicy],
    buckets: list[list[str]],
    usage: dict[str, int],
    per_msg_bounds: tuple[int, int],
    recent_sets: Sequence[frozenset[str]],
) -> None:
    """Two-pass weighted allocation with Bernoulli eligibility and exponential renewal cooldown."""
    lo_mods, hi_mods = per_msg_bounds
    targets = [_rand_inclusive(lo_mods, hi_mods) for _ in range(count)]

    all_optional_ids = frozenset(
        mod_id for mod_id, policy in active_policies.items() if not policy.required
    )
    sampled_optional_ids = frozenset(
        mod_id
        for mod_id in all_optional_ids
        if _bernoulli_sample(active_policies[mod_id].probability)
    )
    total_optional_weight = sum(
        active_policies[mod_id].weight for mod_id in all_optional_ids
    )

    # Pass 1: prevent starvation of later slots by giving every zero-cost slot one content topic first.
    for idx in range(count):
        current_cost = sum(active_policies[m].slot_cost for m in buckets[idx])
        if current_cost == 0 and targets[idx] > 0:
            picked = _pick_optional_for_slot(
                idx=idx,
                count=count,
                remaining_budget=targets[idx],
                active_policies=active_policies,
                allowed_optional_ids=sampled_optional_ids,
                total_optional_weight=total_optional_weight,
                buckets=buckets,
                usage=usage,
                recent_sets=recent_sets,
                require_positive_cost=True,
            )
            if picked is None:
                _pick_optional_for_slot(
                    idx=idx,
                    count=count,
                    remaining_budget=targets[idx],
                    active_policies=active_policies,
                    allowed_optional_ids=all_optional_ids,
                    total_optional_weight=total_optional_weight,
                    buckets=buckets,
                    usage=usage,
                    recent_sets=recent_sets,
                    require_positive_cost=True,
                )

    # Pass 2: top up remaining per-message budgets in slot order from today's sampled optional pool.
    for idx in range(count):
        current_cost = sum(active_policies[m].slot_cost for m in buckets[idx])
        while current_cost < targets[idx]:
            added_cost = _pick_optional_for_slot(
                idx=idx,
                count=count,
                remaining_budget=targets[idx] - current_cost,
                active_policies=active_policies,
                allowed_optional_ids=sampled_optional_ids,
                total_optional_weight=total_optional_weight,
                buckets=buckets,
                usage=usage,
                recent_sets=recent_sets,
            )
            if added_cost is None:
                break
            current_cost += added_cost


def _max_content_slot_capacity(
    active_policies: dict[str, DigestModifierPolicy],
    *,
    allow_first_placement: bool,
) -> int | None:
    """Returns max slots that can carry >= 1 positive-cost modifier, or None if all cost 0."""
    has_positive = any(p.slot_cost > 0 for p in active_policies.values())
    if not has_positive:
        return None
    first_covered = False
    last_covered = False
    extra_required_slots = 0
    optional_slots = 0
    for policy in active_policies.values():
        if policy.slot_cost <= 0:
            continue
        if not policy.required:
            optional_slots += policy.max_per_day
            continue
        if policy.placement == ModifierPlacement.FIRST and allow_first_placement:
            first_covered = True
        elif policy.placement == ModifierPlacement.LAST:
            last_covered = True
        elif policy.placement == ModifierPlacement.FIRST_AND_LAST:
            if allow_first_placement:
                first_covered = True
            last_covered = True
        elif policy.placement == ModifierPlacement.ANY:
            extra_required_slots += policy.max_per_day
        elif policy.placement in (ModifierPlacement.AFTER_FIRST, ModifierPlacement.EVERY):
            return None
    return int(first_covered) + int(last_covered) + extra_required_slots + optional_slots


def _resolve_plan_count(
    *,
    settings: DigestSettings,
    start_min: int,
    end_min: int,
    count_override: int | None,
    content_capacity: int | None = None,
) -> int:
    lo_count, hi_count = settings.daily_count_bounds
    max_feasible = 1 + max(0, (end_min - start_min) // settings.min_gap_minutes)
    if count_override is not None:
        return min(count_override, max_feasible)
    if content_capacity is not None and content_capacity > 0:
        max_feasible = min(max_feasible, content_capacity)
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

    active_policies: dict[str, DigestModifierPolicy] = {}
    for mod_id, policy in settings.modifiers.items():
        if mod_id not in registered_ids:
            continue
        if not allow_first_placement and policy.placement == ModifierPlacement.FIRST:
            continue
        active_policies[mod_id] = policy

    content_capacity = _max_content_slot_capacity(
        active_policies,
        allow_first_placement=allow_first_placement,
    )
    count = _resolve_plan_count(
        settings=settings,
        start_min=start_min,
        end_min=end_min,
        count_override=count_override,
        content_capacity=content_capacity,
    )
    if count <= 0:
        return DailyPlan(plan_date=plan_date, entries=())

    minutes = _sample_spaced_minutes(
        start_min=start_min,
        end_min=end_min,
        count=count,
        min_gap=settings.min_gap_minutes,
        anchor_start=allow_first_placement,
        anchor_end=True,
        edge_jitter=settings.edge_jitter_minutes,
    )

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
            if policy.placement in (ModifierPlacement.AFTER_FIRST, ModifierPlacement.EVERY):
                for idx in range(count):
                    buckets[idx].append(mod_id)
                    usage[mod_id] += 1
            elif policy.placement in (ModifierPlacement.LAST, ModifierPlacement.FIRST_AND_LAST):
                buckets[count - 1].append(mod_id)
                usage[mod_id] += 1

    _fill_optional_modifiers(
        count=count,
        active_policies=active_policies,
        buckets=buckets,
        usage=usage,
        per_msg_bounds=settings.modifiers_per_message_bounds,
        recent_sets=recent_sets,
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
        parsed: JsonValue = json.loads(raw)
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




def _reindex_entries(entries: Sequence[PlannedDigest]) -> tuple[PlannedDigest, ...]:
    ordered = sorted(entries, key=lambda item: item.run_at)
    return tuple(
        PlannedDigest(index=idx, run_at=item.run_at, modifier_ids=item.modifier_ids)
        for idx, item in enumerate(ordered)
    )


def _validate_modifiers(
    modifier_ids: Sequence[str] | None,
    registered_ids: frozenset[str],
) -> tuple[tuple[str, ...], str | None]:
    if not modifier_ids:
        return (), "modifier_ids must be a non-empty list"
    cleaned = tuple(dict.fromkeys(m.strip() for m in modifier_ids if m.strip()))
    if not cleaned:
        return (), "modifier_ids must be a non-empty list"
    unknown = [m for m in cleaned if m not in registered_ids]
    if unknown:
        allowed = ", ".join(sorted(registered_ids))
        return (), f"unknown modifiers: {', '.join(unknown)}. Allowed: {allowed}"
    return cleaned, None


def _parse_future_run_at(
    *,
    plan_date: date,
    time_hhmm: str | None,
    now_local: datetime,
    tz: ZoneInfo,
) -> tuple[datetime | None, str | None]:
    parsed_time = parse_iso_time(time_hhmm)
    if parsed_time is None:
        return None, "valid time_hhmm (HH:MM) is required"
    run_at = datetime.combine(plan_date, parsed_time, tzinfo=tz)
    if run_at <= now_local:
        return None, f"time {time_hhmm} is already in the past"
    return run_at, None


def _add_plan_entry(
    *,
    entries: list[PlannedDigest],
    plan_date: date,
    now_local: datetime,
    tz: ZoneInfo,
    registered_ids: frozenset[str],
    time_hhmm: str | None,
    modifier_ids: Sequence[str] | None,
) -> str | None:
    run_at, time_err = _parse_future_run_at(
        plan_date=plan_date, time_hhmm=time_hhmm, now_local=now_local, tz=tz
    )
    if time_err is not None or run_at is None:
        return time_err
    validated_mods, mod_err = _validate_modifiers(modifier_ids, registered_ids)
    if mod_err is not None:
        return mod_err
    entries.append(PlannedDigest(index=len(entries), run_at=run_at, modifier_ids=validated_mods))
    return None


def _mutate_plan_entries(
    *,
    entries: list[PlannedDigest],
    plan_date: date,
    action: str,
    now_local: datetime,
    tz: ZoneInfo,
    registered_ids: frozenset[str],
    index: int | None,
    time_hhmm: str | None,
    modifier_ids: Sequence[str] | None,
) -> str | None:
    if action == "add":
        return _add_plan_entry(
            entries=entries,
            plan_date=plan_date,
            now_local=now_local,
            tz=tz,
            registered_ids=registered_ids,
            time_hhmm=time_hhmm,
            modifier_ids=modifier_ids,
        )
    if index is None or index < 1 or index > len(entries):
        return f"valid 1-based index in 1..{len(entries)} is required"
    target = entries[index - 1]
    if target.run_at <= now_local:
        return f"entry #{index} ({target.run_at.strftime('%H:%M')}) is already in the past"

    err: str | None = None
    if action == "remove":
        entries.pop(index - 1)
    elif action == "reschedule":
        run_at, time_err = _parse_future_run_at(
            plan_date=plan_date, time_hhmm=time_hhmm, now_local=now_local, tz=tz
        )
        if time_err is not None or run_at is None:
            err = time_err
        else:
            entries[index - 1] = PlannedDigest(index=target.index, run_at=run_at, modifier_ids=target.modifier_ids)
    elif action == "set_modifiers":
        validated_mods, mod_err = _validate_modifiers(modifier_ids, registered_ids)
        if mod_err is not None:
            err = mod_err
        else:
            entries[index - 1] = PlannedDigest(index=target.index, run_at=target.run_at, modifier_ids=validated_mods)
    else:
        err = f"unknown action: {action}"
    return err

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

    async def edit_plan(
        self,
        *,
        plan_date: date,
        action: str,
        now_local: datetime,
        registered_ids: frozenset[str],
        index: int | None = None,
        time_hhmm: str | None = None,
        modifier_ids: Sequence[str] | None = None,
    ) -> tuple[DailyPlan | None, str | None]:
        """Applies targeted edits (`reschedule`, `set_modifiers`, `add`, `remove`) to today's plan."""
        existing = await self.get_plan(plan_date)
        entries = list(existing.entries) if existing is not None else []
        err = _mutate_plan_entries(
            entries=entries,
            plan_date=plan_date,
            action=action,
            now_local=now_local,
            tz=self._tz,
            registered_ids=registered_ids,
            index=index,
            time_hhmm=time_hhmm,
            modifier_ids=modifier_ids,
        )
        if err is not None:
            return None, err
        updated = DailyPlan(plan_date=plan_date, entries=_reindex_entries(entries))
        await self.save_plan(updated)
        return updated, None
