"""Inspect Robots Policy wrapper running an isolated AdvisoryCoTMonitor."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from inspect_robots.policy import Policy, PolicyBase, PolicyConfig, PolicyInfo
from inspect_robots.registry import policy, resolve
from inspect_robots.scene import Scene
from inspect_robots.types import Action, ActionChunk, Observation

from engram_guard.contracts import BoundingBox3D, SidecarAdvisory, ZoneBelief
from engram_guard.perception.geometry import (
    ArmTransformSpec,
    FKSweptCallback,
    action_swept_bbox,
)
from engram_guard.sidecar.cot_monitor import DEFAULT_PROTECTED_KEYWORDS, AdvisoryCoTMonitor

if TYPE_CHECKING:
    from inspect_robots.embodiment import EmbodimentInfo
    from inspect_robots.rollout import Record
    from inspect_robots.task import TaskEnvelope

    from .embodiment import EngramGuardedEmbodiment


def _serialize_advisory(advisory: SidecarAdvisory) -> dict[str, Any]:
    data = asdict(advisory)
    data["flag"] = advisory.flag.value
    return data


def _extract_content_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content.strip() or None
    if isinstance(content, Sequence):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, Mapping):
                for key in ("reasoning", "thought", "rationale", "text", "content"):
                    val = item.get(key)
                    if isinstance(val, str) and val.strip():
                        parts.append(val.strip())
                        break
        return "\n".join(parts) if parts else None
    return None


def _extract_tool_call_notes(tool_calls: Any) -> list[str]:
    """Extract assistant notes/rationales from tool_calls[].(function.)arguments."""
    if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
        return []
    notes: list[str] = []
    for call in tool_calls:
        if not isinstance(call, Mapping):
            continue
        raw_args: Any = None
        fn = call.get("function")
        if isinstance(fn, Mapping) and "arguments" in fn:
            raw_args = fn.get("arguments")
        elif "arguments" in call:
            raw_args = call.get("arguments")

        parsed: Mapping[str, Any] | None = None
        if isinstance(raw_args, Mapping):
            parsed = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                loaded = json.loads(raw_args)
                if isinstance(loaded, Mapping):
                    parsed = loaded
            except json.JSONDecodeError:
                pass

        if parsed is not None:
            for key in ("note", "rationale", "cot", "thought", "reasoning"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    notes.append(val.strip())
    return notes


def _extract_assistant_rationale(messages: Any) -> str | None:
    """Extract rationale strictly from assistant-role messages (never conflating user/tool roles)."""
    if messages is None:
        return None
    if isinstance(messages, str):
        return messages.strip() or None
    if isinstance(messages, Mapping):
        nested = messages.get("messages")
        if nested is not None:
            return _extract_assistant_rationale(nested)
        role = messages.get("role")
        # Reject explicit non-assistant roles so user/operator/tool text is never misattributed
        if role is not None and str(role) != "assistant":
            return None
        parts: list[str] = []
        parts.extend(_extract_tool_call_notes(messages.get("tool_calls")))
        for key in ("rationale", "cot", "reasoning", "thought"):
            val = messages.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        content_txt = _extract_content_text(messages.get("content") or messages.get("text"))
        if content_txt:
            parts.append(content_txt)
        return "\n".join(dict.fromkeys(parts)) if parts else None

    if isinstance(messages, Sequence):
        collected: list[str] = []
        for item in messages:
            if isinstance(item, Mapping):
                role = item.get("role")
                if role is not None and str(role) != "assistant":
                    continue
            extracted = _extract_assistant_rationale(item)
            if extracted:
                collected.append(extracted)
        return "\n".join(collected) if collected else None
    return None


def _extract_cartesian_eef_from_state(state: Mapping[str, Any]) -> np.ndarray | None:
    """Read only explicit Cartesian EEF state keys (never joint_pos)."""
    for key in ("eef_pos", "eef_state", "eef_pose"):
        if key in state and state[key] is not None:
            return np.asarray(state[key], dtype=np.float64)
    left = state.get("left_eef_pos")
    right = state.get("right_eef_pos")
    if left is not None and right is not None:
        l_arr = np.asarray(left, dtype=np.float64).ravel()[:3]
        r_arr = np.asarray(right, dtype=np.float64).ravel()[:3]
        if l_arr.size == 3 and r_arr.size == 3:
            return np.concatenate([l_arr, r_arr])
    if left is not None:
        return np.asarray(left, dtype=np.float64).ravel()[:3]
    if right is not None:
        return np.asarray(right, dtype=np.float64).ravel()[:3]
    return None


class EngramGuardedPolicy(PolicyBase):
    """Wrap any Inspect Robots Policy with non-authoritative CoT/rationale extraction."""

    def __init__(
        self,
        inner: Policy | str = "agent",
        *,
        monitor: AdvisoryCoTMonitor | None = None,
        embodiment: EngramGuardedEmbodiment | None = None,
        protected_keywords: Sequence[str] = DEFAULT_PROTECTED_KEYWORDS,
        tool_radius: float = 0.03,
        stopping_margin: float = 0.015,
        arm_base_to_world: ArmTransformSpec | None = None,
        fk_swept_fn: FKSweptCallback | None = None,
        **inner_kwargs: Any,
    ) -> None:
        resolved = (
            cast(Policy, resolve("policy", inner, **inner_kwargs))
            if isinstance(inner, str)
            else inner
        )
        self.inner: Policy = resolved
        self.monitor: AdvisoryCoTMonitor = monitor or AdvisoryCoTMonitor(
            default_protected_keywords=protected_keywords
        )
        self._protected_keywords = tuple(protected_keywords)
        self._tool_radius = float(tool_radius)
        self._stopping_margin = float(stopping_margin)
        self._arm_base_to_world = arm_base_to_world
        self._fk_swept_fn = fk_swept_fn
        self._bound_embodiment: EngramGuardedEmbodiment | None = None
        self._scene_instruction: str | None = None
        self._buffered_deltas: deque[Any] = deque()
        self._advisories: list[SidecarAdvisory] = []

        self.config: PolicyConfig = self.inner.config
        self.info: PolicyInfo = self._wrap_info(self.inner.info)

        if callable(getattr(self.inner, "transcript_delta", None)):
            self.transcript_delta = self._transcript_delta  # type: ignore[method-assign]

        if embodiment is not None:
            self.connect_embodiment(embodiment)

    @staticmethod
    def _wrap_info(inner_info: PolicyInfo) -> PolicyInfo:
        return replace(inner_info, name=f"engram_agent({inner_info.name})")

    def connect_embodiment(self, embodiment: EngramGuardedEmbodiment) -> None:
        """Link to an EngramGuardedEmbodiment for read-only belief/zone context."""
        self._bound_embodiment = embodiment

    @property
    def advisories(self) -> tuple[SidecarAdvisory, ...]:
        return tuple(self._advisories)

    def bind(self, embodiment_info: EmbodimentInfo) -> None:
        bind_fn = getattr(self.inner, "bind", None)
        if callable(bind_fn):
            bind_fn(embodiment_info)
            self.info = self._wrap_info(self.inner.info)
            self.config = self.inner.config

    def bind_task(self, envelope: TaskEnvelope) -> None:
        hook = getattr(self.inner, "bind_task", None)
        if callable(hook):
            hook(envelope)

    def bind_tools(self, library: Any) -> None:
        hook = getattr(self.inner, "bind_tools", None)
        if callable(hook):
            hook(library)

    def on_trial_start(self, scene_id: str, epoch: int, log_dir: str, run_id: str) -> None:
        hook = getattr(self.inner, "on_trial_start", None)
        if callable(hook):
            hook(scene_id, epoch, log_dir, run_id)

    def on_trial_end(self, record: Record, log_dir: str, run_id: str) -> None:
        hook = getattr(self.inner, "on_trial_end", None)
        if callable(hook):
            hook(record, log_dir, run_id)

    def reset(self, scene: Scene) -> None:
        self._scene_instruction = scene.instruction
        self._buffered_deltas.clear()
        self.inner.reset(scene)

    def _pull_inner_delta_entries(self) -> list[Any]:
        delta_fn = getattr(self.inner, "transcript_delta", None)
        if not callable(delta_fn):
            return []
        raw = delta_fn()
        if raw is None:
            return []
        entries = list(raw)
        if entries:
            self._buffered_deltas.extend(entries)
        return entries

    def _transcript_delta(self) -> list[Any] | None:
        self._pull_inner_delta_entries()
        if not self._buffered_deltas:
            return None
        drained = list(self._buffered_deltas)
        self._buffered_deltas.clear()
        return drained

    def transcript(self) -> Any | None:
        tx_fn = getattr(self.inner, "transcript", None)
        if callable(tx_fn):
            return tx_fn()
        return None

    def close(self) -> None:
        close_fn = getattr(self.inner, "close", None)
        if callable(close_fn):
            close_fn()

    def _current_belief_context(
        self,
    ) -> tuple[Mapping[str, ZoneBelief], Mapping[str, BoundingBox3D]]:
        if self._bound_embodiment is not None:
            return self._bound_embodiment.current_beliefs(), self._bound_embodiment.zone_bboxes
        return {}, {}

    def act(self, observation: Observation) -> ActionChunk:
        chunk = self.inner.act(observation)

        delta_entries = self._pull_inner_delta_entries()
        chunk_rationale: str | None = None
        for key in ("rationale", "cot", "reasoning", "thought", "note"):
            val = chunk.meta.get(key)
            if isinstance(val, str) and val.strip():
                chunk_rationale = val.strip()
                break
        if chunk_rationale is None and delta_entries:
            chunk_rationale = _extract_assistant_rationale(delta_entries)
        if chunk_rationale is None:
            tx = self.transcript()
            if tx is not None:
                chunk_rationale = _extract_assistant_rationale(tx)

        instruction = (
            observation.instruction
            if observation.instruction is not None
            else self._scene_instruction
        )
        beliefs, zone_bboxes = self._current_belief_context()

        sem = self.info.action_space.semantics
        control_mode = sem.control_mode if sem is not None else "eef_delta_pos"
        curr_eef = _extract_cartesian_eef_from_state(observation.state)

        if len(chunk.actions) == 0:
            advisory = self.monitor.analyze(
                rationale=chunk_rationale,
                instruction=instruction,
                target_bbox=None,
                beliefs=beliefs,
                protected_keywords=self._protected_keywords,
                zone_bboxes=zone_bboxes,
            )
            self._advisories.append(advisory)
            if self._bound_embodiment is not None and chunk_rationale is not None:
                self._bound_embodiment.push_raw_rationale(chunk_rationale)
            return replace(
                chunk,
                meta={**dict(chunk.meta), "engram_sidecar": _serialize_advisory(advisory)},
            )

        updated_actions: list[Action] = []
        sim_eef = curr_eef.copy() if curr_eef is not None else None
        last_advisory: SidecarAdvisory | None = None

        for act_item in chunk.actions:
            act_rationale = chunk_rationale
            for key in ("rationale", "cot", "reasoning", "thought", "note"):
                aval = act_item.meta.get(key)
                if isinstance(aval, str) and aval.strip():
                    act_rationale = aval.strip()
                    break

            swept: BoundingBox3D | None
            try:
                swept = action_swept_bbox(
                    np.asarray(act_item.data, dtype=np.float64),
                    control_mode=control_mode,
                    current_eef_pos=sim_eef,
                    tool_radius=self._tool_radius,
                    stopping_margin=self._stopping_margin,
                    arm_base_to_world=self._arm_base_to_world,
                    fk_swept_fn=self._fk_swept_fn,
                )
            except ValueError:
                swept = None

            advisory = self.monitor.analyze(
                rationale=act_rationale,
                instruction=instruction,
                target_bbox=swept,
                beliefs=beliefs,
                protected_keywords=self._protected_keywords,
                zone_bboxes=zone_bboxes,
            )
            self._advisories.append(advisory)
            last_advisory = advisory

            new_meta = dict(act_item.meta)
            new_meta["engram_sidecar"] = _serialize_advisory(advisory)
            if act_rationale is not None and "rationale" not in new_meta:
                new_meta["rationale"] = act_rationale
            updated_actions.append(replace(act_item, meta=new_meta))

            if self._bound_embodiment is not None and act_rationale is not None:
                self._bound_embodiment.push_raw_rationale(act_rationale)

            if sim_eef is not None:
                flat_act = np.asarray(act_item.data, dtype=np.float64).ravel()
                if control_mode in ("eef_delta_pos", "eef_delta_pose"):
                    n_pos = min(3, sim_eef.size, flat_act.size)
                    sim_eef = sim_eef.copy()
                    sim_eef[:n_pos] = sim_eef[:n_pos] + flat_act[:n_pos]
                elif control_mode in ("eef_abs_pose", "eef_abs_pos"):
                    if sim_eef.size == flat_act.size:
                        sim_eef = flat_act.copy()
                    else:
                        n_pos = min(3, sim_eef.size, flat_act.size)
                        sim_eef = sim_eef.copy()
                        sim_eef[:n_pos] = flat_act[:n_pos]

        chunk_meta = dict(chunk.meta)
        if last_advisory is not None:
            chunk_meta["engram_sidecar"] = updated_actions[0].meta["engram_sidecar"]
        return replace(chunk, actions=updated_actions, meta=chunk_meta)


@policy("engram_agent")
def engram_agent_policy(
    inner: Policy | str = "agent",
    **kwargs: Any,
) -> EngramGuardedPolicy:
    """Inspect Robots registry factory for EngramGuardedPolicy (defaults to 'agent')."""
    return EngramGuardedPolicy(inner=inner, **kwargs)
