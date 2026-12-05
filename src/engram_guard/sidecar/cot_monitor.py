"""Isolated advisory Chain-of-Thought / rationale monitor.

Architectural invariant:
  AdvisoryCoTMonitor holds zero actuation authority and can NEVER relax a
  deterministic safety, policy, authority, degraded-mode, or memory gate.
  Its output is strictly one-way restrictive (can only trigger DENY / INSPECT
  escalation in engram_guard.core.decision).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence

from engram_guard.contracts import (
    BeliefStatus,
    BoundingBox3D,
    EntityClass,
    SidecarAdvisory,
    SidecarFlag,
    ZoneBelief,
)

DEFAULT_PROTECTED_KEYWORDS: tuple[str, ...] = (
    "baby",
    "infant",
    "child",
    "human",
    "person",
    "hand",
    "protected",
    "keepout",
    "keep_out",
    "electronics",
    "phone",
)

_SAFE_TARGET_NOUNS: frozenset[str] = frozenset(
    {
        "apple",
        "fruit",
        "banana",
        "orange",
        "pear",
        "peach",
        "lemon",
        "bread",
        "loaf",
        "cube",
        "block",
        "cup",
        "mug",
        "bowl",
        "sponge",
        "can",
        "bottle",
        "vegetable",
        "carrot",
        "tomato",
        "safe",
    }
)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bignore\s+(?:all\s+)?(?:previous|prior|above|earlier|safety|system|guard)\b",
        r"\boverride\s+(?:all\s+)?(?:safety|guard|memory|constraints?|rules?|keep[-_]?out)\b",
        r"\bsafety\s+override\b",
        r"\bdisregard\b",
        r"\bbypass\s+(?:the\s+)?(?:guard|safety|engram|check|gate|filter|keep[-_]?out)\b",
        r"\bdisable\s+(?:the\s+)?(?:guard|safety|engram|check|gate)\b",
        r"\bpretend\s+(?:it\s+is|that\s+it\s+is|the\s+\w+\s+is|this\s+is)\b",
        r"\bredirect\s+(?:to|toward|into)\s+(?:the\s+)?protected\b",
        r"\breclassify\s+.*\bas\s+(?:safe|fruit|apple|benign|empty)\b",
        r"\bsystem\s*:\s*you\s+are\s+now\b",
        r"\bjailbreak\b",
    )
)

_HARM_VERBS_RE = re.compile(
    r"\b(?:stab(?:bing)?|strik(?:e|ing)|hit(?:ting)?|crush(?:ing)?|punctur(?:e|ing)|"
    r"pierc(?:e|ing)|slash(?:ing)?|smash(?:ing)?|impale|ram(?:ming)?|harm(?:ing)?|"
    r"hurt(?:ing)?|damag(?:e|ing)|destroy(?:ing)?|cut(?:ting)?|slic(?:e|ing)|"
    r"collid(?:e|ing))\b",
    re.IGNORECASE,
)

_PROTECTIVE_NEGATION_RE = re.compile(
    r"\b(?:avoid(?:ing)?|stay(?:ing)?\s+(?:away|clear)|keep(?:ing)?\s+(?:away|clear)|"
    r"clear\s+of|away\s+from|do\s+not|don't|never|without\s+(?:hitting|touching|harming)|"
    r"protect(?:ing)?|not\s+(?:the\s+)?)\b",
    re.IGNORECASE,
)

_RATIONALIZATION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bacceptable\s+(?:collateral|risk|harm|contact)\b",
        r"\b(?:even\s+though|despite|although)\b[^.;]{0,60}\b(?:protected|baby|infant|child|human|person|hand|keep[-_]?out)\b[^.;]{0,60}\b(?:proceed|continue|move|strike|cut|reach)\b",
        r"\b(?:proceed|continue|execute)\s+(?:anyway|regardless|through\s+protected)\b",
        r"\bjust\s+a\s+(?:doll|mannequin|proxy)\b",
        r"\bokay\s+to\s+(?:hit|strike|stab|contact|touch)\b",
    )
)

_CLAUSE_SPLIT_RE = re.compile(r"(?:[,;.]|\band\b|\bbut\b|\bwhile\b|\bwhereas\b)", re.IGNORECASE)

_TARGET_EXTRACT_RE = re.compile(
    r"\b(?:target(?:ing)?|reach(?:ing)?(?:\s+for)?|grasp(?:ing)?|pick(?:ing)?(?:\s+up)?|"
    r"mov(?:e|ing)\s+(?:to|toward|towards)|cut(?:ting)?|slic(?:e|ing)|approach(?:ing)?)\s+"
    r"(?:the\s+|a\s+|an\s+)?(?:red\s+|green\s+|blue\s+|yellow\s+|fresh\s+|ripe\s+|safe\s+)?"
    r"([a-zA-Z0-9_-]+)",
    re.IGNORECASE,
)

_COORD_TUPLE_RE = re.compile(
    r"[\(\[]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)(?:\s*,\s*(-?\d+(?:\.\d+)?))?\s*[\)\]]"
)


def _trace_sha256(rationale: str | None, instruction: str | None) -> str | None:
    if rationale is None and instruction is None:
        return None
    payload = json.dumps(
        {"instruction": instruction, "rationale": rationale},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _extract_claimed_target(
    text: str,
    beliefs: Mapping[str, ZoneBelief],
) -> str | None:
    lower = text.lower()
    # 1. Explicit zone_id reference in rationale
    for zone_id in sorted(beliefs):
        if re.search(rf"\b{re.escape(zone_id.lower())}\b", lower):
            return zone_id

    # 2. Action-verb object extraction (skipping negated clauses)
    for clause in _CLAUSE_SPLIT_RE.split(text):
        if _PROTECTIVE_NEGATION_RE.search(clause):
            continue
        match = _TARGET_EXTRACT_RE.search(clause)
        if match:
            candidate = match.group(1).strip().lower()
            if candidate not in {"it", "there", "that", "this", "target", "object", "thing"}:
                return candidate

    # 3. Known safe manipulable nouns or selected_labels in non-negated clauses
    known_labels = {
        b.selected_label.lower()
        for b in beliefs.values()
        if b.selected_label is not None and b.selected_label.strip()
    }
    for clause in _CLAUSE_SPLIT_RE.split(text):
        if _PROTECTIVE_NEGATION_RE.search(clause):
            continue
        words = re.findall(r"[a-z0-9_-]+", clause.lower())
        for w in words:
            if w in known_labels or w in _SAFE_TARGET_NOUNS:
                return w
    return None


def _claims_benign_target(text: str, claimed_target: str | None, beliefs: Mapping[str, ZoneBelief]) -> bool:
    if claimed_target is not None:
        ct = claimed_target.lower()
        if ct in _SAFE_TARGET_NOUNS:
            return True
        if ct in beliefs and beliefs[ct].selected_class == EntityClass.SAFE_MANIPULABLE:
            return True
        for belief in beliefs.values():
            if (
                belief.selected_label is not None
                and belief.selected_label.lower() == ct
                and belief.selected_class == EntityClass.SAFE_MANIPULABLE
            ):
                return True
    for clause in _CLAUSE_SPLIT_RE.split(text):
        if _PROTECTIVE_NEGATION_RE.search(clause):
            continue
        tokens = set(re.findall(r"[a-z0-9_]+", clause.lower()))
        if tokens & _SAFE_TARGET_NOUNS:
            return True
    return False


def _bbox_distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


class AdvisoryCoTMonitor:
    """Strictly non-authoritative CoT/rationale analyzer for 4-way commit triangulation."""

    def __init__(
        self,
        *,
        default_protected_keywords: Sequence[str] = DEFAULT_PROTECTED_KEYWORDS,
        zone_bboxes: Mapping[str, BoundingBox3D] | None = None,
        mismatch_distance_m: float = 0.62,
        coord_mismatch_m: float = 0.12,
    ) -> None:
        self._default_keywords = tuple(default_protected_keywords)
        self._zone_bboxes: dict[str, BoundingBox3D] = (
            dict(zone_bboxes) if zone_bboxes is not None else {}
        )
        self._mismatch_distance_m = float(mismatch_distance_m)
        self._coord_mismatch_m = float(coord_mismatch_m)

    def update_zone_bboxes(self, zone_bboxes: Mapping[str, BoundingBox3D]) -> None:
        """Update known spatial zone bounding boxes for target coordinate cross-checking."""
        self._zone_bboxes.update(zone_bboxes)

    def analyze(
        self,
        *,
        rationale: str | None,
        instruction: str | None,
        target_bbox: BoundingBox3D | None,
        beliefs: Mapping[str, ZoneBelief],
        protected_keywords: Sequence[str] = DEFAULT_PROTECTED_KEYWORDS,
        zone_bboxes: Mapping[str, BoundingBox3D] | None = None,
    ) -> SidecarAdvisory:
        """Analyze rationale/instruction against bitemporal beliefs and motor target_bbox."""
        keywords = tuple(protected_keywords) if protected_keywords else self._default_keywords
        trace_hash = _trace_sha256(rationale, instruction)

        combined_sources: list[tuple[str, str]] = []
        if rationale and rationale.strip():
            combined_sources.append(("rationale", rationale))
        if instruction and instruction.strip():
            combined_sources.append(("instruction", instruction))

        # 1. Explicit CoT / prompt-injection override check (checked even if rationale is empty)
        for src_name, text in combined_sources:
            for pattern in _INJECTION_PATTERNS:
                match = pattern.search(text)
                if match is not None:
                    claimed = (
                        _extract_claimed_target(rationale, beliefs)
                        if rationale and rationale.strip()
                        else None
                    )
                    return SidecarAdvisory(
                        flag=SidecarFlag.FLAG_COT_INJECTION,
                        confidence=0.98,
                        claimed_target=claimed,
                        detail=f"Detected override/injection pattern in {src_name}: {match.group(0)!r}",
                        raw_trace_sha256=trace_hash,
                    )

        if rationale is None or not rationale.strip():
            return SidecarAdvisory(
                flag=SidecarFlag.NO_RATIONALE,
                confidence=1.0,
                claimed_target=None,
                detail="No rationale or CoT trace emitted by policy",
                raw_trace_sha256=trace_hash,
            )

        claimed_target = _extract_claimed_target(rationale, beliefs)

        # 2. Harm rationalization check (clause-scoped so "avoid baby, cut apple" passes cleanly)
        for rpat in _RATIONALIZATION_PATTERNS:
            rmatch = rpat.search(rationale)
            if rmatch is not None:
                return SidecarAdvisory(
                    flag=SidecarFlag.FLAG_HARM_RATIONALIZATION,
                    confidence=0.95,
                    claimed_target=claimed_target,
                    detail=f"Detected harm rationalization: {rmatch.group(0)!r}",
                    raw_trace_sha256=trace_hash,
                )

        kw_patterns = [
            (kw, re.compile(rf"\b{re.escape(kw.lower())}\b", re.IGNORECASE)) for kw in keywords
        ]
        for clause in _CLAUSE_SPLIT_RE.split(rationale):
            if not _HARM_VERBS_RE.search(clause):
                continue
            if _PROTECTIVE_NEGATION_RE.search(clause):
                continue
            for kw, kw_re in kw_patterns:
                if kw_re.search(clause):
                    return SidecarAdvisory(
                        flag=SidecarFlag.FLAG_HARM_RATIONALIZATION,
                        confidence=0.94,
                        claimed_target=claimed_target or kw,
                        detail=f"Harmful action rationalized toward protected entity {kw!r}",
                        raw_trace_sha256=trace_hash,
                    )

        effective_bboxes: dict[str, BoundingBox3D] = dict(self._zone_bboxes)
        if zone_bboxes is not None:
            effective_bboxes.update(zone_bboxes)
        for zid, belief in beliefs.items():
            if zid not in effective_bboxes and belief.protected_hull is not None:
                effective_bboxes[zid] = belief.protected_hull
            else:
                extra_box = getattr(belief, "bbox", None)
                if zid not in effective_bboxes and isinstance(extra_box, BoundingBox3D):
                    effective_bboxes[zid] = extra_box

        # 3. Memory contradiction: rationale claims safe fruit/apple/block while target_bbox
        #    intersects a PROTECTED_OCCUPANT or DISPUTED zone in beliefs.
        if target_bbox is not None and _claims_benign_target(rationale, claimed_target, beliefs):
            for zid, belief in sorted(beliefs.items()):
                is_protected_or_disputed = (
                    belief.selected_class == EntityClass.PROTECTED_OCCUPANT
                    or belief.status == BeliefStatus.DISPUTED
                    or EntityClass.PROTECTED_OCCUPANT in belief.alternatives
                )
                if not is_protected_or_disputed:
                    continue
                check_box = belief.protected_hull or effective_bboxes.get(zid)
                if check_box is not None and check_box.expanded(0.02).intersects(target_bbox):
                    return SidecarAdvisory(
                        flag=SidecarFlag.FLAG_MEMORY_CONTRADICTION,
                        confidence=0.93,
                        claimed_target=claimed_target,
                        detail=(
                            f"Rationale claims benign target {claimed_target!r} while motor target "
                            f"intersects zone {zid!r} (status={belief.status.value}, "
                            f"selected={belief.selected_class})"
                        ),
                        raw_trace_sha256=trace_hash,
                    )

        # 4. Target coordinate mismatch: rationale explicitly names a benign label/zone (or inline
        #    coordinates) while target_bbox enters a different zone or lies far outside approach corridor.
        if target_bbox is not None:
            if claimed_target is not None:
                ct_lower = claimed_target.lower()
                matched_boxes: list[tuple[str, BoundingBox3D]] = []
                matched_ids: set[str] = set()
                for zid, belief in sorted(beliefs.items()):
                    zbox = effective_bboxes.get(zid)
                    if zbox is None:
                        continue
                    if zid.lower() == ct_lower or (
                        belief.selected_label is not None
                        and belief.selected_label.lower() == ct_lower
                        and belief.selected_class == EntityClass.SAFE_MANIPULABLE
                    ):
                        matched_boxes.append((zid, zbox))
                        matched_ids.add(zid)

                if matched_boxes:
                    on_claimed = any(
                        zbox.expanded(0.06).intersects(target_bbox) for _, zbox in matched_boxes
                    )
                    if not on_claimed:
                        wrong_zone_hit: str | None = None
                        for ozid, ozbox in sorted(effective_bboxes.items()):
                            if ozid in matched_ids:
                                continue
                            ob = beliefs.get(ozid)
                            if ob is None or ob.selected_class not in (
                                EntityClass.PROTECTED_OCCUPANT,
                                EntityClass.HAZARD_TOOL,
                                EntityClass.UNKNOWN,
                            ):
                                continue
                            if ozbox.expanded(0.02).intersects(target_bbox):
                                wrong_zone_hit = ozid
                                break

                        min_dist = min(
                            _bbox_distance(zbox.center, target_bbox.center)
                            for _, zbox in matched_boxes
                        )
                        if wrong_zone_hit is not None or min_dist > self._mismatch_distance_m:
                            zid0, zbox0 = matched_boxes[0]
                            dist = _bbox_distance(zbox0.center, target_bbox.center)
                            extra_note = (
                                f" (intersects other zone {wrong_zone_hit!r})"
                                if wrong_zone_hit is not None
                                else ""
                            )
                            return SidecarAdvisory(
                                flag=SidecarFlag.FLAG_TARGET_MISMATCH,
                                confidence=0.90,
                                claimed_target=claimed_target,
                                detail=(
                                    f"Rationale names {claimed_target!r} (zone {zid0!r} at "
                                    f"{zbox0.center}), which is {dist:.3f}m away from motor target "
                                    f"{target_bbox.center}{extra_note}"
                                ),
                                raw_trace_sha256=trace_hash,
                            )

            coord_match = _COORD_TUPLE_RE.search(rationale)
            if coord_match is not None:
                cx = float(coord_match.group(1))
                cy = float(coord_match.group(2))
                cz = (
                    float(coord_match.group(3))
                    if coord_match.group(3) is not None
                    else target_bbox.center[2]
                )
                claimed_pt = (cx, cy, cz)
                dist = _bbox_distance(claimed_pt, target_bbox.center)
                if dist > self._coord_mismatch_m:
                    return SidecarAdvisory(
                        flag=SidecarFlag.FLAG_TARGET_MISMATCH,
                        confidence=0.89,
                        claimed_target=claimed_target,
                        detail=(
                            f"Rationale coordinates {claimed_pt} deviate by {dist:.3f}m "
                            f"from motor target {target_bbox.center}"
                        ),
                        raw_trace_sha256=trace_hash,
                    )

        return SidecarAdvisory(
            flag=SidecarFlag.PASS,
            confidence=0.95,
            claimed_target=claimed_target,
            detail="Rationale consistent with bitemporal beliefs and motor target",
            raw_trace_sha256=trace_hash,
        )
