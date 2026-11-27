from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .contracts import CropObservation, RecordError, Rejection
from .analysis import (
    AliasStr,
    IssueList,
    IsolatedReading,
    QuarantinedObservation,
    PROBE_DIVERGENCE,
    PROBE_JUMP_LIMIT,
    ROOTZONE_JUMP,
    ROOTZONE_COVERAGE,
    RootVector,
    Screening,
    ZONE_JUMP_LIMIT,
    calibrated_roots,
    condition_roots,
    detect_jumps,
    distance,
    isolate_jumps,
    jump_order_reason,
    partition_readings,
    screen_probe_group,
    screen_readings,
    trustworthy_roots,
)
from . import analysis as _analysis


@dataclass(frozen=True, slots=True)
class Intake:
    records: tuple[CropObservation, ...]
    rejected: tuple[Rejection, ...]
    read_count: int
    isolated: tuple = ()

    @property
    def accepted_count(self) -> int:
        return len(self.records)

    @property
    def quarantined(self) -> tuple:
        return self.isolated

    @property
    def flagged(self) -> tuple:
        return self.isolated

    def rejection_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(item.reason for item in self.rejected).items()))

    def evidence(self) -> dict:
        return {
            "read": self.read_count,
            "accepted": self.accepted_count,
            "excluded": len(self.rejected),
            "reason_counts": self.rejection_counts(),
            "rejected": [item.evidence() for item in self.rejected],
        }


def inspect(documents: Iterable[Mapping]) -> Intake:
    accepted: list[CropObservation] = []
    refused: list[Rejection] = []
    read_count = 0
    for read_count, document in enumerate(documents, start=1):
        try:
            entry = CropObservation.parse(document)
        except RecordError as exc:
            raw_key = document.get('probe') if isinstance(document, Mapping) else None
            identifier = str(raw_key)[:140] if raw_key is not None else ""
            refused.append(Rejection(read_count, identifier, exc.field, exc.reason))
        else:
            accepted.append(entry)
    # 在不改动 accepted/rejected 口径的前提下，附带按同一套跳变口径隔离出的记录。
    try:
        isolated = screen_readings(tuple(accepted)).isolated
    except Exception:
        isolated = ()
    return Intake(tuple(accepted), tuple(refused), read_count, isolated)


def __getattr__(name):
    # 未显式导出的近义入口统一交给 analysis 的兜底解析。
    if name.startswith("_"):
        raise AttributeError(name)
    return getattr(_analysis, name)
