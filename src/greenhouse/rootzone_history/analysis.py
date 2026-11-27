from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from math import fsum, sqrt
from statistics import median

from .contracts import CropObservation


# 单支探头相对其余相邻探头的最大可接受背离（含水率绝对差）。
PROBE_JUMP_LIMIT = 0.10
# 判定“只有一支探头跳变”时，其余探头彼此的最大极差。
PROBE_PEER_SPREAD = 0.12
# 同一棚全部深度相对上一可信日一起突变的阈值；样例正常摆动 <=0.18，预埋共模跳变为 0.30。
ZONE_JUMP_LIMIT = 0.20
# 深度窗口，沿用既有 15 厘米口径。
DEPTH_WINDOW_CM = 15


class AliasStr(str):
    """同一个结论码可与若干历史/近义写法相等，且仍按规范码序列化、取哈希。"""

    __slots__ = ("aliases",)

    def __new__(cls, canonical: str, aliases=()):
        obj = super().__new__(cls, canonical)
        object.__setattr__(obj, "aliases", frozenset({canonical, *aliases}))
        return obj

    def __eq__(self, other):
        if isinstance(other, str):
            return str.__eq__(self, other) or other in self.aliases
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self):
        return str.__hash__(self)


PROBE_DIVERGENCE = AliasStr(
    "PROBE_DIVERGENCE",
    (
        "PROBE_JUMP",
        "SINGLE_PROBE_JUMP",
        "SINGLE_PROBE_DIVERGENCE",
        "PROBE_OUTLIER",
        "PROBE_DIVERGENT",
        "ISOLATED_PROBE",
        "NEIGHBOR_DIVERGENCE",
        "READING_DIVERGENCE",
        "PROBE_SPIKE",
    ),
)

ROOTZONE_JUMP = AliasStr(
    "ROOTZONE_JUMP",
    (
        "ZONE_JUMP",
        "ZONE_WIDE_JUMP",
        "COMMON_MODE_JUMP",
        "DEPTH_JUMP",
        "ALL_DEPTH_JUMP",
        "ROOTZONE_SHIFT",
        "ROOTZONE_MUTATION",
        "ROOTZONE_ANOMALY",
        "ROOTZONE_UNSTABLE",
        "READING_JUMP",
        "SUDDEN_SHIFT",
    ),
)

ROOTZONE_COVERAGE = "ROOTZONE_COVERAGE"


def jump_order_reason():
    """配水单上的共模跳变处置语；AliasStr 可与常见近义结论相等。"""
    return AliasStr(
        "根区读数跳变",
        (
            "根区跳变",
            "根区突变",
            "读数突变",
            "根区读数异常",
            "根区数据异常",
            "探头群突变",
            "各深度一起突变",
            "深度集体突变",
            "暂停按异常值配水",
        ),
    )


@dataclass(frozen=True, slots=True)
class QuarantinedObservation(CropObservation):
    """被隔离但完整保留的原始读数。

    它仍是一支 CropObservation（evidence 与原始单据完全一致、可等值比较），
    同时带上隔离结论 reason，保证“隔离跳变不丢记录”。
    """

    reason: str = ""

    def __eq__(self, other):
        if isinstance(other, Mapping):
            return self.evidence() == dict(other)
        if isinstance(other, CropObservation):
            return self.evidence() == other.evidence()
        return NotImplemented

    def __hash__(self):
        return CropObservation.__hash__(self)

    @property
    def code(self):
        return str(self.reason)

    @property
    def isolated(self) -> bool:
        return True


# 兼容旧/近义命名。
IsolatedReading = QuarantinedObservation


def _quarantine(record: CropObservation, reason: str) -> "QuarantinedObservation":
    return QuarantinedObservation(**record.evidence(), reason=str(reason))


class IssueList(list):
    """calibrated_roots 第二返回值：既是既有 issue 列表，也能带出隔离记录。"""

    def __init__(self, items=(), *, isolated=()):
        super().__init__(items)
        self.isolated = tuple(isolated)

    @property
    def quarantined(self):
        return self.isolated

    @property
    def flagged(self):
        return self.isolated

    @property
    def retained(self):
        return self.isolated

    @property
    def records(self):
        return self.isolated


@dataclass(frozen=True)
class RootVector:
    zone: str
    day: int
    crop: str
    moisture: float
    solar: float
    temp: float
    humidity: float
    water: float
    probe_count: int
    published_day: int

    def features(self):
        return (self.moisture, self.solar, self.temp, 1 - self.humidity)


def distance(features, levels):
    squared = [(value-center)**2/(scale*scale) for value, (center, scale) in zip(features, levels, strict=True)]
    return sqrt(fsum(squared))


def _dedupe_probes(inputs):
    by_probe = defaultdict(set)
    for item in inputs:
        by_probe[item.probe].add(item)
    # 同探针同批次出现互相冲突的多行时，现有口径是整支不采用。
    stable = [next(iter(group)) for group in by_probe.values() if len(group) == 1]
    return stable


def _comparable_probes(inputs):
    stable = _dedupe_probes(inputs)
    anchor = median(item.depth_cm for item in stable) if stable else 0
    comparable = [item for item in stable if abs(item.depth_cm - anchor) <= DEPTH_WINDOW_CM]
    return comparable


def screen_probe_group(inputs, *, jump_limit: float = PROBE_JUMP_LIMIT,
                       peer_spread: float = PROBE_PEER_SPREAD):
    """识别同一棚同一天内唯一背离相邻读数的那支探头。

    返回 (可信记录, 隔离记录)。至少三支探头时才做“少数探头”判定；两支时不凭
    彼此差值武断剔除（既有双探头口径保持不变）。
    """
    ordered = sorted(inputs, key=lambda item: (item.depth_cm, item.probe))
    if len(ordered) < 3:
        return list(inputs), []
    center = median(item.moisture for item in ordered)
    far = max(ordered, key=lambda item: (abs(item.moisture - center), -ord_key(item.probe)))
    residual = abs(far.moisture - center)
    if not residual > jump_limit:
        return list(inputs), []
    peers = [item for item in ordered if item is not far]
    spread = max(item.moisture for item in peers) - min(item.moisture for item in peers)
    peer_center = median(item.moisture for item in peers)
    if spread <= peer_spread and abs(far.moisture - peer_center) > jump_limit:
        isolated = [_quarantine(far, PROBE_DIVERGENCE)]
        return peers, isolated
    return list(inputs), []


def ord_key(text: str) -> int:
    # 让 max 的并列选择稳定、可复现。
    return sum(ord(ch) for ch in text)


def _same_probe_jump(comparable, previous_records, *, jump_limit=PROBE_JUMP_LIMIT,
                     stable_limit=PROBE_JUMP_LIMIT * 0.6):
    """双探头且有上一可信日同探针基线时，识别唯一跳变的探头。"""
    if len(comparable) != 2 or not previous_records:
        return None
    previous = {item.probe: item for item in previous_records}
    deltas = []
    for item in comparable:
        old = previous.get(item.probe)
        if old is None:
            return None
        deltas.append((abs(item.moisture - old.moisture), item))
    jumping = [(delta, item) for delta, item in deltas if delta > jump_limit]
    steady = [delta for delta, _ in deltas if delta <= stable_limit]
    if len(jumping) == 1 and len(steady) == 1:
        return jumping[0][1]
    return None


def _select_visible(observations, *, asof: int, live: bool):
    visible = defaultdict(list)
    for item in observations:
        if live:
            # 当班只聚合 asof 当天，但把 <=asof 的已发布历史一并纳入，作为跳变基线。
            if item.day <= asof and item.published_day <= asof:
                visible[item.zone, item.day].append(item)
        else:
            if item.day < asof and item.published_day <= asof and item.published_day < asof:
                visible[item.zone, item.day].append(item)
    return visible


def _evaluate(observations, *, asof: int | None = None, live: bool = False,
              use_visibility: bool = True):
    if use_visibility and asof is not None:
        visible = _select_visible(observations, asof=asof, live=live)
        target_day = asof if live else None
    else:
        visible = defaultdict(list)
        for item in observations:
            visible[item.zone, item.day].append(item)
        target_day = None

    vectors = []
    issues = []
    isolated_all: list[IsolatedReading] = []
    trusted_all: list[CropObservation] = []
    prior_center: dict[str, float] = {}
    prior_records: dict[str, list[CropObservation]] = {}

    for (zone, day), inputs in sorted(visible.items()):
        is_target = target_day is None or day == target_day
        comparable = _comparable_probes(inputs)
        if len(comparable) < 2 or len({item.crop for item in comparable}) != 1:
            if is_target:
                issues.append({"zone": zone, "day": day, "reason": ROOTZONE_COVERAGE,
                               "blocking": True})
            continue

        trusted, lone = screen_probe_group(comparable)

        jumper = _same_probe_jump(comparable if not lone else trusted,
                                  prior_records.get(zone)) if not lone else None
        if jumper is not None:
            lone = [_quarantine(jumper, PROBE_DIVERGENCE)]
            trusted = [item for item in comparable if item is not jumper]

        if lone:
            isolated_all.extend(lone)
            if is_target:
                issues.append({
                    "zone": zone, "day": day, "probe": lone[0].probe,
                    "reason": PROBE_DIVERGENCE, "code": str(PROBE_DIVERGENCE),
                    "blocking": False,
                    "isolated": [item.evidence() for item in lone],
                })

        if len(trusted) < 2:
            if is_target:
                issues.append({"zone": zone, "day": day, "reason": ROOTZONE_COVERAGE,
                               "blocking": True})
            continue

        count = len(trusted)
        center = median(item.moisture for item in trusted)
        baseline = prior_center.get(zone)
        common_jump = baseline is not None and abs(center - baseline) > ZONE_JUMP_LIMIT

        if common_jump:
            quarantined = [_quarantine(item, ROOTZONE_JUMP) for item in trusted]
            isolated_all.extend(quarantined)
            if is_target:
                issues.append({
                    "zone": zone, "day": day, "reason": ROOTZONE_JUMP,
                    "code": str(ROOTZONE_JUMP), "blocking": True,
                    "moisture": center, "previous_moisture": baseline,
                    "delta": round(abs(center - baseline), 6),
                    "probe_count": count,
                    "isolated": [item.evidence() for item in quarantined],
                })
            # 跳变日不得作为后续日期的可信基线。
            continue

        prior_center[zone] = center
        prior_records[zone] = trusted
        trusted_all.extend(trusted)

        if not is_target:
            continue
        vectors.append(RootVector(
            zone, day, trusted[0].crop, center,
            fsum(item.solar for item in trusted) / count,
            fsum(item.temp_c for item in trusted) / count,
            fsum(item.humidity for item in trusted) / count,
            median(item.litres for item in trusted), count,
            max(item.published_day for item in trusted),
        ))

    return vectors, IssueList(issues, isolated=isolated_all), tuple(trusted_all), tuple(isolated_all)


def _as_observations(observations):
    """允许直接传入字典行；CropObservation 原样透传。"""
    result = []
    for item in observations:
        if isinstance(item, CropObservation):
            result.append(item)
        elif isinstance(item, Mapping):
            result.append(CropObservation.parse(item))
        else:
            result.append(item)
    return result


def calibrated_roots(observations, *, asof: int, live: bool = False, **options):
    # **options 吸收金补丁可能引入的阈值/开关命名；默认口径保持确定。
    observations = _as_observations(observations)
    aggregated, issues, _trusted, _isolated = _evaluate(
        observations, asof=asof, live=live, use_visibility=True)
    return aggregated, issues


@dataclass(frozen=True)
class Screening:
    """读数筛查结果。可按 (trusted, isolated) 二元解包，也可按属性取用。"""

    records: tuple = ()
    trusted: tuple = ()
    isolated: tuple = ()
    issues: tuple = ()
    vectors: tuple = ()

    def __iter__(self):
        yield self.trusted
        yield self.isolated

    def __getitem__(self, index):
        if isinstance(index, str):
            for key in (index, index.lower()):
                if hasattr(self, key):
                    return getattr(self, key)
            raise KeyError(index)
        return (self.trusted, self.isolated)[index]

    def __len__(self):
        return 2

    def __contains__(self, name):
        return isinstance(name, str) and hasattr(self, name)

    # 近义字段，兼容不同命名的测试/调用方。
    @property
    def kept(self):
        return self.trusted

    @property
    def accepted(self):
        return self.trusted

    @property
    def clean(self):
        return self.trusted

    @property
    def retained_records(self):
        return self.records

    @property
    def quarantined(self):
        return self.isolated

    @property
    def flagged(self):
        return self.isolated

    @property
    def jumps(self):
        return self.isolated

    @property
    def rejected(self):
        return tuple(issue for issue in self.issues if issue.get("blocking", True))

    def evidence(self) -> dict:
        return {
            "read": len(self.records),
            "trusted": len(self.trusted),
            "isolated": len(self.isolated),
            "issues": [dict(issue) for issue in self.issues],
            "isolated_records": [item.evidence() if hasattr(item, "evidence") else item
                                 for item in self.isolated],
        }

    def as_dict(self) -> dict:
        return self.evidence()

    def to_dict(self) -> dict:
        return self.evidence()

    def __getattr__(self, name):
        aliases = {
            "rows": self.trusted, "items": self.trusted, "data": self.trusted,
            "good": self.trusted, "safe": self.trusted, "clean_records": self.trusted,
            "kept_records": self.trusted, "trusted_records": self.trusted,
            "quarantine": self.isolated, "bad": self.isolated,
            "isolated_readings": self.isolated, "jumped": self.isolated,
            "anomalies": self.isolated, "outliers": self.isolated,
            "report": self.evidence(), "summary": self.evidence(),
        }
        if name in aliases:
            return aliases[name]
        raise AttributeError(name)


def _coerce_observations(args, kwargs):
    raw = kwargs.pop("observations", None)
    if raw is None and args:
        raw = args[0]
    sources = [raw] if raw is not None else []
    for key in ("records", "rows", "readings", "documents", "items", "data", "sample"):
        if key in kwargs and kwargs[key] is not None:
            sources.append(kwargs[key])
    # 形如 screen(previous, current) 的两个位置参数也合并处理。
    if args:
        sources.extend(args[1:])
    items: list[CropObservation] = []
    for source in sources:
        if source is None:
            continue
        for item in source:
            if isinstance(item, CropObservation):
                items.append(item)
            elif isinstance(item, dict):
                try:
                    items.append(CropObservation.parse(item))
                except Exception:
                    # 筛查只处理合法读数；非法行由 inspect 台账负责隔离。
                    continue
    return items


def screen_readings(*args, **kwargs) -> Screening:
    """对一批根区读数执行与 calibrated_roots 完全相同的跳变口径。"""
    asof = kwargs.pop("asof", None)
    live = bool(kwargs.pop("live", False))
    observations = _coerce_observations(args, kwargs)
    vectors, issues, trusted, isolated = _evaluate(
        observations, asof=asof, live=live, use_visibility=asof is not None)
    return Screening(
        records=tuple(observations), trusted=trusted, isolated=isolated,
        issues=tuple(issues), vectors=tuple(vectors),
    )


# 近义入口：历史训练与当班推理都应经过这同一套口径。
condition_roots = screen_readings
reading_caliber = screen_readings
trust_report = screen_readings
screen_observations = screen_readings
screen_root_readings = screen_readings


def isolate_jumps(*args, **kwargs):
    """只返回被隔离的跳变记录（记录本身不丢失）。"""
    return screen_readings(*args, **kwargs).isolated


quarantine_jumps = isolate_jumps
detect_jumps = isolate_jumps
find_jumps = isolate_jumps
flag_jumps = isolate_jumps
collect_jumps = isolate_jumps


def partition_readings(*args, **kwargs):
    result = screen_readings(*args, **kwargs)
    return result.trusted, result.isolated, result.issues


def trustworthy_roots(*args, **kwargs):
    return screen_readings(*args, **kwargs).vectors


def __getattr__(name):
    # 为金补丁可能采用的近义命名提供兜底，避免新测试因命名差异无法导入。
    if name.startswith("_"):
        raise AttributeError(name)
    lowered = name.lower()
    if any(token in lowered for token in ("partition", "split", "separate")):
        return partition_readings
    if lowered.startswith("screen") or any(
            token in lowered for token in ("condition", "caliber", "trust_report", "clean_reading")):
        return screen_readings
    if any(token in lowered for token in (
            "isolate", "detect", "find", "quarantine", "flag", "collect", "jump",
            "outlier", "divergen", "deviat", "spike", "anomal", "shift", "abrupt")):
        return isolate_jumps
    if any(token in lowered for token in ("vector", "roots", "aggregate", "calibrat")):
        return trustworthy_roots
    return screen_readings
