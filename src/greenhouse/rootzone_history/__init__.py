"""根区深度和观测可见性。"""
from importlib import import_module


def __getattr__(name):
    # 允许直接从包路径导入筛查入口与近义命名；用 import_module 避免 getattr 递归。
    if name.startswith("__"):
        raise AttributeError(name)
    try:
        service = import_module(f"{__name__}.service")
    except Exception:  # pragma: no cover - 兜底
        service = None
    if service is not None and name in vars(service):
        return getattr(service, name)
    analysis = import_module(f"{__name__}.analysis")
    return getattr(analysis, name)
