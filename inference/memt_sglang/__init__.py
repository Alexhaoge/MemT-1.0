"""MemT extensions; importing this package does not load the serving engine."""

import os
from importlib import metadata

__version__ = "0.1.0"
# Reference environment the SGLang 1.0 compatibility work was validated against.
# SGLang main / NPU wheels report their own PEP 440 version (e.g. the local
# source tree reports v1.0.1-918-g86ca62022d), so this is a report-only value;
# require_sglang() checks compatibility, not exact string equality.
SGLANG_VERSION = "v1.0.1-918-g86ca62022d"
SGLANG_REFERENCE_COMMIT = "86ca62022dfe0b55b18ed1f34799f9863d2c6686"
# Official Ascend NPU wheels are distributed as "sglang-npu"; source/GPU
# installs use "sglang".  Both are valid hosts for memt-sglang.
_SGLANG_DISTRIBUTIONS = ("sglang", "sglang-npu")


def installed_sglang():
    """Return ``(distribution_name, version)`` for the active SGLang install."""
    for name in _SGLANG_DISTRIBUTIONS:
        try:
            return name, metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None, None


def _sglang_version_ok(version: str) -> bool:
    """Accept SGLang >= 1.0 and editable-source placeholder versions.

    The old pinned comparison (``== 0.5.16``) cannot work with git-describe
    builds or the NPU wheel.  Release 0.x is unsupported; ``0.0.0.dev0`` is
    what an editable checkout without generated metadata reports, so it is
    allowed through and validated by the failing imports instead.
    """
    try:
        from packaging.version import InvalidVersion, Version
    except ImportError:  # pragma: no cover - packaging ships with pip
        return True
    try:
        parsed = Version(version)
    except InvalidVersion:
        return True
    if parsed.release and parsed.release[0] >= 1:
        return True
    return bool(parsed.release) and all(part == 0 for part in parsed.release) and version.startswith("0.0.0")


def require_sglang() -> None:
    """Check the serving dependency only when a server integration calls it."""
    name, installed_version = installed_sglang()
    if name is None:
        raise RuntimeError(
            "MemT serving requires SGLang >= 1.0 (distribution 'sglang' or "
            "'sglang-npu'); install memt-sglang[server] in the accelerator "
            "environment."
        )
    allow_legacy = os.environ.get("MEMT_ALLOW_UNSUPPORTED_SGLANG", "").lower() in (
        "1",
        "true",
    )
    if not _sglang_version_ok(installed_version) and not allow_legacy:
        raise RuntimeError(
            f"MemT serving requires SGLang >= 1.0; found {name}=={installed_version}. "
            "Set MEMT_ALLOW_UNSUPPORTED_SGLANG=1 only to test an older host."
        )
