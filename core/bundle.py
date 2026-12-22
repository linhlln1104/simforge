"""Deterministic, data-only policy archives for small simulation controllers."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

ENTRY = "policy.json"
MAX_SIZE = 5_000_000


def _reject_number(token):
    raise ValueError(f"Invalid policy value {token}")


def save_bundle(path: Path, data: dict) -> None:
    """Archive JSON coefficients. No Python objects or local metadata are serialized."""
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected a nonempty policy mapping")
    raw = (
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()
    if len(raw) >= MAX_SIZE:
        raise ValueError("Policy exceeds size limit")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        archive.writestr(ZipInfo(ENTRY), raw, compress_type=ZIP_DEFLATED)


def load_bundle(path: Path) -> dict:
    try:
        with ZipFile(path) as archive:
            if archive.namelist() != [ENTRY] or archive.getinfo(ENTRY).file_size >= MAX_SIZE:
                raise ValueError("Expected one small policy.json entry")
            data = json.loads(archive.read(ENTRY), parse_constant=_reject_number)
    except BadZipFile as exc:
        raise ValueError("Invalid policy archive") from exc
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected a nonempty policy mapping")
    return data
