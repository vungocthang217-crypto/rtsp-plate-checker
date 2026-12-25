"""Compact OCR keys and type-aware Vietnamese plate display."""
import re


_CAR = re.compile(r"([0-9]{2}[A-Z])([0-9]{4,5})")
_MOTORCYCLE = re.compile(r"([0-9]{2}[A-Z][A-Z0-9])([0-9]{4,5})")
_DELIMITED = re.compile(r"([0-9]{2}\s*[A-Z][A-Z0-9]?)\s*[-–—]\s*([0-9][0-9.\s]*)")
_SEPARATORS = re.compile(r"[.\s\-–—]+")


def compact_plate(text: str) -> str:
    return _SEPARATORS.sub("", (text or "").upper())


def _plate_parts(text: str, object_type: str | None = None) -> list[tuple[str, str]]:
    value = compact_plate(text)
    if not 7 <= len(value) <= 9:
        return []
    if object_type in ("car", "truck", "bus"):
        patterns = (_CAR,)
    elif object_type == "motorcycle":
        patterns = (_MOTORCYCLE,)
    else:
        patterns = (_CAR, _MOTORCYCLE)
    explicit = _DELIMITED.fullmatch((text or "").strip().upper())
    splits = []
    for pattern in patterns:
        match = pattern.fullmatch(value)
        if match and (not explicit or match.groups() == tuple(compact_plate(part) for part in explicit.groups())):
            splits.append(match.groups())
    return splits


def normalize_vietnam_plate(text: str, object_type: str | None = None) -> str | None:
    """Validate without rewriting any OCR letter or digit."""
    return compact_plate(text) if _plate_parts(text, object_type) else None


def display_plate(text: str, object_type: str | None = None) -> str:
    parts = _plate_parts(text, object_type)
    if len(parts) == 1:
        return "-".join(parts[0])
    if parts:
        # No vehicle type and two valid readings of the series position.
        return compact_plate(text)
    return f"Cần kiểm tra (OCR: {' '.join(text.split())[:32]})"
