"""Pixel geometry shared by the crop preview and the export pipeline."""
from dataclasses import dataclass
from fractions import Fraction
import math
import re

ASPECT_CHOICES = ("Automatisch (Quelle)", "4:3", "16:9", "Benutzerdefiniert …")
ADJUSTMENTS = ("Anpassen", "Beschneiden")


def parse_ratio(value):
    if len(value) > 64:
        raise ValueError("Bitte das Seitenverhältnis als Breite:Höhe eingeben, z. B. 4:3 oder 2,39:1.")
    match = re.fullmatch(r"\s*(\d+(?:[.,]\d{1,6})?)\s*:\s*(\d+(?:[.,]\d{1,6})?)\s*", value)
    if not match:
        raise ValueError("Bitte das Seitenverhältnis als Breite:Höhe eingeben, z. B. 4:3 oder 2,39:1.")
    width, height = (Fraction(part.replace(",", ".")) for part in match.groups())
    if width <= 0 or height <= 0:
        raise ValueError("Breite und Höhe des Seitenverhältnisses müssen größer als null sein.")
    return width / height


def even(value):
    return max(2, 2 * round(value / 2))


@dataclass(frozen=True)
class Framing:
    ratio: Fraction | None = None
    mode: str = "Anpassen"
    position: tuple[float, float] = (0.5, 0.5)
    crop: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class FrameGeometry:
    source_width: int
    source_height: int
    width: int
    height: int
    ratio: Fraction
    crop: tuple[int, int, int, int] | None = None  # width, height, x, y


def frame_geometry(width, height, framing):
    ratio = framing.ratio
    if framing.crop is not None and (ratio is None or framing.mode == "Beschneiden"):
        w, h, x, y = framing.crop
        if (min(w, h) < 2 or min(x, y) < 0 or x + w > width or y + h > height
                or any(v % 2 for v in framing.crop)):
            raise ValueError("Ungültiger Ausschnitt.")
        crop = framing.crop if (w, h) != (width, height) else None
        return FrameGeometry(width, height, w, h, ratio or Fraction(w, h), crop)
    if ratio is None:
        return None
    if ratio <= 0 or framing.mode not in ADJUSTMENTS:
        raise ValueError("Bitte ein gültiges Seitenverhältnis und eine Anpassung auswählen.")
    if len(framing.position) != 2 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in framing.position):
        raise ValueError("Die Position des Ausschnitts ist ungültig.")
    if framing.mode == "Anpassen":
        return FrameGeometry(width, height, even(height * ratio), height, ratio)
    if Fraction(width, height) > ratio:
        crop_w, crop_h = min(width, even(height * ratio)), height
    else:
        crop_w, crop_h = width, min(height, even(width / ratio))
    # Prefer an exact even-sized ratio when this retains essentially all of the
    # largest possible crop. Very precise custom ratios still work on small inputs.
    unit_w, unit_h = 2 * ratio.numerator, 2 * ratio.denominator
    count = min(width // unit_w, height // unit_h)
    if count and (unit_w * count) * (unit_h * count) >= crop_w * crop_h * 0.98:
        crop_w, crop_h = unit_w * count, unit_h * count
    room_x, room_y = width - crop_w, height - crop_h
    x = min(room_x, max(0, 2 * round(room_x * framing.position[0] / 2)))
    y = min(room_y, max(0, 2 * round(room_y * framing.position[1] / 2)))
    crop = (crop_w, crop_h, x, y) if (crop_w, crop_h) != (width, height) else None
    return FrameGeometry(width, height, crop_w, crop_h, ratio, crop)


def drag_crop(rect, handle, dx, dy, width, height, ratio):
    """Move or resize from the drag-start rectangle in square-pixel source coordinates."""
    w, h, x, y = rect
    if handle == "move":
        return (w, h, min(width - w, max(0, x + 2 * round(dx / 2))),
                min(height - h, max(0, y + 2 * round(dy / 2))))
    horizontal = -1 if "w" in handle else 1 if "e" in handle else 0
    vertical = -1 if "n" in handle else 1 if "s" in handle else 0
    max_w = x + w if horizontal < 0 else width - x if horizontal > 0 else width
    max_h = y + h if vertical < 0 else height - y if vertical > 0 else height
    wanted_w, wanted_h = w + horizontal * dx, h + vertical * dy
    if ratio is not None:
        r = float(ratio)
        if horizontal and vertical:
            wanted_h = (r * wanted_w + wanted_h) / (1 + r * r)
        elif horizontal:
            wanted_h = wanted_w / r
        wanted_h = min(max_h, max_w / r, max(2, 2 / r, wanted_h))
        wanted_w = wanted_h * r
    new_w, new_h = min(max_w, even(wanted_w)), min(max_h, even(wanted_h))
    left = x + w - new_w if horizontal < 0 else x if horizontal else x + (w - new_w) / 2
    top = y + h - new_h if vertical < 0 else y if vertical else y + (h - new_h) / 2
    return (new_w, new_h, min(width - new_w, max(0, 2 * round(left / 2))),
            min(height - new_h, max(0, 2 * round(top / 2))))
