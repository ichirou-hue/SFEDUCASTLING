"""Поиск ровной сетки 8×8. Не использует движок распознавания фигур."""

from io import BytesIO
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 1024
MIN_SIDE = 128
# Для поиска достаточно уменьшенной копии. Обрезаем затем исходник.
SEARCH_SIDE = 1024


class BoardNotFound(ValueError):
    pass


def _edges(rgb, axis):
    # На границе клеток чередуются перепады в обе стороны. Однотонные линии
    # окон, панелей и полей страницы дают сильный перепад только в одну.
    diff = np.diff(rgb, axis=axis).clip(-64, 64)
    up = np.maximum(diff, 0).sum(axis=1 - axis)
    down = np.maximum(-diff, 0).sum(axis=1 - axis)
    return np.minimum(up, down).max(axis=1)


def _fit(indices):
    # Линейная регрессия для номеров внутренних границ от 1 до 7.
    pitch = float(indices @ np.arange(-3, 4)) / 28
    mid = float(indices.mean())
    return mid - 4 * pitch, mid + 4 * pitch


def _spans(strength, max_side):
    """Ищем семь внутренних границ с равным шагом по одной оси."""
    # Один перепад цвета может приходиться на два соседних пикселя.
    length = strength.size + 1
    energy = np.pad(strength, 1)
    smooth = np.convolve(energy, [0.5, 1.0, 0.5], mode="same")
    peaks = np.flatnonzero((smooth[1:-1] > smooth[:-2]) & (smooth[1:-1] >= smooth[2:])) + 1
    peaks = peaks[np.argsort(-smooth[peaks])[:96]]
    start, end = np.meshgrid(peaks, peaks)
    start, end = start.ravel(), end.ravel()
    step = (end - start) / 6
    keep = ((step >= 6) & (step * 8 <= max_side + 4)
            & (start >= step - 2) & (end + step <= length + 2))
    step, start = step[keep], start[keep]
    if not len(step):
        return []
    expected = np.rint(start[:, None] + step[:, None] * np.arange(7)).astype(int)
    offsets = np.arange(-2, 3)
    weights = smooth[expected[:, :, None] + offsets]
    indices = expected + offsets[weights.argmax(axis=2)]
    support = smooth[indices]
    # Слабейшие линии не должны теряться на фоне одной яркой рамки.
    scores = support.mean(axis=1) + np.median(support, axis=1)
    spans = []
    for k in np.argsort(-scores):
        if (support[k] >= support[k].mean() * 0.35).sum() < 6:
            continue
        lo, hi = _fit(indices[k])
        if lo < -2 or hi > length + 2 or hi - lo > max_side + 4:
            continue
        if any(abs(lo - left) + abs(hi - right) < 5 for left, right, _ in spans):
            continue
        spans.append((max(0, lo), min(length, hi), float(scores[k])))
        if len(spans) == 48:
            break
    return spans


def _checkerboard(rgb, box):
    """Проверяем фон по углам клеток, чтобы не зависеть от формы фигур."""
    x0, y0, x1, y1 = box
    # Несколько точек у каждого угла. Центры клеток часто заняты фигурами.
    pos = np.arange(8)[:, None] + np.array([0.11, 0.18, 0.82, 0.89])
    x = (x0 + pos * (x1 - x0) / 8).astype(int)
    y = (y0 + pos * (y1 - y0) / 8).astype(int)
    pixels = rgb[y[:, None, :, None], x[None, :, None, :]]
    cells = np.median(pixels, axis=(2, 3))
    parity = np.indices((8, 8)).sum(axis=0) % 2
    colors = np.array([np.median(cells[parity == i], axis=0) for i in (0, 1)])
    contrast = np.linalg.norm(colors[0] - colors[1])
    if contrast < 32:
        return False

    def matches(samples, expected):
        here = np.linalg.norm(samples - colors[expected], axis=-1)
        other = np.linalg.norm(samples - colors[1 - expected], axis=-1)
        return (here < max(28, contrast * 0.48)) & (other > here + 0.20 * contrast)

    good = matches(cells, parity)
    if good.sum() < 54 or good.sum(axis=0).min() < 5 or good.sum(axis=1).min() < 5:
        return False
    # Не принимаем фрагмент более крупного клетчатого узора за доску.
    for view, along, low, high in ((rgb, x, y0, y1), (rgb.transpose(1, 0, 2), y, x0, x1)):
        for edge, sign, expected in ((low, -1, parity[1]), (high, 1, parity[0])):
            outside = int(edge + sign * (high - low) / 16)
            if 0 <= outside < len(view):
                strip = np.median(view[outside, along], axis=1)
                if matches(strip, expected).sum() >= 7:
                    return False
    return True


def _refine(image, crop):
    """Уточняем границы на исходном разрешении без влияния соседних панелей."""
    x0, y0, x1, y1 = crop

    def axis_bounds(axis, start, end, limit):
        size = end - start
        # Вдоль искомой оси сохраняем все пиксели, по другой оси достаточно 128.
        dims = (size, 128) if axis else (128, size)
        with image.resize(dims, Image.Resampling.BOX, box=crop) as strip:
            signal = _edges(np.asarray(strip, dtype=np.int16), axis)
        centers = np.rint(np.arange(1, 8) * (size / 8)).astype(int)
        radius = max(2, size // 48)
        window = centers[:, None] + np.arange(-radius, radius + 1)
        lines = centers + signal[window - 1].argmax(axis=1) - radius
        left, right = _fit(lines)
        return max(0, start + round(left)), min(limit, start + round(right))

    left, right = axis_bounds(1, x0, x1, image.width)
    top, bottom = axis_bounds(0, y0, y1, image.height)
    return left, top, right, bottom


def find_board(image):
    """Координаты в системе изображения после коррекции ориентации."""
    width, height = image.size
    if min(width, height) < MIN_SIDE:
        raise BoardNotFound
    scale = min(1.0, SEARCH_SIDE / max(width, height))
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    if min(w, h) < 48:
        raise BoardNotFound
    with image.resize((w, h), Image.Resampling.BILINEAR) as preview:
        rgb = np.asarray(preview, dtype=np.int16)

    horizontal = _spans(_edges(rgb, 1), min(w, h))
    vertical = _spans(_edges(rgb, 0), min(w, h))
    candidates = []
    for left, right, sx in horizontal:
        for top, bottom, sy in vertical:
            side = (right - left + bottom - top) / 2
            if abs((right - left) - (bottom - top)) <= max(3, side * 0.025):
                candidates.append((sx + sy, (left, top, right, bottom)))
    for _, box in sorted(candidates, reverse=True)[:112]:
        if _checkerboard(rgb, box):
            x0, y0, x1, y1 = box
            crop = (round(x0 * width / w), round(y0 * height / h),
                    round(x1 * width / w), round(y1 * height / h))
            if min(crop[2] - crop[0], crop[3] - crop[1]) >= MIN_SIDE - 2:
                refined = _refine(image, crop)
                if min(refined[2] - refined[0], refined[3] - refined[1]) >= MIN_SIDE:
                    return refined
    raise BoardNotFound


def prepare_board(source: BinaryIO) -> bytes:
    """Вызывается только после проверки формата, размера и числа пикселей."""
    source.seek(0)
    with Image.open(source) as image:
        if getattr(image, "is_animated", False):
            raise ValueError("animated image")
        image.load()
        ImageOps.exif_transpose(image, in_place=True)
        if "A" in image.getbands() or "transparency" in image.info:
            with image.convert("RGBA") as rgba:
                rgb = Image.new("RGB", image.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
        else:
            rgb = image if image.mode == "RGB" else image.convert("RGB")
        with rgb:
            box = find_board(rgb)
            side = min(MAX_SIDE, box[2] - box[0], box[3] - box[1])
            with rgb.resize((side, side), Image.Resampling.LANCZOS, box=box) as board:
                board.info.clear()
                with BytesIO() as data:
                    board.save(data, format="PNG")
                    return data.getvalue()
