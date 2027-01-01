"""Детерминированные изображения для тестирования входного формата."""

from io import BytesIO

from PIL import Image, ImageDraw


def board_image(cell=32, count=8):
    image = Image.new("RGB", (count * cell, count * cell))
    for row in range(count):
        for col in range(count):
            color = ("#f4eedb", "#719062")[(row + col) % 2]
            image.paste(color, (col * cell, row * cell, (col + 1) * cell, (row + 1) * cell))
    # Асимметричная метка для проверки EXIF-поворотов и отражений.
    ImageDraw.Draw(image).ellipse((cell // 4, cell // 4, 3 * cell // 4, 3 * cell // 4), fill="#e02124")
    return image


def encode(image, fmt="PNG", **options):
    with BytesIO() as data:
        image.save(data, format=fmt, **options)
        return data.getvalue()


def board_png():
    return encode(board_image())
