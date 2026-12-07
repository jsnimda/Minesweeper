from io import BytesIO

from PIL import Image
import pytest

from synthetic_scenes.augmentation import adjust_image


@pytest.mark.parametrize('mode', ['RGB', 'L', 'RGBA'])
@pytest.mark.parametrize('quality', [30, 95])
def test_jpeg_matches_previous_conversion_and_survives_buffer_close(mode, quality):
    image = Image.new(mode, (13, 7), 120 if mode == 'L' else (20, 80, 200, 100) if mode == 'RGBA' else (20, 80, 200))
    with BytesIO() as buffer:
        (image if mode == 'RGB' else image.convert('RGB')).save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            previous = decoded.convert('RGB')
    result = adjust_image(image, jpeg_quality=quality)
    assert result.mode == 'RGB'
    assert result.tobytes() == previous.tobytes()
    assert result.copy().getpixel((0, 0)) == previous.getpixel((0, 0))
