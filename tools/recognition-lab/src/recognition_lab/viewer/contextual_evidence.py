"""Render unpadded geometry evidence in continuous screenshot coordinates."""
import numpy as np
import skia

from .pixel_inspection import inspect_pixel
from .sampling_image import SamplingImage


class ContextualEvidence:
    def __init__(self, screenshot_size, tile, image, *, evidence_opacity=100, dim_background=False):
        self.screenshot = skia.Rect.MakeWH(*screenshot_size)
        self.tile = tile
        self.evidence_opacity = evidence_opacity
        self.dim_background = dim_background
        self.image = None
        if image is not None:
            x0, y0, x1, y1 = tile.box
            self.image = image.crop((0, 0, x1 - x0, y1 - y0)).convert('RGBA')
            self.destination = tuple(tile.input_to_screen((0, 0, *self.image.size)))
            self.raster = SamplingImage(skia.Image.fromarray(np.asarray(self.image).copy()))

    def draw(self, canvas, sampling):
        canvas.save()
        canvas.clipRect(self.screenshot)
        opacity = self.evidence_opacity
        if self.dim_background:
            canvas.save()
            if self.image is not None:
                canvas.clipRect(skia.Rect.MakeLTRB(*self.destination), skia.ClipOp.kDifference)
            canvas.drawRect(self.screenshot, skia.Paint(Color=0x99000000))
            canvas.restore()
        if self.image is not None and opacity != 0:
            x0, y0, x1, y1 = self.destination
            canvas.translate(x0, y0)
            canvas.scale((x1 - x0) / self.image.width, (y1 - y0) / self.image.height)
            paint = None if opacity == 100 else skia.Paint(Alphaf=opacity / 100)
            self.raster.draw(canvas, sampling, paint)
        canvas.restore()

    def inspect(self, x, y):
        if self.image is None or not (0 <= x < self.screenshot.width() and 0 <= y < self.screenshot.height()):
            return None
        x0, y0, x1, y1 = self.destination
        if not (x0 <= x < x1 and y0 <= y < y1):
            return None
        inspection = inspect_pixel(self.image, *self.tile.screen_to_input((x, y)))
        return inspection if inspection.pixel is not None else None
