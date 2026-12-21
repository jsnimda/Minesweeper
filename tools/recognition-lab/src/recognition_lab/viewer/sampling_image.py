"""Source image and lazily prepared raster mipmaps for display sampling."""
import skia


class SamplingImage:
    def __init__(self, image):
        self.image = image
        self._mipmapped = None

    def draw(self, canvas, mode, paint=None):
        if mode == 'nearest':
            image = self.image
            options = skia.SamplingOptions(skia.FilterMode.kNearest)
        elif mode == 'bilinear':
            image = self.image
            options = skia.SamplingOptions(skia.FilterMode.kLinear)
        elif mode == 'mipmap':
            if self._mipmapped is None:
                self._mipmapped = self.image.withDefaultMipmaps()
                if self._mipmapped is None:
                    raise RuntimeError('Skia could not generate mipmaps')
            image = self._mipmapped
            options = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
        else:
            raise ValueError('unknown downsampling filter')
        canvas.drawImage(image, 0, 0, options, paint)

