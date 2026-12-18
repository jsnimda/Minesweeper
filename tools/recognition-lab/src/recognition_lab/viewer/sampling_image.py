"""Source image and lazily prepared raster mipmaps for display sampling."""
import skia


_COVERAGE_EFFECT = skia.RuntimeEffect.MakeForShader("""
uniform shader source;
uniform float2 footprint;
half4 main(float2 p) {
    float2 lo = p - footprint * 0.5;
    float2 base = floor(lo);
    float2 weight = clamp((lo + footprint - (base + 1.0)) / footprint, 0.0, 1.0);
    half4 a = source.eval(base + float2(0.5, 0.5));
    half4 b = source.eval(base + float2(1.5, 0.5));
    half4 c = source.eval(base + float2(0.5, 1.5));
    half4 d = source.eval(base + float2(1.5, 1.5));
    return mix(mix(a, b, weight.x), mix(c, d, weight.x), weight.y);
}
""")


class SamplingImage:
    def __init__(self, image):
        self.image = image
        self._mipmapped = None
        self._coverage_source = None

    def draw(self, canvas, mode):
        if mode == 'antialiased_nearest':
            self._draw_coverage(canvas)
            return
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
        canvas.drawImage(image, 0, 0, options)

    def _draw_coverage(self, canvas):
        matrix = canvas.getTotalMatrix()
        sx, sy = matrix.getScaleX(), matrix.getScaleY()
        if not matrix.isScaleTranslate() or sx < 1 or sy < 1:
            raise ValueError('coverage sampling requires axis-aligned magnification of at least 1')
        if self._coverage_source is None:
            self._coverage_source = self.image.makeShader(
                skia.TileMode.kDecal, skia.TileMode.kDecal,
                skia.SamplingOptions(skia.FilterMode.kNearest))
        builder = skia.RuntimeShaderBuilder(_COVERAGE_EFFECT)
        builder.setChild('source', self._coverage_source)
        builder.setUniform('footprint', skia.V2(1 / sx, 1 / sy))
        paint = skia.Paint(Shader=builder.makeShader())
        # Expand to include destination pixels whose centers are just outside
        # the image but whose footprints still overlap it.
        canvas.drawRect(skia.Rect.MakeLTRB(-.5 / sx, -.5 / sy,
                                          self.image.width() + .5 / sx,
                                          self.image.height() + .5 / sy), paint)
