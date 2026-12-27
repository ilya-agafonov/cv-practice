import numpy as np
from abc import ABC, abstractmethod


class ImageFilter(ABC):
    @staticmethod
    def get_filter(filter_name, **kwargs):
        filters = {
            'resize': Resize,
            'grayscale': Grayscale,
            'antique': Antique,
            'fade': Fade,
            'infrared': Infrared,
            'matte': Matte,
            'noise': Noise,
            'neon': Neon
        }
        if filter_name not in filters:
            raise ValueError(f"Filter '{filter_name}' not found.")
        return filters[filter_name](**kwargs)

    @abstractmethod
    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        pass


class Resize(ImageFilter):
    def __init__(self, width=800, height=600):
        self.width = int(width)
        self.height = int(height)

    def apply_filter(self, image):
        h, w, c = image.shape
        print(h, w)
        x_ratio = w / self.width
        y_ratio = h / self.height
        
        x_idx = (np.arange(self.width) * x_ratio).astype(int)
        y_idx = (np.arange(self.height) * y_ratio).astype(int)
        
        return image[np.ix_(y_idx, x_idx)]


class Grayscale(ImageFilter):
    def __init__(self, weights=(0.114, 0.587, 0.299)):
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (3,) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("Grayscale requires three finite nonnegative BGR weights.")
        total = weights.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Grayscale weights must have a finite positive sum.")
        self.weights = weights / total

    def apply_filter(self, image):
        gray = np.dot(image[..., :3], self.weights).astype(np.uint8)
        return np.stack([gray, gray, gray], axis=-1)


def _ellipse_mask(shape, radius):
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Ellipse radius must be finite and positive.")
    h, w = shape[:2]
    y, x = np.ogrid[:h, :w]
    center_y, center_x = h / 2, w / 2
    distance = (x - center_x) ** 2 / center_x ** 2 + (y - center_y) ** 2 / center_y ** 2
    return np.clip(distance / radius / radius, 0, 1)[..., None]


class Antique(ImageFilter):
    def __init__(self, vignette_strength=0.35, vignette_radius=1.0):
        self.vignette_strength = np.clip(vignette_strength, 0, 1)
        self.vignette_radius = vignette_radius

    def apply_filter(self, image):
        matrix = np.array([
            [0.131, 0.534, 0.272],
            [0.168, 0.686, 0.349],
            [0.189, 0.769, 0.393]
        ])
        sepia = np.dot(image, matrix.T)
        sepia = np.clip(sepia, 0, 255)
        if self.vignette_strength:
            mask = _ellipse_mask(image.shape, self.vignette_radius)
            sepia *= 1 - self.vignette_strength * mask
            sepia += 255 * self.vignette_strength * mask
        return sepia.astype(np.uint8)


class Fade(ImageFilter):
    def __init__(self, fade_factor=0.6):
        self.fade_factor = float(fade_factor)

    def apply_filter(self, image):
        weights = np.array([0.114, 0.587, 0.299])
        gray_1d = np.dot(image, weights)
        gray_3d = np.stack([gray_1d] * 3, axis=-1)
        
        faded = image * (1 - self.fade_factor) + gray_3d * self.fade_factor
        return np.clip(faded, 0, 255).astype(np.uint8)



class Infrared(ImageFilter):

  def __init__(self, strength: float = 0.85, noise: float = 8.0):
    self.strength = np.clip(strength, 0.0, 1.0)
    self.noise = noise

  def apply_filter(self, image: np.ndarray):
    img = image.astype(np.float32)

    blue, green, red = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    foliage_mask = np.maximum(0.0, green - np.maximum(red, blue) * 0.85)

    ir_red = red * 0.4 + green * 0.9 + foliage_mask * 0.8
    ir_green = blue * 0.55 + red * 0.15 - foliage_mask * 0.3
    ir_blue = blue * 0.95 + foliage_mask * 0.4

    new_blue = (1 - self.strength) * blue + self.strength * ir_blue
    new_green = (1 - self.strength) * green + self.strength * ir_green
    new_red = (1 - self.strength) * red + self.strength * ir_red

    out = np.stack([new_blue, new_green, new_red], axis=2)

    if self.noise > 0:
      grain = np.random.normal(0, self.noise, (out.shape[0], out.shape[1], 1))
      out += grain

    return np.clip(out, 0, 255).astype(np.uint8)


class Matte(ImageFilter):
    def __init__(self, strength=1.0, radius=1.0):
        self.strength = np.clip(strength, 0, 1)
        self.radius = radius

    def apply_filter(self, image):
        mask = self.strength * _ellipse_mask(image.shape, self.radius)
        return (image * (1 - mask) + 255 * mask).astype(np.uint8)


class Noise(ImageFilter):
    def __init__(self, noise: float = 0.2, scratch_density: float = 0.03, seed: int = 40, sepia_strength: float = 0.6):
        self.noise = noise
        self.scratch_density = scratch_density
        self.seed = seed
        self.sepia_strength = np.clip(sepia_strength, 0, 1)

    @staticmethod
    def _draw_line(field: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                   value: float, thickness: int) -> None:
        n = max(abs(x2 - x1), abs(y2 - y1), 1)
        xs = np.linspace(x1, x2, n).round().astype(np.int32)
        ys = np.linspace(y1, y2, n).round().astype(np.int32)
        h, w = field.shape
        for dx in range(thickness):
            xr = np.clip(xs + dx, 0, w - 1)
            yr = np.clip(ys, 0, h - 1)
            field[yr, xr] = np.maximum(field[yr, xr], value)

    @staticmethod
    def _blur3x3(image: np.ndarray, iterations: int) -> np.ndarray:
        result = image.astype(np.float32)
        for _ in range(iterations):
            p = np.pad(result, 1, mode="edge")
            result = (
                p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
                p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:] +
                p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
            ) / 9.0
        return result

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        rng = np.random.default_rng(self.seed)

        grain = rng.normal(0.0, 255.0 * self.noise * 0.18, size=(h, w, 1))

        stripe_field = np.zeros((h, w), dtype=np.float32)
        num_scratches = int(w * self.scratch_density * 0.5)

        for _ in range(num_scratches):
            x1 = rng.integers(0, w)
            y1 = rng.integers(0, h)
            min_length = int(h * 0.05)
            length = rng.integers(min_length, max(min_length + 1, int(h * 0.40)))
            angle = rng.uniform(-5, 5) * np.pi / 180.0
            x2 = int(x1 + length * np.sin(angle))
            y2 = int(y1 + length * np.cos(angle))

            thickness = int(rng.choice([1, 1, 1, 2]))
            intensity = float(rng.uniform(0.20, 0.45))

            self._draw_line(stripe_field, x1, y1, x2, y2, intensity, thickness)

        stripe_field = self._blur3x3(stripe_field, iterations=3)

        specks = (rng.random((h, w)) < (self.scratch_density * 0.04)).astype(np.float32)
        specks *= 0.4

        scratch = np.clip(stripe_field + specks, 0.0, 1.0)[..., None]
        scratch_value = rng.uniform(0.60, 0.85, size=(h, w, 1))

        result = (image.astype(np.float32) + grain + scratch * (255.0 * scratch_value - image.astype(np.float32)))

        result = np.clip(result, 0, 255).astype(np.uint8)

        sepia = Antique(vignette_strength=0).apply_filter(result)

        strength = self.sepia_strength
        final_result = result.astype(np.float32) * (1.0 - strength) + sepia * strength

        return np.clip(final_result, 0, 255).astype(np.uint8)


class Neon(ImageFilter):
    def __init__(self, line_width: float = 1.0, glow_strength: float = 1.0):
        self.line_width = float(line_width)
        self.glow_strength = float(glow_strength)
        if not np.isfinite(self.line_width) or self.line_width <= 0:
            raise ValueError("Neon line width must be finite and greater than 0.")
        if not np.isfinite(self.glow_strength) or self.glow_strength < 0:
            raise ValueError("Neon glow strength must be finite and at least 0.")

    @staticmethod
    def _gaussian_blur(field: np.ndarray, sigma: float) -> np.ndarray:
        radius = int(np.ceil(3 * sigma))
        offsets = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
        kernel /= kernel.sum()

        channel_padding = ((0, 0),) * (field.ndim - 2)
        padded = np.pad(field, ((0, 0), (radius, radius)) + channel_padding, mode="edge")
        horizontal = np.apply_along_axis(np.convolve, 1, padded, kernel, mode="valid")
        padded = np.pad(horizontal, ((radius, radius), (0, 0)) + channel_padding, mode="edge")
        return np.apply_along_axis(np.convolve, 0, padded, kernel, mode="valid")

    @staticmethod
    def _sobel(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height, width = gray.shape
        kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / 4
        kernel_y = kernel_x.T
        padded = np.pad(gray, 1, mode="edge")
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)

        for y in range(3):
            for x in range(3):
                pixels = padded[y:y + height, x:x + width]
                gx += kernel_x[y, x] * pixels
                gy += kernel_y[y, x] * pixels
        return gx, gy

    @staticmethod
    def _contour_mask(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        magnitude = np.hypot(gx, gy)
        # Сохраняем локальные максимумы поперёк контура, чтобы линии были тонкими.
        direction = np.rint(np.arctan2(gy, gx) * (4 / np.pi)).astype(np.int8) % 4
        height, width = magnitude.shape
        padded = np.pad(magnitude, 1, mode="edge")
        peaks = np.zeros_like(magnitude, dtype=bool)

        for index, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (1, -1))):
            ahead = padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
            behind = padded[1 - dy:1 - dy + height, 1 - dx:1 - dx + width]
            peaks |= (direction == index) & (magnitude >= ahead) & (magnitude > behind)

        low, high = 0.048, 0.185
        strength = np.clip((magnitude - low) / (high - low), 0, 1) ** 0.65
        return np.where(peaks, strength, 0)

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        img = image[..., :3].astype(np.float32) / 255
        gray = img @ np.array([0.114, 0.587, 0.299], dtype=np.float32)
        gx, gy = self._sobel(self._gaussian_blur(gray, 1.05))
        contour = self._contour_mask(gx, gy)

        cyan = np.array([1.0, 0.63, 0.035], dtype=np.float32)
        colored_contour = contour[..., None] * cyan

        near_glow = 5.0 * self._gaussian_blur(colored_contour, 2.5)
        far_glow = 12.0 * self._gaussian_blur(colored_contour, 12.0)
        glow = 1 - np.exp(-self.glow_strength * (near_glow + far_glow))

        background = 0.6 * img + 0.09 * gray[..., None]
        lit = background + (1 - background) * glow
        core_sigma = max(0.1, 0.65 * self.line_width)
        # Широкое размытие рассеивает свет линии, поэтому усиливаем её сердцевину.
        core_gain = 2.7 * max(1.0, self.line_width)
        core = np.clip(core_gain * self._gaussian_blur(contour, core_sigma), 0, 1)[..., None]
        neon = lit * (1 - core) + 0.98 * core

        result = np.empty_like(image, dtype=np.uint8)
        result[..., :3] = np.rint(np.clip(neon, 0, 1) * 255).astype(np.uint8)
        result[..., 3:] = np.clip(image[..., 3:] * 0.25, 0, 255).astype(np.uint8)
        return result
