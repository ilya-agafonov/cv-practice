
import numpy as np

from .base import ImageFilter


class Matte(ImageFilter):
    """Создаёт белую мягкую овальную рамку по краям"""

    def apply(self, image, radius=0.58, strength=1.0, softness=2.2, **kwargs):
        if not 0 < radius < 1:
            raise ValueError("radius должен быть между 0 и 1")
        if not 0 <= strength <= 1:
            raise ValueError("strength должен быть от 0 до 1")
        if softness <= 0:
            raise ValueError("softness должен быть положительным")

        height, width = image.shape[:2]

        y, x = np.mgrid[-1:1:complex(height), -1:1:complex(width)]
        distance = np.sqrt(x**2 + y**2)

        t = np.clip((distance - radius) / (1 - radius), 0, 1)
        mask = (t**softness * strength)[:, :, None]

        result = image.astype(np.float32) * (1 - mask) + 255 * mask

        return np.clip(result, 0, 255).astype(np.uint8)


def box_blur(array):
    """Усредняющее размытие двумерного массива 3x3."""
    array = np.asarray(array, dtype=np.float32)

    if array.ndim != 2:
        raise ValueError("box_blur ожидает двумерный массив")

    padded = np.pad(array, 1, mode="edge")

    return (
        padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:] +
        padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:] +
        padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
    ) / 9.0


class Noise(ImageFilter):
    """Создаёт эффект старой фотографии: зерно, царапины и засветка."""

    def apply(self, image, amount=0.3, scratch_density=0.05, **kwargs):
        if amount < 0:
            raise ValueError("amount не может быть отрицательным")

        if not 0 <= scratch_density <= 1:
            raise ValueError("scratch_density должен быть от 0 до 1")

        rng = np.random.default_rng()

        height, width = image.shape[:2]
        result = image.astype(np.float32).copy()

        result *= 0.88

        grain = rng.normal(
            0,
            amount * 24,
            (height, width, 1)
        )
        result += grain

    
        count = int(
            height * width / 1_000_000
            * (500 + 1600 * scratch_density)
        )

        for _ in range(count):
            x = int(rng.integers(0, width))
            y = int(rng.integers(0, height))

            length = int(rng.integers(5, 40))
            brightness = rng.uniform(0.2, 0.4)

            angle = rng.uniform(0, 2 * np.pi)

            curve = rng.uniform(-3, 3)

            for i in range(length):
                t = i / max(length - 1, 1)

                bend = curve * np.sin(np.pi * t)

                px = int(round(
                    x + length * t * np.cos(angle)
                    - bend * np.sin(angle)
                ))

                py = int(round(
                    y + length * t * np.sin(angle)
                    + bend * np.cos(angle)
                ))

                if 0 <= px < width and 0 <= py < height:
                    result[py, px] += brightness * 60

    
        yy, xx = np.mgrid[0:height, 0:width]

        x_norm = xx / max(width - 1, 1)
        y_norm = yy / max(height - 1, 1)

        distance = np.sqrt(
            (x_norm / 0.5) ** 2
            + ((1 - y_norm) / 0.5) ** 2
        )

        leak = np.clip(1 - distance, 0, 1) ** 2

        result[:, :, 0] += leak * 45
        result[:, :, 1] += leak * 110
        result[:, :, 2] += leak * 190

        return np.clip(result, 0, 255).astype(np.uint8)



class Neon(ImageFilter):

    @staticmethod
    def fast_blur(array):
        """Быстрое сглаживание 3x3 для подготовки изображения."""
        padded = np.pad(array, 1, mode="edge")

        return (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:] +
            padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:] +
            padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
        ) / 9.0

    @staticmethod
    def gaussian_blur(array, sigma):
        """Быстрая аппроксимация гауссова размытия тремя box blur."""

        if sigma <= 0:
            return array.astype(np.float32).copy()

        result = array.astype(np.float32)
        radius = max(1, int(round(sigma)))
        window = 2 * radius + 1

        for _ in range(3):

            padded = np.pad(
                result,
                ((0, 0), (radius, radius), (0, 0)),
                mode="edge"
            )

            cumulative = np.cumsum(
                padded,
                axis=1,
                dtype=np.float32
            )

            cumulative = np.pad(
                cumulative,
                ((0, 0), (1, 0), (0, 0)),
                mode="constant"
            )

            horizontal = (
                cumulative[:, window:, :] -
                cumulative[:, :-window, :]
            ) / window

            # Вертикальное размытие
            padded = np.pad(
                horizontal,
                ((radius, radius), (0, 0), (0, 0)),
                mode="edge"
            )

            cumulative = np.cumsum(
                padded,
                axis=0,
                dtype=np.float32
            )

            cumulative = np.pad(
                cumulative,
                ((1, 0), (0, 0), (0, 0)),
                mode="constant"
            )

            result = (
                cumulative[window:, :, :] -
                cumulative[:-window, :, :]
            ) / window

        return result

    def apply(self, image, strength=2.0, blur=3.5, **kwargs):
        """Создает неоновое свечение по контурам изображения."""

        image = image.astype(np.float32)

        gray = (
            0.114 * image[:, :, 0] +
            0.587 * image[:, :, 1] +
            0.299 * image[:, :, 2]
        )

        gray = self.fast_blur(gray)
        gray = self.fast_blur(gray)

        padded = np.pad(gray, 1, mode="edge")

        gx = (
            -padded[:-2, :-2] + padded[:-2, 2:] -
            2 * padded[1:-1, :-2] +
            2 * padded[1:-1, 2:] -
            padded[2:, :-2] + padded[2:, 2:]
        )

        gy = (
            -padded[:-2, :-2] -
            2 * padded[:-2, 1:-1] -
            padded[:-2, 2:] +
            padded[2:, :-2] +
            2 * padded[2:, 1:-1] +
            padded[2:, 2:]
        )

        magnitude = np.sqrt(gx ** 2 + gy ** 2)

        low = np.percentile(magnitude, 90)
        high = np.percentile(magnitude, 99.5)

        if high > low:
            edges = np.clip(
                (magnitude - low) / (high - low),
                0,
                1
            )
        else:
            edges = np.zeros_like(magnitude)

        edges = edges ** 1.5

        glow = np.zeros_like(image, dtype=np.float32)

        glow[:, :, 0] = 220 * edges
        glow[:, :, 1] = 15 * edges
        glow[:, :, 2] = 255 * edges

        near_glow = self.gaussian_blur(
            glow,
            sigma=3.5
        )

        middle_glow = self.gaussian_blur(
            glow,
            sigma=max(2.0, blur * 2.5)
        )

        wide_glow = self.gaussian_blur(
            glow,
            sigma=max(4.0, blur * 5.0)
        )

        core = np.zeros_like(image, dtype=np.float32)

        core[:, :, 0] = 255 * edges
        core[:, :, 1] = 175 * edges
        core[:, :, 2] = 255 * edges

        base = image * 0.65

        result = (
            base
            + wide_glow * strength * 5.0
            + middle_glow * strength * 2.5
            + near_glow * strength * 1.5
            + core * strength
        )

        return np.clip(result, 0, 255).astype(np.uint8)
