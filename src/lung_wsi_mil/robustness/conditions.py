"""Fixed RGB perturbations applied before the shared frozen KimiaNet encoder."""

import hashlib
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter
from skimage.color import rgb_from_hed

# Zero is clean. All nonzero severities are expressed at the 512px, 5x patch grid.
LEVELS = {
    "stain": (0.12, 0.23, 0.34),  # fractional H/E gain change
    "defocus": (0.8, 1.5, 2.5),  # Gaussian radius, in pixels
    "jpeg": (80, 55, 30),  # Pillow quality, fixed 4:2:0
    "noise": (2.0, 5.0, 9.0),  # SD in uint8 intensity levels
}
CONDITIONS = tuple(f"{family}-{severity}" for family in LEVELS for severity in range(1, 4))
TRAIN_CONDITIONS = ("stain-1", "defocus-1")
UNSEEN_FAMILIES = ("jpeg", "noise")
DEFOCUS_FRACTION = 0.35
RENDER_SEED = 81731


def rng_for(slide_id, stream):
    identity = f"{RENDER_SEED}/{slide_id}/{stream}".encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(identity).digest()[:16], "big"))


class SlidePerturbation:
    """Share stain parameters and a spatially localized defocus mask within a slide."""

    def __init__(self, condition, slide_id, coords):
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown perturbation: {condition}")
        self.family, severity = condition.split("-")
        self.amount = LEVELS[self.family][int(severity) - 1]
        self.slide_id = slide_id
        self.mask = np.ones(len(coords), dtype=bool)
        if self.family == "defocus":
            anchor = rng_for(slide_id, "defocus").integers(len(coords))
            distances = np.square(coords.astype(np.float64) - coords[anchor]).sum(axis=1)
            nearest = np.argsort(distances, kind="stable")[
                : max(1, round(len(coords) * DEFOCUS_FRACTION))
            ]
            self.mask[:] = False
            self.mask[nearest] = True
        if self.family == "stain":
            direction = rng_for(slide_id, "stain").choice((-1, 1))
            self.stain_transform = (
                np.linalg.inv(rgb_from_hed)
                @ np.diag([1 + direction * self.amount, 1 - direction * self.amount, 1])
                @ rgb_from_hed
            ).astype(np.float32)

    def apply(self, rgb, index):
        if not self.mask[index]:
            return rgb
        if self.family == "stain":
            # Use an invertible shifted log mapping. White stays white and the
            # residual third component is retained. The basis approximates H&E.
            od = -np.log((rgb.astype(np.float32) + 1) / 256)
            transformed = 256 * np.exp(-(od @ self.stain_transform)) - 1
        elif self.family == "noise":
            # Fix the standardized noise across severities and extraction batch sizes.
            noise = rng_for(self.slide_id, f"noise/{index}").standard_normal(
                rgb.shape, dtype=np.float32
            )
            transformed = rgb.astype(np.float32) + self.amount * noise
        elif self.family == "defocus":
            return np.array(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(self.amount)))
        else:
            stream = BytesIO()
            Image.fromarray(rgb).save(stream, format="JPEG", quality=self.amount, subsampling=2)
            stream.seek(0)
            with Image.open(stream) as compressed:
                return np.array(compressed.convert("RGB"))
        return np.rint(transformed).clip(0, 255).astype(np.uint8)
