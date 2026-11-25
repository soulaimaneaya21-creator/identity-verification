from pathlib import Path

from src.utils.image_preprocessing import convert_to_grayscale, resize_image
from src.utils.image_utils import load_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_grayscale_conversion_preserves_spatial_dimensions():
    image = load_image(PROJECT_ROOT / "data/raw/comparison/document_mobile/normal/normal_02.jpg")
    gray = convert_to_grayscale(image)

    assert gray.shape == image.shape[:2]
    assert gray.ndim == 2


def test_resize_limits_width_and_preserves_aspect_ratio():
    image = load_image(PROJECT_ROOT / "data/raw/comparison/document_mobile/normal/normal_03.jpg")
    resized = resize_image(image, width=640)

    assert resized.shape[1] == 640
    assert abs(resized.shape[0] / resized.shape[1] - image.shape[0] / image.shape[1]) < 0.002
