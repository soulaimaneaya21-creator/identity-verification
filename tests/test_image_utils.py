from pathlib import Path

import pytest

from src.utils.image_utils import get_image_info, load_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = PROJECT_ROOT / "data/raw/comparison/document_mobile/normal/normal_02.jpg"


def test_load_image_and_get_dimensions():
    image = load_image(SAMPLE_IMAGE)

    assert get_image_info(image) == {"width": 515, "height": 321, "channels": 3}


def test_missing_image_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_image(SAMPLE_IMAGE.with_name("absent.jpg"))


def test_unreadable_image_raises_value_error(tmp_path):
    path = tmp_path / "not_an_image.jpg"
    path.write_text("not an image", encoding="utf-8")

    with pytest.raises(ValueError):
        load_image(path)
