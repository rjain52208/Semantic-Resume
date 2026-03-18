from app.utils.text_utils import normalize_text


def test_normalize_text_basic():
    text = "Senior Data Scientist!!!  "
    norm = normalize_text(text)
    assert norm == "senior data scientist"

