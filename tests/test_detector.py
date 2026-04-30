import pytest
from app.detector import DocumentTableDetector

def test_detect_table_success():
    detector = DocumentTableDetector()
    results = detector.predict("assets/invoice_template2.jpg")

    assert results is not None
    assert len(results) > 0

def test_no_table_detected():
    detector = DocumentTableDetector()
    results = detector.predict("assets/invoice_no_table.png")

    assert isinstance(results, list)
    assert len(results) == 0

def test_invalid_image_path():
    detector = DocumentTableDetector()

    with pytest.raises(Exception):
        detector.predict("assets/invoice_wrong_path.jpg")

def test_invalid_input_type():
    detector = DocumentTableDetector()

    with pytest.raises(Exception):
        detector.predict("assets/invoice_format_pdf.pdf")

def test_output_format():
    detector = DocumentTableDetector()
    results = detector.predict("assets/invoice_template2.jpg")

    for item in results:
        assert "score" in item
        assert "label" in item
        assert "box" in item