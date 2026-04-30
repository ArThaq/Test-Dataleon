## Overview
This project implements a Python class to detect tables in document images using a pre-trained transformer model.


## Installation
pip install -r requirements.txt


## Usage
from app.detector import DocumentTableDetector
detector = DocumentTableDetector()
results = detector.predict("path/to/image.jpg")
print(results)


## Running tests
python -m pytest tests/


## Project structure
- app/
- assets/
- tests/


## Notes
- Uses DETR-based model from HuggingFace
- Threshold configurable