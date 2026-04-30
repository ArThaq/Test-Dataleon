from transformers import DetrImageProcessor, DetrForObjectDetection
import torch
from PIL import Image

class DocumentTableDetector:
    """
    Detects tables in document images using a pre-trained DETR model.
    """

    def __init__(self, model_name="TahaDouaji/detr-doc-table-detection", threshold=0.9):
        self.model_name = model_name
        self.threshold = threshold
        self.processor = None
        self.model = None

    def _load_model(self):
        if self.processor is None or self.model is None:
            self.processor = DetrImageProcessor.from_pretrained(self.model_name)
            self.model = DetrForObjectDetection.from_pretrained(self.model_name)

    def predict(self, image_path: str):
        """
        Runs table detection on the given image.

        Args:
            image_path (str): Path to the image file.

        Returns:
            list: List of detected tables with label, score, and bounding box.
        """

        self._load_model()

        try:
            image = Image.open(image_path)

            inputs = self.processor(images=image, return_tensors="pt")
            outputs = self.model(**inputs)

            target_sizes = torch.tensor([image.size[::-1]])
            results = self.processor.post_process_object_detection(
                outputs,
                target_sizes=target_sizes,
                threshold=self.threshold
            )[0]

            detections = []
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                detections.append({
                    "label": self.model.config.id2label[label.item()],
                    "score": round(score.item(), 3),
                    "box": [round(i, 2) for i in box.tolist()]
                })
            return detections
        
        except Exception as e:
            raise ValueError(f"Invalid image path or format: {image_path}") from e
    
if __name__ == "__main__":
        detector = DocumentTableDetector()
        results = detector.predict("assets/invoice_template2.jpg")

        print(results)