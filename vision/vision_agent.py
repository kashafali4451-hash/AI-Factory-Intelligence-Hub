import cv2
import numpy as np


class VisionAgent:

    def analyze_product_image(self, image):

        # Check whether an image was provided
        if image is None:
            return {
                "agent": "Vision Agent",
                "status": "No image provided",
                "severity": "Unknown",
                "confidence": 0.0
            }

        # Convert image to OpenCV format
        image_array = np.array(image)

        # Convert RGB image to grayscale
        gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

        # Calculate average brightness
        brightness = float(np.mean(gray))

        # Detect edges
        edges = cv2.Canny(gray, 50, 150)

        # Calculate percentage of edge pixels
        edge_ratio = float(np.mean(edges > 0))

        # Calculate texture variation
        texture_variation = float(np.std(gray))

        # Create an anomaly score from visual characteristics
        anomaly_score = (
            (edge_ratio * 0.5)
            + (texture_variation / 255.0 * 0.5)
        )

        # Keep score between 0 and 1
        anomaly_score = min(max(anomaly_score, 0.0), 1.0)

        # Determine visual condition
        if anomaly_score >= 0.55:
            status = "Visual Anomaly Detected"
            severity = "High"

        elif anomaly_score >= 0.35:
            status = "Possible Visual Anomaly"
            severity = "Medium"

        else:
            status = "No Significant Visual Anomaly"
            severity = "Low"

        return {
            "agent": "Vision Agent",
            "status": status,
            "severity": severity,
            "confidence": round(anomaly_score, 2),
            "brightness": round(brightness, 2),
            "edge_ratio": round(edge_ratio, 3),
            "texture_variation": round(texture_variation, 2)
        }