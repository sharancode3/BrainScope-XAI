"""Deterministic input transform matching Stage 15/17/18 evaluation."""

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

CLASS_FOLDERS = (
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented",
)
CLASS_NAMES = tuple(name.replace("_", " ") for name in CLASS_FOLDERS)

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def decode_grayscale(image_bytes: bytes) -> np.ndarray:
    """Decode encoded bytes into a 2D grayscale array matching cv2 grayscale decode."""
    gray = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("The provided file could not be decoded as an image.")
    return gray


def raw_image_to_tensor(gray: np.ndarray):
    """Match Stage 15/17/18: cv2 gray decode -> RGB -> PIL Resize((224,224)) -> ToTensor -> ImageNet Normalize."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    pil_image = Image.fromarray(rgb)
    tensor = EVAL_TRANSFORM(pil_image)
    resized_rgb = np.asarray(pil_image.resize((224, 224), Image.Resampling.BILINEAR))
    return tensor, resized_rgb
