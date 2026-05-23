import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
import logging
import cv2
import numpy as np
from pathlib import Path

logger = logging.getLogger("car_tracking")


class SegmentationModel:
    def __init__(
        self,
        encoder: str = "resnet50",
        input_size: int = 512,
        device: str = "auto",
    ):
        self.input_size = input_size
        self.device = self._resolve_device(device)

        self.model = smp.FPN(
            encoder_name=encoder,
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
        )
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"Model loaded: FPN+{encoder} on {self.device}")

        self.preprocess_fn = smp.encoders.get_preprocessing_fn(
            encoder, pretrained="imagenet"
        )

    def _resolve_device(self, device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> np.ndarray:
        original_h, original_w = image.shape[:2]

        resized = cv2.resize(
            image, (self.input_size, self.input_size),
            interpolation=cv2.INTER_NEAREST,
        )

        x = self.preprocess_fn(resized)
        x = torch.from_numpy(x).float().permute(2, 0, 1).unsqueeze(0).to(self.device)

        mask = self.model(x)
        mask = torch.sigmoid(mask)
        mask = mask.squeeze().cpu().numpy()

        mask = cv2.resize(
            mask, (original_w, original_h),
            interpolation=cv2.INTER_NEAREST,
        )
        return mask
