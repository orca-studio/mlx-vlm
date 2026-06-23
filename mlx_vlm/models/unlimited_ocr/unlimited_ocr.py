from transformers import AutoProcessor

from ..deepseekocr.deepseekocr import (
    LanguageModel,
    MlpProjector,
    Model as DeepseekOCRModel,
    VisionModel,
)
from .processing_unlimited_ocr import UnlimitedOCRProcessor

AutoProcessor.register("unlimited-ocr", UnlimitedOCRProcessor)


class Model(DeepseekOCRModel):
    pass


__all__ = [
    "LanguageModel",
    "MlpProjector",
    "Model",
    "UnlimitedOCRProcessor",
    "VisionModel",
]
