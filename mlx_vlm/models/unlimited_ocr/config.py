from dataclasses import dataclass

from ..deepseekocr.config import (
    ModelConfig as DeepseekOCRModelConfig,
    ProjectorConfig,
    TextConfig,
    VisionConfig,
)


@dataclass
class ModelConfig(DeepseekOCRModelConfig):
    model_type: str = "unlimited-ocr"

    @classmethod
    def from_dict(cls, params):
        params = dict(params)
        if "language_config" in params:
            params["text_config"] = params.pop("language_config")

        vision_config = dict(params.get("vision_config") or {})
        width_config = vision_config.get("width")
        if isinstance(width_config, dict):
            clip_config = width_config.get("clip-l-14-224") or {}
            vision_config.setdefault("layers", clip_config.get("layers", 24))
            vision_config.setdefault("hidden_size", clip_config.get("width", 1024))
            vision_config.setdefault(
                "num_attention_heads", clip_config.get("heads", 16)
            )
            vision_config.setdefault("patch_size", clip_config.get("patch_size", 14))
            vision_config.pop("width", None)
        vision_config.setdefault("model_type", "vision")
        vision_config.setdefault("intermediate_size", 4096)
        params["vision_config"] = vision_config

        params.setdefault("projector_config", {})
        params["projector_config"] = {
            "projector_type": "linear",
            "input_dim": 2048,
            "n_embed": 1280,
            **dict(params["projector_config"]),
        }
        params.setdefault("image_token_index", 128815)
        return super().from_dict(params)
