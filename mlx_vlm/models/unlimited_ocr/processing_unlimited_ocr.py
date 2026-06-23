import math
from pathlib import Path

import mlx.core as mx
from PIL import ImageOps
from transformers import LlamaTokenizerFast

from ..base import install_auto_processor_patch
from ..deepseekocr.processing_deepseekocr import (
    DeepseekOCRProcessor,
    dynamic_preprocess,
)


class UnlimitedOCRProcessor(DeepseekOCRProcessor):
    """Processor for Baidu Unlimited-OCR.

    Unlimited-OCR keeps DeepSeek-OCR's image-token packing but raises crop tiling
    to 32 patches and uses a distinct processor/model type on the Hub.
    """

    def __init__(self, *args, sft_format: str = "unlimitedocr", **kwargs):
        super().__init__(*args, sft_format=sft_format, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        processor_kwargs = {}
        model_path = Path(pretrained_model_name_or_path)
        tokenizer_kwargs = {}

        if model_path.is_dir():
            processor_config_path = model_path / "processor_config.json"
            if processor_config_path.exists():
                import json

                with open(processor_config_path, "r", encoding="utf-8") as f:
                    processor_kwargs.update(json.load(f))
            tokenizer_config_path = model_path / "tokenizer_config.json"
            if tokenizer_config_path.exists():
                import json

                with open(tokenizer_config_path, "r", encoding="utf-8") as f:
                    tokenizer_config = json.load(f)
                for key in ("bos_token", "eos_token", "pad_token", "unk_token"):
                    if tokenizer_config.get(key) is not None:
                        tokenizer_kwargs[key] = tokenizer_config[key]

        processor_kwargs.pop("processor_class", None)
        kwargs.pop("trust_remote_code", None)
        tokenizer_file = model_path / "tokenizer.json"
        if model_path.is_dir() and tokenizer_file.exists():
            tokenizer = LlamaTokenizerFast(
                tokenizer_file=str(tokenizer_file),
                **tokenizer_kwargs,
            )
        else:
            tokenizer = LlamaTokenizerFast.from_pretrained(
                pretrained_model_name_or_path,
                **kwargs,
            )
        return cls(tokenizer=tokenizer, **processor_kwargs)

    def __call__(
        self,
        *,
        text: str = None,
        images=None,
        image_mode: str = None,
        inference_mode: bool = True,
        image_size: int = 640,
        base_size: int = 1024,
        cropping: bool = True,
        padding: bool = True,
        return_tensors: str = "mx",
        **kwargs,
    ):
        if image_mode == "base":
            cropping = False
            image_size = kwargs.pop("base_image_size", 1024)
        elif image_mode == "gundam":
            cropping = True
            image_size = kwargs.pop("gundam_image_size", 640)

        return super().__call__(
            text=text,
            images=images,
            inference_mode=inference_mode,
            image_size=image_size,
            base_size=base_size,
            cropping=cropping,
            padding=padding,
            return_tensors=return_tensors,
            **kwargs,
        )

    def tokenize_with_images(
        self,
        conversation: str,
        images,
        base_size: int = 1024,
        image_size: int = 640,
        cropping: bool = True,
    ):
        if images is None:
            images = []

        image_token_count = conversation.count(self.image_token)
        if image_token_count == 1 and len(images) > 1:
            return self._tokenize_multi_images_at_single_token(
                conversation, images, image_size=image_size
            )

        return self._tokenize_single_image_tokens(
            conversation,
            images,
            base_size=base_size,
            image_size=image_size,
            cropping=cropping,
            max_num=32,
        )

    def _tokenize_single_image_tokens(
        self,
        conversation,
        images,
        base_size,
        image_size,
        cropping,
        max_num,
    ):
        patch_size = 16
        downsample_ratio = 4
        valid_img_tokens = 0
        ratio = 1

        if images:
            w, h = images[0].size
            ratio = 1 - ((max(w, h) - min(w, h)) / (max(w, h)))

        assert conversation.count(self.image_token) == len(images), (
            "The number of image tokens in the prompt does not match the number "
            f"of images: {conversation.count(self.image_token)} != {len(images)}"
        )
        text_splits = conversation.split(self.image_token)

        images_list, images_crop_list, images_seq_mask = [], [], []
        tokenized_str = []
        images_spatial_crop = []
        for text_sep, image in zip(text_splits, images):
            tokenized_sep = self.encode(text_sep, bos=False, eos=False)
            tokenized_str += tokenized_sep
            images_seq_mask += [False] * len(tokenized_sep)

            if cropping:
                if image.size[0] <= 640 and image.size[1] <= 640:
                    crop_ratio = [1, 1]
                else:
                    images_crop_raw, crop_ratio = dynamic_preprocess(
                        image, max_num=max_num, image_size=image_size
                    )

                global_view = ImageOps.pad(
                    image,
                    (base_size, base_size),
                    color=tuple(int(x * 255) for x in self.image_transform.mean),
                )

                if base_size == 1024:
                    valid_img_tokens += int(256 * ratio)
                elif base_size == 1280:
                    valid_img_tokens += int(400 * ratio)
                elif base_size == 640:
                    valid_img_tokens += int(100 * ratio)

                images_list.append(
                    self.image_transform(global_view).astype(mx.bfloat16)
                )

                width_crop_num, height_crop_num = crop_ratio
                images_spatial_crop.append([width_crop_num, height_crop_num])

                if width_crop_num > 1 or height_crop_num > 1:
                    for crop in images_crop_raw:
                        images_crop_list.append(
                            self.image_transform(crop).astype(mx.bfloat16)
                        )

                if image_size == 640:
                    valid_img_tokens += len(images_crop_list) * 100

                num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
                num_queries_base = math.ceil(
                    (base_size // patch_size) / downsample_ratio
                )

                tokenized_image = (
                    [self.image_token_id] * num_queries_base + [self.image_token_id]
                ) * num_queries_base
                tokenized_image += [self.image_token_id]
                if width_crop_num > 1 or height_crop_num > 1:
                    tokenized_image += (
                        [self.image_token_id] * (num_queries * width_crop_num)
                        + [self.image_token_id]
                    ) * (num_queries * height_crop_num)
                tokenized_str += tokenized_image
                images_seq_mask += [True] * len(tokenized_image)

            else:
                if image_size <= 640:
                    image = image.resize((image_size, image_size))

                global_view = ImageOps.pad(
                    image,
                    (image_size, image_size),
                    color=tuple(int(x * 255) for x in self.image_transform.mean),
                )
                images_list.append(
                    self.image_transform(global_view).astype(mx.bfloat16)
                )

                if base_size == 1024:
                    valid_img_tokens += int(256 * ratio)
                elif base_size == 1280:
                    valid_img_tokens += int(400 * ratio)
                elif base_size == 640:
                    valid_img_tokens += 100
                elif base_size == 512:
                    valid_img_tokens += 64

                width_crop_num, height_crop_num = 1, 1
                images_spatial_crop.append([width_crop_num, height_crop_num])

                num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
                tokenized_image = (
                    [self.image_token_id] * num_queries + [self.image_token_id]
                ) * num_queries
                tokenized_image += [self.image_token_id]

                tokenized_str += tokenized_image
                images_seq_mask += [True] * len(tokenized_image)

        tokenized_sep = self.encode(text_splits[-1], bos=False, eos=False)
        tokenized_str += tokenized_sep
        images_seq_mask += [False] * len(tokenized_sep)

        return self._finalize_images(
            tokenized_str,
            images_seq_mask,
            images_list,
            images_crop_list,
            images_spatial_crop,
            image_size=image_size,
            base_size=base_size,
            valid_img_tokens=valid_img_tokens,
        )

    def _tokenize_multi_images_at_single_token(self, conversation, images, image_size):
        patch_size = 16
        text_splits = conversation.split(self.image_token)
        tokenized_str = self.encode(text_splits[0], bos=False, eos=False)
        images_seq_mask = [False] * len(tokenized_str)

        images_list = []
        images_spatial_crop = []
        num_queries = math.ceil((image_size // patch_size) / 4)

        for image in images:
            if image_size <= 640:
                image = image.resize((image_size, image_size))
            global_view = ImageOps.pad(
                image,
                (image_size, image_size),
                color=tuple(int(x * 255) for x in self.image_transform.mean),
            )
            images_list.append(self.image_transform(global_view).astype(mx.bfloat16))
            images_spatial_crop.append([1, 1])

            tokenized_image = (
                [self.image_token_id] * num_queries + [self.image_token_id]
            ) * num_queries
            tokenized_image += [self.image_token_id]
            tokenized_str += tokenized_image
            images_seq_mask += [True] * len(tokenized_image)

        tokenized_sep = self.encode(text_splits[1], bos=False, eos=False)
        tokenized_str += tokenized_sep
        images_seq_mask += [False] * len(tokenized_sep)

        return self._finalize_images(
            tokenized_str,
            images_seq_mask,
            images_list,
            [],
            images_spatial_crop,
            image_size=image_size,
            base_size=image_size,
            valid_img_tokens=0,
        )

    def _finalize_images(
        self,
        tokenized_str,
        images_seq_mask,
        images_list,
        images_crop_list,
        images_spatial_crop,
        image_size,
        base_size,
        valid_img_tokens,
    ):
        tokenized_str = [0] + tokenized_str
        images_seq_mask = [False] + images_seq_mask
        images_seq_mask = mx.array(images_seq_mask)

        if len(images_list) == 0:
            images_ori = mx.zeros((1, 3, image_size, image_size))
            images_spatial_crop = mx.zeros((1, 2))
            images_crop = mx.zeros((1, 3, base_size, base_size))
        else:
            images_ori = mx.stack(images_list, axis=0)
            images_spatial_crop = mx.array(images_spatial_crop)
            if images_crop_list:
                images_crop = mx.stack(images_crop_list, axis=0)
            else:
                images_crop = mx.zeros((1, 3, base_size, base_size))

        assert len(tokenized_str) == len(images_seq_mask), (
            "tokenize_with_images func: tokenized_str's length "
            f"{len(tokenized_str)} is not equal to images_seq_mask's length "
            f"{len(images_seq_mask)}"
        )

        return (
            tokenized_str,
            [images_crop, images_ori],
            images_seq_mask,
            images_spatial_crop,
            valid_img_tokens,
        )


install_auto_processor_patch("unlimited-ocr", UnlimitedOCRProcessor)
