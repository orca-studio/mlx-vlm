# Unlimited-OCR

Unlimited-OCR is Baidu's OCR model for document understanding, text extraction, and
visual grounding. It reuses DeepSeek-OCR's SAM + Qwen2 vision encoder and image-token
packing, but raises crop tiling to 32 patches and ships under a distinct
`unlimited-ocr` processor/model type on the Hub.

This MLX-VLM integration includes:
- custom processor registration for `unlimited-ocr` (`UnlimitedOCRProcessor`)
- DeepSeek-OCR's dynamic-resolution image preprocessing with higher crop tiling
- prompt formatting through `apply_chat_template`

## Model

- Base architecture: DeepSeek-OCR (SAM + Qwen2 encoder, DeepSeek-V2 language model)
- Best for: OCR, document-to-markdown, figure/table parsing, and text grounding

> Replace `<model-path>` below with the Unlimited-OCR weights (a local directory or
> the Hugging Face repo id).

## Install

```sh
pip install -U mlx-vlm
```

## Prompt Formats

Unlimited-OCR uses the same prompt formats as DeepSeek-OCR:

### Document to Markdown
```
<image>
<|grounding|>Convert the document to markdown.
```

### General OCR
```
<image>
<|grounding|>OCR this image.
```

### Free OCR (without layout)
```
<image>
Free OCR.
```

### Text Localization (Grounding)
```
<image>
Locate <|ref|>your text here<|/ref|> in the image.
```

Output format: `<|/ref|><|det|>[[x1, y1, x2, y2]]<|/det|>` (coordinates normalized to 0–1000).

## CLI

### General OCR
```sh
mlx_vlm.generate \
  --model <model-path> \
  --image /path/to/document.png \
  --prompt "<|grounding|>OCR this image." \
  --max-tokens 1000 \
  --temperature 0
```

### Document to Markdown
```sh
mlx_vlm.generate \
  --model <model-path> \
  --image /path/to/document.png \
  --prompt "<|grounding|>Convert the document to markdown." \
  --max-tokens 2000 \
  --temperature 0
```

### Free OCR
```sh
mlx_vlm.generate \
  --model <model-path> \
  --image /path/to/text_image.png \
  --prompt "Free OCR." \
  --max-tokens 500 \
  --temperature 0
```

## Python

```python
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template

model, processor = load("<model-path>")

image = ["/path/to/document.png"]
prompt = "<|grounding|>OCR this image."

formatted_prompt = apply_chat_template(
    processor,
    model.config,
    prompt,
    num_images=len(image),
)

output = generate(model, processor, formatted_prompt, image, max_tokens=1000, temperature=0)
print(output)
```
