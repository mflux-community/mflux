import io
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class Ideogram46Expansion:
    # The caption the image model reads, and for text-to-image the brief it was written from.
    # missing names the parts the caption format requires and the LLM left out; empty for a complete caption.
    caption: str
    brief: str | None
    missing: tuple[str, ...] = ()


class Ideogram46MagicPromptText:
    # The text side of Ideogram's magic prompt, as the adapter was trained (ideogram-oss/ideogram4.6,
    # lora_magic_prompt.py): the user turns that go to the LLM and what is kept of its answers.
    # Text-to-image is two calls, prompt -> brief -> caption. An edit is one call that sees the references.

    TEXT_TO_IMAGE_BRIEF = "text_to_image_brief"
    TEXT_TO_IMAGE_CAPTION = "text_to_image_caption"
    IMAGE_TO_IMAGE = "image_to_image"
    SYSTEM_PROMPT_KEYS = (TEXT_TO_IMAGE_BRIEF, TEXT_TO_IMAGE_CAPTION, IMAGE_TO_IMAGE)

    MAX_ASPECT_QUOTIENT = 6
    # Training shrank larger references to this longest side and re-encoded them as JPEG at this quality.
    REFERENCE_MAX_SIDE = 1024
    REFERENCE_JPEG_QUALITY = 90

    # The key orders the image model was trained on (CaptionVerifier of ideogram-oss/ideogram4.6).
    ELEMENT_KEY_ORDER = ("type", "bbox", "text", "desc", "color_palette")
    INSTRUCTION_KEY_ORDER = (
        "high_level_instruction",
        "content_change_instructions",
        "content_that_stay_the_same",
        "style_change_instructions",
        "style_that_stay_the_same",
    )
    INSTRUCTION_ENTRY_KEY_ORDER = ("type", "desc")

    @staticmethod
    def expand(
        generate: Callable[[str, str, list[Image.Image]], str],
        system_prompts: dict[str, str],
        prompt: str,
        aspect_ratio: str = "1:1",
        reference_images: Sequence[Image.Image] | None = None,
    ) -> Ideogram46Expansion:
        # generate(system_prompt, user_text, images) returns the LLM's answer; the images come before the text.
        text = Ideogram46MagicPromptText
        if reference_images:
            sizes = [image.size for image in reference_images]
            images = [text.shrink_reference(image) for image in reference_images]
            answer = generate(system_prompts[text.IMAGE_TO_IMAGE], text.image_to_image_user_text(prompt, sizes), images)
            caption = text.parse_instruction_caption(answer)
            return Ideogram46Expansion(caption=caption, brief=None, missing=text.missing_parts(caption, edit=True))
        brief = text.parse_brief(
            generate(system_prompts[text.TEXT_TO_IMAGE_BRIEF], text.text_to_image_user_turn(aspect_ratio, prompt), [])
        )
        answer = generate(
            system_prompts[text.TEXT_TO_IMAGE_CAPTION], text.text_to_image_user_turn(aspect_ratio, brief), []
        )
        caption = text.parse_text_to_image_caption(answer)
        return Ideogram46Expansion(caption=caption, brief=brief, missing=text.missing_parts(caption, edit=False))

    @staticmethod
    def load_system_prompts(path: str) -> dict[str, str]:
        with open(path, encoding="utf-8") as file:
            stored = json.load(file)
        missing = [key for key in Ideogram46MagicPromptText.SYSTEM_PROMPT_KEYS if key not in stored]
        if missing:
            raise ValueError(f"{path} is missing the system prompts {missing}")
        return {key: stored[key]["text"] for key in Ideogram46MagicPromptText.SYSTEM_PROMPT_KEYS}

    @staticmethod
    def aspect_ratio(width: int, height: int) -> str:
        divisor = math.gcd(width, height) or 1
        return f"{width // divisor}:{height // divisor}"

    @staticmethod
    def lowest_terms_aspect(width: int, height: int) -> str:
        # A reference's ratio as the edit prompt lists it: lowest terms, clamped to 1:6..6:1.
        if width <= 0 or height <= 0:
            raise ValueError(f"image size must be positive, got {width}x{height}")
        quotient = Ideogram46MagicPromptText.MAX_ASPECT_QUOTIENT
        if width > quotient * height:
            return f"{quotient}:1"
        if height > quotient * width:
            return f"1:{quotient}"
        return Ideogram46MagicPromptText.aspect_ratio(width, height)

    @staticmethod
    def text_to_image_user_turn(aspect_ratio: str, text: str) -> str:
        return f"Aspect ratio: {aspect_ratio}\nPrompt: {text}"

    @staticmethod
    def image_to_image_user_text(prompt: str, reference_sizes: Sequence[tuple[int, int]]) -> str:
        lines = [
            f"  image {index}: {Ideogram46MagicPromptText.lowest_terms_aspect(width, height)}"
            for index, (width, height) in enumerate(reference_sizes, start=1)
        ]
        return "REFERENCE IMAGE ASPECT RATIOS:\n" + "\n".join(lines) + "\n\nUSER PROMPT:\n" + prompt

    @staticmethod
    def shrink_reference(image: Image.Image) -> Image.Image:
        side = Ideogram46MagicPromptText.REFERENCE_MAX_SIDE
        if max(image.size) <= side:
            return image
        image = image.copy()
        image.thumbnail((side, side))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=Ideogram46MagicPromptText.REFERENCE_JPEG_QUALITY)
        buffer.seek(0)
        return Image.open(buffer)

    @staticmethod
    def strip_code_fences(text: str) -> str:
        text = text.strip()
        if not text.startswith("```"):
            return text
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()

    @staticmethod
    def parse_brief(answer: str) -> str:
        # The first call answers {"aspect_ratio": ..., "prompt": "<brief>"}.
        data = Ideogram46MagicPromptText._json_object(answer)
        brief = data.get("prompt") if data is not None else None
        if not isinstance(brief, str) or not brief.strip():
            raise RuntimeError(f"The magic prompt returned no brief: {answer[:500]}")
        return brief

    @staticmethod
    def parse_text_to_image_caption(answer: str) -> str:
        # The caption the image model reads: no aspect ratio, no bboxes, element keys in the trained order.
        data = Ideogram46MagicPromptText._json_object(answer)
        if data is None:
            raise RuntimeError(f"The magic prompt did not return a JSON caption: {answer[:500]}")
        data.pop("aspect_ratio", None)
        composition = data.get("compositional_deconstruction")
        elements = composition.get("elements") if isinstance(composition, dict) else None
        if isinstance(elements, list):
            order = Ideogram46MagicPromptText.ELEMENT_KEY_ORDER
            composition["elements"] = [
                {key: element[key] for key in [*order, *element] if key in element and key != "bbox"}
                if isinstance(element, dict)
                else element
                for element in elements
            ]
        return Ideogram46MagicPromptText._minified(data)

    @staticmethod
    def parse_instruction_caption(answer: str) -> str:
        # An edit answers {"target_canvas": "W:H", "instruction_caption": {...}}. Only the instruction caption is
        # a prompt: the output size is the one the command runs at, so the suggested canvas is dropped.
        data = Ideogram46MagicPromptText._json_object(answer)
        caption = data.get("instruction_caption") if data is not None else None
        if not isinstance(caption, dict):
            raise RuntimeError(f"The magic prompt returned no instruction_caption object: {answer[:500]}")
        ordered: dict[str, Any] = {}
        for key in Ideogram46MagicPromptText.INSTRUCTION_KEY_ORDER:
            if key not in caption:
                continue
            value = caption[key]
            if isinstance(value, list):
                value = [
                    {k: entry[k] for k in Ideogram46MagicPromptText.INSTRUCTION_ENTRY_KEY_ORDER if k in entry}
                    if isinstance(entry, dict)
                    else entry
                    for entry in value
                ]
            ordered[key] = value
        return Ideogram46MagicPromptText._minified({"instruction_caption": ordered})

    @staticmethod
    def missing_parts(caption: str, edit: bool) -> tuple[str, ...]:
        # The parts Ideogram's CaptionVerifier says "must exist". Its pipeline refuses a caption without them;
        # here the caller decides, and the command warns.
        data = json.loads(caption)
        if edit:
            instruction = data.get("instruction_caption")
            if not isinstance(instruction, dict):
                return ("instruction_caption",)
            return tuple(
                f"instruction_caption.{key}"
                for key in Ideogram46MagicPromptText.INSTRUCTION_KEY_ORDER
                if key not in instruction
            )
        composition = data.get("compositional_deconstruction")
        if not isinstance(composition, dict):
            return ("compositional_deconstruction",)
        return tuple(
            f"compositional_deconstruction.{key}" for key in ("background", "elements") if key not in composition
        )

    @staticmethod
    def _json_object(answer: str) -> dict | None:
        try:
            data = json.loads(Ideogram46MagicPromptText.strip_code_fences(answer))
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _minified(data: dict) -> str:
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
