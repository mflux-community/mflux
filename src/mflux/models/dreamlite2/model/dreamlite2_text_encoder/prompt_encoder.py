import mlx.core as mx

from mflux.models.common_models.qwen3_5 import Qwen35TextModel

QWEN3_5_0_8B_TEXT_CONFIG = dict(
    vocab_size=248320,
    hidden_size=1024,
    intermediate_size=3584,
    num_hidden_layers=24,
    full_attention_interval=4,
    num_attention_heads=8,
    num_key_value_heads=2,
    head_dim=256,
    partial_rotary_factor=0.25,
    rope_theta=10000000.0,
    linear_num_key_heads=16,
    linear_num_value_heads=16,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    rms_norm_eps=1e-6,
)

QWEN_T2I_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
QWEN_DROP_INDEX = 34

QWEN_EDIT_TEXT_ONLY_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the key features of the input image (color, shape, size, "
    "texture, objects, background), then explain how the user's text "
    "instruction should alter or modify the image. Generate a new image "
    "that meets the user's requirements while maintaining consistency "
    "with the original input where appropriate.<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
QWEN_EDIT_DROP_INDEX = 64
TEXT_MAX_LENGTH = 300


class DreamLite2PromptEncoder:
    @staticmethod
    def _encode_single(
        prompt: str,
        tokenizer,
        text_encoder: Qwen35TextModel,
        template: str,
        drop_index: int,
        allow_empty: bool,
        max_length: int,
        dtype: mx.Dtype,
    ) -> tuple[mx.array, mx.array]:
        rendered = template.format(prompt)
        encoded = tokenizer(
            text=[rendered],
            truncation=True,
            max_length=max_length,
            padding=False,
            add_special_tokens=True,
            return_tensors="np",
        )
        input_ids = mx.array(encoded["input_ids"], dtype=mx.int32)
        hidden = text_encoder(input_ids)[0]
        sliced = hidden[drop_index:]
        if sliced.shape[0] == 0:
            if not allow_empty:
                raise RuntimeError("A prompt became empty after dropping the Qwen prefix")
            embed = mx.zeros((1, hidden.shape[-1]), dtype=dtype)
            mask = mx.zeros((1,), dtype=mx.int32)
            return embed, mask
        return sliced.astype(dtype), mx.ones((sliced.shape[0],), dtype=mx.int32)

    @staticmethod
    def encode_prompts(
        prompts: list[str],
        tokenizer,
        text_encoder: Qwen35TextModel,
        *,
        edit: bool = False,
        max_length: int = TEXT_MAX_LENGTH,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        template = QWEN_EDIT_TEXT_ONLY_TEMPLATE if edit else QWEN_T2I_TEMPLATE
        drop_index = QWEN_EDIT_DROP_INDEX if edit else QWEN_DROP_INDEX
        items = [
            DreamLite2PromptEncoder._encode_single(
                prompt,
                tokenizer,
                text_encoder,
                template=template,
                drop_index=drop_index,
                allow_empty=edit,
                max_length=max_length,
                dtype=dtype,
            )
            for prompt in prompts
        ]
        max_len = max(emb.shape[0] for emb, _ in items)
        hidden_dim = items[0][0].shape[-1]
        embeds = []
        masks = []
        for emb, msk in items:
            pad = max_len - emb.shape[0]
            if pad > 0:
                emb = mx.concatenate([emb, mx.zeros((pad, hidden_dim), dtype=dtype)], axis=0)
                msk = mx.concatenate([msk, mx.zeros((pad,), dtype=mx.int32)], axis=0)
            embeds.append(emb)
            masks.append(msk)
        out_embeds = mx.stack(embeds, axis=0)
        out_masks = mx.stack(masks, axis=0)
        mx.eval(out_embeds, out_masks)
        return out_embeds, out_masks
