from functools import lru_cache

import mlx.core as mx

from mflux.models.common.resolution.config_resolution import ConfigResolution


class ModelConfig:
    precision: mx.Dtype = mx.bfloat16

    def __init__(
        self,
        priority: int,
        aliases: list[str],
        model_name: str,
        base_model: str | None,
        controlnet_model: str | None,
        custom_transformer_model: str | None,
        num_train_steps: int | None,
        max_sequence_length: int | None,
        supports_guidance: bool | None,
        requires_sigma_shift: bool | None,
        transformer_overrides: dict | None = None,
        text_encoder_overrides: dict | None = None,
        sigma_base_shift: float = 0.5,
        sigma_max_shift: float = 1.15,
        sigma_base_seq_len: int = 256,
        sigma_max_seq_len: int = 4096,
        sigma_shift_terminal: float | None = None,
        lora_training_steps: int | None = None,
        lora_training_guidance: float | None = None,
        supports_kv_cache: bool = False,
        mflux_repo_stem: str | None = None,
        mflux_repo_missing: tuple[str, ...] = (),
        max_auto_q: dict[int, int] | None = None,
    ):
        self.aliases = aliases
        self.model_name = model_name
        self.base_model = base_model
        self.controlnet_model = controlnet_model
        self.custom_transformer_model = custom_transformer_model
        self.num_train_steps = num_train_steps
        self.max_sequence_length = max_sequence_length
        self.supports_guidance = supports_guidance
        self.requires_sigma_shift = requires_sigma_shift
        self.priority = priority
        self.transformer_overrides = transformer_overrides or {}
        self.text_encoder_overrides = text_encoder_overrides or {}
        self.sigma_base_shift = sigma_base_shift
        self.sigma_max_shift = sigma_max_shift
        self.sigma_base_seq_len = sigma_base_seq_len
        self.sigma_max_seq_len = sigma_max_seq_len
        self.sigma_shift_terminal = sigma_shift_terminal
        self.lora_training_steps = lora_training_steps
        self.lora_training_guidance = lora_training_guidance
        self.supports_kv_cache = supports_kv_cache
        # mflux-community/<stem>-mflux-q<N>, loaded with -q N (#938); levels the org has no repo for
        self.mflux_repo_stem = mflux_repo_stem
        self.mflux_repo_missing = mflux_repo_missing
        # The highest level the no -q path picks on a Mac with at most this much memory, {GB: level} (d#794)
        self.max_auto_q = max_auto_q

    @staticmethod
    @lru_cache
    def dev() -> "ModelConfig":
        return AVAILABLE_MODELS["dev"]

    @staticmethod
    @lru_cache
    def schnell() -> "ModelConfig":
        return AVAILABLE_MODELS["schnell"]

    @staticmethod
    @lru_cache
    def dev_kontext() -> "ModelConfig":
        return AVAILABLE_MODELS["dev-kontext"]

    @staticmethod
    @lru_cache
    def dev_fill() -> "ModelConfig":
        return AVAILABLE_MODELS["dev-fill"]

    @staticmethod
    @lru_cache
    def dev_redux() -> "ModelConfig":
        return AVAILABLE_MODELS["dev-redux"]

    @staticmethod
    @lru_cache
    def dev_depth() -> "ModelConfig":
        return AVAILABLE_MODELS["dev-depth"]

    @staticmethod
    @lru_cache
    def dev_controlnet_canny() -> "ModelConfig":
        return AVAILABLE_MODELS["dev-controlnet-canny"]

    @staticmethod
    @lru_cache
    def schnell_controlnet_canny() -> "ModelConfig":
        return AVAILABLE_MODELS["schnell-controlnet-canny"]

    @staticmethod
    @lru_cache
    def dev_controlnet_upscaler() -> "ModelConfig":
        return AVAILABLE_MODELS["dev-controlnet-upscaler"]

    @staticmethod
    @lru_cache
    def dev_fill_catvton() -> "ModelConfig":
        return AVAILABLE_MODELS["dev-fill-catvton"]

    @staticmethod
    @lru_cache
    def krea_dev() -> "ModelConfig":
        return AVAILABLE_MODELS["krea-dev"]

    @staticmethod
    @lru_cache
    def flux2_klein_4b() -> "ModelConfig":
        return AVAILABLE_MODELS["flux2-klein-4b"]

    @staticmethod
    @lru_cache
    def flux2_klein_9b() -> "ModelConfig":
        return AVAILABLE_MODELS["flux2-klein-9b"]

    @staticmethod
    @lru_cache
    def flux2_klein_9b_kv() -> "ModelConfig":
        return AVAILABLE_MODELS["flux2-klein-9b-kv"]

    @staticmethod
    @lru_cache
    def flux2_klein_base_4b() -> "ModelConfig":
        return AVAILABLE_MODELS["flux2-klein-base-4b"]

    @staticmethod
    @lru_cache
    def flux2_klein_base_9b() -> "ModelConfig":
        return AVAILABLE_MODELS["flux2-klein-base-9b"]

    @staticmethod
    @lru_cache
    def flux3_image_klein() -> "ModelConfig":
        return AVAILABLE_MODELS["flux3-image-klein"]

    @staticmethod
    @lru_cache
    def flux3_image_klein_base() -> "ModelConfig":
        return AVAILABLE_MODELS["flux3-image-klein-base"]

    @staticmethod
    @lru_cache
    def iris_3b() -> "ModelConfig":
        return AVAILABLE_MODELS["iris-3b"]

    @staticmethod
    @lru_cache
    def iris_3b_base() -> "ModelConfig":
        return AVAILABLE_MODELS["iris-3b-base"]

    @staticmethod
    @lru_cache
    def sensenova_u15() -> "ModelConfig":
        return AVAILABLE_MODELS["sensenova-u1.5"]

    @staticmethod
    @lru_cache
    def dreamlite() -> "ModelConfig":
        return AVAILABLE_MODELS["dreamlite"]

    @staticmethod
    @lru_cache
    def dreamlite_mobile() -> "ModelConfig":
        return AVAILABLE_MODELS["dreamlite-mobile"]

    @staticmethod
    @lru_cache
    def dreamlite2() -> "ModelConfig":
        return AVAILABLE_MODELS["dreamlite2"]

    @staticmethod
    @lru_cache
    def dreamlite2_mobile() -> "ModelConfig":
        return AVAILABLE_MODELS["dreamlite2-mobile"]

    @staticmethod
    @lru_cache
    def krea2() -> "ModelConfig":
        return AVAILABLE_MODELS["krea-2"]

    @staticmethod
    @lru_cache
    def krea2_raw() -> "ModelConfig":
        return AVAILABLE_MODELS["krea-2-raw"]

    @staticmethod
    @lru_cache
    def krea2_controlnet_depth() -> "ModelConfig":
        return AVAILABLE_MODELS["krea-2-controlnet-depth"]

    @staticmethod
    @lru_cache
    def qwen_image() -> "ModelConfig":
        return AVAILABLE_MODELS["qwen-image"]

    @staticmethod
    @lru_cache
    def qwen_image_edit() -> "ModelConfig":
        return AVAILABLE_MODELS["qwen-image-edit"]

    @staticmethod
    @lru_cache
    def qwen_image_edit_2511() -> "ModelConfig":
        return AVAILABLE_MODELS["qwen-image-edit-2511"]

    @staticmethod
    @lru_cache
    def qwen_image_21() -> "ModelConfig":
        return AVAILABLE_MODELS["qwen-image-2.1"]

    @staticmethod
    @lru_cache
    def qwen_image_21_controlnet_union() -> "ModelConfig":
        return AVAILABLE_MODELS["qwen-image-2.1-controlnet-union"]

    @staticmethod
    @lru_cache
    def qwen_image_21_turbo() -> "ModelConfig":
        return AVAILABLE_MODELS["qwen-image-2.1-turbo"]

    @staticmethod
    @lru_cache
    def qwen_image_21_turbo_controlnet_union() -> "ModelConfig":
        return AVAILABLE_MODELS["qwen-image-2.1-turbo-controlnet-union"]

    @staticmethod
    @lru_cache
    def boogu_image_turbo() -> "ModelConfig":
        return AVAILABLE_MODELS["boogu-image-turbo"]

    @staticmethod
    @lru_cache
    def moss_image_sft() -> "ModelConfig":
        return AVAILABLE_MODELS["moss-image-sft"]

    @staticmethod
    @lru_cache
    def moss_image_base() -> "ModelConfig":
        return AVAILABLE_MODELS["moss-image-base"]

    @staticmethod
    @lru_cache
    def anima_turbo() -> "ModelConfig":
        return AVAILABLE_MODELS["anima-turbo"]

    @staticmethod
    @lru_cache
    def anima_aesthetic() -> "ModelConfig":
        return AVAILABLE_MODELS["anima-aesthetic"]

    @staticmethod
    @lru_cache
    def anima_base() -> "ModelConfig":
        return AVAILABLE_MODELS["anima-base"]

    @staticmethod
    @lru_cache
    def fibo() -> "ModelConfig":
        return AVAILABLE_MODELS["fibo"]

    @staticmethod
    @lru_cache
    def fibo_lite() -> "ModelConfig":
        return AVAILABLE_MODELS["fibo-lite"]

    @staticmethod
    @lru_cache
    def fibo_edit() -> "ModelConfig":
        return AVAILABLE_MODELS["fibo-edit"]

    @staticmethod
    @lru_cache
    def fibo_edit_rmbg() -> "ModelConfig":
        return AVAILABLE_MODELS["fibo-edit-rmbg"]

    @staticmethod
    @lru_cache
    def fibo2() -> "ModelConfig":
        return AVAILABLE_MODELS["fibo2"]

    @staticmethod
    @lru_cache
    def fibo2_edit_turbo() -> "ModelConfig":
        return AVAILABLE_MODELS["fibo2-edit-turbo"]

    @staticmethod
    @lru_cache
    def ernie_image_turbo() -> "ModelConfig":
        return AVAILABLE_MODELS["ernie-image-turbo"]

    @staticmethod
    @lru_cache
    def ernie_image() -> "ModelConfig":
        return AVAILABLE_MODELS["ernie-image"]

    @staticmethod
    @lru_cache
    def lens_turbo() -> "ModelConfig":
        return AVAILABLE_MODELS["lens-turbo"]

    @staticmethod
    @lru_cache
    def z_image_turbo() -> "ModelConfig":
        return AVAILABLE_MODELS["z-image-turbo"]

    @staticmethod
    @lru_cache
    def z_image() -> "ModelConfig":
        return AVAILABLE_MODELS["z-image"]

    @staticmethod
    @lru_cache
    def ming_image_design() -> "ModelConfig":
        return AVAILABLE_MODELS["ming-image-design"]

    @staticmethod
    @lru_cache
    def ming_image_0_2_design() -> "ModelConfig":
        return AVAILABLE_MODELS["ming-image-0.2-design"]

    @staticmethod
    @lru_cache
    def z_image_turbo_controlnet_union_2_1() -> "ModelConfig":
        return AVAILABLE_MODELS["z-image-turbo-controlnet-union-2.1"]

    @staticmethod
    @lru_cache
    def seedvr2_3b() -> "ModelConfig":
        return AVAILABLE_MODELS["seedvr2-3b"]

    @staticmethod
    @lru_cache
    def seedvr2_7b() -> "ModelConfig":
        return AVAILABLE_MODELS["seedvr2-7b"]

    @staticmethod
    @lru_cache
    def kandinsky_imagesr_2_0() -> "ModelConfig":
        return AVAILABLE_MODELS["kandinsky-imagesr-2.0"]

    @staticmethod
    @lru_cache
    def kandinsky_imagesr_2_0_flash() -> "ModelConfig":
        return AVAILABLE_MODELS["kandinsky-imagesr-2.0-flash"]

    @staticmethod
    @lru_cache
    def ideogram4_fp8() -> "ModelConfig":
        return AVAILABLE_MODELS["ideogram-4-fp8"]

    @staticmethod
    @lru_cache
    def ideogram4_6_dev() -> "ModelConfig":
        return AVAILABLE_MODELS["ideogram-4.6-dev"]

    def x_embedder_input_dim(self) -> int:
        if "Fill" in self.model_name:
            return 384
        if "Depth" in self.model_name:
            return 128
        else:
            return 64

    def is_canny(self) -> bool:
        return self.controlnet_model is not None and "Canny" in self.controlnet_model

    @staticmethod
    def from_name(
        model_name: str | None,
        # Any root alias is accepted here, not just the three Flux ones this used to name.
        # The resolver validates against every root config and raises InvalidBaseModel
        # with the full list, so the annotation stays wide and the check stays in one place.
        base_model: str | None = None,
    ) -> "ModelConfig":
        return ConfigResolution.resolve(model_name=model_name, base_model=base_model)


AVAILABLE_MODELS = {
    "krea-2": ModelConfig(
        priority=15,
        aliases=["krea-2", "krea2"],
        model_name="krea/Krea-2-Turbo",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=1024,
        supports_guidance=True,
        requires_sigma_shift=True,
        # Per krea/Krea-2-Raw scheduler_config.json: base_shift 0.5, max_shift 1.15,
        # base/max image seq len 256/6400, exponential dynamic shifting.
        sigma_max_shift=1.15,
        sigma_max_seq_len=6400,
        mflux_repo_stem="krea-2-turbo",
    ),
    "krea-2-raw": ModelConfig(
        # Krea 2 Raw: the base checkpoint. Krea recommends it as the base for finetuning /
        # training LoRAs (Turbo is the distilled inference checkpoint). Same architecture as Turbo.
        priority=15,
        aliases=["krea-2-raw", "krea2-raw"],
        model_name="krea/Krea-2-Raw",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=1024,
        supports_guidance=True,
        requires_sigma_shift=True,
        sigma_max_shift=1.15,
        sigma_max_seq_len=6400,
        mflux_repo_stem="krea-2-raw",
    ),
    "krea-2-controlnet-depth": ModelConfig(
        # Krea 2 Turbo with Tanmay Patil's depth ControlNet merged into it at load.
        priority=16,
        aliases=["krea-2-controlnet-depth", "krea-2-controlnet", "krea2-controlnet"],
        model_name="krea/Krea-2-Turbo",
        base_model=None,
        controlnet_model="Patil/Krea-2-depth-controlnet",
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=1024,
        supports_guidance=True,
        requires_sigma_shift=True,
        sigma_max_shift=1.15,
        sigma_max_seq_len=6400,
    ),
    "dev": ModelConfig(
        priority=0,
        aliases=["dev"],
        model_name="black-forest-labs/FLUX.1-dev",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
        mflux_repo_stem="flux-1-dev",
    ),
    "schnell": ModelConfig(
        priority=1,
        aliases=["schnell"],
        model_name="black-forest-labs/FLUX.1-schnell",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=256,
        supports_guidance=False,
        requires_sigma_shift=False,
        mflux_repo_stem="flux-1-schnell",
    ),
    "dev-kontext": ModelConfig(
        priority=2,
        aliases=["dev-kontext"],
        model_name="black-forest-labs/FLUX.1-Kontext-dev",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
        mflux_repo_stem="flux-1-dev-kontext",
    ),
    "dev-fill": ModelConfig(
        priority=3,
        aliases=["dev-fill"],
        model_name="black-forest-labs/FLUX.1-Fill-dev",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
        mflux_repo_stem="flux-1-dev-fill",
    ),
    "dev-redux": ModelConfig(
        priority=4,
        aliases=["dev-redux"],
        model_name="black-forest-labs/FLUX.1-Redux-dev",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
    ),
    "dev-depth": ModelConfig(
        priority=5,
        aliases=["dev-depth"],
        model_name="black-forest-labs/FLUX.1-Depth-dev",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
        mflux_repo_stem="flux-1-dev-depth",
        mflux_repo_missing=("q4", "q5"),
    ),
    "dev-controlnet-canny": ModelConfig(
        priority=6,
        aliases=["dev-controlnet-canny"],
        model_name="black-forest-labs/FLUX.1-dev",
        base_model=None,
        controlnet_model="InstantX/FLUX.1-dev-Controlnet-Canny",
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
    ),
    "schnell-controlnet-canny": ModelConfig(
        priority=7,
        aliases=["schnell-controlnet-canny"],
        model_name="black-forest-labs/FLUX.1-schnell",
        base_model=None,
        controlnet_model="InstantX/FLUX.1-dev-Controlnet-Canny",
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=256,
        supports_guidance=False,
        requires_sigma_shift=False,
    ),
    "dev-controlnet-upscaler": ModelConfig(
        priority=8,
        aliases=["dev-controlnet-upscaler"],
        model_name="black-forest-labs/FLUX.1-dev",
        base_model=None,
        controlnet_model="jasperai/Flux.1-dev-Controlnet-Upscaler",
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=False,
        requires_sigma_shift=False,
    ),
    "dev-fill-catvton": ModelConfig(
        priority=9,
        aliases=["dev-fill-catvton"],
        model_name="black-forest-labs/FLUX.1-Fill-dev",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model="xiaozaa/catvton-flux-beta",
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=False,
    ),
    "krea-dev": ModelConfig(
        priority=10,
        aliases=["krea-dev", "dev-krea"],
        model_name="black-forest-labs/FLUX.1-Krea-dev",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
        mflux_repo_stem="flux-1-krea-dev",
    ),
    "flux2-klein-4b": ModelConfig(
        priority=11,
        aliases=["flux2-klein-4b", "flux2-klein-4B", "flux2-klein", "klein-4b", "klein-4B"],
        model_name="black-forest-labs/FLUX.2-klein-4B",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
        transformer_overrides={
            "num_layers": 5,
            "num_single_layers": 20,
            "num_attention_heads": 24,
            "joint_attention_dim": 7680,
        },
        text_encoder_overrides={
            "hidden_size": 2560,
            "intermediate_size": 9728,
        },
        mflux_repo_stem="flux2-klein-4b",
    ),
    "flux3-image-klein": ModelConfig(
        priority=11,
        aliases=["flux3-image-klein", "flux3-klein", "flux3", "flux-3-image-klein"],
        model_name="black-forest-labs/flux-3-image-klein",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=4096,
        supports_guidance=False,
        requires_sigma_shift=False,
        text_encoder_overrides={
            "hidden_size": 2560,
            "intermediate_size": 9728,
            "num_hidden_layers": 32,
            "rope_theta": 5000000.0,
        },
        mflux_repo_stem="flux-3-image-klein",
    ),
    "flux3-image-klein-base": ModelConfig(
        priority=11,
        aliases=["flux3-image-klein-base", "flux3-klein-base", "flux3-base", "flux-3-image-klein-base"],
        model_name="black-forest-labs/flux-3-image-klein-base",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=4096,
        supports_guidance=True,
        requires_sigma_shift=False,
        transformer_overrides={"flow_map": False},
        text_encoder_overrides={
            "hidden_size": 2560,
            "intermediate_size": 9728,
            "num_hidden_layers": 32,
            "rope_theta": 5000000.0,
        },
        mflux_repo_stem="flux-3-image-klein-base",
    ),
    "iris-3b": ModelConfig(
        priority=35,
        aliases=["iris-3b", "iris-3b-turbo", "iris-turbo", "iris"],
        model_name="speridlabs/iris-3b",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=300,
        supports_guidance=False,
        requires_sigma_shift=False,
        text_encoder_overrides={
            "hidden_size": 2560,
            "intermediate_size": 9728,
            "num_hidden_layers": 36,
            "rope_theta": 5000000.0,
        },
    ),
    "iris-3b-base": ModelConfig(
        priority=36,
        aliases=["iris-3b-base", "iris-base"],
        model_name="speridlabs/iris-3b",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=300,
        supports_guidance=True,
        requires_sigma_shift=False,
        text_encoder_overrides={
            "hidden_size": 2560,
            "intermediate_size": 9728,
            "num_hidden_layers": 36,
            "rope_theta": 5000000.0,
        },
    ),
    "sensenova-u1.5": ModelConfig(
        priority=42,
        aliases=["sensenova-u1.5", "sensenova-u1.5-8b-mot", "sensenova"],
        model_name="sensenova/SenseNova-U1.5-8B-MoT",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=None,
        supports_guidance=True,
        requires_sigma_shift=False,
    ),
    "dreamlite": ModelConfig(
        priority=43,
        aliases=["dreamlite", "dreamlite-base"],
        model_name="carlofkl/DreamLite-base",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=None,
        supports_guidance=True,
        requires_sigma_shift=False,
    ),
    "dreamlite-mobile": ModelConfig(
        priority=44,
        aliases=["dreamlite-mobile"],
        model_name="carlofkl/DreamLite-mobile",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=None,
        supports_guidance=False,
        requires_sigma_shift=False,
    ),
    "dreamlite2": ModelConfig(
        priority=47,
        aliases=["dreamlite2", "dreamlite2-base"],
        model_name="ByteDance/DreamLite2",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=None,
        supports_guidance=True,
        requires_sigma_shift=False,
    ),
    "dreamlite2-mobile": ModelConfig(
        priority=48,
        aliases=["dreamlite2-mobile"],
        model_name="ByteDance/DreamLite2",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=None,
        supports_guidance=False,
        requires_sigma_shift=False,
    ),
    "flux2-klein-9b": ModelConfig(
        priority=12,
        aliases=["flux2-klein-9b", "flux2-klein-9B", "klein-9b", "klein-9B"],
        model_name="black-forest-labs/FLUX.2-klein-9B",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
        transformer_overrides={
            "num_layers": 8,
            "num_single_layers": 24,
            "num_attention_heads": 32,
            "joint_attention_dim": 12288,
        },
        text_encoder_overrides={
            "hidden_size": 4096,
            "intermediate_size": 12288,
        },
        mflux_repo_stem="flux2-klein-9b",
    ),
    "flux2-klein-9b-kv": ModelConfig(
        priority=12,
        aliases=[
            "flux2-klein-9b-kv",
            "flux2-klein-9B-kv",
            "flux2-klein-9b-KV",
            "klein-9b-kv",
            "klein-9B-kv",
        ],
        model_name="black-forest-labs/FLUX.2-klein-9b-kv",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
        transformer_overrides={
            "num_layers": 8,
            "num_single_layers": 24,
            "num_attention_heads": 32,
            "joint_attention_dim": 12288,
        },
        text_encoder_overrides={
            "hidden_size": 4096,
            "intermediate_size": 12288,
        },
        supports_kv_cache=True,
        mflux_repo_stem="flux2-klein-9b-kv",
    ),
    "flux2-klein-base-4b": ModelConfig(
        priority=13,
        aliases=[
            "flux2-klein-base-4b",
            "flux2-klein-base-4B",
            "flux2-base-4b",
            "flux2-base-4B",
            "klein-base-4b",
            "klein-base-4B",
        ],
        model_name="black-forest-labs/FLUX.2-klein-base-4B",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
        transformer_overrides={
            "num_layers": 5,
            "num_single_layers": 20,
            "num_attention_heads": 24,
            "joint_attention_dim": 7680,
        },
        text_encoder_overrides={
            "hidden_size": 2560,
            "intermediate_size": 9728,
        },
        mflux_repo_stem="flux-2-klein-base-4b",
    ),
    "flux2-klein-base-9b": ModelConfig(
        priority=14,
        aliases=[
            "flux2-klein-base-9b",
            "flux2-klein-base-9B",
            "flux2-base-9b",
            "flux2-base-9B",
            "klein-base-9b",
            "klein-base-9B",
        ],
        model_name="black-forest-labs/FLUX.2-klein-base-9B",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
        transformer_overrides={
            "num_layers": 8,
            "num_single_layers": 24,
            "num_attention_heads": 32,
            "joint_attention_dim": 12288,
        },
        text_encoder_overrides={
            "hidden_size": 4096,
            "intermediate_size": 12288,
        },
        mflux_repo_stem="flux-2-klein-base-9b",
    ),
    "qwen-image": ModelConfig(
        priority=15,
        aliases=["qwen-image", "qwen", "qwen-image-2512", "qwen-2512"],
        model_name="Qwen/Qwen-Image-2512",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=None,
        supports_guidance=True,
        requires_sigma_shift=True,
        sigma_max_shift=0.9,
        sigma_max_seq_len=8192,
        sigma_shift_terminal=0.02,
        mflux_repo_stem="qwen-image-2512",
        # 20B transformer and 7B text encoder: q3 on a 16 GB Mac (d#794)
        max_auto_q={16: 3},
    ),
    "qwen-image-edit": ModelConfig(
        priority=16,
        aliases=[
            "qwen-image-edit",
            "qwen-edit",
            "qwen-edit-plus",
            "qwen-edit-2509",
        ],
        model_name="Qwen/Qwen-Image-Edit-2509",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=None,
        supports_guidance=True,
        requires_sigma_shift=True,
        sigma_max_shift=0.9,
        sigma_max_seq_len=8192,
        sigma_shift_terminal=0.02,
        mflux_repo_stem="qwen-image-edit-2509",
        # 20B transformer and 7B text encoder: q3 on a 16 GB Mac (d#794)
        max_auto_q={16: 3},
    ),
    "qwen-image-edit-2511": ModelConfig(
        # Same schedule as 2509. Its transformer config sets zero_cond_t: the reference-image tokens are
        # modulated at timestep 0. Run as a 2509 it blurs the edit and can leave it undone.
        priority=16,
        aliases=["qwen-image-edit-2511", "qwen-edit-2511"],
        model_name="Qwen/Qwen-Image-Edit-2511",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=None,
        supports_guidance=True,
        requires_sigma_shift=True,
        transformer_overrides={"zero_cond_t": True},
        sigma_max_shift=0.9,
        sigma_max_seq_len=8192,
        sigma_shift_terminal=0.02,
        mflux_repo_stem="qwen-image-edit-2511",
        # 20B transformer and 7B text encoder: q3 on a 16 GB Mac (d#794)
        max_auto_q={16: 3},
    ),
    "fibo": ModelConfig(
        priority=17,
        aliases=["fibo"],
        model_name="briaai/FIBO",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=False,
    ),
    "fibo-lite": ModelConfig(
        priority=18,
        aliases=["fibo-lite", "fibo_lite"],
        model_name="briaai/Fibo-lite",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=False,
    ),
    "fibo-edit": ModelConfig(
        priority=19,
        aliases=["fibo-edit", "fiboedit"],
        model_name="briaai/Fibo-Edit",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=False,
    ),
    "fibo-edit-rmbg": ModelConfig(
        priority=24,
        aliases=["fibo-edit-rmbg", "fiboedit-rmbg"],
        model_name="briaai/Fibo-Edit-RMBG",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=False,
    ),
    "fibo2": ModelConfig(
        priority=38,
        aliases=["fibo2", "fibo-2.0-dev", "fibo-2-0-dev"],
        model_name="briaai/Fibo-2.0-dev",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=4096,
        supports_guidance=True,
        requires_sigma_shift=False,
        mflux_repo_stem="fibo-2-0-dev",
    ),
    "fibo2-edit-turbo": ModelConfig(
        priority=39,
        aliases=["fibo2-edit-turbo", "fibo-2-edit-turbo", "fibo-2.0-edit-turbo", "fibo-2-0-edit-turbo"],
        model_name="briaai/Fibo-2.0-edit-turbo",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=4096,
        supports_guidance=False,
        requires_sigma_shift=False,
        mflux_repo_stem="fibo-2-0-edit-turbo",
    ),
    "z-image": ModelConfig(
        priority=20,
        aliases=["z-image", "zimage"],
        model_name="Tongyi-MAI/Z-Image",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=True,
        requires_sigma_shift=True,
        mflux_repo_stem="z-image-base",
    ),
    "ming-image-design": ModelConfig(
        priority=30,
        aliases=["ming-image-design", "ming-image", "ming-design", "ming"],
        model_name="inclusionAI/Ming-Image-0.1-Design",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=1024,
        supports_guidance=True,  # CFG off by default (1.0); >1 uses the zeroed-condition negative
        requires_sigma_shift=False,  # static shift 6, see MingImage.sigmas
    ),
    "ming-image-0.2-design": ModelConfig(
        priority=47,
        aliases=["ming-image-0.2-design", "ming-image-0.2", "ming-image-0-2", "ming-0.2"],
        model_name="inclusionAI/Ming-Image-0.2-Design",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=1024,
        supports_guidance=True,
        requires_sigma_shift=False,
    ),
    "lens-turbo": ModelConfig(
        priority=22,
        aliases=["lens-turbo", "lens"],
        model_name="Comfy-Org/Lens",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=False,  # 4-step distillation, CFG internalized
        requires_sigma_shift=True,
    ),
    "z-image-turbo-controlnet-union-2.1": ModelConfig(
        priority=15,
        aliases=[
            "z-image-turbo-controlnet-union-2.1",
            "z-image-controlnet-union-2.1",
            "z-image-controlnet",
            "z-image-turbo-controlnet",
        ],
        model_name="Tongyi-MAI/Z-Image-Turbo",
        base_model=None,
        controlnet_model="alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1",
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=False,
        requires_sigma_shift=True,
    ),
    "z-image-turbo": ModelConfig(
        priority=21,
        aliases=["z-image-turbo", "zimage-turbo"],
        model_name="Tongyi-MAI/Z-Image-Turbo",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=512,
        supports_guidance=False,  # Turbo model uses guidance_scale=0
        requires_sigma_shift=True,
        mflux_repo_stem="z-image-turbo",
    ),
    "seedvr2-3b": ModelConfig(
        priority=22,
        aliases=["seedvr2-3b", "seedvr2"],
        model_name="numz/SeedVR2_comfyUI",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=None,
        supports_guidance=True,
        requires_sigma_shift=None,
    ),
    "ernie-image": ModelConfig(
        priority=27,
        aliases=["ernie-image"],
        model_name="baidu/ERNIE-Image",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=2048,
        supports_guidance=True,
        requires_sigma_shift=True,
        sigma_base_shift=1.3863,
        sigma_max_shift=1.3863,
        lora_training_steps=50,
        lora_training_guidance=4.0,
        transformer_overrides={"rope_axes_dim": [32, 48, 48]},
        mflux_repo_stem="ernie-image-base",
    ),
    "ernie-image-turbo": ModelConfig(
        priority=26,
        aliases=["ernie-image-turbo"],
        model_name="baidu/ERNIE-Image-Turbo",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=2048,
        supports_guidance=False,  # guidance-distilled: the CLI errors on anything but 1.0
        requires_sigma_shift=True,
        sigma_base_shift=1.3863,
        sigma_max_shift=1.3863,
        lora_training_steps=8,
        lora_training_guidance=1.0,
        transformer_overrides={"rope_axes_dim": [32, 48, 48]},
        mflux_repo_stem="ernie-image-turbo",
    ),
    "qwen-image-2.1-turbo-controlnet-union": ModelConfig(
        # The Turbo checkpoint with the Fun ControlNet-Union branch beside it. alibaba-pai trained the
        # branch with the base model. It runs on the Turbo schedule in 8 steps.
        priority=34,
        aliases=[
            "qwen-image-2.1-turbo-controlnet-union",
            "qwen-image-2.1-turbo-controlnet",
            "qwen-2.1-turbo-controlnet",
        ],
        model_name="Qwen/Qwen-Image-2.1-Turbo",
        base_model=None,
        controlnet_model="alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union",
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=None,
        supports_guidance=False,
        requires_sigma_shift=False,
    ),
    "seedvr2-7b": ModelConfig(
        priority=23,
        aliases=["seedvr2-7b", "seedvr2-7B"],
        model_name="numz/SeedVR2_comfyUI",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=None,
        supports_guidance=True,
        requires_sigma_shift=None,
        transformer_overrides={
            "vid_dim": 3072,
            "heads": 24,
            "num_layers": 36,
            "mm_layers": 36,
            "rope_dim": 64,
            "rope_on_text": False,
            "rope_freqs_for": "pixel",
            "mlp_type": "normal",
            "use_output_ada": False,
            "last_layer_vid_only": False,
        },
    ),
    "ideogram-4-fp8": ModelConfig(
        priority=25,
        aliases=[
            "ideogram-4-fp8",
            "ideogram4-fp8",
            "ideogram4",
            "ideogram-4",
            "ideogram",
        ],
        model_name="ideogram-ai/ideogram-4-fp8",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=2048,
        supports_guidance=True,
        requires_sigma_shift=False,
    ),
    "ideogram-4.6-dev": ModelConfig(
        priority=25,
        aliases=[
            "ideogram-4.6-dev",
            "ideogram4.6-dev",
            "ideogram-4.6",
            "ideogram4.6",
        ],
        model_name="ideogram-ai/Ideogram-4.6-dev",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=2048,
        supports_guidance=False,
        requires_sigma_shift=False,
    ),
    "boogu-image-turbo": ModelConfig(
        priority=28,
        aliases=["boogu-image-turbo", "boogu-turbo", "boogu-image", "boogu"],
        model_name="Boogu/Boogu-Image-0.1-Turbo",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=1024,
        supports_guidance=False,
        requires_sigma_shift=False,
        mflux_repo_stem="boogu-image-turbo",
    ),
    "moss-image-sft": ModelConfig(
        priority=37,
        aliases=["moss-image-sft", "moss-image", "moss"],
        model_name="OpenMOSS-Team/MOSS-Image-SFT",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=4096,
        supports_guidance=True,
        requires_sigma_shift=False,
        mflux_repo_stem="moss-image-sft",
    ),
    "moss-image-base": ModelConfig(
        # The same architecture, text encoder and VAE as SFT. Only the transformer weights differ.
        priority=38,
        aliases=["moss-image-base", "moss-base"],
        model_name="OpenMOSS-Team/MOSS-Image-Base",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=4096,
        supports_guidance=True,
        requires_sigma_shift=False,
    ),
    "qwen-image-2.1": ModelConfig(
        priority=29,
        aliases=["qwen-image-2.1", "qwen-2.1", "qwen-image-21", "qwen-image-2-1"],
        model_name="Qwen/Qwen-Image-2.1",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=None,
        supports_guidance=True,
        requires_sigma_shift=True,
        sigma_max_shift=0.9,
        sigma_max_seq_len=8192,
        sigma_shift_terminal=0.02,
    ),
    "qwen-image-2.1-turbo": ModelConfig(
        # The distilled 8-step checkpoint of the base model, with the same architecture. It
        # samples on the fixed sigma nodes in its model_index.json (see Qwen21TurboScheduler),
        # not on a shifted linspace. It runs without CFG.
        priority=32,
        aliases=[
            "qwen-image-2.1-turbo",
            "qwen-2.1-turbo",
            "qwen-image-21-turbo",
            "qwen-image-turbo-21",
            "qwen-image-2-1-turbo",
        ],
        model_name="Qwen/Qwen-Image-2.1-Turbo",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=None,
        supports_guidance=False,
        requires_sigma_shift=False,
    ),
    "qwen-image-2.1-controlnet-union": ModelConfig(
        # The base model with alibaba-pai's Fun ControlNet-Union branch beside it.
        priority=31,
        aliases=[
            "qwen-image-2.1-controlnet-union",
            "qwen-image-2.1-controlnet",
            "qwen-2.1-controlnet",
            "qwen-image-2-1-controlnet-union",
        ],
        model_name="Qwen/Qwen-Image-2.1",
        base_model=None,
        controlnet_model="alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union",
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=None,
        supports_guidance=True,
        requires_sigma_shift=True,
        sigma_max_shift=0.9,
        sigma_max_seq_len=8192,
        sigma_shift_terminal=0.02,
    ),
    # Anima (circlestone-labs and Comfy Org): one repo of ComfyUI single files, three transformer variants.
    # Turbo is the distilled one the model card recommends to start with, so the bare repo id and "anima" run it.
    "anima-turbo": ModelConfig(
        priority=39,
        aliases=["anima-turbo", "anima"],
        model_name="circlestone-labs/Anima",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=4096,
        supports_guidance=True,
        requires_sigma_shift=False,
        mflux_repo_stem="anima-turbo",
        # AnimaInitializer rejects -q 3 before the lookup; kept so the org listing test checks the level
        mflux_repo_missing=("q3",),
    ),
    "anima-aesthetic": ModelConfig(
        priority=40,
        aliases=["anima-aesthetic"],
        model_name="circlestone-labs/Anima",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=4096,
        supports_guidance=True,
        requires_sigma_shift=False,
        mflux_repo_stem="anima-aesthetic",
        # AnimaInitializer rejects -q 3 before the lookup; kept so the org listing test checks the level
        mflux_repo_missing=("q3",),
    ),
    "anima-base": ModelConfig(
        priority=41,
        aliases=["anima-base"],
        model_name="circlestone-labs/Anima",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=1000,
        max_sequence_length=4096,
        supports_guidance=True,
        requires_sigma_shift=False,
        mflux_repo_stem="anima-base",
        # AnimaInitializer rejects -q 3 before the lookup; kept so the org listing test checks the level
        mflux_repo_missing=("q3",),
    ),
    "kandinsky-imagesr-2.0": ModelConfig(
        priority=45,
        aliases=["kandinsky-imagesr-2.0", "kandinsky-imagesr", "imagesr-2.0", "imagesr"],
        model_name="kandinskylab/Kandinsky-ImageSR-2.0",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=None,
        supports_guidance=False,
        requires_sigma_shift=False,
        mflux_repo_stem="kandinsky-imagesr-2.0",
    ),
    "kandinsky-imagesr-2.0-flash": ModelConfig(
        priority=46,
        aliases=["kandinsky-imagesr-2.0-flash", "kandinsky-imagesr-flash", "imagesr-2.0-flash", "imagesr-flash"],
        model_name="kandinskylab/Kandinsky-ImageSR-2.0-Flash",
        base_model=None,
        controlnet_model=None,
        custom_transformer_model=None,
        num_train_steps=None,
        max_sequence_length=None,
        supports_guidance=False,
        requires_sigma_shift=False,
        transformer_overrides={"num_visual_blocks": 47, "flash": True},
        mflux_repo_stem="kandinsky-imagesr-2.0-flash",
    ),
}
