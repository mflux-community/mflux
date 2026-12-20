import mlx.core as mx
from mlx import nn

from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.out_layer import Kandinsky5OutLayer
from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.rope import Kandinsky5RoPE3D
from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.transformer_block import (
    KandinskyImageSRBakedBlock,
)
from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.visual_embeddings import (
    Kandinsky5VisualEmbeddings,
)

BAKED_TIMESTEPS: tuple[float, ...] = (
    0.005,
    0.01,
    0.015,
    0.02,
    0.025,
    0.035,
    0.05,
    0.07,
    0.086,
    0.1,
    0.118,
    0.134,
    0.15,
    0.17,
    0.18,
    0.1885,
    0.207,
    0.21,
    0.2255,
    0.244,
    0.27,
    0.278,
    0.3,
    0.312,
    0.346,
    0.38,
)

FLASH_LAYOUT: tuple[tuple[int, int], ...] = (
    (12, 1280),
    (12, 1280),
    (10, 1280),
    (12, 1280),
    (10, 2560),
    (16, 2560),
    (16, 3840),
    (20, 5120),
    (20, 5120),
    (18, 5120),
    (20, 5120),
    (20, 5120),
    (18, 6400),
    (20, 5120),
    (20, 6400),
    (20, 7680),
    (20, 8960),
    (20, 7680),
    (20, 7680),
    (20, 7680),
    (20, 7680),
    (20, 8960),
    (20, 8960),
    (20, 8960),
    (20, 8960),
    (18, 7680),
    (20, 7680),
    (20, 7680),
    (12, 8960),
    (18, 7680),
    (18, 7680),
    (20, 7680),
    (12, 6400),
    (10, 3840),
    (8, 2560),
    (4, 1280),
    (6, 1280),
    (4, 1280),
    (6, 1280),
    (8, 1280),
    (4, 1280),
    (2, 1280),
    (2, 1280),
    (4, 1280),
    (2, 1280),
    (4, 1280),
    (4, 1280),
)


class KandinskyImageSRTransformer(nn.Module):
    _FLASH_BRIDGE_BLOCK = 35

    def __init__(
        self,
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        time_dim: int = 512,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        model_dim: int = 2560,
        ff_dim: int = 10240,
        num_visual_blocks: int = 50,
        axes_dims: tuple[int, int, int] = (32, 48, 48),
        baked_timesteps: tuple[float, ...] = BAKED_TIMESTEPS,
        baked_latent_size: int = 128,
        flash: bool = False,
        flash_layout: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
        bridge_block_index: int | None = None,
    ):
        super().__init__()
        if not baked_timesteps:
            raise ValueError("baked_timesteps must not be empty")

        if flash and flash_layout is None:
            flash_layout = FLASH_LAYOUT

        head_dim = sum(axes_dims)
        self.in_visual_dim = in_visual_dim
        self.out_visual_dim = out_visual_dim
        self.model_dim = model_dim
        self.patch_size = patch_size
        self.baked_timesteps = tuple(float(v) for v in baked_timesteps)
        self.baked_latent_size = int(baked_latent_size)
        self.is_flash = flash_layout is not None
        self.bridge_block_index = self._FLASH_BRIDGE_BLOCK if bridge_block_index is None else bridge_block_index

        if flash_layout is not None:
            if len(flash_layout) != num_visual_blocks:
                raise ValueError(
                    f"flash_layout length ({len(flash_layout)}) must match num_visual_blocks ({num_visual_blocks})"
                )

        self.visual_embeddings = Kandinsky5VisualEmbeddings(in_visual_dim, model_dim, patch_size)
        self.visual_rope_embeddings = Kandinsky5RoPE3D(axes_dims)

        if flash_layout is not None:
            self.bridge = nn.Linear(model_dim, model_dim, bias=False)
            self.bridge_bias = mx.zeros((model_dim,), dtype=mx.float32)
            self.visual_transformer_blocks = [
                KandinskyImageSRBakedBlock(
                    model_dim=model_dim,
                    ff_dim=block_ff_dim,
                    head_dim=head_dim,
                    num_timesteps=len(self.baked_timesteps),
                    num_heads=block_heads,
                    fused_qkv=True,
                )
                for block_heads, block_ff_dim in flash_layout
            ]
        else:
            self.visual_transformer_blocks = [
                KandinskyImageSRBakedBlock(
                    model_dim=model_dim,
                    ff_dim=ff_dim,
                    head_dim=head_dim,
                    num_timesteps=len(self.baked_timesteps),
                )
                for _ in range(num_visual_blocks)
            ]

        self.out_layer = Kandinsky5OutLayer(model_dim, time_dim, out_visual_dim, patch_size)
        self.time_embed_table = mx.zeros((len(self.baked_timesteps), time_dim), dtype=mx.float32)

    def resolve_timestep_index(self, timestep: float) -> int:
        best_index = 0
        best_distance = float("inf")
        for index, candidate in enumerate(self.baked_timesteps):
            distance = abs(timestep - candidate)
            if distance < best_distance:
                best_distance = distance
                best_index = index
        if best_distance > 1e-6:
            raise ValueError(
                f"one_step_t={timestep} is not present in this baked model; available values: {list(self.baked_timesteps)}"
            )
        return best_index

    def __call__(
        self,
        hidden_states: mx.array,
        timestep: float,
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> mx.array:
        if not self.is_flash and hidden_states.shape[2:4] != (self.baked_latent_size, self.baked_latent_size):
            raise ValueError(
                f"baked transformer expects {self.baked_latent_size}x{self.baked_latent_size} latents, "
                f"got {tuple(hidden_states.shape[2:4])}"
            )

        timestep_index = self.resolve_timestep_index(timestep)
        time_embed = self.time_embed_table[timestep_index : timestep_index + 1]

        visual_embed = self.visual_embeddings(hidden_states.astype(mx.bfloat16))
        batch_size, duration, grid_h, grid_w, _ = visual_embed.shape
        rotary_emb = self.visual_rope_embeddings(
            height=grid_h,
            width=grid_w,
            duration=duration,
            scale_factor=scale_factor,
        )

        x = visual_embed.reshape(batch_size, duration * grid_h * grid_w, self.model_dim)
        if self.is_flash:
            x = x.astype(mx.float32)

        for i, block in enumerate(self.visual_transformer_blocks):
            if self.is_flash and i == self.bridge_block_index:
                x = x + self.bridge(x.astype(mx.bfloat16)).astype(mx.float32) + self.bridge_bias
            x = block(
                x,
                rotary_emb=rotary_emb,
                timestep_index=timestep_index,
                spatial_shape=(grid_h, grid_w),
                flash=self.is_flash,
            )

        x = x.reshape(batch_size, duration, grid_h, grid_w, self.model_dim)
        return self.out_layer(x, time_embed)
