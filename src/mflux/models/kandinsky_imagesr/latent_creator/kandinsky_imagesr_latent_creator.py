import mlx.core as mx


class KandinskyImageSRLatentCreator:
    @staticmethod
    def unpack_latents(latents: mx.array, height: int, width: int) -> mx.array:
        if latents.ndim == 5 and latents.shape[2] == 1:
            return latents[:, :, 0, :, :]
        return latents
