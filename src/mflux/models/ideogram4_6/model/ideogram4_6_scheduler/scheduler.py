import math

import numpy as np

from mflux.models.ideogram4.model.ideogram4_scheduler.scheduler import Ideogram4LogitNormalSchedule


class Ideogram46Scheduler:
    # V4_6_TURBO_12, the only sampler preset of Ideogram 4.6: 12 steps, no guidance schedule.
    NUM_STEPS = 12
    MU = 1.25
    STD = 2.25
    ALPHA = 0.25
    KNOWN_PIXELS = 512 * 512

    @staticmethod
    def make_timesteps(num_steps: int, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        if num_steps < 1:
            raise ValueError(f"num_inference_steps must be >= 1, got {num_steps}")
        mean = Ideogram46Scheduler.MU + Ideogram46Scheduler.ALPHA * math.log(
            height * width / Ideogram46Scheduler.KNOWN_PIXELS
        )
        schedule = Ideogram4LogitNormalSchedule(mean=float(mean), std=Ideogram46Scheduler.STD)
        intervals = np.linspace(0.0, 1.0, num_steps + 1, dtype=np.float32)
        return schedule(intervals[1:]), schedule(intervals[:-1])
