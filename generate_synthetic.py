"""Generate the three synthetic catchments used by the executable example."""

from pathlib import Path
import numpy as np
from scipy.signal import lfilter


def generate(path):
    rng = np.random.default_rng(7301)
    sites, days = 3, 395
    t = np.arange(days * 24)
    weather = np.empty((sites, len(t), 3), dtype="f4")
    runoff = np.empty((sites, len(t)), dtype="f4")
    static = rng.standard_normal((sites, 25)).astype("f4")
    for i in range(sites):
        rain = lfilter(
            [0.52],
            [1, -0.48],
            rng.gamma(1.1, 2.3, len(t)) * (rng.random(len(t)) < 0.11),
        )
        temperature = (
            9
            + 8 * np.sin(2 * np.pi * t / (365 * 24) + i)
            + 3 * np.sin(2 * np.pi * t / 24)
            + rng.normal(0, 0.6, len(t))
        )
        evaporation = 0.02 + 0.13 * np.maximum(
            0, np.sin(2 * np.pi * (t % 24 - 6) / 24)
        ) * (1 + np.maximum(temperature, 0) / 30)
        weather[i] = np.stack((rain, evaporation, temperature), axis=1)
        slow = lfilter([0.012], [1, -0.988], rain)
        fast = lfilter([0.18], [1, -0.82], rain)
        runoff[i] = np.maximum(
            0.005, 0.03 + 0.1 * slow + 0.3 * fast + 0.006 * rng.standard_normal(len(t))
        )
    partition = np.zeros((sites, len(t)), dtype="i1")
    partition[:2, 380 * 24 : 390 * 24] = 1
    partition[:2, 390 * 24 : 394 * 24] = 2
    partition[2, 390 * 24 : 394 * 24] = 3
    covered = np.ones((sites, days, 4), dtype=bool)
    covered[2, 390, 0] = False
    covered[1, 389, 2] = False
    np.savez_compressed(
        path,
        weather=weather,
        attributes=static,
        runoff=runoff,
        teacher_available=covered,
        partition=partition,
    )


if __name__ == "__main__":
    generate(Path(__file__).with_name("synthetic.npz"))
