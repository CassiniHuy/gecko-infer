
from dataclasses import dataclass

@dataclass
class ExtractConfig:
    victim_input_size: int
    victim_input_mean: tuple
    victim_input_std: tuple
    adv_input_size: int
    adv_input_mean: tuple
    adv_input_std: tuple
    batch_size: int = 128
    epochs: int = 30
    lr: float = 0.001
