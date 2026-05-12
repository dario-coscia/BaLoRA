from dataclasses import dataclass, field, asdict
from typing import Optional

# ======== Model Config ======== #

@dataclass
class MoFTransformerConfig:
    # --- Graph setting ---
    atom_fea_len: int = 64
    nbr_fea_len: int = 64
    max_graph_len: int = 300
    max_nbr_atoms: int = 12

    # --- Grid setting ---
    img_size: int = 30
    patch_size: int = 5
    in_chans: int = 1
    max_grid_len: int = -1

    # --- Transformer setting ---
    hid_dim: int = 768
    num_heads: int = 12
    num_layers: int = 12
    mlp_ratio: int = 4
    drop_rate: float = 0.1
    mpp_ratio: float = 0.15

    # --- Downstream ---
    n_targets: int = 1
    n_classes: int = 0
    task: str = "regression"

    # --- Normalization ---
    mean: Optional[float] = None
    std: Optional[float] = None

    # --- Load path ---
    load_path: str = ""
    test_only: bool = False

    def __getitem__(self, key):
        return asdict(self)[key]

    def get(self, key, default=None):
        return asdict(self).get(key, default)

@dataclass
class QMOFBandgapConfig(MoFTransformerConfig):
    mean: float = 2.0899
    std: float = 1.1295


# ======== Dataset Config ======== #

@dataclass
class DatasetConfig:
    # --- Data ---
    root_dataset: str = ""
    downstream: str = ""

    # --- Loader ---
    num_workers: int = 4
    per_gpu_batchsize: int = 32

    # --- Grid ---
    img_size: int = 30
    draw_false_grid: bool = False

    # --- Graph ---
    nbr_fea_len: int = 64
    task: str = "regression"
    loss_names: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.loss_names:
            self.loss_names = {self.task: 1}

    def __getitem__(self, key):
        return asdict(self)[key]

    def get(self, key, default=None):
        return asdict(self).get(key, default)


@dataclass
class QMOFBandgapDatasetConfig(DatasetConfig):
    downstream: str = "bandgap"
    batch_size: int = 32