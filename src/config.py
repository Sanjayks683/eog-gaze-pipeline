"""
src/config.py
=============
Single source of truth for every tunable parameter.
Nothing downstream should hard-code a magic number that belongs here.

All values are STARTING POINTS verified against the real dataset fs in Phase 0.
Adjust after reading each dataset's Data Description file.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import yaml
import os

@dataclass
class PreprocessingConfig:
    highpass_cutoff_hz: float = 0.2
    lowpass_cutoff_hz: float = 30.0
    filter_order: int = 4
    notch_hz: Optional[float] = 50.0
    notch_quality_factor: float = 30.0
    blink_threshold_std: float = 4.5
    blink_min_duration_ms: float = 40.0
    drift_removal_method: str = "highpass"
    polynomial_detrend_order: int = 2
    median_baseline_sec: float = 30.0
    median_baseline_causal: bool = False
    baseline_window_sec: float = 30.0
    baseline_causal: bool = False
    baseline_clip_mad: float = 3.0
    # Extra per-window context for classical regression (empty = off): window means
    # of other baseline estimates minus the main one, as [method, window_sec] pairs
    # (same causal setting as the main baseline), and of the main signal lagged by
    # context_lags_sec seconds.
    context_baselines: List[list] = field(default_factory=list)
    context_lags_sec: List[float] = field(default_factory=list)
    # Rolling-quantile range features over these windows (empty = off), one set per
    # [low, high] quantile pair; see src/features/context.py.
    context_range_windows_sec: List[float] = field(default_factory=list)
    context_range_quantiles: List[list] = field(default_factory=lambda: [[0.10, 0.90], [0.05, 0.95]])
    # Head-pose context features (window mean of yaw / pitch / roll and its difference from
    # their rolling mean over baseline_window_sec); needs head pose, i.e. Dataset 3.
    context_head_pose: bool = False
    # Per-subject z-score: True subtracts the mean of each recording's rest segment (in
    # practice its first 10%, since no recording marks a first saccade); False keeps the
    # drift baseline's zero and divides by the scale only (docs/recentring_plan.md).
    zscore_recentre: bool = True
    # Causal versions of the three preprocessing steps that otherwise look ahead
    # (docs/causal_plan.md); all off by default, the pipeline of every earlier result.
    # lowpass_causal: the 30 Hz Butterworth runs once forward (started in steady state at the
    # first sample) instead of forward and backward.
    lowpass_causal: bool = False
    # zscore_causal: each sample is divided by the standard deviation of its recording from the
    # start up to that sample, frozen once zscore_causal_sec have elapsed, instead of by the
    # first 10%'s (and re-centred, with zscore_recentre, by the matching running mean).
    zscore_causal: bool = False
    zscore_causal_sec: float = 100.0
    # notch_causal: the 50 Hz notch is decided from the recording's first notch_decision_sec
    # only and, when applied, runs once forward from then on, instead of being decided from the
    # whole recording's spectrum and applied forward and backward.
    notch_causal: bool = False
    notch_decision_sec: float = 30.0
    use_augmentation: bool = True

@dataclass
class SegmentationConfig:
    window_ms: float = 300.0
    stride_ms: float = 150.0
    classes: List[str] = field(default_factory=lambda: [
        "rest",
        "saccade_onset",
        "saccade_return_or_second",
        "blink"
    ])
    majority_overlap_threshold: float = 0.5
    # A window is a "fixation" window when it lies inside one ControlSignal 1/2
    # interval and starts this long after the interval (the cue) began. Saccades on
    # Dataset 2 peak ~200 ms and settle by ~400 ms after the cue.
    fixation_settle_ms: float = 400.0

@dataclass
class CVConfig:
    strategy: str = "group_kfold"
    k: int = 5
    random_seed: int = 42
    use_grid_search: bool = False
    grid_search_max_samples: int = 20000
    svm_max_train_samples: int = 50000
    # Classical models run by train_classical (the trivial baselines always run).
    # Kernel SVC/SVR get slow on wide feature sets such as Dataset 4's 18 channels.
    classical_classifiers: List[str] = field(default_factory=lambda: ["svc", "rf"])
    classical_regressors: List[str] = field(default_factory=lambda: ["svr", "xgb"])
    # XGBoost device: "cpu" (every Dataset 2 result) or "cuda". GPU training is much
    # faster but its results differ slightly from CPU ones.
    xgb_device: str = "cpu"
    # Which training windows classical regressors are fit on: "all", "fixation"
    # (fixation windows only) or "weighted" (all windows, non-fixation ones weighted
    # by regression_nonfixation_weight). Test windows are never filtered.
    regression_train_windows: str = "all"
    regression_nonfixation_weight: float = 0.2

@dataclass
class ModelConfig:
    model_type: str = "conv_bilstm"
    loss_type: str = "uncertainty"
    in_channels: int = 2
    # conv_bilstm only: feed the classical context / range features (the processed
    # "context" arrays, standardised per fold) to the regression head; context_dim is
    # set from the data at training time.
    context_features: bool = False
    context_dim: int = 0
    conv_channels: List[int] = field(default_factory=lambda: [32, 64, 128])
    kernel_sizes: List[int] = field(default_factory=lambda: [7, 5, 3])
    dropout: float = 0.3
    num_classes: int = 4
    regression_outputs: int = 2

    lambda_regression_loss: float = 1.0
    lambda_corr: float = 0.5
    lambda_var: float = 0.2
    huber_delta: float = 2.0
    calibration_prompt_sec: float = 30.0
    class_weights: Optional[List[float]] = None
    auto_class_weights: bool = True

    optimizer: str = "adam"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lr_scheduler_patience: int = 5
    lr_scheduler_factor: float = 0.5

    batch_size: int = 64
    max_epochs: int = 100
    early_stopping_patience: int = 10
    grad_clip_norm: float = 5.0

    label_smoothing: float = 0.1
    mixup_alpha: float = 0.2

    lstm_hidden_size: int = 128
    lstm_num_layers: int = 2
    conv_bilstm_backbone_layers: int = 2

@dataclass
class AugmentationConfig:
    scale_range: Tuple[float, float] = (0.9, 1.1)
    noise_std: float = 0.02
    channel_dropout_prob: float = 0.1
    shift_max_samples: int = 2

@dataclass
class DataConfig:
    fs_hz_by_dataset: Dict[str, float] = field(default_factory=lambda: {
        "dataset1": 256.0, "dataset2": 256.0, "dataset3": 256.0, "dataset4": 256.0,
    })
    fs_fallback_hz: float = 256.0
    datasets_to_load: List[str] = field(default_factory=lambda: [
        "dataset1", "dataset2", "dataset3", "dataset4",
    ])
    window_channel_mode: str = "bipolar"

class PathConfig:
    """
    Filesystem layout. `folds_file` is a property derived from `data_processed`
    so that overriding data_processed (CLI/YAML/tests) always redirects the
    folds file with it.
    """

    def __init__(self):
        self.project_root: str = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..")
        )
        self.data_raw: str = os.path.join(self.project_root, "data", "raw")
        self.data_processed: str = os.path.join(self.project_root, "data", "processed")
        self.reports_figures: str = os.path.join(self.project_root, "reports", "figures")
        self.results: str = os.path.join(self.project_root, "reports")

        self.dataset1_dir: str = os.path.join(self.data_raw, "Dataset_ZeroCentred")
        self.dataset2_dir: str = os.path.join(self.data_raw, "Dataset_Stationary")
        self.dataset3_dir: str = os.path.join(self.data_raw, "Dataset_NonStationary")
        self.dataset4_dir: str = os.path.join(self.data_raw, "Dataset_Isotropic")

    @property
    def folds_file(self) -> str:
        return os.path.join(self.data_processed, "cv_folds.pkl")

@dataclass
class KnownStartConfig:
    """Separate known-start evaluation (src/evaluation/known_start.py)."""
    lowpass_hz: float = 20.0
    speed_onset_sd: float = 8.0       # event must reach this speed (robust velocity SDs)
    speed_offset_sd: float = 4.0      # event extends while speed stays above this
    merge_ms: float = 150.0           # merge events closer than this (blink strokes, corrective saccades)
    min_event_ms: float = 8.0
    # Median level window before / after an event. Each event's displacement error accumulates
    # over a 32 s segment, so a longer window helps there, while short segments and Dataset 3's
    # head-rotation term prefer a shorter one. It is therefore fitted per subject on the fit
    # part, like the fusion time constant; level_window_ms is the fallback when the candidate
    # list is empty.
    level_window_ms: float = 100.0
    level_window_candidates_ms: List[float] = field(default_factory=lambda: [100.0, 160.0, 240.0, 320.0])
    after_gap_ms: float = 50.0        # skip this long after an event before measuring its end level
    # Blink = vertical excursion > blink_excursion_ratio x net vertical displacement AND the
    # returned part > blink_return_scale x median |vertical displacement| of events shorter
    # than saccade_max_ms. On Dataset 2 this flags 90% of blink-interval events and 1% of
    # cue-driven saccades (blinks last ~190-400 ms, saccades ~50-110 ms).
    blink_excursion_ratio: float = 3.0
    blink_return_scale: float = 1.5
    saccade_max_ms: float = 150.0
    blink_pair_ms: float = 500.0      # two events this close whose vertical displacements cancel = blink
    blink_pair_residual: float = 0.3
    # Ground-truth labels (paper App. E.1), from sample-to-sample EOG differences
    gt_fixation_sd: float = 5.0       # |difference| above this many robust SDs on either channel = moving
    gt_merge_ms: float = 20.0         # fixation gaps shorter than this inside a movement count as movement
    gt_min_saccade_ms: float = 10.0   # shorter movement runs are ignored when judging subject mistakes
    gt_blink_ratio: float = 0.5       # blink spike threshold = this x median largest |V difference| per blink interval
    gt_blink_second_ratio: float = 0.5  # the opposite closing spike must exceed this x the threshold
    gt_blink_max_ms: float = 500.0
    # Windows and subject mistakes (paper Sec. 4.5.3)
    response_min_ms: float = 80.0     # response saccade must start this long after the cue ...
    response_max_ms: float = 600.0    # ... and no later than this
    premature_ms: float = 150.0       # a saccade starting this close to the window end is premature
    blink_margin_ms: float = 150.0    # saccade-labelled strokes this close to a labelled blink belong to it
    min_scored_ms: float = 50.0       # windows need at least this many fixation samples to be scored
    # Outlier segments: H or V error beyond Q3 + outlier_iqr_factor x IQR (Tukey's far-out
    # fence), per subject and segment kind. The paper only says "substantially high" error.
    outlier_iqr_factor: float = 3.0
    # "Detected saccades + head rotation" estimator (recordings with head pose): the gaze
    # moves by -vor_gain x the head's yaw (H) / pitch (V) change between detected movements
    # (1 = the eyes fully counter-rotate). On Dataset 3, within-cue target changes regress on
    # head yaw and pitch with slopes of -1.0 to -1.1.
    vor_gain: float = 1.0
    n_subsets: int = 3
    short_saccade_windows: int = 66   # per subset, as in the paper
    short_blink_windows: int = 33
    long_segments: int = 8            # per subset, each of long_trials consecutive 4 s trials
    long_trials: int = 8

@dataclass
class DeviceConfig:
    auto_detect_cuda: bool = True

@dataclass
class Config:
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    data: DataConfig = field(default_factory=DataConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    known_start: KnownStartConfig = field(default_factory=KnownStartConfig)


CFG = Config()

_CONFIG_SECTIONS = (
    "preprocessing", "segmentation", "cv", "model",
    "augmentation", "data", "paths", "device", "known_start",
)


def get_device():
    """Return the torch.device to use for training."""
    import torch
    if CFG.device.auto_detect_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# Preprocessing settings added after feature caches and checkpoints were first fingerprinted.
LATER_PREPROCESSING_SETTINGS = ("zscore_recentre", "lowpass_causal", "zscore_causal", "zscore_causal_sec",
                                "notch_causal", "notch_decision_sec")


def preprocessing_fingerprint_settings() -> dict:
    """
    CFG.preprocessing as feature-cache and checkpoint fingerprints see it. Each of
    LATER_PREPROCESSING_SETTINGS is left out at its default, so everything written before it
    existed stays valid; set to anything else, it is part of the fingerprint.
    """
    import dataclasses
    defaults = {f.name: f.default for f in dataclasses.fields(PreprocessingConfig)}
    settings = dataclasses.asdict(CFG.preprocessing)
    for name in LATER_PREPROCESSING_SETTINGS:
        if name in settings and settings[name] == defaults[name]:
            settings.pop(name)
    return settings


def window_samples(fs: float) -> int:
    """Convert window_ms to integer sample count given sampling rate fs."""
    return int(round(CFG.segmentation.window_ms * fs / 1000.0))


def stride_samples(fs: float) -> int:
    """Convert stride_ms to integer sample count given sampling rate fs."""
    return int(round(CFG.segmentation.stride_ms * fs / 1000.0))


def overlapping_windows(fs: float = None) -> int:
    """
    How many consecutive windows share raw samples with a given one. When a recording is cut
    into contiguous parts, that many windows at the cut overlap the other part and have to be
    dropped for the parts to be temporally disjoint.

    Pass `fs` to count in samples, which is what actually matters: at 256 Hz the configured
    300 ms / 150 ms become 77 and 38 samples, so a window reaches two strides ahead, not one.
    """
    import math
    if fs is None:
        window, stride = CFG.segmentation.window_ms, CFG.segmentation.stride_ms
    else:
        window, stride = window_samples(fs), stride_samples(fs)
    return max(0, int(math.ceil(window / stride)) - 1)


def blink_min_samples(fs: float) -> int:
    """Convert blink_min_duration_ms to integer sample count given fs."""
    return int(round(CFG.preprocessing.blink_min_duration_ms * fs / 1000.0))


def load_config_from_yaml(yaml_path: str) -> Config:
    """
    Override the GLOBAL CFG defaults from a YAML file (in place) and return it.
    Only keys present in the YAML override; all others remain at their current
    value. Every downstream module reads the global CFG, so mutating it here is
    what actually applies the overrides.
    """
    with open(yaml_path, "r") as f:
        overrides = yaml.safe_load(f) or {}

    if not isinstance(overrides, dict):
        raise ValueError(f"Config file {yaml_path!r} must contain a YAML mapping.")

    for section, values in overrides.items():
        if section not in _CONFIG_SECTIONS:
            raise ValueError(
                f"Unknown config section {section!r} in {yaml_path}. "
                f"Valid sections: {', '.join(_CONFIG_SECTIONS)}."
            )
        if not isinstance(values, dict):
            raise ValueError(f"Section {section!r} in {yaml_path} must be a mapping.")
        sub_cfg = getattr(CFG, section)
        for k, v in values.items():
            if not hasattr(sub_cfg, k):
                raise ValueError(
                    f"Unknown config key {section}.{k} in {yaml_path}. "
                    "Check src/config.py for valid field names."
                )
            if section == "paths" and isinstance(v, str) and not os.path.isabs(v):
                v = os.path.normpath(os.path.join(CFG.paths.project_root, v))
            setattr(sub_cfg, k, v)
    return CFG
