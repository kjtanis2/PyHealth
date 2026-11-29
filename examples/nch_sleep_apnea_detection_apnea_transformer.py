"""Sleep apnea detection on NCH (or CHAT): which modalities does the model need?

What it shows: the full pipeline of :class:`~pyhealth.datasets.NCHSleepDataset`
(or :class:`~pyhealth.datasets.CHATDataset`),
:class:`~pyhealth.tasks.SleepApneaDetection` and
:class:`~pyhealth.models.ApneaTransformer`, and two ablations on it:

1. Feature sets (task configuration). The task is built with different
   ``modalities``, from the full polysomnography montage down to the two
   signals of an at-home wearable (SpO2 and ECG) and single signals, and a
   model is trained and tested on each.
2. Missing modality at test time. The model trained on all modalities is
   tested with one modality removed (filled with its training mean, see
   :mod:`pyhealth.tasks.sleep_apnea_ablations`), as when a sensor falls off.

Each setting is trained with several seeds (``--seeds``); the patient split
is the same for every setting of a seed, so settings are compared on the
same test patients. A study without some channel keeps its other channels,
with the missing modality filled with zeros (``fill_missing=True``), so
every setting sees the same studies. Windows are labelled 1 when an apnea
or hypopnea covers at least one second of them; wake windows are left out.

Dataset: NCH Sleep DataBank and CHAT come from NSRR and are restricted
(approved data request). Without access, the script runs on the synthetic
studies of ``examples/sleep_apnea/make_mock_apnea_data.py``, and writes them
first if they are missing. Pass ``--root`` (and ``--cache-dir`` inside
storage covered by the NSRR data use agreement) for real data.

How to run, from the PyHealth repo root::

    python examples/nch_sleep_apnea_detection_apnea_transformer.py
    python examples/nch_sleep_apnea_detection_apnea_transformer.py --dataset all
    python examples/nch_sleep_apnea_detection_apnea_transformer.py \\
        --root /data/nchsdb --cache-dir /data/pyhealth_cache --min-ahi 3 \\
        --epochs 20 --seeds 0 1 2

Results on the synthetic data (``--dataset all``, defaults: 8 epochs, seeds
0-2, 20-minute mock studies; mean +/- standard deviation over seeds; the
script also prints PR AUC)::

    data  ablation         setting                     ROC AUC             F1
    chat  feature set      all                  0.844 +/- 0.095 0.614 +/- 0.216
    chat  feature set      cardiorespiratory    0.930 +/- 0.052 0.636 +/- 0.220
    chat  feature set      wearable             0.970 +/- 0.019 0.830 +/- 0.074
    chat  feature set      spo2                 0.965 +/- 0.036 0.851 +/- 0.052
    chat  feature set      ecg                  0.864 +/- 0.036 0.699 +/- 0.059
    chat  feature set      resp                 0.965 +/- 0.027 0.915 +/- 0.004
    chat  missing at test  all without eog      0.848 +/- 0.095 0.614 +/- 0.216
    chat  missing at test  all without eeg      0.847 +/- 0.095 0.614 +/- 0.216
    chat  missing at test  all without resp     0.804 +/- 0.100 0.454 +/- 0.047
    chat  missing at test  all without spo2     0.799 +/- 0.026 0.491 +/- 0.058
    chat  missing at test  all without co2      0.949 +/- 0.010 0.711 +/- 0.063
    chat  missing at test  all without ecg      0.833 +/- 0.100 0.604 +/- 0.201
    nch   feature set      all                  0.846 +/- 0.095 0.676 +/- 0.159
    nch   feature set      cardiorespiratory    0.865 +/- 0.097 0.681 +/- 0.158
    nch   feature set      wearable             0.938 +/- 0.035 0.818 +/- 0.061
    nch   feature set      spo2                 0.905 +/- 0.023 0.837 +/- 0.014
    nch   feature set      ecg                  0.903 +/- 0.025 0.693 +/- 0.048
    nch   feature set      resp                 0.989 +/- 0.016 0.961 +/- 0.019
    nch   missing at test  all without eog      0.852 +/- 0.094 0.677 +/- 0.158
    nch   missing at test  all without eeg      0.857 +/- 0.096 0.670 +/- 0.148
    nch   missing at test  all without resp     0.848 +/- 0.092 0.653 +/- 0.141
    nch   missing at test  all without spo2     0.614 +/- 0.036 0.463 +/- 0.066
    nch   missing at test  all without co2      0.899 +/- 0.060 0.753 +/- 0.094
    nch   missing at test  all without ecg      0.840 +/- 0.083 0.677 +/- 0.158

Findings, on the synthetic data:

- Fewer signals did better, not worse. Airflow alone (ROC AUC 0.99 on NCH,
  0.97 on CHAT) and the SpO2 + ECG wearable set (0.94, 0.97) beat the full
  montage (0.85, 0.84). In the mock studies every event shows clearly in
  airflow and SpO2, so the other channels add parameters but no
  information, and with about 6 training patients the larger input
  overfits. On real studies, where each signal is noisier, this need not
  hold; the paper's question is exactly how much each modality adds there.
- The full-montage model leans on SpO2: removing it at test time costs the
  most (NCH 0.85 to 0.61, CHAT 0.84 to 0.80). Removing EEG or EOG changes
  nothing, which matches how the mock data was built (no event signal in
  EEG or EOG beyond an arousal). Removing CO2 helps (0.90 and 0.95),
  which suggests the model fitted something in the CO2 channel of the
  training patients that does not carry over to the test patients.
- The spread over seeds is large (up to 0.10 ROC AUC): a test part holds 1
  or 2 of the 8 patients, so these numbers show that the pipeline and the
  ablations run end to end, not how the model would do on real studies. Run
  with ``--root`` on NSRR data for meaningful numbers.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from pyhealth.datasets import (
    CHATDataset,
    NCHSleepDataset,
    get_dataloader,
    split_by_patient,
)
from pyhealth.metrics import binary_metrics_fn
from pyhealth.models import ApneaTransformer
from pyhealth.tasks import SleepApneaDetection
from pyhealth.tasks.sleep_apnea_ablations import DropModalities
from pyhealth.trainer import Trainer

EXAMPLE_DIR = Path(__file__).parent / "sleep_apnea"
MOCK_DIR = EXAMPLE_DIR / "out"
DATASETS = {
    "nch": (NCHSleepDataset, "nchsdb"),
    "chat": (CHATDataset, "chat"),
}
METRICS = ["roc_auc", "pr_auc", "f1"]

# Ablation 1: modality sets the task is built with.
FEATURE_SETS = {
    "all": ["eog", "eeg", "resp", "spo2", "co2", "ecg"],
    "cardiorespiratory": ["resp", "spo2", "co2", "ecg"],
    "wearable": ["spo2", "ecg"],
    "spo2": ["spo2"],
    "ecg": ["ecg"],
    "resp": ["resp"],
}


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", choices=["nch", "chat", "all"], default="nch")
    p.add_argument(
        "--root",
        default=None,
        help="Dataset root; default: the synthetic studies (one dataset only).",
    )
    p.add_argument("--cache-dir", default=None, help="PyHealth cache folder.")
    p.add_argument("--min-ahi", type=float, default=None)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    if args.root and args.dataset == "all":
        p.error("--root points at one dataset; choose --dataset nch or chat.")
    return args


def ensure_mock_data() -> None:
    """Write the synthetic NCH and CHAT studies if they are missing."""
    if (MOCK_DIR / "raw").is_dir():
        return
    print(f"Writing synthetic studies to {MOCK_DIR} ...")
    subprocess.run(
        [
            sys.executable,
            str(EXAMPLE_DIR / "make_mock_apnea_data.py"),
            "--out",
            str(MOCK_DIR),
        ],
        check=True,
    )


def score(model: ApneaTransformer, loader, ablation=None, seed: int = 0) -> dict:
    """Score a model on a loader, optionally corrupting each batch.

    Args:
        model: A trained model.
        loader: Loader of the windows to score.
        ablation: Callable ``(signal, generator) -> signal``, or None.
        seed: Seed of the ablation's random generator.

    Returns:
        ROC AUC, PR AUC and F1 (NaN when the windows hold one class only).
    """
    generator = torch.Generator().manual_seed(seed)
    model.eval()
    y_true, y_prob = [], []
    with torch.no_grad():
        for batch in loader:
            if ablation is not None:
                batch = {**batch, "signal": ablation(batch["signal"], generator)}
            out = model(**batch)
            y_true.append(out["y_true"].cpu().numpy().ravel())
            y_prob.append(out["y_prob"].cpu().numpy().ravel())
    y_true, y_prob = np.concatenate(y_true), np.concatenate(y_prob)
    if len(np.unique(y_true)) < 2:
        return dict.fromkeys(METRICS, float("nan"))
    return binary_metrics_fn(y_true, y_prob, metrics=METRICS)


def train(samples, args: argparse.Namespace, seed: int) -> tuple:
    """Split by patient, train an ApneaTransformer, return it and the test set.

    Args:
        samples: Window samples of one task configuration.
        args: Command-line options.
        seed: Seed of the split and of training.

    Returns:
        ``(model, test_loader)``.
    """
    # 80/0/20: the mock datasets have 8 patients, too few to also hold out
    # a validation part, so the model is trained for a fixed number of epochs.
    train_set, _, test_set = split_by_patient(samples, [0.8, 0.0, 0.2], seed=seed)
    torch.manual_seed(seed)
    model = ApneaTransformer(train_set)  # channels and statistics from train
    trainer = Trainer(model=model, device=args.device, enable_logging=False)
    trainer.train(
        train_dataloader=get_dataloader(
            train_set, batch_size=args.batch_size, shuffle=True
        ),
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
    )
    return model, get_dataloader(test_set, batch_size=args.batch_size)


def run_dataset(name: str, args: argparse.Namespace) -> list[dict]:
    """Run both ablations on one dataset.

    Args:
        name: ``"nch"`` or ``"chat"``.
        args: Command-line options.

    Returns:
        One row per setting and seed.
    """
    dataset_class, folder = DATASETS[name]
    root = args.root or str(MOCK_DIR / "raw" / folder)
    dataset = dataset_class(root=root, cache_dir=args.cache_dir)
    rows = []
    for setting, modalities in FEATURE_SETS.items():
        # fill_missing keeps studies that lack a channel (one mock study has
        # no CO2) in every setting, so all settings split the same patients.
        task = SleepApneaDetection(
            modalities=modalities, min_ahi=args.min_ahi, fill_missing=True
        )
        samples = dataset.set_task(task)
        for seed in args.seeds:
            model, test_loader = train(samples, args, seed)
            rows.append(
                {
                    "dataset": name,
                    "ablation": "feature set",
                    "setting": setting,
                    "seed": seed,
                    **score(model, test_loader),
                }
            )
            if setting != "all":
                continue
            # Ablation 2: the all-modality model with one modality missing.
            fill = model.normalization.mean.reshape(-1)
            for missing in FEATURE_SETS["all"]:
                drop = DropModalities(task, [missing], fill_value=fill)
                rows.append(
                    {
                        "dataset": name,
                        "ablation": "missing at test",
                        "setting": f"all without {missing}",
                        "seed": seed,
                        **score(model, test_loader, drop, seed),
                    }
                )
    return rows


def summarize(rows: list[dict]) -> str:
    """Format mean and standard deviation over seeds as a table.

    Args:
        rows: Rows returned by :func:`run_dataset`.

    Returns:
        The table as text.
    """
    keys = list(
        dict.fromkeys((r["dataset"], r["ablation"], r["setting"]) for r in rows)
    )
    # Feature sets first, then the missing-modality rows, per dataset.
    keys.sort(key=lambda k: (k[0], k[1] != "feature set"))
    lines = [
        f"{'dataset':8s} {'ablation':16s} {'setting':22s} "
        + " ".join(f"{m:>15s}" for m in METRICS)
    ]
    for dataset, ablation, setting in keys:
        group = [
            r
            for r in rows
            if (r["dataset"], r["ablation"], r["setting"])
            == (dataset, ablation, setting)
        ]
        cells = []
        for metric in METRICS:
            values = np.array([r[metric] for r in group], dtype=float)
            values = values[~np.isnan(values)]
            cells.append(
                f"{values.mean():.3f} +/- {values.std():.3f}" if len(values) else "n/a"
            )
        lines.append(
            f"{dataset:8s} {ablation:16s} {setting:22s} "
            + " ".join(f"{c:>15s}" for c in cells)
        )
    return "\n".join(lines)


def main() -> None:
    """Run the ablations and print the results table."""
    args = parse_args()
    if args.root is None:
        ensure_mock_data()
    names = ["nch", "chat"] if args.dataset == "all" else [args.dataset]
    rows = [row for name in names for row in run_dataset(name, args)]
    print()
    print(summarize(rows))


if __name__ == "__main__":  # needed on Windows: PyHealth starts worker processes
    main()
