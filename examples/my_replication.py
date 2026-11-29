"""Full pipeline: sleep study dataset -> apnea windows -> ApneaTransformer.

What it shows, end to end and in the order PyHealth runs it:

1. Data loading: :class:`~pyhealth.datasets.NCHSleepDataset` or
   :class:`~pyhealth.datasets.CHATDataset` indexes the sleep studies, one
   event per study, with its EDF, annotation file, AHI and demographics.
2. Task processing: :class:`~pyhealth.tasks.SleepApneaDetection` cuts each
   study into 30 second windows at 64 Hz, leaves out wake windows, and
   labels a window 1 when an apnea or hypopnea covers at least one second of
   it. ``--modalities`` picks the signals (ECG becomes the R-R interval and
   R-peak amplitude).
3. Model training: :class:`~pyhealth.models.ApneaTransformer` is built from
   the training patients (channel count and normalization statistics come
   from them) and trained with :class:`~pyhealth.trainer.Trainer`.
4. Evaluation: ROC AUC, PR AUC and F1 on held-out patients, first on the
   clean test windows and then with each modality missing (filled with its
   training mean, see :mod:`pyhealth.tasks.sleep_apnea_ablations`).

The split is by patient, so a child's two studies never end up on both
sides. For the ablation studies (feature sets and missing modalities, over
several seeds, with results and findings), see
``nch_sleep_apnea_detection_apnea_transformer.py`` and
``chat_sleep_apnea_detection_apnea_transformer.py``.

Dataset: NCH and CHAT come from NSRR and are restricted (approved data
request). Without ``--root`` the script runs on the synthetic studies of
``examples/sleep_apnea/make_mock_apnea_data.py``, and writes them first if
they are missing. With real data, put ``--cache-dir`` inside storage covered
by the NSRR data use agreement: PyHealth caches every task window there.

How to run, from the PyHealth repo root::

    python examples/my_replication.py
    python examples/my_replication.py --dataset chat --modalities spo2 ecg
    python examples/my_replication.py --dataset nch --root /data/nchsdb \\
        --cache-dir /data/pyhealth_cache --min-ahi 3 --epochs 20

On the synthetic data the test part holds one or two of the 8 patients, so
the numbers only show that the pipeline runs end to end.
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
ALL_MODALITIES = ["eog", "eeg", "resp", "spo2", "co2", "ecg"]
METRICS = ["roc_auc", "pr_auc", "f1"]


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", choices=sorted(DATASETS), default="nch")
    p.add_argument(
        "--root", default=None, help="Dataset root; default: the synthetic studies."
    )
    p.add_argument("--cache-dir", default=None, help="PyHealth cache folder.")
    p.add_argument(
        "--modalities", nargs="+", choices=ALL_MODALITIES, default=ALL_MODALITIES
    )
    p.add_argument("--min-ahi", type=float, default=None)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default=None)
    return p.parse_args()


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


def evaluate(
    model: ApneaTransformer, loader, ablation=None, seed: int = 0
) -> dict[str, float]:
    """Score the trained model on a loader, optionally corrupting each batch.

    Args:
        model: The trained model.
        loader: Loader of the windows to score.
        ablation: Callable ``(signal, generator) -> signal``, such as
            :class:`~pyhealth.tasks.sleep_apnea_ablations.DropModalities`,
            or None for the clean windows.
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


def format_scores(scores: dict[str, float]) -> str:
    """Format metrics on one line.

    Args:
        scores: Metric name to value.

    Returns:
        ``"roc_auc 0.912  pr_auc 0.801  f1 0.700"``.
    """
    return "  ".join(f"{name} {scores[name]:.3f}" for name in METRICS)


def main() -> None:
    """Run the pipeline and print what each step produced."""
    args = parse_args()
    if args.root is None:
        ensure_mock_data()
    dataset_class, folder = DATASETS[args.dataset]

    # 1. Data loading.
    root = args.root or str(MOCK_DIR / "raw" / folder)
    dataset = dataset_class(root=root, cache_dir=args.cache_dir)
    dataset.stats()

    # 2. Task processing. fill_missing keeps a study that lacks one of the
    # chosen channels, with that channel set to zeros.
    task = SleepApneaDetection(
        modalities=args.modalities, min_ahi=args.min_ahi, fill_missing=True
    )
    samples = dataset.set_task(task)
    labels = np.array([int(sample["label"]) for sample in samples])
    print(
        f"\n{len(samples)} windows, {labels.mean():.0%} with apnea or hypopnea; "
        f"signal {tuple(samples[0]['signal'].shape)}: {', '.join(task.channel_names)}"
    )

    # 3. Model training. 80/0/20 by patient: the synthetic datasets have 8
    # patients, too few to also hold out a validation part, so the model is
    # trained for a fixed number of epochs.
    train_set, _, test_set = split_by_patient(samples, [0.8, 0.0, 0.2], seed=args.seed)
    print(f"train: {len(train_set)} windows, test: {len(test_set)} windows")
    torch.manual_seed(args.seed)
    model = ApneaTransformer(train_set)  # channels and statistics from train
    trainer = Trainer(model=model, device=args.device, enable_logging=False)
    trainer.train(
        train_dataloader=get_dataloader(
            train_set, batch_size=args.batch_size, shuffle=True
        ),
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
    )

    # 4. Evaluation, clean and with each modality missing at test time.
    test_loader = get_dataloader(test_set, batch_size=args.batch_size)
    print(f"\n{'test windows':24s} {format_scores(evaluate(model, test_loader))}")
    if len(args.modalities) > 1:
        fill = model.normalization.mean.reshape(-1)
        for missing in args.modalities:
            drop = DropModalities(task, [missing], fill_value=fill)
            scores = evaluate(model, test_loader, drop, args.seed)
            print(f"{'without ' + missing:24s} {format_scores(scores)}")


if __name__ == "__main__":  # needed on Windows: PyHealth starts worker processes
    main()
