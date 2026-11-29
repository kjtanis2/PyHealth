"""Sleep apnea detection on CHAT: which modalities does the model need?

What it shows: the full pipeline of :class:`~pyhealth.datasets.CHATDataset`,
:class:`~pyhealth.tasks.SleepApneaDetection` and
:class:`~pyhealth.models.ApneaTransformer`, and two ablations on it:

1. Feature sets (task configuration). The task is built with different
   ``modalities``, from the full polysomnography montage down to the two
   signals of an at-home wearable (SpO2 and ECG) and single signals, and a
   model is trained and tested on each.
2. Missing modality at test time. The model trained on all modalities is
   tested with one modality removed (filled with its training mean, see
   :mod:`pyhealth.tasks.sleep_apnea_ablations`), as when a sensor falls off.

Each setting is trained with several seeds (``--seeds``). For a seed, every
setting splits the same patients 60/20/20 into train, validation and test,
so settings are compared on the same test patients, and a child's baseline
and follow-up studies stay in the same part. The weights of the epoch with
the best validation ROC AUC are kept. A study without some channel keeps its
other channels, with the missing modality filled with zeros
(``fill_missing=True``), so every setting sees the same studies. Windows are
labelled 1 when an apnea or hypopnea covers at least one second of them;
wake windows are left out. The steps are in ``modality_ablation.py`` and
``apnea_common.py`` next to this script;
``nsrr_nch_sleep_apnea_detection_apnea_transformer.py`` runs the same
ablations on the NCH Sleep DataBank.

Dataset: CHAT comes from NSRR and is restricted (approved data request).
Without access, the script runs on synthetic studies of
``make_mock_apnea_data.py`` (20 patients, 10 minute studies), and writes
them to ``examples/sleep_apnea/out_ablation`` first if they are missing.
Pass ``--root`` (the folder holding ``polysomnography/`` and ``datasets/``,
and ``--cache-dir`` inside storage covered by the NSRR data use agreement)
for real data.

How to run, from the PyHealth repo root::

    python examples/sleep_apnea/nsrr_chat_sleep_apnea_detection_apnea_transformer.py
    python examples/sleep_apnea/nsrr_chat_sleep_apnea_detection_apnea_transformer.py \\
        --root /data/chat --cache-dir /data/pyhealth_cache --min-ahi 3 \\
        --epochs 20 --seeds 0 1 2

Results on the synthetic data (defaults: 20 patients, 10 minute studies,
10 epochs, seeds 0-2, 4 test patients per seed; mean +/- standard deviation
over seeds)::

   ablation         setting            roc_auc          pr_auc           f1
   ---------------  -----------------  ---------------  ---------------  ---------------
   feature set      all                0.948 +/- 0.042  0.843 +/- 0.126  0.808 +/- 0.057
   feature set      cardiorespiratory  0.958 +/- 0.050  0.851 +/- 0.177  0.839 +/- 0.109
   feature set      wearable           0.947 +/- 0.026  0.855 +/- 0.080  0.778 +/- 0.025
   feature set      spo2               0.914 +/- 0.022  0.812 +/- 0.056  0.699 +/- 0.098
   feature set      ecg                0.903 +/- 0.069  0.840 +/- 0.079  0.738 +/- 0.036
   feature set      resp               0.965 +/- 0.038  0.957 +/- 0.040  0.775 +/- 0.261
   missing at test  all without eog    0.948 +/- 0.041  0.837 +/- 0.132  0.807 +/- 0.061
   missing at test  all without eeg    0.947 +/- 0.039  0.837 +/- 0.122  0.772 +/- 0.048
   missing at test  all without resp   0.947 +/- 0.037  0.812 +/- 0.139  0.717 +/- 0.055
   missing at test  all without spo2   0.905 +/- 0.033  0.817 +/- 0.085  0.529 +/- 0.142
   missing at test  all without co2    0.914 +/- 0.049  0.797 +/- 0.125  0.698 +/- 0.048
   missing at test  all without ecg    0.942 +/- 0.037  0.848 +/- 0.108  0.791 +/- 0.058

Findings, on the synthetic data:

- The SpO2 + ECG wearable set (ROC AUC 0.95) matched the full montage
  (0.95), and the cardiorespiratory set (0.96) and airflow alone (0.97) did
  as well or slightly better. SpO2 alone (0.91) and ECG alone (0.90) trail,
  so on these studies the two wearable signals together recover what either
  one misses.
- The full-montage model leans on SpO2: removing it at test time lowers
  ROC AUC from 0.95 to 0.91 and F1 from 0.81 to 0.53, the largest drop.
  Removing CO2 costs 0.03; removing EEG, EOG, airflow or ECG barely changes
  ROC AUC, since each event also shows in other channels.
- The spread over seeds reaches 0.26 F1 with 4 test patients, so these
  numbers show that the pipeline and the ablations run end to end, not how
  the model would do on real studies, where Fayyaz et al. (2023) measure how
  much each modality adds. Run with ``--root`` on NSRR data for that.
"""

from modality_ablation import main

if __name__ == "__main__":  # needed on Windows: PyHealth starts worker processes
    main("chat", __doc__.split("\n")[0])
