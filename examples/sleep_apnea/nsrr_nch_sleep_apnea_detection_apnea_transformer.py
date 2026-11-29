"""Sleep apnea detection on NCH: which modalities does the model need?

What it shows: the full pipeline of :class:`~pyhealth.datasets.NCHSleepDataset`,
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
so settings are compared on the same test patients, and the weights of the
epoch with the best validation ROC AUC are kept. A study without some
channel keeps its other channels, with the missing modality filled with
zeros (``fill_missing=True``), so every setting sees the same studies.
Windows are labelled 1 when an apnea or hypopnea covers at least one second
of them; wake windows are left out. The steps are in ``modality_ablation.py``
and ``apnea_common.py`` next to this script;
``nsrr_chat_sleep_apnea_detection_apnea_transformer.py`` runs the same
ablations on CHAT.

Dataset: the NCH Sleep DataBank comes from NSRR and is restricted (approved
data request). Without access, the script runs on synthetic studies of
``make_mock_apnea_data.py`` (20 patients, 10 minute studies), and writes
them to ``examples/sleep_apnea/out_ablation`` first if they are missing.
Pass ``--root`` (and ``--cache-dir`` inside storage covered by the NSRR data
use agreement) for real data.

How to run, from the PyHealth repo root::

    python examples/sleep_apnea/nsrr_nch_sleep_apnea_detection_apnea_transformer.py
    python examples/sleep_apnea/nsrr_nch_sleep_apnea_detection_apnea_transformer.py \\
        --root /data/nchsdb --cache-dir /data/pyhealth_cache --min-ahi 3 \\
        --epochs 20 --seeds 0 1 2

Results on the synthetic data (defaults: 20 patients, 10 minute studies,
10 epochs, seeds 0-2, 4 test patients per seed; mean +/- standard deviation
over seeds)::

   ablation         setting            roc_auc          pr_auc           f1
   ---------------  -----------------  ---------------  ---------------  ---------------
   feature set      all                0.899 +/- 0.035  0.901 +/- 0.033  0.828 +/- 0.036
   feature set      cardiorespiratory  0.865 +/- 0.102  0.857 +/- 0.093  0.745 +/- 0.117
   feature set      wearable           0.828 +/- 0.057  0.834 +/- 0.026  0.767 +/- 0.016
   feature set      spo2               0.804 +/- 0.039  0.807 +/- 0.004  0.785 +/- 0.060
   feature set      ecg                0.862 +/- 0.024  0.817 +/- 0.032  0.735 +/- 0.071
   feature set      resp               0.955 +/- 0.020  0.939 +/- 0.016  0.826 +/- 0.095
   missing at test  all without eog    0.905 +/- 0.026  0.909 +/- 0.028  0.828 +/- 0.036
   missing at test  all without eeg    0.902 +/- 0.035  0.911 +/- 0.030  0.860 +/- 0.051
   missing at test  all without resp   0.891 +/- 0.050  0.883 +/- 0.036  0.813 +/- 0.018
   missing at test  all without spo2   0.874 +/- 0.038  0.851 +/- 0.054  0.739 +/- 0.121
   missing at test  all without co2    0.845 +/- 0.087  0.844 +/- 0.071  0.739 +/- 0.131
   missing at test  all without ecg    0.886 +/- 0.012  0.859 +/- 0.020  0.801 +/- 0.009

Findings, on the synthetic data:

- Airflow alone did best (ROC AUC 0.96), ahead of the full montage (0.90).
  In the mock studies every event shows most clearly in airflow, and the
  other channels add parameters for the 12 training patients to fit. The
  SpO2 + ECG wearable set (0.83) and SpO2 alone (0.80) trail the full
  montage, so on these studies the at-home signals lose some accuracy.
- Removing one modality from the full-montage model at test time costs
  little (about 0.05 at most), because each event shows in several channels.
  CO2 (0.90 to 0.85) and SpO2 (0.87) cost the most; EEG and EOG cost
  nothing, which matches how the mock data was built (no event signal in
  them beyond an arousal).
- The spread over seeds reaches 0.10 ROC AUC with 4 test patients, so these
  numbers show that the pipeline and the ablations run end to end, not how
  the model would do on real studies, where Fayyaz et al. (2023) measure how
  much each modality adds. Run with ``--root`` on NSRR data for that.
"""

from modality_ablation import main

if __name__ == "__main__":  # needed on Windows: PyHealth starts worker processes
    main("nch", __doc__.split("\n")[0])
