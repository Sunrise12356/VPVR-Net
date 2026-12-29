# VPVR-Net

Voxel affinity and progressive vessel-semantic recalibration for joint
liver-vessel-tumor segmentation from partially labeled abdominal CT.

This repository contains the models, experiment records and analysis scripts
used in the study.

## Included experiments

Seven-method comparison: 3D U-Net, SegResNet, nnU-Net v2 PlainConvUNet, UNETR,
Swin UNETR, MedNeXt-S, and VPVR-Net. Progressive ablation adds spatial-only and
VPVR-Net without vessel auxiliary supervision. There are nine configurations,
each with five folds, seed 2026, 200 epochs and 150 training steps per epoch.

| Paper configuration | Internal variant |
| --- | --- |
| Swin UNETR | `baseline` |
| Spatial-only ablation | `vasr_spatial_only` |
| VPVR-Net without auxiliary supervision | `vasr_vsp_no_aux` |
| Full VPVR-Net | `vasr_vsp` |
| External comparators | `unet3d`, `segresnet`, `nnunetv2`, `unetr`, `mednext_s` |

The package name `tce_vasr` and the Swin adapter class name are retained for
checkpoint compatibility. The nnU-Net comparator is PlainConvUNet retrained
under the shared protocol, rather than the full self-configuring nnU-Net pipeline.

## Source provenance and validation

Training and evaluation code follows the archived experiment implementation.
Unused model branches were removed while preserving parameter names and the
operation order of the included models. Statistical analysis and figure scripts
were added after the training experiments. File origins and validation results
are recorded in `PROVENANCE.json` and `verification/`.

Original per-fold configurations, split summaries and metrics are retained under
the historical run-directory names. Inactive keys in these archival configs record
the actual runs. They do not enable additional models in the model factory.
The entry-point configurations in `configs/` contain the settings needed for
the included experiments.

## Installation

Use Python 3.10 or newer. Install a suitable PyTorch build for your hardware,
then from this repository root:

```text
python -m pip install -r requirements.txt
python -m pip install -e .
```

For the external nnU-Net and MedNeXt architectures on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_external_comparison_models.ps1 -PythonExe python
```

The setup pins dynamic-network-architectures 0.4.4 and MedNeXt commit
`0b78ed869fbd1cc2fd38754d2f8519f1b72d43ba`. MedNeXt imports as
`nnunet_mednext`, while its installed distribution is `mednextv1`.
The captured server environment uses Python 3.10.19, PyTorch 2.9.1+cu128 and
MONAI 1.5.2. This capture does not establish the exact package versions at
training time. The CPU verification environment is recorded separately;
bitwise comparisons apply within that environment.

On Linux, obtain the same external architecture source with:

```text
python -m pip install dynamic-network-architectures==0.4.4
git clone https://github.com/MIC-DKFZ/MedNeXt.git third_party/MedNeXt
git -C third_party/MedNeXt checkout 0b78ed869fbd1cc2fd38754d2f8519f1b72d43ba
python -m pip install --no-deps -e third_party/MedNeXt
```

The reproduction workflow has been checked locally on Windows CPU, not Linux GPU.

## Data

Obtain the datasets from their providers under their applicable terms. Medical
images, annotations, patch caches and prediction volumes are not redistributed.
The loader expects:

```text
data/
  LiTS2017/ct/volume-N.nii.gz
  LiTS2017/seg/segmentation-N.nii.gz
  Task08_HepaticVessel/imagesTr/hepaticvessel_NNN.nii.gz
  Task08_HepaticVessel/labelsTr/hepaticvessel_NNN.nii.gz
  3Dircadb1_nifti/case_01/{image,liver,vessel,tumor}.nii.gz
```

Outputs have independent liver/vessel/tumor sigmoid channels; they are not a
mutually exclusive softmax label map. Visibility is LiTS [1,0,1], HepaticVessel
[0,1,1], IRCAD [1,1,1]. LiTS cases 28-47 are excluded to avoid overlap with IRCAD.
Check discovery against the saved case IDs: 111 LiTS, 303 HepaticVessel, 20 IRCAD.
Convert the source data to this NIfTI layout before running the loader.
Automatic source-data conversion is not included.

## Reproduce a training fold

Use its saved configuration to preserve architecture sizes and training settings.
For example, the full VPVR-Net Fold 0:

```text
python -m tce_vasr.train --config runs_vsp_confirmation_200x150_seed2026/vasr_vsp/fold_0/config.yaml --cuda-device 0 --output-dir runs_reproduced
```

Change the configuration path to the desired retained model/fold. Set `data_root`
in a local copy if required. Do not reuse an old output directory unintentionally.
The saved splits support auditing the exact membership. Validate regenerated
membership against each `split_summary.json` before comparing results.

## Evaluate trained folds

```text
python -m tce_vasr.evaluate_final --runs-dir runs_reproduced --variants vasr_vsp --folds 0 1 2 3 4 --cuda-device 0 --sw-batch-size 1 --postprocess raw --output-dir results/reproduced_vpvr
```

Use raw predictions, threshold 0.5, and no connected-component postprocessing for
the paper results. Checkpoints were selected by validation class-macro Dice on the
held-out fold; the final reported Mean Dice averages each case's visible-class
Dice. These are different aggregations. The held-out fold selects the checkpoint,
so this is not an independent test set beyond model selection.

## Reproduce tables and statistical figures without retraining

```text
python scripts/reproduce_tables.py
python scripts/plot_real_data_figures_2_3.py --baseline-dir results/baseline --vsp-dir results/vsp_evaluation --output-dir figures/statistical
```

`results/paper_raw_per_case.csv` contains 434 cases for each of nine configurations.
Mean Dice averages the visible-class Dice within each case, then averages
across cases. It is not the mean of the three aggregate class Dice values.
The plot script retains historical Figure2/Figure3 filenames; they correspond to
manuscript Figures 3 and 4 after insertion of the feature-ablation figure.
Cross-method Holm correction is applied within each endpoint over the six
retained comparators. Historical per-comparator bootstrap streams are retained.
Verification reports include the numerical outputs and their agreement with
the values reported in the manuscript.
`primary_same_backbone.csv` uses the primary figure's random streams and corrects
the four Dice endpoints together. Exploratory cross-method intervals use their
own recorded streams, so Monte Carlo interval endpoints need not be identical
for an otherwise identical pair of predictions.

## Reproduce feature and qualitative figures

With the datasets and corresponding out-of-fold checkpoints available locally:

```text
python -m tce_vasr.feature_ablation --stage all --config configs/feature_ablation.json --cuda-device 0 --output-dir results/feature_export --figure-dir figures/feature
python -m tce_vasr.qualitative_comparison --config configs/qualitative_comparison_7models.json --stage plan --cases ircad_01,ircad_04
python -m tce_vasr.qualitative_comparison --config configs/qualitative_comparison_7models.json --stage export --cuda-device 0 --save-volumes
python -m tce_vasr.qualitative_joint_quantiles --input-dir results/qualitative_comparison_7models --output-dir figures/qualitative --main-figures-only --no-main-notes
```

These commands generate Figure 2 and Figures 5-6. The two illustrative cases,
ircad_01 and ircad_04, are fixed; axial and coronal planes follow the same
GT-median rule. The cases were not randomly sampled. Slice Dice is measured
over the complete plane, not the zoomed ROI. Feature maps use matched local
patches rather than stitched volumes.

## Tests and trained weights

```text
python -m unittest discover -s tests -v
```

Checkpoints are not included in the source repository. Regenerating feature
and qualitative exports requires the corresponding trained checkpoints and
datasets. The raw image and prediction arrays used for rendering checks are
also excluded. Checkpoint download links have not yet been added.

## Third-party attribution

Backbones use MONAI; PlainConvUNet uses dynamic-network-architectures; MedNeXt
uses the pinned MIC-DKFZ repository. The setup script obtains the upstream
sources; their licenses and citations apply. A license for the original
VPVR-Net code has not yet been selected.
