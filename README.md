# VPVR-Net

Voxel affinity and progressive vessel-semantic recalibration for joint
liver-vessel-tumor segmentation from partially labeled abdominal CT.

This candidate is scoped to manuscript v34 (based on v29, with annotated minor
corrections and a Discussion). It is not the complete historical research workspace.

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

The historical package name `tce_vasr` and Swin adapter class name are retained
for compatibility, not as additional experimental methods. The nnU-Net comparator
is the PlainConvUNet architecture retrained with our shared protocol, not the
full self-configuring nnU-Net pipeline.

## Source provenance and validation

Training, losses, model operations, data handling and final evaluation derive
from the downloaded server snapshot. Disabled trial branches were removed from
the adapter and training driver. State-dict names and retained operation order
are unchanged. The later local validation-aggregation option was NOT imported.
Final feature and qualitative rendering and statistical plots come from the local
paper workflow. `PROVENANCE.json` and `verification/` record these distinctions.

Original per-fold configurations, split summaries and metrics are retained under
the historical run-directory names. Inactive keys in these archival configs record
the actual runs; they do not enable additional models in the paper-scoped factory.
The ordinary `configs/` entry points remove inactive trial-only settings.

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
The recorded CURRENT server environment is Python 3.10.19, PyTorch 2.9.1+cu128,
MONAI 1.5.2; this is not a verified historical dependency lock. The clean CPU
validation environment is documented separately. Bitwise agreement is asserted
only for the tested configurations within the same validation environment.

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
Conversion from source datasets to this NIfTI layout is a preparation prerequisite,
not a newly validated automatic conversion pipeline in this release.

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
Mean Dice is NOT the arithmetic mean of the three aggregate class Dice values.
The plot script retains historical Figure2/Figure3 filenames; they correspond to
manuscript Figures 3 and 4 after insertion of the feature-ablation figure.
Cross-method Holm correction is applied within each endpoint over the six
retained comparators. Historical per-comparator bootstrap streams are retained.
Both the numeric comparison outputs and manuscript-rounding checks are recorded.
`primary_same_backbone.csv` uses the primary figure's random streams and corrects
the four Dice endpoints together. Exploratory cross-method intervals use their
own recorded streams, so Monte Carlo interval endpoints need not be identical
for an otherwise identical pair of predictions.

## Reproduce feature and qualitative figures

With authorized local images and the corresponding out-of-fold checkpoints:

```text
python -m tce_vasr.feature_ablation --stage all --config configs/feature_ablation.json --cuda-device 0 --output-dir results/feature_export --figure-dir figures/feature
python -m tce_vasr.qualitative_comparison --config configs/qualitative_comparison_7models.json --stage plan --cases ircad_01,ircad_04
python -m tce_vasr.qualitative_comparison --config configs/qualitative_comparison_7models.json --stage export --cuda-device 0 --save-volumes
python -m tce_vasr.qualitative_joint_quantiles --input-dir results/qualitative_comparison_7models --output-dir figures/qualitative --main-figures-only --no-main-notes
```

These reproduce manuscript Figure 2 and Figures 5-6. Cases are retained
illustrations, not randomly sampled evidence; axial/coronal planes use the
common GT-median rule. Slice Dice is measured over the complete plane, not the
zoomed ROI. Feature maps use matched local patches rather than stitched volumes.
Some helper functions remain shared across visualization modules; no extra
trained models are included by retaining these helpers.

## Tests and trained weights

```text
python -m unittest discover -s tests -v
```

Weights are separate release assets, not Git source files. Only full-model and
spatial-only five-fold checkpoint archives are currently available locally.
All comparative/feature exports without retraining also require the relevant
other checkpoints; missing assets are NOT silently substituted or fabricated.
Raw arrays used for local rendering checks are not part of this source archive.

## Publication status

Candidate prepared locally; not yet uploaded. Confirm author authorization,
repository owner, code license, and any weight/data redistribution conditions
before making it public. No license has been chosen on the authors' behalf.
Repository and weight-download URLs are deliberately not invented.

## Third-party attribution

Backbones use MONAI; PlainConvUNet uses dynamic-network-architectures; MedNeXt
uses the pinned official MIC-DKFZ repository. The setup obtains upstream sources
rather than vendoring them. Preserve their licenses and citations. A specific
license for the original VPVR-Net contributions remains to be confirmed.
