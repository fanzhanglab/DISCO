# DISCO: Domain-Invariant Spatial Classification and pattern discOvery

<!-- TODO: Insert manuscript Figure 1 -->

## Overview

<!-- TODO: Add the final method description. -->

## 1. Preparation

### 1.1 Installation

DISCO is implemented in Python and uses PyTorch, AnnData, NumPy, pandas, SciPy and scikit-learn. The tutorials also use Jupyter and visualization packages. A dependency file and a verified installation procedure are not yet available.

<!-- TODO: Add the experimental environment, including Python, package and CUDA versions, and verified environment creation and dependency installation commands. Distinguish these from tested minimum requirements. -->

The training tutorials use a CUDA device by default. The CODEX training initialization checks for CUDA availability; the CUDA version and GPU memory requirements have not been documented.

### 1.2 Prepare Datasets

1. Human lung pulmonary fibrosis dataset profiled using 10x Xenium, from [Spatial transcriptomics identifies molecular niche dysregulation associated with distal lung remodeling in pulmonary fibrosis](https://www.nature.com/articles/s41588-025-02080-x).
2. Mouse lupus spleen dataset profiled using CODEX, from [Deep Profiling of Mouse Splenic Architecture with CODEX Multiplexed Imaging](https://doi.org/10.1016/j.cell.2018.07.010).
3. Semi-synthetic datasets generated in this study using human Alzheimer's disease and control cortical tissues profiled using 10x Xenium as templates. The original biological dataset is described in [Molecular signatures of resilience to Alzheimer’s disease in neocortical layer 4 neurons](https://www.nature.com/articles/s41467-026-68920-4); the simulated datasets are distinct from the original measurements.

The original lung data are available from [GEO GSE250346](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250346), and the original brain data are linked to [Zenodo record 16703438](https://zenodo.org/records/16703438). The processed CODEX input used in the tutorials is available as [data/spleen_CODEX.h5ad](data/spleen_CODEX.h5ad). The repository provides [data loading and spatial graph construction code](datasets/); scripts for preparing these datasets from the original sources are not yet included.

<!-- TODO: Add the original CODEX data source or accession and processed lung and semi-synthetic dataset download links. Add raw-data preparation scripts when available. -->

For the lung tutorial, provide one AnnData `.h5ad` file per tissue and a metadata CSV. Each file must contain cell-by-gene expression in `X`, spatial coordinates in `obsm['spatial']`, cell IDs in `obs['full_cell_id']`, and cell types in `obs['final_CT']`; genes must have the same order across tissues. The metadata requires tissue ID, patient, condition and TMA columns. See [the Xenium data loader](datasets/data_manager_Xenium.py) and [configuration](args/args_Xenium.py) for the expected column names and paths. For CODEX, the [shared AnnData interface](ANNDATA_INTERFACE_REPORT.md) describes the input used by the spleen tutorials.

## 2. Tutorials

### 2.1 Training DISCO

[Tutorial 1.1](tutorials/Tutorial_1.1_Train_DISCO_Lung_Data.ipynb) loads and prepares the lung data, configures model parameters, trains Module 1 and Module 2, and saves the trained models and analysis results. Update the input and output paths in [args/args_Xenium.py](args/args_Xenium.py) before running the notebook.

### 2.2 Downstream analysis and visualization

[Tutorial 1.2](tutorials/Tutorial_1.2_Visualize_DISCO_Lung_Data.ipynb) loads previously saved models and results without retraining. It illustrates visualization of spatially informed cell embeddings, ranking of differential spatial pattern (DSP) genes, examination of prototype-specific expression tensors (PETs), localization of predictive spatial regions, and tissue-level condition predictions.

## 3. Reproducing manuscript results

The following materials are related to the manuscript analyses. Complete figure reproduction requires the corresponding data and any missing analysis code.

- **Figure 2: Semi-synthetic simulation.**
  <!-- TODO: Add simulation data and reproduction code. -->
- **Figure 3: Benchmarking and performance evaluation.**
  <!-- TODO: Add benchmarking data and reproduction code. -->
- **Figure 4: Human lung pulmonary fibrosis application.** [Training](tutorials/Tutorial_1.1_Train_DISCO_Lung_Data.ipynb) and [visualization](tutorials/Tutorial_1.2_Visualize_DISCO_Lung_Data.ipynb) notebooks demonstrate the lung analysis using [saved results](results/lung_Xenium/).
  <!-- TODO: Add processed lung data and the mapping of manuscript panels to reproduction code. -->
- **Figure 5: Mouse lupus spleen application.** [Training](tutorials/Tutorial_2.1_Train_DISCO_Lupus_Data.ipynb) and [visualization](tutorials/Tutorial_2.2_Visualize_Lupus_Results.ipynb) notebooks demonstrate the spleen analysis using [saved results](results/spleen_CODEX/).
  <!-- TODO: Add the mapping of manuscript panels to reproduction code. -->
- **Supplementary figures: Additional analyses.**
  <!-- TODO: Add supplementary figure reproduction materials and panel mappings. -->

## 4. Citation

If you find DISCO useful, please cite our manuscript:

<!-- TODO: Add the manuscript citation, BibTeX entry, DOI and publication URL. -->

## 5. License

<!-- TODO: Add a link to the repository license when available. -->

## 6. Contact

For questions, bug reports or suggestions, please open a [GitHub Issue](../../issues).

<!-- TODO: Add official contact email addresses. -->
