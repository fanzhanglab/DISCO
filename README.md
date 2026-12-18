# DISCO

An accurate and scalable deep learning method that predicts clinical condition-specific patterns for multi-sample spatial omics.

## Overview

<img src="DISCO_logo.png" align="right" width="230" alt="DISCO logo">

As spatial omics studies expand to larger patient cohorts, identifying spatial expression patterns that consistently distinguish clinical conditions across individuals remains challenging. Here we present **DISCO**, a deep learning framework identifying genes with differential spatial patterns (DSP) predictive of clinical conditions. By integrating spatial representation learning with interpretable tissue-level prediction, DISCO **identifies DSP genes**, **localizes predictive tissue regions** and **classifies unseen tissues** without predefined annotations. In extensive semi-simulated benchmarks, DISCO accurately recovered diverse DSPs and maintained robust performance across sample sizes. Applied to human lung spatial transcriptomics data, DISCO identified spatial patterns associated with pulmonary fibrosis and accurately classified tissues from independent donors. In mouse spleen spatial proteomics data, it revealed lupus-associated changes in tissue architecture, demonstrating applicability across omics modalities and disease tissues. DISCO enables scalable analysis of multi-condition spatial omics cohorts, with broad potential for spatial biomarker discovery and patient stratification.

<br clear="right">

![](DISCO_overview.png)

## Installation

#### 1. Clone the repository 

```bash
git clone https://github.com/fanzhanglab/DISCO.git
cd DISCO
```

#### 2. Install the dependencies
```bash
conda create -n disco python=3.11
conda activate disco
pip install -r requirements.txt
```

The GPU training tutorials require a CUDA-enabled PyTorch. See the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) for a build compatible with your system.


## Data Preparation

1. **Human pulmonary fibrosis lung spatial transcriptomics** from [Spatial transcriptomics identifies molecular niche dysregulation associated with distal lung remodeling in pulmonary fibrosis](https://www.nature.com/articles/s41588-025-02080-x).  
  The original data are available from [GEO GSE250346](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250346).
2. **Mouse lupus spleen Spatial proteomics** from [Deep Profiling of Mouse Splenic Architecture with CODEX Multiplexed Imaging](https://doi.org/10.1016/j.cell.2018.07.010).  
  The origional data are available from [Mendeley Data](https://pmc.ncbi.nlm.nih.gov/articles/6086938/).  
3. **Semi-synthetic spatial transcriptomics** generated using human Alzheimer's disease and control cortical tissues from [Molecular signatures of resilience to Alzheimer’s disease in neocortical layer 4 neurons](https://www.nature.com/articles/s41467-026-68920-4).   
  The original data are available from [Zenodo record 16703438](https://zenodo.org/records/16703438). 

See [datasets/](datasets/) for data loaders and [data/](data/) for instructions on data preparation and input formats.

## Tutorials
For each spatial omics dataset, we provide separate Jupyter notebooks for model training and testing, and for results visualization. Before running the training notebook, please update the input and output paths in the 'args' folder. Refer to the data preparation guide for input requirements and parameter descriptions. 

- **DISCO applied to human pulmonary fibrosis lung tissues**  
  Identifying pulmonary fibrosis-associated DSP genes, localizing predictive regions, and predicting disease status in unseen tissue samples (Figure 4).   
  [Training and testing](tutorials/Tutorial_1.1_Train_DISCO_Lung_Data.ipynb) | [Results and visualization](tutorials/Tutorial_1.2_Visualize_DISCO_Lung_Results.ipynb)

- **DISCO applied to mouse lupus spleen tissues**   
  Characterizing spatial protein expression patterns that distinguish lupus-prone and control mouse spleens (Figure 5).  
  [Training and testing](tutorials/Tutorial_2.1_Train_DISCO_Lupus_Data.ipynb) | [Results and visualization](tutorials/Tutorial_2.2_Visualize_Lupus_Results.ipynb)  

- **DISCO spatial transcritpomics semi-simulation tutorial**  
  Generating semi-synthetic spatial transcriptomics datasets with predefined differential spatial patterns for benchmarking DSP detection (Figure 2&3).   
  [Training and testing](tutorials/Tutorial_3.1_Train_DISCO_Simulation_Data.ipynb) | [Results and visualization](tutorials/Tutorial_3.Simulation.ipynb)  

## API Reference

The API documentation provides detailed descriptions of DISCO's main functions and classes, including input parameters, default settings, and return values.

See the [API Reference](docs/API.md) for details and usage examples.


## Citations

If you find DISCO useful in your research, please cite our manuscript:

Nanxi Guo, Breanna Remigio, and Fan Zhang. **Accurate and scalable prediction of clinical condition-specific patterns for multi-sample spatial omics with DISCO.** *In submission.*


## Help, Suggestion and Contribution
We encourage you to use [GitHub Issues](../../issues) for questions, suggestions, and bu reports. 

- Please check GitHub issues for similar issues that has been reported and resolved. 
- Please include a minimal reproducible example, relevant code, and error messages whenever possible When reporting a bug.

## Contact
Please contact fanzhanglab@gmail.com for further questions or potential collaborative opportunities!

