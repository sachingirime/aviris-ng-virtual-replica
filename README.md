<div align="center">

# AVIRIS-NG-like Smart Virtual Remote Sensing via Spectra-Aware Physics Informed GANs

**[Sachin Giri](https://github.com/sachingirime), Rafal Krzysiak, Derek Hollenbeck, YangQuan Chen**

MESA Lab, University of California, Merced

**ASME IDETC-CIE 2025**, Anaheim, CA (21st IEEE/ASME MESA conference)

[![Paper](https://img.shields.io/badge/DOI-10.1115%2FDETC2025--168671-blue)](https://doi.org/10.1115/DETC2025-168671)
[![Dataset](https://img.shields.io/badge/Dataset-Dryad-2C7BB6)](https://doi.org/10.5061/dryad.msbcc2gbt)
[![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/sachingiri348/aviris-ng-hyperspectral-data)
[![Model](https://img.shields.io/badge/Model-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/models/sachingiri348/physics-informed-gan-for-aviris-ng)
[![Hugging Face](https://img.shields.io/badge/Model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/girisachin248/aviris-ng-virtual-replica)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

</div>

<p align="center">
  <img src="assets/real_vs_generated.jpg" width="100%" alt="Real vs synthesized AVIRIS-NG images"/>
  <br/><em>Top: real AVIRIS-NG test tiles (RGB bands). Bottom: the corresponding images synthesized by our physics-informed GAN.</em>
</p>

## Abstract

This paper aims to create a physics informed virtual replica of the hyperspectral image captured by NASA's Airborne Visible InfraRed Imaging Spectrometer - Next Generation (AVIRIS-NG) sensor equipped on manned aircraft. Few image samples are selected from study site around New Mexico, USA from flight mission ran in 2019. Out of 425 bands, 8 bands are utilized. For each band, reflectance spectra are chosen from United States Geological Survey (USGS) based on site specific geographical features. These spectras are infused during the image generation process with the correction check using matched filters. Moreover, we include the methane plumes along with other closely related hydrocarbons during the image generation process. Generative Adversarial Networks (GANs) architecture is employed with physics informed loss function for generating realistic and physically plausible images. Additionally, we also propose a new light weight dataset for creating the virtual replica of the AVIRIS-NG sensor on selected 8 bands in the visible light spectrum and the short-wave infrared region.

## Overview

We generate a **physics-informed virtual replica** of hyperspectral imagery from NASA's **AVIRIS-NG** airborne sensor. The input is an RGB image. The generator predicts a per-pixel **abundance map** over **75 USGS reference spectra**, and the hyperspectral cube is reconstructed with a linear mixing model plus AVIRIS-NG-calibrated noise:

$$
P = \sum_{i=1}^{N} a_i\, r_i + n,\qquad a_i = G_i(I;\theta_g),\qquad n \sim \mathcal{N}(0,\Sigma)
$$

**Key ideas**
- **Spectra-aware.** We hand-picked 75 material signatures from the USGS Spectral Library v7b to match the desert oil-and-gas study site: artificial materials, coatings, liquids including methane and related hydrocarbons, organics, soils and vegetation.
- **Matched-filter loss.** This loss keeps 11 key targets detectable in the synthesized images, including methane, sand, roads, roofs, water and desert vegetation.
- **Spectral losses.** L1, cosine, SAM and spectral-correlation losses are combined with spatial and spectral discriminators.
- **Lightweight dataset.** 8 AVIRIS-NG bands (460, 550 and 640 nm, plus SWIR at 2004, 2109, 2310, 2350 and 2360 nm) from 2019 flights over Carlsbad, NM, about 0.5 GB in total.

<p align="center">
  <img src="assets/architecture.png" width="75%" alt="Network architecture"/>
</p>

$$
\mathcal{L}_G = \lambda_{L1}\mathcal{L}_{L1} + \lambda_{COS}\mathcal{L}_{COS} + \lambda_{MF}\mathcal{L}_{MF} + \lambda_{SAM}\mathcal{L}_{SAM} + \lambda_{SpecCorr}\mathcal{L}_{SpecCorr}
$$

## Results

Reconstruction metrics on the 6 held-out test tiles, over all 8 synthesized bands:

| SAM ↓ | MPSNR (dB) ↑ | MSSIM ↑ | Spectral corr. ↑ | FSIM ↑ |
|:---:|:---:|:---:|:---:|:---:|
| 0.466 | 37.40 | 0.569 | 0.625 | **0.955** |

The model preserves spectral shape and perceptual features well, as the low SAM and high FSIM show. Absolute pixel errors are higher (RMSE 5333, MRAE 69.6), partly because of the injected sensor-level noise. See the paper for the full discussion.

<p align="center">
  <img src="assets/study_site.jpg" width="55%" alt="Study site with methane plume"/>
  <br/><em>The study site near Carlsbad, NM: an AVIRIS-NG scene over an oil and gas field, with a methane plume shown in orange.</em>
</p>

## Dataset

The 8-band AVIRIS-NG dataset (56 tiles: 50 train, 6 test, about 0.5 GB) is openly available under CC0. Its tiles are a subset of the **STARCOP** dataset ([Růžička et al., 2023](https://doi.org/10.1038/s41598-023-44918-6); [Zenodo](https://doi.org/10.5281/zenodo.7863343)), restacked into 8-band GeoTIFFs and resized to 512 × 512.

- **Dryad (recommended, citable):** https://doi.org/10.5061/dryad.msbcc2gbt
- **Kaggle mirror:** https://www.kaggle.com/datasets/sachingiri348/aviris-ng-hyperspectral-data

Place the data so that it matches the layout below. Each `multi/` file is the RGB input and has a same-named `hyper/` file, which is the 8-band target:

```
data/grss_dfc_2018/
├── train/      {hyper/, multi/}
└── test_mini/  {hyper/, multi/}
```

## Spectral library

| Path | Contents |
|---|---|
| `spe_grss_75.mat` | The library the model uses: `spe_grss` (75 × 8 reflectance at the selected bands), `name_chose` and `class_chose` |
| `spectral_library/usgs_splib07b_cvAVIRISc2014/` | The 75 source spectra from the [USGS Spectral Library v7](https://doi.org/10.3133/ds1035) (AVIRIS-2014 convolved), sorted by chapter, plus the per-class selection lists and the AVIRIS wavelength file |

## Usage

**Setup** (needs a CUDA GPU; we trained on 2× RTX 4090):

```bash
conda env create -f environment.yml
conda activate HSI2
```

**Train.** The paper's settings are λ_L1 = 100, λ_COS = 1000, λ_SAM = 100, λ_SpecCorr = 0.4 and λ_MF = 1, with 1500 epochs and cosine LR decay:

```bash
python grss_generation_physics.py --lib_path spe_grss_75.mat --train_epoch 1500
```

Checkpoints are saved every 100 epochs to `grss_dfc_2018_results/model/`.

**Pretrained model.** The trained generator is available on [Kaggle Models](https://www.kaggle.com/models/sachingiri348/physics-informed-gan-for-aviris-ng) and [Hugging Face](https://huggingface.co/girisachin248/aviris-ng-virtual-replica). To test without training, place the checkpoint at `grss_dfc_2018_results/model/generator_param_<epoch>.pth` and pass the same `<epoch>` to `--model_epoch`.

**Test.** This writes the synthesized `.tif` cubes, the abundance maps and `performance.txt` (SAM, MPSNR, MSSIM, spectral correlation, FSIM):

```bash
python grss_generation_physics_test.py --lib_path spe_grss_75.mat --model_epoch 1500 --test_flag test_mini
```

| File | Purpose |
|---|---|
| `grss_generation_physics.py` | Training: generator plus spatial and spectral discriminators, physics-informed losses, SNR-based noise |
| `grss_generation_physics_test.py` | Inference and evaluation metrics |
| `network.py` | U-Net generator and the discriminators |
| `datasets.py` | Paired RGB / hyperspectral tile loader |
| `util.py` | Logging and metric helpers |

## Acknowledgements

This code builds on **[PDASS](https://github.com/liuliqin/PDASS-Physics-informed-HSI-Synthesis-with-Deep-CGAN)** by Liu *et al.*, *"Physics-informed hyperspectral remote sensing image synthesis with deep conditional generative adversarial networks"*, IEEE TGRS 2022. We adapted it to AVIRIS-NG with a USGS spectral library, matched-filter, SAM and spectral-correlation losses, and SNR-calibrated noise. Please also cite their work.

The AVIRIS-NG tiles come from the [STARCOP](https://github.com/spaceml-org/STARCOP) dataset (Růžička *et al.*, Scientific Reports 2023).

This work was supported by the **Center for Methane Emission Research and Innovation (CMERI)** through the Climate Action Seed Funds grant (2023–2026) at UC Merced.

## Citation

```bibtex
@inproceedings{giri2025aviris,
  title     = {{AVIRIS-NG}-Like Smart Virtual Remote Sensing via Spectra-Aware Physics Informed {GANs}},
  author    = {Giri, Sachin and Krzysiak, Rafal and Hollenbeck, Derek and Chen, YangQuan},
  booktitle = {Proceedings of the ASME 2025 International Design Engineering Technical Conferences and Computers and Information in Engineering Conference (IDETC-CIE2025)},
  volume    = {5},
  year      = {2025},
  publisher = {American Society of Mechanical Engineers},
  doi       = {10.1115/DETC2025-168671}
}

@dataset{giri2025avirisdata,
  title     = {{AVIRIS-NG}-like smart virtual remote sensing via spectra-aware physics informed {GANs}},
  author    = {Giri, Sachin and Krzysiak, Rafal and Hollenbeck, Derek and Chen, YangQuan},
  publisher = {Dryad},
  year      = {2025},
  doi       = {10.5061/dryad.msbcc2gbt}
}

@article{liu2022physics,
  title   = {Physics-informed hyperspectral remote sensing image synthesis with deep conditional generative adversarial networks},
  author  = {Liu, Liqin and Li, Wenyuan and Shi, Zhenwei and Zou, Zhengxia},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  volume  = {60},
  pages   = {1--15},
  year    = {2022}
}
```
