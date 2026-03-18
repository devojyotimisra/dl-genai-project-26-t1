# Messy Mashup Kaggle Competition

---

| **Author** | **Roll Number** | **Course** | **Institution** | **Term** |
|:---:|:---:|:---:|:---:|:---:|
| Devojyoti Misra | DS24f1002239 | DLGenAI Project | IIT Madras | Jan 2026 |

---

## Table of Contents

- [Problem Statement](#-problem-statement)
- [Our Approach](#-our-approach)
- [Setup Guide](#-setup-guide)
- [Data Acquisition](#-data-acquisition)
- [Dataset Description](#-dataset-description)
- [Workflow](#-workflow)
- [Deployment](#-deployment)
- [Evaluation Metric](#-evaluation-metric)

---

## Problem Statement

The **Messy Mashup** competition challenges participants to classify music genres under realistic and noisy mixing conditions. Unlike standard genre classification benchmarks that operate on clean, studio-quality recordings, this competition tests models on **mashups** - audio tracks constructed by:

1.  Selecting instrument stems (`drums`, `vocals`, `bass`, `others`) from **different songs of the same genre**.
2.  Applying **tempo adjustments** to synchronize rhythms across stems.
3.  Mixing the synchronized stems into a **single audio track**.
4.  Injecting **environmental noise** from the ESC-50 dataset at random positions and intensities.

### Key Challenges

| Challenge | Description |
|---|---|
| **Distribution Shift** | Training data consists of clean, isolated stems; test data consists of noisy, recombined mashups. |
| **Cross-Song Recombination** | Stems originate from different songs, breaking timbral consistency. |
| **Tempo Warping** | Stems are tempo-adjusted for synchronization, altering temporal characteristics. |
| **Instrument Imbalance** | Stem mixing levels vary, changing the spectral profile of each mashup. |
| **Additive Noise** | Environmental sounds (ESC-50) are overlaid at varying SNRs. |

> **The central challenge is bridging the distribution gap between clean training stems and noisy test mashups through robust data augmentation and noise-invariant feature learning.**

---

## Our Approach

This project employs an **ensemble of three deep learning models**, each trained on mel-spectrogram representations of augmented audio data:

| Model | Architecture | Description |
|---|---|---|
| `model-basecnn-v001` | Custom CNN | Baseline convolutional network for genre features |
| `model-ft-resnet18-v001` | Fine-tuned ResNet-18 | Transfer learning from ImageNet, adapted to spectrograms |
| `model-ft-efficientnetb2-v001` | Fine-tuned EfficientNet-B2 + SE-Block + BiLSTM + GeM | Advanced hybrid architecture with attention and sequential modelling |

### Audio Processing Pipeline

- **Sample Rate:** 22,050 Hz
- **Mel Bands:** 128
- **FFT Window:** 2,048 samples
- **Hop Length:** 512 samples
- **Crop Duration:** 30 seconds (5 random crops per track at inference)
- **Normalization:** Per-spectrogram zero-mean, unit-variance

---

## Prerequisites

Ensure the following are installed on your system before proceeding:

| Requirement | Version | Purpose |
|---|---|---|
| **Python** | ≥ 3.14 | Runtime |
| **[uv](https://docs.astral.sh/uv/)** | Latest | Fast Python package manager & virtual env |
| **[FFmpeg](https://ffmpeg.org/download.html)** | Latest | Required by `librosa` and `torchaudio` for audio I/O |
| **CUDA** *(optional)* | ≥ 12.x | GPU acceleration for PyTorch training & inference |
| **Git** | Latest | Version control |

### Core Python Dependencies

> Managed automatically via `uv sync` - no manual pip installs needed.

---

## Setup Guide

### 1. Clone the Repository

```bash
git clone https://github.com/24f1002239/dl-genai-project-25-t3.git
cd dl-genai-project
```

### 2. Create Virtual Environment & Install Dependencies

```bash
uv sync
```

This reads `pyproject.toml` and `uv.lock` to create a reproducible `.venv/` with all dependencies.

### 3. Configure Environment Variables

```bash
cp .env.sample .env
```

Edit `.env` with your actual values:

```env
DATA_DIR=./data                     # Path where datasets & models will be stored
ROOT_DIR=.                          # Project root directory
WANDB_API_KEY=your_wandb_key        # (Optional) Weights & Biases API key for experiment tracking
MODEL_1_PATH=your/kaggle/model1     # Kaggle Hub path for Model 1 (BaseCNN)
MODEL_2_PATH=your/kaggle/model2     # Kaggle Hub path for Model 2 (ResNet-18)
MODEL_3_PATH=your/kaggle/model3     # Kaggle Hub path for Model 3 (EfficientNet-B2)
```

---

## Data Acquisition

### Step 1: Join the Kaggle Competition

> **[Join the Messy Mashup Competition](https://www.kaggle.com/t/498bacc37b6d416e9dc1995899b3fa61)**

You must accept the competition rules before downloading data.

### Step 2: Set Up Kaggle API Credentials

1. Go to [Kaggle Account Settings](https://www.kaggle.com/settings/account).
2. Scroll to the **API** section → click **"Create New API Token"**.
3. A `kaggle.json` file will be downloaded. Place it in the correct location:

### Step 3: Download the Dataset

```bash
uv run python utils/init_dataset.py
```

This script authenticates via `kagglehub`, downloads the full competition dataset, and moves it to your configured `DATA_DIR`.

---

## Dataset Description

### 1. `genres_stems/` - Training Data

- **10 genres** × **100 songs** × **4 stems** = **4,000 audio files**
- Stems: `drums.wav`, `vocals.wav`, `bass.wav`, `others.wav`
- Genres: `blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock`

### 2. `ESC-50-master/` - Environmental Noise

- **2,000 clips** across **50 sound classes** (e.g., rain, dog barking, engine)
- Used during mashup creation and available for training-time noise augmentation

### 3. `mashups/` - Test Set

- **3,020 unlabeled mashup audio files**
- Constructed from same-genre stems with tempo sync and noise injection

### 4. `test.csv` - Test Index

Maps each `id` to its corresponding mashup filename.

### 5. `sample_submission.csv` - Submission Template

Reference format for Kaggle leaderboard submissions.

---

## Workflow

### Phase 1 - Exploratory Data Analysis

```bash
uv notebooks/analysis/eda.ipynb
```

Explore the dataset, visualize spectrograms, analyze genre distributions, and understand the noise characteristics.

### Phase 2 - Training

```
notebooks/training/...
```

Train models using the instrument-separated stems. Key strategies include:

- **Data Augmentation:** Synthetic mashup creation, noise injection, tempo perturbation, pitch shifting
- **Feature Extraction:** Mel-spectrograms with configurable parameters
- **Model Training:** Multi-model training with early stopping, learning rate scheduling, and W&B logging

### Phase 3 - Download the Models

After training and use the models directly:

```bash
uv run python utils/init_models.py
```

This downloads all three model checkpoints from Kaggle Hub and saves them to `DATA_DIR`:

| Directory | Model |
|---|---|
| `model-basecnn-v001/` | Custom Baseline CNN |
| `model-ft-resnet18-v001/` | Fine-tuned ResNet-18 |
| `model-ft-efficientnetb2-v001/` | Fine-tuned EfficientNet-B2 |

### Phase 4 - Final Inference & Submission

```bash
uv notebooks/final/final.ipynb
```

Load trained model checkpoints, run inference on the test mashups, and generate a `submission.csv` in the required format.

---

## Deployment

A **Gradio** web application is provided for interactive, real-time genre prediction.

This is hosted in huggingface and is a web interface where you can upload any audio track and receive genre predictions with confidence scores for the top-3 predicted genres.

> [You can view the deployment here](https://devojyotimisra-dlgenai-project.hf.space)

### Features

- Upload any `.wav`, `.mp3`, or `.flac` audio file
- Multi-crop inference (5 × 30-second random crops) for robust prediction
- Real-time probability distribution across all 10 genres
- No GPU required (runs on CPU)

---

## Evaluation Metric

Submissions are evaluated using the **Macro F1 Score**:

$$\text{Macro F1} = \frac{1}{C} \sum_{i=1}^{C} F1_i$$

where $C = 10$ (number of genre classes) and $F1_i$ is the F1 score for genre $i$.

| Property | Detail |
|---|---|
| **Equal weighting** | All genres contribute equally, regardless of class size |
| **Precision + Recall** | Balances false positives and false negatives |
| **Range** | 0.0 (worst) → 1.0 (perfect) |

### Submission Format

```csv
id,genre
0001,blues
0002,classical
0003,country
...
```

Valid genres: `blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock`
