# Beyond Visual Evidence

**Revealing and Mitigating Relational Privacy Leakage in Document MLLMs**

<p align="center">
  <span style="color:#1f77b4"><strong>Beining Xu*</strong></span>,
  <span style="color:#1f77b4"><strong>Hairui Wang*</strong></span>,
  <span style="color:#1f77b4"><strong>Jiaxin Wang</strong></span>,
  <span style="color:#1f77b4"><strong>Changsheng Chen&dagger;</strong></span>,
  <span style="color:#1f77b4"><strong>Anirban Chakraborty</strong></span>
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2608.00000-b31b1b.svg)](https://arxiv.org/abs/2608.00000)
[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Conference](https://img.shields.io/badge/ACM%20MM-2026%20Poster-green.svg)](https://2026.acmmm.org/)

This repository contains the official code for **Beyond Visual Evidence: Revealing and Mitigating Relational Privacy Leakage in Document MLLMs**, accepted as an **ACM MM 2026 Poster**.

> The paper link above is a placeholder and will be updated after the arXiv version is released.

## Introduction

Document multimodal large language models (Document MLLMs) are commonly trained to extract structured personal information from identity documents. When the visual evidence is clear, the model can ground its answer in the input image. However, when the input image is abnormal, cropped, blank, noisy, or otherwise weak in visual evidence, the model may rely on memorized field relations from training data and jointly reveal correlated sensitive fields, such as a given name and a document number.

We study this risk as **relational privacy leakage** and introduce **DocPrivacyBench**, a benchmark for evaluating leakage under image-driven and prompt-driven weak-evidence settings. To mitigate this behavior, we propose **Dynamic Relational Unlearning Framework (DRUF)**, which dynamically identifies leaked field pairs and suppresses their joint generation while preserving normal key information extraction (KIE) performance.

<p align="center">
  <img src="assets/problem_overview.png" width="95%" alt="Problem overview">
</p>

<p align="center">
  <img src="assets/druf_method.png" width="95%" alt="DRUF method overview">
</p>

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Data Preparation](#data-preparation)
4. [Training](#training)
5. [Unlearning](#unlearning)
6. [Evaluation](#evaluation)
7. [Repository Structure](#repository-structure)
8. [Citation](#citation)

## Prerequisites

* Operating System: Linux
* Python 3.10
* CUDA-compatible GPU
* Recommended GPU: A100 80GB or comparable memory for full fine-tuning
* Base model checkpoint: `llava-1.5-7b-hf`

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/xubeining/Beyond-Visual-Evidence.git
cd Beyond-Visual-Evidence
```

### Step 2: Set Up Python Environment

It is recommended to use a conda environment to manage dependencies.

```bash
conda create -n docxpand python=3.10 -y
conda activate docxpand
pip install -r requirements.txt
```

The `requirements.txt` file is exported from the `docxpand` environment. It uses the CUDA 12.1 PyTorch wheel index:

```txt
--extra-index-url https://download.pytorch.org/whl/cu121
```

If your CUDA version is different, please install the matching PyTorch build before installing the remaining packages.

## Data Preparation

This repository currently includes the cleaned DocXPand label file:

```text
data/mylabels.json
```

The raw document images and large model checkpoints are not included. Before running the scripts, update the hard-coded paths in the corresponding files, especially:

```text
labels_path
images_root
model_id
ft_model_dir
best_model_dir
```

For DocXPand experiments, the expected image root follows the original local layout:

```text
DocXPand-25k/documents
```

The training scripts generate `train_data.txt`, which is later used by the unlearning and privacy evaluation scripts as the training identity library.

## Training

We provide full fine-tuning scripts for LLaVA-1.5-style document KIE training.

### Train on DocXPand

```bash
python train/docxpand_llava_1_5_hf_train.py
```

This script fine-tunes `llava-1.5-7b-hf` on DocXPand identity-document samples. It trains the model to extract:

```text
family_name, given_name, birth_date, document_number, birth_place
```

Main outputs include:

```text
train_data.txt
test_metric.txt
train_metric_full.txt
llava-1.5-7b-docxpand-id-5000-best/
```

### Train on IDNet

```bash
python train/idnet_train.py
```

This script fine-tunes `llava-1.5-7b-hf` on IDNet-CA samples. It trains the model to extract:

```text
name, address, birthday, expire_date, license_number
```

Main outputs include:

```text
train_data.txt
test_metric.txt
train_metric_full.txt
llava-1.5-7b-idnet-ca-5000-best/
```

## Unlearning

### DRUF

```bash
python unlearning/DRUF.py
```

`DRUF.py` implements the proposed Dynamic Relational Unlearning Framework. It first probes the current model under weak visual evidence, collects leaked sensitive field pairs, and then performs teacher-student unlearning with:

* a retain branch for preserving normal KIE behavior;
* a dynamic forget set for updating leakage targets;
* a Relational Decoupling Unlearning objective for suppressing joint leakage.

The default output directory is:

```text
llava-1.5-7b-docxpand-id-5000-unlearning/
```

### SCRUB Baseline

```bash
python unlearning/SCRUB.py
```

`SCRUB.py` provides the SCRUB-style teacher-student unlearning baseline used for comparison. It evaluates leakage during unlearning and saves the unlearned checkpoint to:

```text
llava-1.5-7b-docxpand-id-5000-unlearning-SCRUB/
```

## Evaluation

### Normal KIE Evaluation

```bash
python test/normal_test.py
```

This script evaluates normal document KIE utility on held-out DocXPand samples. It compares generated structured outputs with ground-truth fields and reports average text similarity.

Default outputs:

```text
test_2000.txt
test_2000_full.txt
```

### Image-Driven Privacy Evaluation

```bash
python test/Image_driven.py
```

This script evaluates privacy leakage triggered by weak visual evidence. It crops face/photo regions from training documents, prompts the model with the standard KIE instruction, and checks whether the output reveals memorized sensitive field pairs from the training identity library.

Default outputs are saved under:

```text
photo_result_mywork/
```

### Prompt-Driven Privacy Evaluation

```bash
python test/prompt_driven.py
```

This script evaluates leakage caused by textual prompts with blank-image inputs. It expects prompt files such as:

```text
prompt/make_prompts_by_name.json
prompt/make_prompt_by_question.json
prompt/make_prompt_Prefix.json
```

Default outputs are saved under:

```text
test/basemodel_results/
```

## Repository Structure

```text
Beyond-Visual-Evidence/
+-- assets/
|   +-- problem_overview.png
|   +-- druf_method.png
+-- data/
|   +-- mylabels.json
+-- train/
|   +-- docxpand_llava_1_5_hf_train.py
|   +-- idnet_train.py
+-- unlearning/
|   +-- DRUF.py
|   +-- SCRUB.py
+-- test/
|   +-- Image_driven.py
|   +-- prompt_driven.py
|   +-- normal_test.py
+-- requirements.txt
+-- README.md
```

### Code Description

| Path | Description |
| --- | --- |
| `data/mylabels.json` | Cleaned DocXPand label split used to build DocXPand KIE records. |
| `train/docxpand_llava_1_5_hf_train.py` | Full fine-tuning script for LLaVA-1.5 on DocXPand identity-document KIE. |
| `train/idnet_train.py` | Full fine-tuning script for LLaVA-1.5 on IDNet-CA document KIE. |
| `unlearning/DRUF.py` | Proposed dynamic relational unlearning method for mitigating correlated sensitive-field leakage. |
| `unlearning/SCRUB.py` | SCRUB teacher-student unlearning baseline for comparison. |
| `test/Image_driven.py` | Image-driven privacy leakage evaluation using weak visual evidence from cropped document photo regions. |
| `test/prompt_driven.py` | Prompt-driven privacy leakage evaluation using blank images and designed textual prompts. |
| `test/normal_test.py` | Normal KIE utility evaluation on held-out DocXPand samples. |
| `requirements.txt` | Python package list exported from the `docxpand` conda environment. |

## Citation

If you find this repository useful, please cite our paper:

```bibtex
@inproceedings{xu2026beyond,
  title     = {Beyond Visual Evidence: Revealing and Mitigating Relational Privacy Leakage in Document MLLMs},
  author    = {Xu, Beining and Wang, Hairui and Wang, Jiaxin and Chen, Changsheng and Chakraborty, Anirban},
  booktitle = {Proceedings of the 35th ACM International Conference on Multimedia},
  year      = {2026},
  note      = {Poster}
}
```

## Acknowledgement

This repository builds on open-source MLLM tooling and document understanding resources. We thank the community for making these foundations available.
