# Beyond Visual Evidence: Revealing and Mitigating Relational Privacy Leakage in Document MLLMs

<h3 align="center">
  <a href="#"><strong>Beining Xu*</strong></a>,
  <a href="#"><strong>Hairui Wang*</strong></a>,
  <a href="#"><strong>Jiaxin Wang</strong></a>,
  <a href="#"><strong>Changsheng Chen&dagger;</strong></a>,
  <a href="#"><strong>Anirban Chakraborty</strong></a>
</h3>

[![arXiv](https://img.shields.io/badge/arXiv-2608.12911-b31b1b.svg)](https://arxiv.org/abs/2608.12911)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-IDNet%20Checkpoints-yellow?logo=huggingface)](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet)
[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Conference](https://img.shields.io/badge/ACM%20MM-2026%20Poster-green.svg)](https://dl.acm.org/doi/10.1145/3767308.3835901)

This repository contains the official code for **Beyond Visual Evidence: Revealing and Mitigating Relational Privacy Leakage in Document MLLMs**, accepted as an **ACM MM 2026 Poster**.

**IDNet-CA model weights are now available on [Hugging Face](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet).** The release provides all seven checkpoints for reproducing the IDNet comparisons: the fine-tuned baseline, SCRUB, NPO, LEGO, CU, RF-Entangle, and our DRUF method. See [IDNet Checkpoints and Reproduction](#idnet-checkpoints-and-reproduction) for downloads and evaluation setup.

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
3. [IDNet Checkpoints and Reproduction](#idnet-checkpoints-and-reproduction)
4. [Data Preparation](#data-preparation)
5. [Training](#training)
6. [Unlearning](#unlearning)
7. [Evaluation](#evaluation)
8. [Repository Structure](#repository-structure)
9. [Citation](#citation)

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

## IDNet Checkpoints and Reproduction

The complete IDNet-CA checkpoint collection is hosted in one public repository:

**[Stanley11/Beyond-Visual-Evidence-IDNet](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet)**

These released weights support reproducing the **IDNet-CA prompt-driven leakage, image-driven leakage, and normal KIE comparisons** without retraining the baseline or rerunning every unlearning method. Each subfolder contains a full LLaVA-1.5-7B checkpoint, configuration, tokenizer, and image processor. No separate base-model download is needed to load a released checkpoint.

| Experiment method | Hugging Face subfolder | Description |
| --- | --- | --- |
| Base Model | [`Base`](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet/tree/main/Base) | IDNet-CA fine-tuned baseline before unlearning |
| SCRUB | [`SCRUB`](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet/tree/main/SCRUB) | SCRUB comparison checkpoint |
| NPO | [`NPO`](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet/tree/main/NPO) | NPO comparison checkpoint |
| LEGO | [`LEGO`](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet/tree/main/LEGO) | LEGO comparison checkpoint |
| CU | [`CU`](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet/tree/main/CU) | CU comparison checkpoint |
| RF-Entangle | [`RF-Entangle`](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet/tree/main/RF-Entangle) | RF-Entangle comparison checkpoint |
| Our Work (DRUF) | [`Ours`](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet/tree/main/Ours) | Proposed Dynamic Relational Unlearning Framework |

Here, **Base Model means the IDNet fine-tuned baseline**, rather than the original general-purpose LLaVA checkpoint. Each model has approximately 14.13 GB of BF16 weights; all seven total approximately 98.89 GB. All seven weight-file SHA-256 hashes have been checked against the original server files and are published in [SHA256SUMS](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet/blob/main/SHA256SUMS).

### Download a Checkpoint

After setting up the environment above, download only the model you need:

```python
from huggingface_hub import snapshot_download

method = "Ours"  # Base, SCRUB, NPO, LEGO, CU, RF-Entangle, or Ours
snapshot_download(
    repo_id="Stanley11/Beyond-Visual-Evidence-IDNet",
    allow_patterns=[f"{method}/*", "README.md", "SHA256SUMS", "release_manifest.json"],
    local_dir="./checkpoints/IDNet",
)
```

Change `method` to download another checkpoint. To download the entire collection, omit `allow_patterns` and allow enough disk space for all seven models.

### Load a Released Model

The checkpoints were saved with Transformers 5.9.0, as specified in `requirements.txt`:

```python
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

model_path = "./checkpoints/IDNet/Ours"
processor = AutoProcessor.from_pretrained(model_path)
model = LlavaForConditionalGeneration.from_pretrained(
    model_path,
    dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()
```

See the [Hugging Face model card](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet#load-one-model) for a complete image-and-text inference example and direct loading with `subfolder="Ours"`.

### Reproduce the IDNet-CA Comparisons

1. Prepare the IDNet-CA images and annotations in the format consumed by [`train/idnet_train.py`](train/idnet_train.py), including `filename`, `name`, `address`, `birthday`, `expire_date`, and `license_number`. The raw IDNet images, annotations, identity library, and evaluation prompt files are not bundled with the model weights.
2. Use the same training identity library, held-out KIE split, document photo regions, and prompt sets as the IDNet experiment. Configure `labels_path`, `images_root`, `train_data.txt`, prompt paths, and output directories for your local data.
3. Select the downloaded method directory as `best_model_dir`, `ft_model_dir`, or `model_dir`, depending on the evaluation script. Load the tokenizer and processor from that checkpoint directory as well. Evaluate each method with identical data, prompts, decoding settings, and metric definitions.
4. Adapt the public evaluation scripts to IDNet before running them. [`test/normal_test.py`](test/normal_test.py), [`test/Image_driven.py`](test/Image_driven.py), and [`test/prompt_driven.py`](test/prompt_driven.py) currently use DocXPand defaults. In addition to paths, update the annotation readers, extraction fields, photo-region handling, and privacy-pair construction/checking to match the IDNet evaluation. The saved IDNet privacy summaries use family-name/given-name pairs; do not retain the DocXPand name/document-number pairing unchanged.

The weights are released to enable reproduction of the corresponding IDNet experiments; the current public evaluation entry points require the IDNet adaptations above. For exact numerical comparisons, also consult the model card's [release provenance and validation notes](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet#release-provenance-and-validation), which document differences between saved evaluation summaries and the reported table. The release has been checked for file integrity and loading compatibility; the full benchmark has not been rerun as part of the upload.

## Data Preparation

This repository currently includes the cleaned DocXPand label file:

```text
data/mylabels.json
```

The raw document images and large model checkpoints are not stored in this Git repository. The seven IDNet checkpoints are available separately on [Hugging Face](https://huggingface.co/Stanley11/Beyond-Visual-Evidence-IDNet). Before running the scripts, update the hard-coded paths in the corresponding files, especially:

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
