# Are we ready for fully automated annotation of complex layouts? A comparative analysis in the scholarly article domain

## Citation

If you use vlmseg-bench or the resources in this repository, please cite the following papers:

**APA Style:**

Massai, L., & Marinai, S. (2027). Are we ready for fully automated annotation of complex layouts? A comparative analysis in the scholarly article domain. In *Proceedings of IRCDL 2027*. https://ircdl2027.isti.cnr.it/

**BibTeX:**

```bibtex
@incollection{Massai2027ircdl,
  title={Are we ready for fully automated annotation of complex layouts? A comparative analysis in the scholarly article domain},
  author={Massai, Lorenzo and Marinai, Simone},
  booktitle={Proceedings of IRCDL 2027},
  year={2027},
  url = {https://ircdl2027.isti.cnr.it/}
}
```

## Overview

Recent advances in Large Language Models (LLMs) and Vision-Language Models (VLMs) have demonstrated strong capabilities across a wide range of tasks. However, for these technologies, Document Layout Analysis (DLA) remains particularly challenging, especially for layout-rich documents, as it requires the joint interpretation of semantic, geometric, and structural information. Existing approaches typically rely on dedicated tools trained on large annotated datasets, which recognize a predefined set of classes. VLMs are increasingly proposed as an alternative, since they can potentially identify and localize document regions from natural language instructions, without task-specific training.

In this paper, we investigate the ability of VLMs to segment scholarly articles, focusing on two complementary aspects of the task: the classification of semantically relevant regions and the geometric accuracy with which their boundaries are identified. We compare two families of systems: recent open-weight VLMs, prompted to annotate each page from scratch, and state-of-the-art layout segmentation engines. All systems are evaluated on the 450 scholarly articles of the Dense Article Dataset (DAD), using its manually annotated ground truth. In addition to standard region-level detection metrics, we measure these two aspects separately and classify the errors according to a structural error taxonomy (missing, hallucinated, resized, split, merged, duplicated, and misclassified regions).

Our results reveal substantial differences between the two families of systems, indicating the extent to which open-weight VLMs can currently replace dedicated tools for the segmentation of scholarly documents, and the tasks for which they may already represent a viable option.

## Features

This repository contains the code of the evaluation protocol described in the paper.

- **Ground truth.** The annotations of the 450 articles of DAD are read from a CSV export. Section headings and subheadings, which the export merges, are separated using the original DAD annotation files.
- **Label sets.** All systems are evaluated on an aligned set of 12 classes, shared by VLMs and segmentation engines (`harmonized` in the code). VLMs are also evaluated on the full DAD taxonomy of 42 classes (`dad`). The classes, their definitions, and the label mappings are in `configs/labels.yaml`.
- **Layout segmentation engines.** The outputs of MinerU, PP-Structure V3, Amazon Textract, and GROBID are read from CSV files and mapped to the aligned label set. Predictions of elements that DAD does not annotate, such as running headers and page numbers, are discarded. The line segments returned by GROBID are joined into regions.
- **VLMs.** Gemma 4 12B, GLM-4.6V-Flash 9B, InternVL3.5 8B, and Qwen3-VL 8B are run locally through [Ollama](https://ollama.com). Each page is rendered from the PDF at 200 dpi and resized to fit 1008 × 1344 pixels. The prompt (`vlmseg/vlm/prompts.py`) lists the target classes with their definitions and asks for a JSON array of labeled bounding boxes, with coordinates normalized to 0–1000. The raw answers are stored on disk, so a run can be interrupted and resumed. They are then parsed, and invalid outputs and discarded elements are counted.
- **Evaluation.** Predictions are matched one-to-one with the ground-truth regions of the same class. The code computes precision, recall, and F1 at IoU 0.5, AP@0.5 per class, mAP@0.5, and mAP@[0.5:0.95]. It also separates recognition from localization, and classifies the errors according to the structural error types of LED (missing, hallucination, size error, split, merge, misclassification, duplicate). Confidence intervals and paired comparisons between systems are obtained by bootstrap resampling of the articles.
- **Report.** The result tables are written in LaTeX and the figures in PDF. Two scripts add the analysis by region size and the qualitative figure.
- **Data.** The CSV files used in the evaluation, with the ground truth and the outputs of the four layout segmentation engines, are available [at this link](https://drive.google.com/drive/folders/18JScHYVzr9T6Xlxq-r-JduGH4PHz-wya?usp=sharing). The code reads them from `data/segm_engine_output`.

## Installation

Requirements:

- Python 3.13 or later.
- Ollama, to run the VLMs. The paper used Ollama 0.40.17.

### Code

```
git clone https://github.com/lmassai/vlmseg-bench.git
cd vlmseg-bench
pip install -r requirements.txt
```

### Models

```
ollama pull gemma4:12b-it-q4_K_M
ollama pull hf.co/ggml-org/GLM-4.6V-Flash-GGUF:Q4_K_M
ollama pull blaifa/InternVL3_5:8b
ollama pull qwen3-vl:8b-instruct-q8_0
```

### Data

Download the CSV files of the ground truth and of the four layout segmentation engines [at this link](https://drive.google.com/drive/folders/18JScHYVzr9T6Xlxq-r-JduGH4PHz-wya?usp=sharing). Put them in the folder `data/segm_engine_output` of the repository:

```
data/segm_engine_output/
├── ALL_DAD_ANNOTATIONS_ON_DAD_(GT).csv
├── ALL_MINERU_ANNOTATIONS_ON_DAD.csv
├── ALL_PPSTRUCTURE_ANNOTATIONS_ON_DAD.csv
├── ALL_TEXTRACT_ANNOTATIONS_ON_DAD.csv
└── ALL_GROBID_ANNOTATIONS_ON_DAD.csv
```

The pipeline also needs the PDF files of the articles, which are open access and can be downloaded from the publishers, and the annotation files of DAD, which can be downloaded from the [DAD repository](https://github.com/LivingSkyTechnologies/Dense_Article_Dataset_DAD):
```
git clone --filter=blob:none --sparse https://github.com/LivingSkyTechnologies/Dense_Article_Dataset_DAD data/DAD
cd data/DAD
git sparse-checkout set dad/annotations
cd ../..
```

The paths of all these files can be changed in `configs/default.yaml` (`paths`, `gt_csv`, and `tool_csv`).

## Run the pipeline

Run the following commands from the repository folder, in this order. All outputs are written to `work/`.

```
python -m vlmseg build-gt
python -m vlmseg convert-tools
python -m vlmseg run-vlm
python -m vlmseg build-vlm
python -m vlmseg evaluate
python -m vlmseg report
```
