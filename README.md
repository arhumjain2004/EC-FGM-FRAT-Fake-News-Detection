# EC-FGM-FRAT Fake News Detection

Research prototype for binary fake-news classification using fine-tuned BERT, with experiments in source metadata, retrieved evidence, and adversarial training.

> **Status:** Model training and saved-checkpoint evaluation are present. A deployed application is not included. The classifier does not independently verify claims.

## Problem and goals

The project studies BERT-based classification on FakeNewsNet-derived data and explores source metadata, retrieved fact-check evidence, and adversarial training. It fine-tunes pretrained BERT; BERT was not built from scratch. Labels are 0 = FAKE and 1 = REAL.

## Implemented variants

- **Text-only BERT:** bert-base-uncased and a two-class head.
- **BERT + source metadata:** the 768-dimensional BERT [CLS] vector plus a 12-feature source vector projected to 32 dimensions, then an MLP classifier.
- **BERT + evidence + source + retrieval confidence:** article representation (768), evidence (384→64), source features (12→32), and five retrieval-confidence features (5→16) form an 880-dimensional classifier input.
- **Adversarial variants:** FGM exists for text-only and evidence/source models. Evidence/source FGM uses clean and adversarial classification losses. Text-only v5 adds a feature-distance regularizer and is **FRAT-inspired**, not an exact reproduction of the base paper.

Source inputs are metadata and heuristics, not validated publisher-reliability scores. Evidence branches require local retrieval artifacts.

## Architecture

```mermaid
flowchart LR
    A[Article text] --> B[BERT encoder]
    B --> C[Article representation]
    D[Source metadata] --> E[Source encoder]
    F[Retrieved passages] --> G[Evidence encoder]
    H[Retriever scores] --> I[Confidence encoder]
    C --> J[Concatenate and classify]
    E --> J
    G --> J
    I --> J
    J --> K[FAKE / REAL]
```

## Data and preprocessing

Local data includes FakeNewsNet-derived PolitiFact and GossipCop records. Preprocessing maps fake to 0 and real to 1. The split script creates stratified 80/10/10 train/validation/test partitions with seed 42 and checks article-ID overlap.

Datasets, archives, generated features, and evidence indexes are not included. Obtain FakeNewsNet from its [official repository](https://github.com/KaiDMML/FakeNewsNet) and follow its terms and citation guidance. prepare_fakenewsnet.py merges four label CSVs (IDs, titles, URLs); it does not download data or retrieve article bodies. Training expects full text at data/processed/article_source_dataset.csv and splits under data/processed/splits/.

MultiFC-derived material is used in retrieval experiments. Its local copy and outputs are excluded; obtain it from the [dataset repository](https://github.com/p-karisani/domain-adaptation-datasets-for-fact-checking) and cite the [MultiFC paper](https://arxiv.org/abs/1909.03242). BuzzFeed-Webis and WELFake data are also local-only.

## Training methodology

Baseline scripts use Hugging Face bert-base-uncased, max length 256, batch size 2, gradient accumulation 4, 3 epochs, learning rate 3e-6, weight decay 0.01, warmup ratio 0.1, and seed 42, as recorded in saved configs. Checkpoint selection uses validation Macro-F1.

Text-only v5 applies FGM to shared word embeddings and adds clean/adversarial cross-entropy plus squared feature distance. Evidence/source FGM perturbs trainable BERT parameters and optimizes clean and adversarial cross-entropy; it has no v5 feature-distance term. Base reference: Qin and Zhang (2024), [“Boosting generalization of fine-tuning BERT for fake news detection”](https://doi.org/10.1016/j.ipm.2024.103745). Do not describe the project variants as exact reproductions.

## Saved evaluation results

Metrics come from saved JSON outputs. Precision, recall, and F1 are macro averages.

### FakeNewsNet-derived held-out split

| Model / split | Articles | Accuracy | Macro precision | Macro recall | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text-only BERT — test | 1,554 | 84.23% | 81.79% | 74.16% | 76.72% |
| BERT + source metadata — test | 1,554 | 84.17% | 81.23% | 74.61% | 76.94% |
| Evidence + source + FGM — validation only | 1,553 | 85.06% | 82.84% | 75.58% | 78.11% |

The first two rows use the same test split; their small difference does not establish a source-fusion benefit. The last row is validation performance, not a test result.

### Saved zero-shot text-only cross-dataset evaluations

| Model / target | Articles | Accuracy | Macro precision | Macro recall | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text-only baseline — BuzzFeed-Webis | 1,556 | 52.19% | 49.80% | 49.71% | 46.73% |
| Text-only baseline — WELFake | 71,351 | 52.31% | 52.90% | 52.60% | 51.20% |
| Text-only v5 FRAT-inspired — BuzzFeed-Webis | 1,556 | 76.67% | 53.41% | 50.47% | 46.20% |
| Text-only v5 FRAT-inspired — WELFake | 71,351 | 49.04% | 48.68% | 49.92% | 34.21% |

These runs use no labeled target-dataset adaptation. Results vary by target and class distribution; accuracy alone does not describe BuzzFeed performance. Metric JSONs contain class-wise scores and confusion matrices. External evidence-fusion outputs are marked experimental because embedding compatibility was not verified, so they are not shown as validated benchmark results.

## Repository layout

    models/        BERT, source, and evidence-fusion architectures
    preprocessing/ dataset preparation, splits, source features
    training/      baselines, FGM/FRAT-inspired methods, evaluators
    evaluation/    test and cross-dataset evaluators
    build_*/run_*  evidence indexing, retrieval, reranking utilities
    checkpoints/   small configs/scalers; weights remain local
    data/          local-only datasets, indexes, generated features
    results/       selected metrics and training histories

## Setup

The local environment used Python 3.12. requirements.txt lists imported packages but is not a pinned lockfile. Install the PyTorch build suitable for your CPU or CUDA setup.

Windows PowerShell:

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

The first use of bert-base-uncased downloads pretrained files from Hugging Face. See the [model card](https://huggingface.co/google-bert/bert-base-uncased).

## Training and evaluation

Run from the repository root with local data, features, and checkpoints present.

Create splits from prepared full-text data:

    python -m preprocessing.create_splits

Train the text-only baseline:

    python -m training.train_text_only_baseline

Evaluate its saved checkpoint:

    python -m training.evaluate_text_only_test --test-csv data/processed/splits/test.csv

Evidence/source training also needs local source features, evidence vectors, confidence arrays, and matching retrieval artifacts. Paths are defined in each script. No clean-environment run was performed for this repository preparation.

There is no standalone interactive inference CLI here. Evaluation scripts perform batch inference from prepared CSVs. A separate web application is not part of this repository.

## Reproducibility and limitations

- Datasets, derived article text, feature arrays, passages, indexes, and weights are excluded because of size, redistribution terms, and local-data handling. Existing local files remain on the original machine.
- Predictions cannot be reproduced from this repository alone without preparing data and supplying compatible checkpoints.
- Dependency versions are not fully pinned; the local virtual environment is not uploaded.
- The default split is stratified by label and article ID, not publisher. Publisher-held-out claims need a separate protocol.
- The classifier does not establish whether claims are true; confidence is not calibrated as factual certainty.
- No deployed application or production monitoring is included.
- Internal audit notes remain local because they contain machine-specific paths and experiment context.

## Future work

Add a versioned environment lockfile and dataset-preparation manifest; complete matched component ablations on identical splits; evaluate publisher-held-out and cross-dataset protocols with leakage checks; calibrate confidence and validate source features; add an inference interface after deployment work is complete.

## References

1. Qin, S. and Zhang, M. (2024). “Boosting generalization of fine-tuning BERT for fake news detection.” *Information Processing & Management*, 61(4), 103745. [DOI](https://doi.org/10.1016/j.ipm.2024.103745).
2. Shu, K., Mahudeswaran, D., Wang, S., Lee, D., and Liu, H. (2020). “FakeNewsNet: A Data Repository with News Content, Social Context, and Spatiotemporal Information for Studying Fake News on Social Media.” *Big Data*, 8(3), 171–188. [Paper](https://doi.org/10.1089/big.2020.0062) · [Dataset](https://github.com/KaiDMML/FakeNewsNet).
3. Augenstein, I. et al. (2019). “MultiFC: A Real-World Multi-Domain Dataset for Evidence-Based Fact Checking of Claims.” [Paper](https://arxiv.org/abs/1909.03242) · [Dataset](https://github.com/p-karisani/domain-adaptation-datasets-for-fact-checking).
4. Devlin, J. et al. (2018). “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.” [Paper](https://arxiv.org/abs/1810.04805) · pretrained model: [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased).
