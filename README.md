# Project 27 — PyCharm + Google Colab Workflow

## Core development rule
- **PyCharm (Windows, CPU):** primary development environment. Use it for writing and debugging code, Git, dataset metadata audits, manifest creation, video inspection/decoding, preprocessing, CPU-compatible landmark extraction, unit tests, and small smoke tests.
- **Google Colab (GPU):** compute environment for GPU-heavy model training and experiments (CNNs, BiLSTM, TCN, Transformer, ST-GCN, multimodal fusion, CTC where GPU-supported).
- **Git:** the shared source of truth. Develop in PyCharm, commit and push; clone/pull the same repository in Colab. Do not maintain separate code copies.
- **Google Drive:** optional persistent storage for datasets, checkpoints and reports. It is not the primary development environment.

## Suggested flow
1. Create/open this project in PyCharm and create a Python virtual environment.
2. Install local CPU dependencies from `requirements-local-cpu.txt`.
3. Develop and test CPU-side pipeline components locally.
4. Commit and push changes to your Git repository.
5. Open `notebooks/Colab_GPU_Worker.ipynb` in Colab, select a GPU runtime, clone your Git repository, and run the GPU checks.
6. Pull the latest code in Colab before experiments; save checkpoints/results to persistent storage (e.g. Drive).
7. Record configs, commit hash, dataset split manifest and GPU details for every experiment.

## Important project rules
- Use task-appropriate datasets; do not force all tasks onto one dataset.
- Keep ASL, ISL and TSL vocabularies and evaluation protocols separate unless running an explicitly designed transfer-learning experiment.
- Split by signer where metadata supports it. Do not guess signer IDs or claim signer-independent results without a valid signer-disjoint split.
- Audit labels, signer IDs, annotations, licence and storage size before downloading/extracting.
- Keep the approximate 50 GB budget inclusive of source files, extracted data, processed caches and checkpoints.
- Profile the pipeline; do not assume decoding is the bottleneck until measured.

## Current first model candidate
For isolated ISL sign recognition:
video -> sampled frames -> ResNet18 RGB features + hand/body landmark features -> feature fusion -> BiLSTM -> sign classifier.

First establish an RGB-only baseline, then add landmarks and compare RGB-only, keypoints-only and fused models.
