# Dynamic Recommender Systems

<p align="center">
  <b>Temporal graph models for recommender systems</b><br/>
  Benchmarking dynamic graph architectures against sequential and static graph recommenders.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Task-Recommendation-6A5ACD" alt="Recommendation">
  <img src="https://img.shields.io/badge/Graphs-Temporal-228BE6" alt="Temporal Graphs">
</p>

---

## Overview

This repository contains a comparative study of temporal graph models for recommender systems. The project investigates how temporal information, dynamic node representations, and memory mechanisms affect recommendation quality under a unified evaluation protocol.

## Models

| Category | Models |
| --- | --- |
| Sequential recommendation | SASRec |
| Graph collaborative filtering | LightGCN |
| Temporal graph models | TGN, GraphMixer, DyGFormer |

---

## Evaluation

Experiments are conducted on MovieLens-1M and LastFM under a unified evaluation framework.

- Global Temporal Split (GTS) for timestamped interactions
- Full-catalog ranking
- Filtering previously seen items
- Recall@K, NDCG@K, Coverage@K
- Multiple test holdouts and 95% confidence intervals

---

## Research directions

- Comparison of temporal graph and sequential architectures
- Trainable node representations
- Temporal memory and message aggregation mechanisms
- Memory update frequency and training strategies
- Loss landscape analysis

---

## Tech stack

| Area | Tools |
| --- | --- |
| Deep learning | PyTorch, PyTorch Geometric |
| Configuration | Hydra, OmegaConf |
| Hyperparameter optimization | Optuna |
| Experiment tracking | ClearML |
| Data processing | NumPy, pandas, SciPy |

---

## Project status

The project is an ongoing study of temporal graph architectures for recommendation, with a focus on consistent evaluation protocols and architectural ablations.