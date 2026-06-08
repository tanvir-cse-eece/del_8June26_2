# Research Basis as of June 8, 2026

## MARSCON 2026

Official page:
https://r10.ieee.org/bd-aps-mtts/marscon/

- Final submission deadline: June 8, 2026.
- Conference: August 13-14, 2026.
- Initial manuscript: blinded IEEE double-column PDF.
- Length: 4-6 pages including references.
- Relevant scope: RF systems, 5G/6G, IoT, wireless communications, sensors,
  interference, and emerging applications.

Because the deadline is June 8, a valid submission requires completed
experiments and a finished blinded paper on that date. This repository does
not fabricate measurements to satisfy that deadline.

## Current Technical Context

The design is informed by the following primary sources:

- Generalizable and Interpretable RF Fingerprinting with Shapelet-Enhanced
  Large Language Models, arXiv:2602.03035, February 2026.
- Dynamic and Open-Set RF Fingerprinting and Localization in Crowded Indoor
  Environments through Contrastive CSI Learning, arXiv:2605.15593, May 2026.
- CrossRF: A Domain-Invariant Deep Learning Approach for RF Fingerprinting,
  arXiv:2505.18200, May 2025.
- Approaching Domain Generalization with Embeddings for Robust Discrimination
  and Recognition of RF Communication Signals, arXiv:2510.23186, October 2025.
- A Large-Scale Dataset and Reproducible Framework for RF Fingerprinting on
  IEEE 802.11g Same-Model Devices, arXiv:2511.07770, November 2025.
- On the Domain Generalizability of RF Fingerprints Through Multifractal
  Dimension Representation, arXiv:2402.10044.

## Defensible Contribution

The repository supports a paper with four concrete contributions:

1. A deterministic real-only 10% benchmark spanning device fingerprinting and
   protocol recognition.
2. A shared spectral-temporal encoder with source-specific classification
   heads, avoiding invalid label merging.
3. Physics-consistent phase/time augmentations and supervised contrastive
   regularization across real captures.
4. Reproducible L4 utilization tuning and open metric export without a hosted
   experiment tracker.

The strongest claims depend on the ablation and transfer results listed in
`paper/experiment_plan.md`.

