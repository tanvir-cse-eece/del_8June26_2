# Data Sources and Usage

Verified on June 8, 2026.

## WIDEFT

- Record: https://zenodo.org/records/4116383
- Paper: https://arxiv.org/abs/2108.01878
- License: CC BY 4.0
- Content used: real `.sc16` WiFi, Bluetooth, and other device bursts.
- Full archive: about 1.96 GB compressed.
- 10% rule: exactly 10 of the 100 bursts for each of 147 device identities.

The downloader uses HTTP range requests against the ZIP and fetches only the
selected burst members. Labels are protocol/vendor/device paths.

## INRIA PLA

- Record: https://zenodo.org/records/18268648
- DOI: https://doi.org/10.5281/zenodo.18268648
- License: CC BY 4.0
- Content used: raw complex64 I/Q captures from 12 COTS devices.
- Release date: January 17, 2026.
- 10% rule: deterministic selection of 10% of non-overlapping windows from
  every device capture.

Each device has one long recording. Train/validation/test windows are separated
temporally, but they still originate from the same recording. This limitation
must be stated in the paper.

## Fraunhofer FKIE Real Evaluation Captures

- Part I: https://fordatis.fraunhofer.de/handle/fordatis/460
- Part II: https://fordatis.fraunhofer.de/handle/fordatis/461
- Paper: https://arxiv.org/abs/2510.23186
- Content used: `basak.zip`, `vuorenmaa.zip`, and `iqengine.zip`.
- Content excluded: `synthetic.zip`.
- 10% rule: five of 50 bursts per protocol class, or three of 30 for RFD900p.

Licenses are inherited from the underlying sources and are not uniform:

- Vuorenmaa drone captures: CC BY 4.0.
- Basak Drone RF Dataset: CC BY-NC 4.0.
- IQEngine captures: per-capture licensing; the FKIE record notes one RFD900p
  source with unknown license.

For a public artifact or commercial reuse, review the source-specific licenses.
For the paper, cite both the FKIE record and the underlying datasets.

## Dataset Integrity

Each preparation run writes a JSON manifest containing:

- source URLs and declared checksums where available;
- selected capture names or window indices;
- requested and realized fractions;
- class maps and split counts;
- output SHA-256.

Do not claim that the three sources share identical collection conditions. The
research question is whether one encoder can learn useful representations
across heterogeneous real RF domains, not whether the datasets are directly
interchangeable.

