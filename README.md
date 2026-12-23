# fastDigest

[![PyPI](https://img.shields.io/pypi/v/fastdigest.svg)](https://pypi.org/project/fastdigest/)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Build](https://github.com/moritzmucha/fastdigest/actions/workflows/build.yml/badge.svg)](https://github.com/moritzmucha/fastdigest/actions)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

***fastDigest*** is a Rust-powered Python extension module that provides a lightning-fast implementation of the [t-digest data structure and algorithm](https://github.com/tdunning/t-digest), offering a lightweight suite of online statistics for streaming and distributed data.

## Contents

- [Features](#features)
- [Installation](#installation)
  - [Installing from PyPI](#installing-from-pypi)
  - [Installing from source](#installing-from-source)
- [Usage](#usage)
  - [Initialization](#initialization)
  - [Mathematical functions](#mathematical-functions)
  - [Updating a TDigest](#updating-a-tdigest)
  - [Merging TDigest objects](#merging-tdigest-objects)
  - [Dict conversion](#dict-conversion)
  - [Migration](#migration)
- [Benchmarks](#benchmarks)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Features

- **Online statistics**: Estimate quantiles, the CDF, (conditional) mean, MAD, and more.
- **Updating**: Update a t-digest incrementally with streaming data or batches of large datasets.
- **Merging**: Merge many t-digests into one, enabling parallel compute operations such as map-reduce.
- **Serialization**: Transform t-digests to/from dict or binary format, or simply use the `pickle` module.
- **Easy API**: The *fastDigest* API is designed to be intuitive and to keep high overlap with popular libraries.
- **Blazing fast**: Rust-powered performance, up to hundreds of times faster than other Python implementations.

## Installation

### Installing from PyPI

Compiled wheels are available on PyPI. Simply install via pip:

```bash
pip install fastdigest
```

### Installing from source

Install Python 3.10+ and [Rust](https://rustup.rs), then download or clone this repository and open a terminal in its root directory.

Now, you can either:

- Directly build and install *fastDigest* in your active Python environment in a single step:

  ```bash
  pip install .
  ```

- Or use [uv](https://docs.astral.sh/uv/) to build a release wheel with the project's locked dependencies:

  ```bash
  uv run --locked maturin build --release
  ```

## Usage

The following examples are intended to give you a quick start. See the [API reference](./API.md) for the full documentation.

### Initialization

Simply call `TDigest()` to create a new instance, or use `TDigest.from_values` to directly create a digest of any sequence of numbers:

```python
from fastdigest import TDigest

digest = TDigest()
digest = TDigest.from_values([2.71, 3.14, 1.42])
```

### Mathematical functions

Estimate the value at the rank `q` using `quantile(q)`:

```python
digest = TDigest.from_values(range(1001))
print("99th percentile:", digest.quantile(0.99))
```

Or the inverse — use `cdf` to find the rank (cumulative probability) of a given value:

```python
print("cdf(990) =", digest.cdf(990))
```

Compute the arithmetic `mean`, or the `trimmed_mean` between two quantiles:

```python
data = list(range(11))  # numbers 1-10
data[-1] = 100_000  # extreme outlier
digest = TDigest.from_values(data)
print(f"        Mean: {digest.mean()}")
print(f"Trimmed mean: {digest.trimmed_mean(0.1, 0.9)}")
```

### Updating a TDigest

Use `batch_update` to merge a sequence of many values at once, or `update` to add one value at a time.

> **Note:** These methods are optimized for different use-cases and have different performance characteristics. See [API.md](./API.md#updating-a-tdigest) for details.

```python
digest = TDigest()
digest.batch_update([0, 1, 2])
digest.update(3)
```

Optionally specify weights in the second argument `w`:

```python
digest.update(4, 0.4)  # single weighted value
digest.batch_update([5, 6, 7], w=1.5)  # whole-batch weight
digest.batch_update([8, 9], [1.0, 2.0])  # per-value weights
```

Exponential decay gives older observations less influence as new values arrive. For long-running streams, you can [rescale weights in place](./API.md#selfrescale_weightsfactor--drop_underflowfalse) periodically to prevent overflow without visiting every centroid on each update.

### Merging TDigest objects

Use the `+` operator to create a new instance from two TDigests, or `+=` to merge in-place:

```python
digest1 = TDigest.from_values(range(20))
digest2 = TDigest.from_values(range(20, 51))
digest3 = TDigest.from_values(range(51, 101))

digest1 += digest2
merged_new = digest1 + digest3
```

The `merge_all` function offers an easy way to merge an iterable of many TDigests:

```python
from fastdigest import TDigest, merge_all

digests = [TDigest.from_values(range(i, i+10)) for i in range(0, 100, 10)]
merged = merge_all(digests)
```

### Dict conversion

Obtain a dictionary representation by calling `to_dict()` and load it into a new instance with `TDigest.from_dict`:

```python
from fastdigest import TDigest
import json

digest = TDigest.from_values(range(101))
td_dict = digest.to_dict()
print(json.dumps(td_dict, indent=2))
restored = TDigest.from_dict(td_dict)
```

### Migration

The *fastDigest* API is designed to be backward compatible with the *tdigest* Python library. Migrating is as simple as changing your `import` statement.

Dicts created by *tdigest* can also natively be used by *fastDigest*.

## Benchmarks

- *Task:* Construct a digest of 1,000,000 uniformly distributed random values and estimate their median (average of 10 consecutive runs).
- *Test environment:* Python 3.12.12, MacBook Pro (M4 Pro), macOS 15.7.2 Sequoia

| Library            | Time (ms) | Relative speed |
|--------------------|-----------|----------------|
| tdigest            | 9,773     | 1x             |
| pytdigest          | 66        | 148x           |
| **fastdigest**     | **20**    | **480x**       |

If you want to try it yourself, install *fastDigest* (and optionally [*tdigest*](https://github.com/CamDavidsonPilon/tdigest) and/or [*pytdigest*](https://github.com/protivinsky/pytdigest)) and run:

```bash
python benchmark.py
```

## License

*fastDigest* is licensed under the MIT License. See the LICENSE file for details.

## Acknowledgements

Credit goes to Ted Dunning for inventing the [t-digest](https://github.com/tdunning/t-digest). Special thanks to Andy Lok and Paul Meng for creating the [*tdigests*](https://github.com/andylokandy/tdigests) and [*tdigest*](https://github.com/MnO2/t-digest) Rust libraries, respectively, as well as to all [*PyO3* contributors](https://github.com/pyo3).
