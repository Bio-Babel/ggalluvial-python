# ggalluvial-python

[![PyPI](https://img.shields.io/pypi/v/ggalluvial-python)](https://pypi.org/project/ggalluvial-python/)

Python port of the R [**ggalluvial**](https://github.com/corybrunson/ggalluvial) alluvial-plot grammar of graphics.

The port mirrors ggalluvial's R API 1:1 on top of `ggplot2-python`, preserving stat/geom semantics, lode-guidance ordering, and the `alluvia`/`lodes` data-shape contract.

## Installation

```bash
pip install ggalluvial-python                # from PyPI
```

For local development:

```bash
git clone https://github.com/corybrunson/ggalluvial.git
cd ggalluvial
pip install -e ".[dev]"
```

## Documentation

```bash
pip install -e ".[docs]"
mkdocs serve
```

