# ggalluvial-python

Python port of the R **ggalluvial** package (v0.12.6).

`ggalluvial-python` extends `ggplot2_py` with the alluvial-diagram grammar of
graphics: variable-width ribbons connecting strata at multiple categorical
axes, suitable for visualising multidimensional or repeated-measures
categorical data.

## Installation

The package is part of the Bio-Babel ecosystem. Editable install:

```bash
pip install -e ggalluvial-python
```

Runtime dependencies — `numpy`, `pandas`, `scipy`, `pyarrow`, `ggplot2_py`,
and `rgrid-python` (`grid_py`) — are pulled in automatically.

## Quick start

```python
import ggalluvial as gga
from ggplot2_py import ggplot, aes, scale_x_discrete

# Use the bundled `vaccinations` dataset.
df = gga.load_vaccinations()

p = (
    ggplot(
        df,
        aes(x="survey", stratum="response", alluvium="subject",
            y="freq", fill="response"),
    )
    + scale_x_discrete(expand=(0.1, 0.1))
    + gga.geom_flow()
    + gga.geom_stratum(alpha=0.5)
)
p
```

## What's exposed

- 7 ggproto-equivalent classes: `StatStratum`, `StatFlow`, `StatAlluvium`,
  `GeomStratum`, `GeomFlow`, `GeomLode`, `GeomAlluvium`.
- 7 layer factories: `stat_*` and `geom_*`.
- 10 lode-guidance functions: `lode_zigzag`, `lode_zagzig`, `lode_forward`,
  `lode_rightward`, `lode_backward`, `lode_leftward`, `lode_frontback`,
  `lode_rightleft`, `lode_backfront`, `lode_leftright`.
- 4 active alluvial-data shape helpers: `is_lodes_form`, `is_alluvia_form`,
  `to_lodes_form`, `to_alluvia_form` — plus 5 deprecated R-name aliases.
- Helpers: `self_adjoin`, `positions_to_flow`, `data_to_alluvium`.
- 2 bundled datasets: `gga.majors`, `gga.vaccinations` (and the matching
  `load_majors()` / `load_vaccinations()` constructors).

The full surface and signatures are documented in [API Reference](api.md).

## Tutorials

- [Alluvial plots in ggplot2-python](tutorials/ggalluvial.ipynb) — port of
  the primary R vignette.
- [Labelling strata, lodes and flows](tutorials/labels.ipynb) — port of
  `vignettes/labels.rmd`.
- [The order of the rectangles](tutorials/order-rectangles.ipynb) — port
  of `vignettes/order-rectangles.rmd`.

## R parity

The port preserves the R public surface 1:1 (36 R exports; the only
intentional adaptation is replacing R's NSE bare-name column references
with explicit string column names, matching the `ggplot2_py` / `ggrepel_py`
precedent).
