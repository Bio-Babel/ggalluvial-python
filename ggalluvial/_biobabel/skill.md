---
name: use-ggalluvial
description: Use when building alluvial / Sankey-style / parallel-sets / bump-chart diagrams that connect categorical strata across a sequence of axes with ggplot2_py — not for plain bar/scatter plots or general graph layouts.
---

# ggalluvial

Python port of R's `ggalluvial` (v0.12.6), extending `ggplot2_py` with the
alluvial-diagram grammar of graphics: variable-width ribbons ("alluvia")
connecting categorical "strata" at multiple axes.

**For R users:** the Python API mirrors R 1:1 (36 R exports, same function
and parameter names). The one intentional adaptation: R's non-standard
evaluation (bare column names) becomes explicit string column names —
`aes(x='survey', stratum='response', alluvium='subject')` instead of
`aes(x = survey, stratum = response, alluvium = subject)`.

**For Python users:** ggalluvial adds three new `stat_*`/`geom_*` layer
families (`stratum`, `flow`, `alluvium`, plus `geom_lode`) on top of
`ggplot2_py`. Layers are combined with `+` exactly like any other
`ggplot2_py` geom.

## When to use / when not to use

Use ggalluvial when you need to show how a categorical population splits,
recombines, or migrates across an ordered sequence of categorical axes
(surveys over time, admissions by department and gender, curricula across
semesters). Do **not** reach for it for a single-axis bar/pie chart (plain
`ggplot2_py` is simpler), for arbitrary graph/network layouts (ggalluvial
only orders alluvia along a linear axis sequence), or for interactive
Sankey diagrams (output is static `grid_py` grobs).

## Entry points

- `to_lodes_form` / `to_alluvia_form` — reshape data between wide ("alluvia",
  one row per subject) and long ("lodes", one row per subject-axis pair)
  form; `is_alluvia_form` / `is_lodes_form` validate a shape without
  reshaping.
- `geom_alluvium`, `geom_flow`, `geom_lode`, `geom_stratum` — the layer
  constructors used directly in a `ggplot()` call (each has a matching
  `stat_*` that can be paired with a different geom, e.g. `geom_text`).
- `load_majors()` / `load_vaccinations()` (or `gga.majors` / `gga.vaccinations`)
  — bundled example datasets used throughout the tutorials.

## Quick reference

```python
import ggalluvial as gga
from ggplot2_py import ggplot, aes, scale_x_discrete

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
```

For more: `biobabel.describe_package(import_name="ggalluvial")`.
