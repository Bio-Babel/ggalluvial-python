"""Expose tutorials/*.ipynb under docs/tutorials/ for mkdocs builds.

The canonical <r_name>-python layout keeps tutorial notebooks at
tutorials/ (the distribution artifact listed in pyproject.toml) while
mkdocs reads from docs/. This pre-build hook ensures
docs/tutorials is a directory symlink pointing at ../tutorials so a
notebook is edited in exactly one place and its rendered outputs (now
embedded by `jupyter nbconvert --execute --inplace`) are immediately
visible to mkdocs-jupyter.

docs/tutorials is declared in .gitignore and is managed exclusively by
this hook -- on each build the symlink is repaired if missing, and any
stale directory copy is removed.

Filesystem-driven, not flag-driven: when tutorials/ is missing or holds
no .ipynb files, this hook is a no-op. Safe to keep registered in
packages ported without tutorials.
"""

from __future__ import annotations

import shutil
from pathlib import Path

_LINK_TARGET = Path("..") / "tutorials"


def _stage_tutorials(config) -> None:
    docs_dir = Path(config["docs_dir"])
    src = docs_dir.parent / "tutorials"
    dest = docs_dir / "tutorials"

    if not src.is_dir() or not any(p.suffix == ".ipynb" for p in src.iterdir()):
        if dest.is_symlink() or dest.is_file():
            dest.unlink()
        elif dest.is_dir():
            shutil.rmtree(dest)
        return

    if dest.is_symlink():
        if Path(dest.readlink()) == _LINK_TARGET:
            return
        dest.unlink()
    elif dest.is_dir():
        shutil.rmtree(dest)
    elif dest.is_file():
        dest.unlink()
    dest.symlink_to(_LINK_TARGET, target_is_directory=True)


def on_pre_build(config, **kwargs) -> None:
    _stage_tutorials(config)


def on_serve(server, config, builder, **kwargs):
    src = Path(config["docs_dir"]).parent / "tutorials"
    if src.is_dir():
        server.watch(str(src))
    return server
