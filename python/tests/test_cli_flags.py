"""CLI flag parsing for MapAnything skip aliases."""

from __future__ import annotations

import argparse

from dashsplat.cli import add_skip_mapanything_flags, skip_mapanything


def _parse(*argv: str) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    add_skip_mapanything_flags(p)
    return p.parse_args(list(argv))


def test_no_torch_skips_mapanything():
    args = _parse("--no-torch")
    assert args.no_torch is True
    assert args.no_mlx is False
    assert skip_mapanything(args) is True


def test_no_mlx_deprecated_alias_still_skips():
    args = _parse("--no-mlx")
    assert args.no_mlx is True
    assert args.no_torch is False
    assert skip_mapanything(args) is True


def test_either_flag_skips_when_both_passed():
    args = _parse("--no-torch", "--no-mlx")
    assert skip_mapanything(args) is True


def test_default_does_not_skip():
    args = _parse()
    assert skip_mapanything(args) is False
