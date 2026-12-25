#!/usr/bin/env python3
"""Build a route-C native model shim: native DeepSeek-V4 config + MemT memory geometry.

Route C C-a runs a native-named DeepSeek-V4 checkpoint (for example the official
low-precision ``DeepSeek-V4-Flash-0731``) through SGLang's native model loader
and mounts the BF16 MemT memory with :mod:`memt_sglang.route_c`.  The native
loader needs a ``config.json`` it already understands; MemT only needs the
``memt`` block from the MemT checkpoint config.  This tool produces that shim
directory without copying weights:

* reads ``<native-model>/config.json`` and adds the ``memt`` object from
  ``--memt-config`` (the native architecture, ``quantization_config`` and all
  other fields are kept verbatim);
* links (default) or copies every other entry of the native checkpoint into
  ``--output-dir`` (safetensors shards, index and tokenizer files);
* writes the merged ``config.json`` as the only new regular file.

It only needs the standard library.  The resulting directory can be passed to
SGLang as ``--model-path`` for the route-C C-a profile in ``docs/ascend_a5.md``.

Example::

    python inference/tools/route_c_native_shim.py \
        --native-model /models/DeepSeek-V4-Flash-0731 \
        --memt-config /models/MemT-1.0-Flash/config.json \
        --output-dir /models/route-c/model-ca
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REQUIRED_NATIVE_FIELDS = ("hidden_size",)


def build_native_shim(
    native_model,
    memt_config,
    output_dir,
    *,
    copy: bool = False,
    quiet: bool = False,
) -> dict:
    """Create ``output_dir`` as ``native_model`` + the MemT ``memt`` block.

    Returns a small summary dict.  ``config.json`` is rewritten; every other
    entry is linked (or copied with ``copy=True``) from the native checkpoint.
    """
    source = Path(native_model)
    destination = Path(output_dir)
    if not (source / "config.json").is_file():
        raise ValueError(f"Native model directory has no config.json: {source}")
    if destination.resolve() == source.resolve():
        raise ValueError("output-dir must differ from the native model directory")
    if destination.exists() and any(destination.iterdir()) and not _only_shim(destination):
        raise ValueError(
            f"output-dir is not empty and is not a previous shim: {destination} "
            "(pass a new directory)"
        )

    native = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if not isinstance(native, dict):
        raise ValueError("native config.json must be a JSON object")
    memt_raw = json.loads(Path(memt_config).read_text(encoding="utf-8"))
    memt = memt_raw.get("memt") if isinstance(memt_raw, dict) else None
    if not isinstance(memt, dict):
        raise ValueError(f"{memt_config} has no 'memt' object (not a MemT config)")
    missing = [field for field in REQUIRED_NATIVE_FIELDS if field not in native]
    if missing:
        raise ValueError(f"native config.json lacks required fields: {missing}")

    destination.mkdir(parents=True, exist_ok=True)
    linked = copied = 0
    for entry in sorted(source.iterdir()):
        if entry.name == "config.json":
            continue
        target = destination / entry.name
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)
        if copy:
            if entry.is_dir():
                shutil.copytree(entry, target)
            else:
                shutil.copy2(entry, target)
            copied += 1
        else:
            target.symlink_to(entry.resolve())
            linked += 1

    shim = dict(native)
    shim["memt"] = memt
    (destination / "config.json").write_text(
        json.dumps(shim, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = {
        "output_dir": str(destination),
        "native_model": str(source),
        "architectures": shim.get("architectures"),
        "model_type": shim.get("model_type"),
        "quantization_config": shim.get("quantization_config"),
        "memt_layers": memt.get("layers"),
        "linked_entries": linked,
        "copied_entries": copied,
    }
    if not quiet:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def _only_shim(directory: Path) -> bool:
    """True when ``directory`` looks like a previous shim (re-runnable)."""
    return (directory / "config.json").is_file() and "memt" in json.loads(
        (directory / "config.json").read_text(encoding="utf-8")
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="route_c_native_shim",
        description=(
            "Create a route-C model directory: native DeepSeek-V4 config.json plus "
            "the MemT `memt` block, with the native checkpoint entries linked/copied."
        ),
    )
    parser.add_argument("--native-model", required=True, help="native checkpoint directory")
    parser.add_argument(
        "--memt-config",
        required=True,
        help="MemT config.json containing the `memt` block (e.g. MemT-1.0-Flash/config.json)",
    )
    parser.add_argument("--output-dir", required=True, help="shim directory to create")
    parser.add_argument(
        "--copy",
        action="store_true",
        help="copy the native checkpoint entries instead of symlinking them",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress the summary")
    return parser


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        build_native_shim(
            args.native_model,
            args.memt_config,
            args.output_dir,
            copy=args.copy,
            quiet=args.quiet,
        )
    except (OSError, ValueError) as exc:
        print(f"route_c_native_shim: ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
