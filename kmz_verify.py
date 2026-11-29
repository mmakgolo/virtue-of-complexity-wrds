"""Check the saved replication notebook, including the exact final seeds and outputs."""

import argparse
import base64
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageChops

from kmz_notebook import NOTEBOOK, section_items, snapshot
from kmz_run import TARGET, expected_shapes, load_run, read_block


FIGURES = tuple(f"figure_{number}" for number in range(7, 12))
SECTIONS = ("status", "headline", "readout", "table", "original_gap", "holdout_evidence",
            *FIGURES, "importance")


def _saved_cells(path):
    notebook = json.loads(Path(path).read_bytes())
    metadata = notebook["metadata"]["kmz_snapshot"]
    cells = {}
    for cell in notebook["cells"]:
        key = cell.get("metadata", {}).get("kmz_result")
        if key not in SECTIONS:
            continue
        if key in cells:
            raise ValueError(f"Duplicate notebook section {key}")
        outputs = cell.get("outputs", [])
        if not outputs or any(o["output_type"] != "display_data" for o in outputs):
            raise ValueError(f"Missing or failed result in {key}")
        # Notebook JSON accepts both a string and an array of strings for MIME data.
        cells[key] = [{mime: "".join(value) for mime, value in o["data"].items()}
                      for o in outputs]
    missing = set(SECTIONS) - cells.keys()
    if missing:
        raise ValueError(f"Notebook lacks result sections: {sorted(missing)}")
    return metadata, cells


def _png(payload):
    raw = base64.b64decode(payload, validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "PNG":
            raise ValueError("Expected a notebook PNG")
        return image.convert("RGB")


def _check_saved(metadata, cells):
    count = metadata["draws"]
    if metadata["target"] != TARGET or not 1 <= count <= TARGET:
        raise ValueError(f"Invalid saved draw count {count}")
    status_text = cells["status"][-1]["text/plain"]
    label = "complete" if count == TARGET else "partial"
    if status_text.count(f"{count:,} / {TARGET:,} draws · {label}") != 3:
        raise ValueError("The three exhibit families have inconsistent saved draw counts")
    readout = cells["readout"][0]["text/plain"]
    prefix = "Final" if count == TARGET else "Interim"
    if not readout.startswith(f"{prefix} comparison using {count:,} complete matched draws"):
        raise ValueError("The written comparison disagrees with the saved draw count")
    for key in FIGURES:
        outputs = cells[key]
        if len(outputs) != 4 or outputs[0]["text/plain"] != (
                f"Published Figure {key.split('_')[1]} · Kelly, Malamud and Zhou"):
            raise ValueError(f"Invalid published figure and replication pairing in {key}")
        _png(outputs[1]["image/png"])
        _png(outputs[3]["image/png"])
    return metadata


def verify_saved(path=NOTEBOOK):
    """Inspect the notebook as saved. An interim snapshot can pass this coverage check."""
    return _check_saved(*_saved_cells(path))


def _compare_saved(cells, result):
    for key in SECTIONS:
        actual = cells[key]
        expected = section_items(result, key)
        if len(actual) != len(expected):
            raise ValueError(f"Output count differs in {key}")
        for value, reference in zip(actual, expected):
            if value.keys() != reference.keys():
                raise ValueError(f"Output formats differ in {key}")
            for mime, content in reference.items():
                if value[mime] == content:
                    continue
                if mime == "image/png":
                    a, b = _png(value[mime]), _png(content)
                    if a.size == b.size and ImageChops.difference(a, b).getbbox() is None:
                        continue
                raise ValueError(f"Saved {key} ({mime}) differs from the checkpoint")


def verify_final(path=NOTEBOOK):
    """Return full-precision exhibit results after verifying every final notebook output."""
    import kmz_data

    metadata, cells = _saved_cells(path)
    if metadata.get("draws") != TARGET or metadata.get("target") != TARGET:
        raise ValueError(f"Saved notebook is at {metadata.get('draws', 0):,}/{TARGET:,} draws")
    _check_saved(metadata, cells)
    if not kmz_data.UPDATED_FILE.is_file():
        raise ValueError("The cached WRDS extension used for this run is missing")
    data, directory = load_run()
    status = json.loads((directory / "status.json").read_bytes())
    if (directory.name != metadata["input_id"] or status["state"] != "complete"
            or status["completed"] != TARGET or status["target"] != TARGET):
        raise ValueError("Coordinator and saved notebook have not finalized the same run")
    months, _, _, names = data
    shapes = expected_shapes(len(months), len(names))
    seeds = set()
    for block in sorted(directory.glob("block_*.npz")):
        ids, totals = read_block(block)
        if seeds.intersection(ids):
            raise ValueError(f"Duplicate checkpoint draws in {block.name}")
        seeds.update(ids)
        if totals.keys() != shapes.keys() or any(
                array.shape != shapes[key] or not np.isfinite(array).all()
                for key, array in totals.items()):
            raise ValueError(f"Incomplete exhibit statistics in {block.name}")
    if seeds != set(range(1, TARGET+1)):
        raise ValueError("Checkpoint seeds do not cover exactly 1 through 10,000")
    result = snapshot(data, directory)
    result["as_of"] = metadata["updated_utc"]
    _compare_saved(cells, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interim", action="store_true",
                        help="check saved interim exhibit coverage without requiring final draws")
    args = parser.parse_args()
    try:
        if args.interim:
            print(json.dumps(verify_saved(), indent=2))
        else:
            result = verify_final()
            print(f"Verified {result['draw_count']:,} draws, Table I, Figures 7–11 and the holdout.")
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(str(exc))
