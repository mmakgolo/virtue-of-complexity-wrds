"""Check the saved replication notebook, including the exact final seeds and outputs."""

import argparse
import base64
import io
import json
from pathlib import Path
import sys

from PIL import Image, ImageChops

from kmz_notebook import NOTEBOOK, section_items, snapshot
from kmz_run import TARGET, accepted_final, load_run, seed_digest, verify_blocks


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
    final_status = metadata.get("final_status")
    if final_status not in (None, "user_cutoff", "target_reached"):
        raise ValueError("Unrecognized notebook final status")
    accepted = final_status == "user_cutoff"
    if final_status:
        if (metadata.get("original_target") != TARGET or metadata.get("final_draws") != count
                or (count < TARGET) != accepted
                or metadata.get("seed_sha256") != seed_digest(range(1, count+1))):
            raise ValueError("Saved final metadata disagrees with its seed coverage or original plan")
    status_text = cells["status"][-1]["text/plain"]
    label = "final at user cutoff" if accepted else "complete" if count == TARGET else "partial"
    if status_text.count(f"{count:,} / {TARGET:,} draws · {label}") != 3:
        raise ValueError("The three exhibit families have inconsistent saved draw counts")
    readout = cells["readout"][0]["text/plain"]
    prefix = "Final" if accepted or count == TARGET else "Interim"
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
    _check_saved(metadata, cells)
    count = metadata["draws"]
    accepted = metadata.get("final_status") == "user_cutoff"
    if count != TARGET and not accepted:
        raise ValueError(f"Saved notebook is still interim at {count:,}/{TARGET:,} draws")
    if not kmz_data.UPDATED_FILE.is_file():
        raise ValueError("The cached WRDS extension used for this run is missing")
    data, directory = load_run()
    status = json.loads((directory / "status.json").read_bytes())
    state = "final_at_user_cutoff" if accepted else "complete"
    if (directory.name != metadata["input_id"] or status["state"] != state
            or status["completed"] != count or status["target"] != TARGET):
        raise ValueError("Coordinator and saved notebook have not finalized the same run")
    cutoff = accepted_final(directory)
    if accepted != bool(cutoff):
        raise ValueError("Saved notebook and checkpoint have different final status")
    if cutoff and (metadata["updated_utc"] != cutoff["accepted_utc"] or any(
            metadata.get(key) != value or status.get(key) != value for key, value in cutoff.items())):
        raise ValueError("Notebook metadata and run status differ from the cutoff receipt")
    digest = verify_blocks(data, directory, count)
    if metadata.get("seed_sha256", digest) != digest:
        raise ValueError("Saved final seed digest differs from the checkpoint")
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
