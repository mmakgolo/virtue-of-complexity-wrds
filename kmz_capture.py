"""Freeze the requested 6,000-draw report while the 10,000-draw run continues."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from kmz_notebook import NOTEBOOK, refresh_notebook, snapshot
from kmz_run import BLOCK, TARGET, WORK, atomic_json, block_path, load_run, utc_now
from kmz_verify import SECTIONS, _compare_saved, _saved_cells, verify_saved


REPORT = WORK / "prelim_report"
MILESTONE = 6000
INPUT_ID = "7d3eddb72f45742142248c72"


def node(path):
    return json.loads(path.read_bytes())


def check_snapshot(path, count, input_id):
    m = verify_saved(path)
    if (m["draws"], m["target"], m["input_id"]) != (count, TARGET, input_id):
        raise ValueError(f"Wrong draw count or input ID in {path}")
    _, cells = _saved_cells(path)
    for key in SECTIONS:
        if key in {"status", "readout"} or key.startswith("figure_"):
            continue
        if not all(cells[key][0].get(mime) for mime in ("text/plain", "text/html")):
            raise ValueError(f"Missing rendered table in {key}")
    return m


def save_boundary(directory, report, count):
    """Keep partial-block bytes; completed 32-seed blocks are immutable under save_draw."""
    boundary = report / f"boundary_{count}"
    if boundary.is_dir():
        return True
    full, partial, ids = [], {}, set()
    for file in sorted(directory.glob("block_*.npz")):
        with file.open("rb") as stream:
            with np.load(stream, allow_pickle=False) as arr:
                seeds = arr["seeds"].tolist()
            if not seeds or len(set(seeds)) != len(seeds) or ids.intersection(seeds):
                raise ValueError(f"Duplicate or empty seed set in {file}")
            if any(block_path(directory, seed) != file or not 1 <= seed <= TARGET for seed in seeds):
                raise ValueError(f"Invalid seed identity in {file}")
            ids.update(seeds)
            if len(seeds) == BLOCK:
                full.append(file.name)
            else:
                stream.seek(0)
                partial[file.name] = stream.read()
    if len(ids) != count:
        return False   # The live writer advanced; the 6,000-draw notebook is still available.
    with tempfile.TemporaryDirectory(dir=report) as tmp:
        staged = Path(tmp) / "capture"
        staged.mkdir()
        for name, raw in partial.items():
            (staged / name).write_bytes(raw)
        atomic_json(staged / "manifest.json", {
            "input_id":directory.name, "draws":count, "captured_utc":utc_now(),
            "full_blocks":full, "partial_sha256":{
                name: hashlib.sha256(raw).hexdigest() for name,raw in partial.items()},
            "seeds_sha256": hashlib.sha256(np.array(sorted(ids),dtype="<i4").tobytes()).hexdigest(),
        })
        try:
            staged.rename(boundary)
        except FileExistsError:
            pass   # The publisher and the report observer can arrive together.
    return True


def preserve_request(directory, count, request):
    """Coordinator-side recovery copy for a registered request on subsequent launches."""
    specification = node(request)
    if specification == {"draws":count, "input_id":directory.name}:
        if not save_boundary(directory, request.parent, count):
            raise ValueError("Saved block count disagrees with checkpoint publication")


def stage_boundary(directory, boundary, stage, count):
    manifest = node(boundary / "manifest.json")
    if (manifest["input_id"],manifest["draws"]) != (directory.name,count):
        raise ValueError("Numeric snapshot belongs to different inputs or a different count")
    staged = stage / directory.name
    staged.mkdir()
    ids = set()
    for name in [*manifest["full_blocks"], *manifest["partial_sha256"]]:
        if name != Path(name).name or not name.startswith("block_") or not name.endswith(".npz"):
            raise ValueError("Invalid checkpoint block name")
        partial = name in manifest["partial_sha256"]
        raw = ((boundary if partial else directory) / name).read_bytes()
        if partial and hashlib.sha256(raw).hexdigest() != manifest["partial_sha256"][name]:
            raise ValueError(f"Archived partial block changed: {name}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as arr:
            seeds = arr["seeds"].tolist()
        if (not partial and len(seeds) != BLOCK) or ids.intersection(seeds):
            raise ValueError(f"Invalid block membership in {name}")
        ids.update(seeds)
        (staged / name).write_bytes(raw)
    checksum = hashlib.sha256(np.array(sorted(ids), dtype="<i4").tobytes()).hexdigest()
    if len(ids) != count or checksum != manifest["seeds_sha256"]:
        raise ValueError("Saved boundary reconstructs a different seed set")
    return staged


def freeze(directory, report, count, notebook, data, raw=None):
    """Verify a published snapshot or reconstruct one from the exact numeric boundary."""
    dest = report / f"snapshot_{count}.ipynb"
    boundary = report / f"boundary_{count}"
    with tempfile.TemporaryDirectory(dir=report) as tmp:
        stage = Path(tmp)
        candidate = stage / dest.name
        staged = stage_boundary(directory, boundary, stage, count) if boundary.is_dir() else None
        if raw is None:
            if staged is None:
                raise RuntimeError("No exact rendered or recoverable numeric snapshot is available")
            shutil.copyfile(notebook, candidate)
            refresh_notebook(data, staged, notebook_path=candidate)
        else:
            candidate.write_bytes(raw)
        metadata = check_snapshot(candidate, count, directory.name)
        # Rebuild every table and image to catch stale or edited result-cell outputs.
        if staged is not None:
            rebuilt = snapshot(data, staged)
            rebuilt["as_of"] = metadata["updated_utc"]
            _compare_saved(_saved_cells(candidate)[1], rebuilt)
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if dest.is_file():
            check_snapshot(dest, count, directory.name)
            if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
                raise ValueError(f"A different verified snapshot already exists at {dest}")
        else:
            candidate.rename(dest)
        atomic_json(report / f"snapshot_{count}.json", {
            "draws":count, "input_id":directory.name, "notebook_sha256":digest,
            "frozen_utc":utc_now(), "snapshot_utc":metadata["updated_utc"],
            "origin":"published notebook" if raw is not None else "reconstructed numeric boundary",
            "numeric_rebuild_verified":staged is not None,
        })
    return dest


def capture(data, directory, report=REPORT, count=MILESTONE, notebook=NOTEBOOK):
    report.mkdir(parents=True, exist_ok=True)
    output = report / f"snapshot_{count}.ipynb"
    receipt = output.with_suffix(".json")
    if output.is_file():
        check_snapshot(output, count, directory.name)
        if receipt.is_file():
            r = node(receipt)
            if (r["draws"],r["input_id"],r["notebook_sha256"]) != (
                    count,directory.name,hashlib.sha256(output.read_bytes()).hexdigest()):
                raise ValueError("Frozen snapshot disagrees with its receipt")
            return output
        return freeze(directory, report, count, notebook, data, output.read_bytes())
    atomic_json(report / f"boundary_{count}.request.json", {"draws":count,"input_id":directory.name})
    seen = None
    boundary_time = None
    while True:
        status = node(directory / "status.json")
        done = status["completed"]
        if status["target"] != TARGET or not 0 <= done <= TARGET:
            raise ValueError("Invalid live coordinator status")
        if done // 250 != seen:
            print(f"{utc_now()} · {done:,} saved · waiting for {count:,}", flush=True)
            seen = done // 250
        if done >= count:
            if done == count:
                save_boundary(directory, report, count)
                if boundary_time is None:
                    boundary_time = time.monotonic()
            raw = notebook.read_bytes()
            meta = json.loads(raw)["metadata"]["kmz_snapshot"]
            if meta["input_id"] != directory.name:
                raise ValueError("Notebook belongs to a different run")
            if meta["draws"] == count:
                return freeze(directory, report, count, notebook, data, raw)
            if (done > count or status["state"] == "stopped"
                    or (boundary_time is not None and time.monotonic()-boundary_time > 120)):
                return freeze(directory, report, count, notebook, data)
        time.sleep(1 if done >= count-15 else 20)


if __name__ == "__main__":
    data, checkpoint = load_run()
    if checkpoint.name != INPUT_ID:
        raise RuntimeError(f"Expected input ID {INPUT_ID}, got {checkpoint.name}")
    frozen = capture(data, checkpoint)
    print(f"{utc_now()} · verified {MILESTONE:,} draws · {frozen}", flush=True)
