"""Read a consistent checkpoint snapshot and render the notebook's result cells."""
import base64
import io
import json
import os
from pathlib import Path
import tempfile
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from kmz_exhibits import render_exhibits
from kmz_run import ROOT, TARGET, WORK, accepted_final, load_run, report_inputs, seed_digest, utc_now

NOTEBOOK = ROOT / "Kelly_Malamud_Zhou_WRDS.ipynb"


def snapshot(data=None, directory=None):
    if data is None:
        data, directory = load_run()
    inputs = report_inputs(data, directory)
    with plt.ioff():
        output = render_exhibits(**inputs)
    output["draw_count"] = inputs["draws"]
    cutoff = accepted_final(directory)
    output["original_target"] = TARGET
    if cutoff:
        output.update(cutoff)
    elif inputs["draws"] == TARGET:
        output.update(final_draws=TARGET, final_status="target_reached",
                      seed_sha256=seed_digest(range(1, TARGET+1)))
    output["as_of"] = cutoff["accepted_utc"] if cutoff else utc_now()
    output["input_id"] = directory.name
    for figure in output["figures"].values():
        plt.close(figure)  # Retain handles for explicit rendering in Jupyter.
    return output


def text_item(text):
    return {"text/plain": text}


def table_item(frame):
    return {"text/html": frame.to_html(na_rep="—", float_format=lambda x:f"{x:,.3f}"),
            "text/plain": frame.to_string(na_rep="—", float_format=lambda x:f"{x:,.3f}")}


def png_item(payload):
    return {"image/png": base64.b64encode(payload).decode("ascii")}


def readout(result):
    count = result["draw_count"]
    if not count:
        return "The deterministic linear benchmarks are available. The nonlinear comparison will appear after the first complete paired draw."
    table = result["table"]
    accepted = result.get("final_status") == "user_cutoff"
    prefix = "Final" if accepted or count == TARGET else "Interim"
    lines = [f"{prefix} comparison using {count:,} complete matched draws and 24 post-publication returns."]
    if accepted:
        lines.append(f"The run closed at the requested cutoff of {count:,} draws from an original plan of {TARGET:,}.")
    for T in (12,60,120):
        orig = table.loc[("Original WRDS",T,"Nonlinear ridge")]
        new = table.loc[("Post-publication WRDS",T,"Nonlinear ridge")]
        linear = table.loc[("Post-publication WRDS",T,"Linear ridge")]
        lines.append(f"T = {T:3d} months   Nonlinear R² {orig['R² (%)']:+.3f}% original and "
                     f"{new['R² (%)']:+.3f}% post-publication. Post-publication Sharpe "
                     f"{new['Sharpe']:.3f} nonlinear and {linear['Sharpe']:.3f} linear ridge.")
    post = table.xs("Post-publication WRDS")
    non = post.xs("Nonlinear ridge",level=1)
    lin = post.xs("Linear ridge",level=1)
    linear_leads = lin[["R² (%)", "Sharpe"]] > non[["R² (%)", "Sharpe"]]
    if linear_leads.all().all():
        lines.append("In 2024–2025, linear ridge had higher predictive R² and higher timing Sharpe "
                     "than nonlinear ridge at every training-window length.")
    else:
        lines.append(f"In 2024–2025, linear ridge had higher predictive R² in "
                     f"{linear_leads['R² (%)'].sum()} of 3 windows and higher timing Sharpe in "
                     f"{linear_leads['Sharpe'].sum()} of 3.")
    if accepted or count == TARGET:
        evidence = result["holdout_evidence"]
        include_zero = int(((evidence["95% low"] <= 0) & (evidence["95% high"] >= 0)).sum())
        if include_zero == len(evidence):
            lines.append("All six paired 95% intervals include zero. These two years leave the "
                         "longer-run ranking uncertain.")
        else:
            lines.append(f"{include_zero} of the six paired 95% intervals include zero.")
    lines.extend([
        "These 24 realized returns show how the fitted forecasts performed. The true conditional mean is unobserved.",
        "The holdout cannot separate any reduction in misspecification from the cost of estimating the extra coefficients.",
    ])
    return "\n".join(lines)


def section_items(result, key):
    if key == "status":
        return [text_item(f"Checkpoint snapshot {result['as_of']}  |  input and solver ID {result['input_id']}"),
                table_item(result["status"])]
    if key == "readout":
        return [text_item(readout(result))]
    if key.startswith("figure_"):
        number = int(key.split("_")[1])
        ref = result["reference_paths"][number]
        buf = io.BytesIO()
        result["figures"][number].savefig(buf,format="png",dpi=105,bbox_inches="tight",facecolor="white")
        return [text_item(f"Published Figure {number} · Kelly, Malamud and Zhou"),
                png_item(ref.read_bytes()),text_item("WRDS replication and 24-month post-publication test"),
                png_item(buf.getvalue())]
    return [table_item(result[key])]


def show(result, key):
    """Used by the interactive result cells."""
    for data in section_items(result, key):
        display(data, raw=True)


def refresh_notebook(data=None, directory=None, *, notebook_path=NOTEBOOK):
    """Refresh tagged outputs. Preserve notebook source, unrelated cells and metadata."""
    result = snapshot(data, directory)
    # Compute images first so the notebook is held only during the short update.
    template = json.loads(notebook_path.read_text(encoding="utf8"))
    keys = [c.get("metadata",{}).get("kmz_result") for c in template["cells"]]
    bundles = {key:section_items(result,key) for key in keys if key}
    for attempt in range(4):
        old = notebook_path.read_bytes()
        nb = json.loads(old)
        for cell in nb["cells"]:
            key = cell.get("metadata",{}).get("kmz_result")
            if not key or key not in bundles:
                continue
            # A user's edited cell keeps its own output until run interactively.
            if "".join(cell["source"]).strip() != f'show(result, "{key}")':
                continue
            cell["outputs"] = [dict(output_type="display_data",metadata={},data=b) for b in bundles[key]]
            cell["execution_count"] = None
        nb["metadata"]["kmz_snapshot"] = {"draws":result["draw_count"],"target":TARGET,
                                          "updated_utc":result["as_of"],"input_id":result["input_id"]}
        for key in ("original_target", "final_draws", "final_status", "seed_sha256", "accepted_utc"):
            if key in result:
                nb["metadata"]["kmz_snapshot"][key] = result[key]
        backend_log = WORK / result["input_id"] / "execution_backends.json"
        if backend_log.is_file():
            nb["metadata"]["kmz_snapshot"]["execution_backends"] = json.loads(backend_log.read_bytes())
        with tempfile.NamedTemporaryFile("w",dir=notebook_path.parent,suffix=".ipynb.tmp",
                                         encoding="utf-8",delete=False) as tmp:
            json.dump(nb,tmp,ensure_ascii=False,indent=1)
            temporary = Path(tmp.name)
        try:
            if notebook_path.read_bytes() == old:
                os.replace(temporary,notebook_path)
                return
        except PermissionError:
            time.sleep(.3*(attempt+1))
        finally:
            temporary.unlink(missing_ok=True)
    raise RuntimeError("Notebook was being edited during refresh. Checkpoint data are saved.")
