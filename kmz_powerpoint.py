"""Build the final local PowerPoint from the verified WRDS notebook."""
import argparse
import importlib
import json
import os
from pathlib import Path
import posixpath
import shutil
import subprocess
import sys
import tempfile
import time
from xml.etree import ElementTree as ET
from zipfile import ZipFile

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kmz_exhibits import METRICS, MODELS, render_exhibits
from kmz_run import ROOT, TARGET, WINDOWS, load_run, replace_file, report_inputs, run_status, utc_now
from kmz_verify import verify_final

OUTPUT = ROOT / "Validation of The Virtue of Complexity.pptx"
BUILD = ROOT / ".deckbuild"
SOURCES = ["Table I, published", "Original WRDS", "Post-publication WRDS"]
PENALTIES = 10. ** np.arange(-3, 4)
FIGURES = {
    7: [(12, "r2", "Forecast R² (%)"), (12, "beta_norm2", "Squared coefficient norm"),
        (12, "mean", "Mean monthly timing return"), (12, "vol", "Monthly timing volatility")],
    8: [(12, "sr", "Annualized Sharpe ratio"), (12, "alpha", "Monthly market alpha"),
        (12, "ir", "Annualized information ratio"), (12, "t_alpha", "Market alpha t-statistic")],
    9: [(60, "ir", "Information ratio · 60 months"), (60, "t_alpha", "Alpha t-statistic · 60 months"),
        (120, "ir", "Information ratio · 120 months"), (120, "t_alpha", "Alpha t-statistic · 120 months")],
}


def display_number(value, places=2):
    if pd.isna(value):
        return "—"
    if abs(value) < .5 * 10 ** -places:
        value = 0.
    return f"{value:,.{places}f}".replace("-", "−")


def wait_for_run(directory):
    """Observe the checked input's coordinator and report an interrupted or failed run."""
    previous_state = None
    while True:
        status = run_status(directory)
        if status["state"] in ("complete", "final_at_user_cutoff"):
            # The final build verifies the notebook and exact saved seed set next.
            return
        if status["state"] not in ("running", "finalization_pending"):
            raise RuntimeError(f"Coordinator {status['state']} after {status['completed']} draws. "
                               f"{status.get('error', '')}".strip())
        stage = status["completed"] // 100
        if stage != previous_state:
            print(f"{utc_now()} · {status['completed']:,}/{TARGET:,} draws", flush=True)
            previous_state = stage
        time.sleep(60)


def extract_data(result, inputs, preview):
    count = inputs["draws"]
    planned = inputs["target_draws"]
    if (not count or count != result["draw_count"] or count != inputs["vi_draws"]
            or count > planned):
        raise ValueError("Input draws disagree with the verified comparison")
    if not preview:
        if count != result.get("final_draws", planned) or planned != result.get("original_target", planned):
            raise ValueError("Final draw count or original target disagrees with the verified notebook")
        if count < planned and result.get("final_status") != "user_cutoff":
            raise ValueError("An early final deck requires a verified user cutoff")
    table, hold, imp = result["table"], result["holdout_evidence"], result["importance"]
    hist, paper, post = (table.loc[s] for s in [SOURCES[1], SOURCES[0], SOURCES[2]])
    def fixed(data, window, model, col, places):
        return display_number(data.loc[(window, model), col], places)
    headline, forward, intervals = [], [], []
    nonlinear = "Nonlinear ridge"
    linear = "Linear ridge"
    for w in WINDOWS:
        headline.append([f"{w} months", fixed(paper, w, nonlinear, "R² (%)", 1),
                         fixed(hist, w, nonlinear, "R² (%)", 3),
                         fixed(paper, w, nonlinear, "Sharpe", 2),
                         fixed(hist, w, nonlinear, "Sharpe", 3)])
        forward.append([f"{w} months", *(fixed(post, w, m, col, p) for col, p in [
                       ("R² (%)", 2), ("Sharpe", 2)] for m in (nonlinear, linear))])
        for measure in ("R² (pp)", "Sharpe"):
            row = hold.loc[(w, measure)]
            if row["Months"] != 24 or not np.isfinite(row).all():
                raise ValueError("Holdout evidence is incomplete")
            intervals.append([f"{w} months", measure, *(display_number(row[k], 2)
                              for k in ("Difference", "95% low", "95% high"))])
    full = {}
    for source in SOURCES:
        rows = []
        precision = (1, 2, 1, 2, 1, 2, 1, 1, 1) if source == SOURCES[0] else (2,) * len(METRICS)
        for w in WINDOWS:
            for m in MODELS:
                name = {"Linear ridgeless":"Ridgeless", "Linear ridge":"Linear", nonlinear:"Nonlinear"}[m]
                values = table.loc[(source, w, m)]
                displayed = [display_number(values[k], places) for k, places in zip(METRICS, precision, strict=True)]
                if source == SOURCES[0] and w == 12 and m == "Linear ridgeless":
                    # Table I prints a bound; §V.D supplies the uncensored value used in the notebook.
                    displayed[0] = "<−100"
                rows.append([f"{w}m · {name}", *displayed])
        full[source] = rows
    gaps = (hist.xs(nonlinear, level=1)-paper.xs(nonlinear, level=1)).abs()
    hold_non = post.xs(nonlinear, level=1)
    hold_lin = post.xs(linear, level=1)
    wins = {k:int((hold_non[k] > hold_lin[k]).sum()) for k in ("R² (%)","Sharpe")}
    covered = int(((hold["95% low"]<=0) & (hold["95% high"]>=0)).sum())
    panels = {}
    curves = inputs["curves"]
    for num, spec in FIGURES.items():
        panels[num] = {}
        for sample in ("original", "post"):
            charts = []
            for w, column, title in spec:
                group = curves[(curves["sample"] == sample) & (curves["T"] == w)]
                series = []
                for z in PENALTIES:
                    line = group[group.z == z].sort_values("P")
                    if line.empty or line["P"].duplicated().any():
                        raise ValueError(f"Missing or duplicate curve values for figure {num}")
                    series.append(dict(x=np.log10(line["P"]/w).tolist(),
                                       y=(line[column]*(100 if column=="r2" else 1)).tolist()))
                charts.append(dict(title=title, series=series))
            panels[num][sample] = charts
    positions, positive = {}, {}
    for sample in ("original","post"):
        series = []
        for w in WINDOWS:
            values = pd.Series(inputs["forecasts"][w,nonlinear], index=inputs["months"][w:])
            smooth = values.rolling(6).mean()
            smooth = (smooth.loc[:"2020-12"] if sample=="original" else smooth.loc["2024-01":"2025-12"]).dropna()
            series.append(dict(name=f"{w} months", x=[v.year+(v.month-1)/12 for v in smooth.index],
                               y=smooth.tolist()))
            if w == 12:
                positive[sample] = int(np.sum(smooth>0)), len(smooth)
        positions[sample] = series
    omissions = {}
    order = imp.loc["original"].sort_values("R² change (pp)",ascending=False).index.tolist()
    for sample in ("original","post"):
        ordered = imp.loc[sample].loc[order]
        omissions[sample] = {"names":order,"r2":ordered["R² change (pp)"].tolist(),
                             "sr":ordered["Sharpe change"].tolist()}
    return dict(draws=count, plannedDraws=planned, preview=preview,
                id=result["input_id"], asof=result["as_of"],
                headline=headline, forward=forward, full=full, intervals=intervals,
                r2gap=display_number(gaps["R² (%)"].max(), 3),
                srgap=display_number(gaps["Sharpe"].max(), 3), wins=wins, covered=covered,
                positive=int((hold_non["R² (%)"] > 0).sum()), panels=panels,
                positions=positions, long_positions=positive, omissions=omissions,
                paper={n:str(p) for n,p in result["reference_paths"].items()})


def bundled_paths():
    local_runtime = (Path(os.getenv("ProgramFiles","C:/Program Files")) / "WindowsApps" /
        "OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt" / "dependencies")
    runtime = Path(os.environ.get("KMZ_CODEX_RUNTIME", local_runtime))
    default_skill = (Path.home() / ".codex/plugins/cache/openai-primary-runtime/presentations" /
                     "26.1123.11515/skills/presentations/container_tools")
    skill_tools = Path(os.environ.get("KMZ_PRESENTATION_TOOLS", default_skill))
    artifact = runtime / "node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs"
    executable = runtime / ("node/bin/node.exe" if os.name == "nt" else "node/bin/node")
    if not artifact.is_file() or not executable.is_file() or not skill_tools.is_dir():
        raise FileNotFoundError("Set KMZ_CODEX_RUNTIME and KMZ_PRESENTATION_TOOLS to the installed "
                                "Codex dependency directory and presentations container_tools directory.")
    return executable, artifact, skill_tools


def package(stage, source, skill_tools, manifest, paper):
    """Embed editable chart data and validate the exact PowerPoint queued for publication."""
    sys.path.insert(0,str(skill_tools))
    charts = importlib.import_module("materialize_literal_chart_workbooks")
    class ExclusivePublication:
        """OneDrive supports exclusive creation for validated snapshots on filesystems without hard links."""
        def __getattr__(self, name):
            return getattr(os, name)
        @staticmethod
        def link(src, dest):
            with open(src,"rb") as reader, open(dest,"xb") as writer:
                shutil.copyfileobj(reader,writer)
    dest = stage/"verified.pptx"
    orig_os = charts.os
    try:
        charts.os = ExclusivePublication()
        receipt = charts.materialize_literal_chart_workbooks(source,dest,
                    workspace=stage,receipt=stage/"workbooks.json")
    finally:
        charts.os = orig_os
    if not receipt["portable_chart_validation_passed"]:
        raise ValueError("The PowerPoint chart caches disagree with their embedded workbooks")
    for script in ("inspect_presentation_package_integrity.py","inspect_presentation_layout_geometry.py"):
        command = [sys.executable, str(skill_tools/script), str(dest)]
        if "layout" in script:
            command.extend(["--expected-slide-size-emu","12192000,6858000","--validate-heading-fit"])
            for slide in manifest["tables"]:
                command.extend(["--require-native-table-slide",str(slide)])
        report = json.loads(subprocess.check_output(command,encoding="utf-8"))
        if report["finding_count"]:
            raise ValueError(f"{script} found {report['findings']}")
    ns = {"p":"http://schemas.openxmlformats.org/presentationml/2006/main",
          "c":"http://schemas.openxmlformats.org/drawingml/2006/chart",
          "a":"http://schemas.openxmlformats.org/drawingml/2006/main",
          "r":"http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    comparisons = manifest["comparisons"]
    if sorted(comparisons.values()) != sorted(paper):
        raise ValueError("The presentation must pair each published figure with its WRDS replication")
    with ZipFile(dest) as file:
        if file.testzip() is not None:
            raise ValueError("Invalid PowerPoint ZIP")
        for idx, title in enumerate(manifest["titles"],1):
            slide = ET.fromstring(file.read(f"ppt/slides/slide{idx}.xml"))
            text = " ".join(n.text or "" for n in slide.findall(".//a:t", ns))
            if title.replace("\n"," ") not in text or f"ppt/notesSlides/notesSlide{idx}.xml" not in file.namelist():
                raise ValueError(f"Slide {idx} is incomplete")
            if len(slide.findall(".//c:chart",ns)) != manifest["charts"].get(str(idx),0):
                raise ValueError(f"Wrong number of native charts on slide {idx}")
            if str(idx) in comparisons:
                number = comparisons[str(idx)]
                pictures = slide.findall(".//p:pic", ns)
                charts = [frame for frame in slide.findall(".//p:graphicFrame", ns)
                          if frame.find(".//c:chart", ns) is not None]
                if len(pictures) != 1 or not charts:
                    raise ValueError(f"Figure {number} requires the original art and editable replication charts")
                picture = pictures[0]
                embed = picture.find("p:blipFill/a:blip", ns).attrib["{" + ns["r"] + "}embed"]
                rels = ET.fromstring(file.read(f"ppt/slides/_rels/slide{idx}.xml.rels"))
                target = next(rel.attrib["Target"] for rel in rels if rel.attrib["Id"] == embed)
                part = posixpath.normpath(posixpath.join("ppt/slides", target)).lstrip("/")
                if file.read(part) != Path(paper[number]).read_bytes():
                    raise ValueError(f"Slide {idx} embeds different artwork from published Figure {number}")
                box = picture.find("p:spPr/a:xfrm", ns)
                right = int(box.find("a:off", ns).attrib["x"]) + int(box.find("a:ext", ns).attrib["cx"])
                if any(int(chart.find("p:xfrm/a:off", ns).attrib["x"]) < right for chart in charts):
                    raise ValueError(f"Figure {number} and its replication must occupy separate columns")
    return dest


def build(preview=False, wait=False, render=False):
    data, directory = load_run()
    if wait:
        wait_for_run(directory)
    if preview:
        inputs = report_inputs(data, directory)
        result = render_exhibits(**inputs)
        result.update(draw_count=inputs["draws"], as_of=utc_now(), input_id=directory.name)
    else:
        result = verify_final()
        inputs = report_inputs(data, directory)
    try:
        report = extract_data(result, inputs, preview)
    finally:
        for figure in result["figures"].values():
            plt.close(figure)
    BUILD.mkdir(exist_ok=True)
    output = BUILD/"validation-preview.pptx" if preview else OUTPUT
    node, artifact, skill_tools = bundled_paths()
    with tempfile.TemporaryDirectory(prefix="deck-", dir=BUILD) as tmp:
        stage = Path(tmp)
        (stage/"data.json").write_text(json.dumps(report,allow_nan=False),encoding="utf-8")
        script = ROOT/"kmz_slides.mjs"
        command = [str(node), str(script), str(artifact), str(stage)]
        if render:
            command.extend(["--render", str(stage/"render")])
        subprocess.run(command,check=True)
        manifest = json.loads((stage/"manifest.json").read_bytes())
        dest = package(stage,stage/"candidate.pptx",skill_tools,manifest,report["paper"])
        if render:
            rendered = BUILD/("preview-render" if preview else "final-render")
            rendered.mkdir(exist_ok=True)
            expected = {f"slide-{idx:02d}.png" for idx in range(1, len(manifest["titles"])+1)}
            if {image.name for image in (stage/"render").glob("slide-*.png")} != expected:
                raise ValueError("Rendered pages differ from the validated slide count")
            for name in expected:
                replace_file(stage/"render"/name, rendered/name)
            for old in rendered.glob("slide-[0-9][0-9].png"):
                if old.name not in expected:
                    old.unlink()
        replace_file(dest,output)
    print(f"{'Preview' if preview else 'Final'} PowerPoint · {report['draws']:,} draws · {output}",
          flush=True)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="write interim test slides under .deckbuild only")
    mode.add_argument("--wait", action="store_true", help="wait for the active coordinator before verification")
    cli.add_argument("--render", action="store_true", help="also render PNGs under .deckbuild for review")
    args = cli.parse_args()
    build(args.preview, args.wait, args.render)
