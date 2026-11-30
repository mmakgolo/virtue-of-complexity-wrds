"""Generate the WRDS validation report from an immutable saved notebook."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile

from PIL import Image
import pandas as pd
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


INPUT_ID = "7d3eddb72f45742142248c72"
WINDOWS = (12, 60, 120)
MODELS = ("Linear ridgeless", "Linear ridge", "Nonlinear ridge")
PUBLISHED, ORIGINAL, POST = "Table I, published", "Original WRDS", "Post-publication WRDS"
METRICS = ("R² (%)", "Sharpe", "t(mean)", "IR vs market", "t(α market)",
           "IR vs linear", "t(α linear)", "Max loss", "Skew")
DOI = "https://doi.org/10.1111/jofi.13298"
WIDTH, HEIGHT = 720, 900
LEFT, RIGHT = 40, 680
SPAN = RIGHT - LEFT
TEXT, SUBTLE, ACCENT = "#18383A", "#4E6668", "#0C6C65"
LINE, PALE, BG, WHITE = "#CEDAD6", "#E5EFEB", "#F8F7F2", "#FFFFFF"
RUST = "#874A37"


def load_checkpoint(path, expected, *, final=False):
    notebook = json.loads(Path(path).read_bytes())
    meta = notebook["metadata"]["kmz_snapshot"]
    if not (0 < expected < 10000 and meta["draws"] == expected
            and meta["target"] == 10000 and meta["input_id"] == INPUT_ID):
        raise ValueError("Expected an exact checkpoint of the requested run.")
    if final:
        seed_ids = struct.pack(f"<{expected}i", *range(1, expected + 1))
        if (meta.get("final_status") != "user_cutoff" or meta.get("final_draws") != expected
                or meta.get("original_target") != meta["target"]
                or meta.get("seed_sha256") != hashlib.sha256(seed_ids).hexdigest()):
            raise ValueError("The notebook does not certify this final cutoff and its matched seed IDs.")
    elif meta.get("final_status") == "user_cutoff":
        raise ValueError("Use --final for an accepted final notebook.")
    outputs = {}
    for cell in notebook["cells"]:
        key = cell.get("metadata", {}).get("kmz_result")
        if key:
            if key in outputs:
                raise ValueError(f"Duplicate notebook section {key}")
            outputs[key] = [o["data"] for o in cell["outputs"] if o["output_type"] == "display_data"]

    def frame(key, levels):
        html = "".join(outputs[key][-1]["text/html"])
        df = pd.read_html(io.StringIO(html), header=0, na_values=["—"])[0]
        df.columns = list(levels) + list(df.columns[len(levels):])
        df = df.iloc[1:].copy()
        if "T" in levels:
            df["T"] = pd.to_numeric(df["T"], errors="raise").astype(int)
        for col in df.columns[len(levels):]:
            df[col] = pd.to_numeric(df[col], errors="raise")
        df = df.set_index(levels)
        if not df.index.is_unique:
            raise ValueError(f"Repeated row in {key}")
        return df

    status = "".join(outputs["status"][-1]["text/plain"])
    state = "final at user cutoff" if final else "partial"
    label = f"{expected:,} / 10,000 draws · {state}"
    if status.count(label) != 3 or not all(k in status for k in ("Table I and Figure 10", "Figures 7–9", "Figure 11")):
        raise ValueError("Saved exhibit families disagree on the draw count.")
    comparison = "Final" if final else "Interim"
    if f"{comparison} comparison using {expected:,} complete matched draws" not in "".join(outputs["readout"][0]["text/plain"]):
        raise ValueError("Saved comparison differs from the requested checkpoint status or draw count.")
    table = frame("table", ["Source", "T", "Model"])
    gaps = frame("original_gap", ["T", "Model"])
    evidence = frame("holdout_evidence", ["T", "Measure"])
    importance = frame("importance", ["sample", "predictor"])
    if list(table.columns) != list(METRICS) or set(table.index) != {
            (s, t, m) for s in (PUBLISHED, ORIGINAL, POST) for t in WINDOWS for m in MODELS}:
        raise ValueError("Incomplete Table I.")
    if set(gaps.index) != {(t, m) for t in WINDOWS for m in MODELS}:
        raise ValueError("Incomplete original-sample differences.")
    if set(evidence.index) != {(t, m) for t in WINDOWS for m in ("R² (pp)", "Sharpe")} or not (evidence["Months"] == 24).all():
        raise ValueError("Incomplete 24-month comparisons.")
    if sorted(importance.groupby(level="sample").size().to_dict().items()) != [("original", 15), ("post", 15)]:
        raise ValueError("Incomplete Figure 11 omissions.")
    images = {}
    for n in range(7, 12):
        cells = outputs[f"figure_{n}"]
        if len(cells) != 4 or f"Published Figure {n}" not in "".join(cells[0]["text/plain"]):
            raise ValueError(f"Missing Figure {n} pair.")
        for source, item in zip(("paper", "wrds"), (cells[1], cells[3])):
            raw = base64.b64decode("".join(item["image/png"]), validate=True)
            with Image.open(io.BytesIO(raw)) as im:
                if im.format != "PNG":
                    raise ValueError(f"Unexpected Figure {n} image.")
                im.verify()
            images[n, source] = raw
    return meta, table, gaps, evidence, importance, images


def register_fonts():
    folder = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name, filename in (("Body", "segoeui.ttf"), ("Bold", "segoeuib.ttf"),
                           ("Serif", "georgia.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(folder / filename)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Bold")


def number(value, precision=2, signed=False):
    if pd.isna(value):
        return "—"
    rounded = round(float(value), precision) or 0.0
    return format(rounded, f"{'+' if signed and rounded else ''},.{precision}f").replace("-", "−")


class Report:
    def __init__(self, path, data):
        self.meta, self.table, self.gaps, self.evidence, self.imp, self.images = data
        self.n = self.meta["draws"]
        self.final = self.meta.get("final_status") == "user_cutoff"
        self.edition = "Final" if self.final else ("Preliminary" if self.n == 6000 else "Layout preview")
        self.c = canvas.Canvas(str(path), pagesize=(WIDTH, HEIGHT), pageCompression=1)
        self.c.setTitle(f"{self.edition} WRDS validation | {self.n:,} matched draws")
        self.c.setAuthor("WRDS replication of Kelly, Malamud and Zhou")
        self.page_num = 0

    def rect(self, x, y, width, height, color):
        self.c.setFillColor(colors.HexColor(color))
        self.c.rect(x, HEIGHT-y-height, width, height, fill=1, stroke=0)

    def line(self, x1, x2, y, color=LINE, thickness=.65):
        self.c.setStrokeColor(colors.HexColor(color))
        self.c.setLineWidth(thickness)
        self.c.line(x1, HEIGHT-y, x2, HEIGHT-y)

    def text(self, x, y, value, size=12, font="Body", color=TEXT, align="left"):
        self.c.setFont(font, size)
        self.c.setFillColor(colors.HexColor(color))
        method = {"left": self.c.drawString, "right": self.c.drawRightString,
                  "center": self.c.drawCentredString}[align]
        method(x, HEIGHT-y-size, str(value))

    def para(self, x, y, w, value, *, size=12.2, leading=17.6, color=TEXT, font="Body"):
        style = ParagraphStyle("para", fontName=font, fontSize=size, leading=leading,
                               textColor=colors.HexColor(color), spaceBefore=0, spaceAfter=0)
        p = Paragraph(value, style)
        _, h = p.wrap(w, HEIGHT)
        if y + h > HEIGHT-42:
            raise ValueError(f"Paragraph runs beyond page {self.page_num} at {y}.")
        p.drawOn(self.c, x, HEIGHT-y-h)
        return y+h

    def page(self, section, title, subtitle=None):
        self.page_num += 1
        self.c.bookmarkPage(f"p{self.page_num}")
        self.c.addOutlineEntry(section + " | " + title, f"p{self.page_num}", level=0)
        self.rect(0, 0, WIDTH, HEIGHT, BG)
        self.text(LEFT, 27, section, 10.5, "Bold", ACCENT)
        right = f"{self.edition.upper()}  /  {self.n:,} DRAWS"
        self.text(RIGHT, 28, right, 9, "Bold", SUBTLE, "right")
        self.line(LEFT, RIGHT, 52)
        self.text(LEFT, 68, title, 28.5, "Serif")
        return self.para(LEFT, 112, SPAN, subtitle, color=SUBTLE) if subtitle else 112

    def end(self, citation=None, link=DOI):
        self.line(LEFT, RIGHT, 851)
        t = citation or "Kelly, Malamud & Zhou · The Journal of Finance (2024)"
        self.text(LEFT, 861, t, 9.3, "Body", SUBTLE)
        self.c.linkURL(link, (LEFT, HEIGHT-877, LEFT+pdfmetrics.stringWidth(t, "Body", 9.3), HEIGHT-859),
                       relative=0, thickness=0)
        self.text(RIGHT, 861, f"{self.page_num} / 8", 9.5, "Bold", SUBTLE, "right")
        self.c.showPage()

    def image(self, n, kind, x, y, w, h, *, align="center"):
        raw = self.images[n, kind]
        im = ImageReader(io.BytesIO(raw))
        iw, ih = im.getSize()
        r = min(w/iw, h/ih)
        dx = (w-iw*r)/2 if align == "center" else 0
        self.c.drawImage(im, x+dx, HEIGHT-y-ih*r, width=iw*r, height=ih*r, mask="auto")
        return y+ih*r

    def grid(self, x, y, widths, headers, rows, *, leftcols=(0,), line_before=(),
             highlighted=(), row_h=25, font_size=10.3, head_h=34):
        width = sum(widths)
        self.rect(x, y, width, head_h, TEXT)
        xx = x
        for i, (w, header) in enumerate(zip(widths, headers)):
            lines = header.split("\n")
            yy = y+(head_h-len(lines)*11)/2-1
            for a in lines:
                self.text(xx+7 if i in leftcols else xx+w-7, yy, a, 9.1, "Bold", WHITE,
                          "left" if i in leftcols else "right")
                yy += 11
            xx += w
        y += head_h
        for ri, row in enumerate(rows):
            self.rect(x, y, width, row_h, PALE if ri in highlighted else WHITE)
            if ri in line_before:
                self.line(x, x+width, y, "#A2B7B1", 1)
            xx = x
            for ci, (w, value) in enumerate(zip(widths, row)):
                family = "Bold" if ri in highlighted and ci < 2 else "Body"
                if pdfmetrics.stringWidth(str(value), family, font_size) > w-11:
                    raise ValueError(f"Table cell too wide on page {self.page_num}: {value}")
                self.text(xx+7 if ci in leftcols else xx+w-7, y+(row_h-font_size)/2-1,
                          value, font_size, family, TEXT, "left" if ci in leftcols else "right")
                xx += w
            self.line(x, x+width, y+row_h)
            y += row_h
        return y

    def full_table(self, source, y, *, row_h=20.0):
        printed = source == PUBLISHED
        rows = []
        for t in WINDOWS:
            for mi, model in enumerate(MODELS):
                data = self.table.loc[(source,t,model)]
                values = [str(t) if mi == 0 else "", model]
                for col, precision in zip(METRICS, (1,2,1,2,1,2,1,1,1)):
                    p = precision if printed else 3
                    if printed and (t,model,col) == (12,"Linear ridgeless","R² (%)"):
                        p = 0
                    values.append(number(data[col], p))
                rows.append(values)
        widths = [33, 93, 68, 45, 48, 52, 61, 53, 61, 64, 62]
        return self.grid(LEFT,y,widths,
                         ["T","Model","R² (%)","Sharpe","t(mean)","IR vs\nmarket","t(α) vs\nmarket",
                          "IR vs\nlinear","t(α) vs\nlinear","Max loss","Skew"],rows,
                         leftcols=(0,1),line_before=(3,6),highlighted=(2,5,8),row_h=row_h,font_size=9.5)

    def first(self):
        self.page("Return prediction", "The virtue of complexity",
                  f"{self.edition} WRDS validation of Kelly, Malamud and Zhou’s U.S. market forecasts")
        non = "Nonlinear ridge"
        r = self.gaps.xs(non, level="Model")
        maxgap = r["R² (%)"].abs().max()
        maxsharpe = r["Sharpe"].abs().max()
        historical = self.table.loc[ORIGINAL]
        forward = self.table.loc[POST]
        forward_non = forward.xs(non, level="Model")
        forward_linear = forward.xs("Linear ridge", level="Model")
        negative = int((forward_non["R² (%)"] < 0).sum())
        linear_wins = int((forward_non["Sharpe"] < forward_linear["Sharpe"]).sum())
        self.line(LEFT, RIGHT, 152, ACCENT, 1.4)
        title = "Historical nonlinear forecasts match closely." if maxgap < .10 else "How the historical estimates compare"
        self.text(LEFT, 171, title, 22, "Serif")
        self.para(LEFT, 212, SPAN,
                  f"The nonlinear model’s predictive R² was within <b>{number(maxgap,3)} percentage points</b> "
                  f"of the published estimate at all three training lengths. Its annualized timing Sharpe ratio "
                  f"was within <b>{number(maxsharpe,3)}</b> of the printed values. "
                  f"In 2024–2025, nonlinear R² was negative in <b>{negative} of 3</b> windows. "
                  f"Linear ridge had the higher timing Sharpe in <b>{linear_wins} of 3</b> windows.")
        self.text(LEFT, 288, "Nonlinear ridge in the original sample", 16, "Bold")
        self.text(LEFT, 315, "Differences are WRDS minus the published estimate.", 11, "Body", SUBTLE)
        rows = []
        for t in WINDOWS:
            a = self.table.loc[(PUBLISHED,t,non)]
            b = historical.loc[(t,non)]
            d = r.loc[t]
            rows.append([f"{t} months", number(a["R² (%)"],1), number(b["R² (%)"],3),
                         number(d["R² (%)"],3,True), number(a["Sharpe"],2), number(b["Sharpe"],3),
                         number(d["Sharpe"],3,True)])
        self.grid(LEFT,342,[94,78,78,92,94,96,108],
                  ["Training\nwindow","Paper\nR² (%)","WRDS\nR² (%)","R² gap\n(pp)",
                   "Paper\nSharpe","WRDS\nSharpe","Sharpe\ngap"], rows, row_h=28)
        self.text(LEFT, 492, "What the paper tested", 16, "Bold")
        self.para(LEFT, 522, SPAN,
                  "The paper asks whether thousands of nonlinear transformations of a small set of familiar signals "
                  "can improve next-month market forecasts. Ridge regression shrinks the fitted weights as the number "
                  "of features grows. Table I compares a linear model without shrinkage, a linear ridge model, and "
                  "nonlinear ridge. Our nonlinear model uses 12,000 sine and cosine features of 15 economic predictors.")
        self.text(LEFT, 620, "How the comparison was run", 16, "Bold")
        self.para(LEFT, 650, SPAN,
                  "The target is the monthly CRSP value-weighted total return on S&amp;P constituents, less the "
                  "risk-free rate and divided by lagged market volatility. Rolling windows use 12, 60 or 120 months. "
                  "The historic sample ends in December 2020. Data for 2021–2023 roll the models forward to "
                  "January 2024–December 2025, the first 24 full months after online publication.")
        stamp = datetime.fromisoformat(self.meta["updated_utc"]).astimezone()
        self.line(LEFT,RIGHT,770)
        cutoff = (f"The run closed at {self.n:,} matched draws out of the 10,000 originally planned. "
                  if self.final else f"Frozen notebook checkpoint with {self.n:,} of 10,000 matched draws. ")
        self.para(LEFT,783,SPAN,
                  cutoff + f"Saved {stamp:%B %d, %Y, %I:%M %p} {stamp.tzname()}. "
                  "Each draw includes the full feature grid and all 15 omission refits. "
                  "The paper’s Table I ensemble uses 1,000 draws.",size=10.6,leading=15,color=SUBTLE)
        self.end()

    def historical(self):
        self.page("Table I", "Published versus reproduced",
                  "All nine model-and-window combinations use the paper’s original sample through December 2020. "
                  "Shading identifies the nonlinear ridge model.")
        self.text(LEFT,170,"Published estimates",15,"Bold")
        bottom = self.full_table(PUBLISHED,199)
        self.text(LEFT,bottom+23,"WRDS reproduction",15,"Bold")
        bottom = self.full_table(ORIGINAL,bottom+52)
        self.text(LEFT,bottom+29,"Reading the statistics",15,"Bold")
        self.para(LEFT,bottom+57,SPAN,
                  "T is the training window in months. R² is 100 × [1 − Var(forecast error) / Var(realized return)]. "
                  "The timing strategy multiplies the forecast by the realized, volatility-standardized return. "
                  "Sharpe and information ratios (IR) are annualized. Market and linear columns give benchmark-specific "
                  "IR and alpha t-statistics. Max loss is the worst single monthly strategy loss in standardized units.",
                  size=11.1,leading=15.2)
        self.para(LEFT,bottom+133,SPAN,
                  "A dash denotes an inapplicable linear-benchmark comparison. The published 12-month ridgeless R² "
                  "uses the uncensored value reported in Section V.D. Published rounding limits comparisons at finer precision.",
                  size=10.2,leading=14,color=SUBTLE)
        self.end("Kelly, Malamud & Zhou · Table I, p. 495 · Section V.D, p. 494")

    def holdout(self):
        self.page("Post-publication test", "What happened in 2024–2025?",
                  "The three rolling windows share the same 24 realized market returns. Nonlinear ridge uses "
                  "12,000 features and ridge penalty z = 1,000 throughout. Features per training month are "
                  "1,000, 200 and 100 for the 12-, 60- and 120-month windows.")
        self.text(LEFT,171,"Forward estimates for all three models",15,"Bold")
        bottom = self.full_table(POST,200)
        self.text(LEFT,bottom+24,"Nonlinear minus linear ridge",15,"Bold")
        rows = []
        for t in WINDOWS:
            for m in ("R² (pp)", "Sharpe"):
                r = self.evidence.loc[(t,m)]
                rows.append([f"{t} months" if m == "R² (pp)" else "",m,
                             number(r["Nonlinear"],3),number(r["Linear ridge"],3),
                             number(r["Difference"],3,True),
                             f"[{number(r['95% low'],2)}, {number(r['95% high'],2)}]"])
        bottom = self.grid(LEFT,bottom+53,[92,86,98,100,111,153],
                           ["Window","Measure","Nonlinear","Linear ridge","Difference","95% interval"],rows,
                           leftcols=(0,1),row_h=23,line_before=(2,4))
        covered = int(((self.evidence["95% low"]<=0)&(self.evidence["95% high"]>=0)).sum())
        interval_summary = ("All six paired intervals include zero." if covered == 6
                            else f"{covered} of six paired intervals include zero.")
        self.para(LEFT,bottom+22,SPAN,
                  f"<b>{interval_summary}</b> "
                  + ("The 24 months provide too little evidence to distinguish the models on either measure. "
                     if covered == 6 else "")
                  + "The intervals hold forecasts fixed and resample months in three-month circular blocks "
                  "using 4,999 bootstrap samples.",
                  size=11.9,leading=16.4)
        self.para(LEFT,bottom+93,SPAN,
                  "Updated Goyal–Welch predictor histories can incorporate later revisions. This evaluates "
                  "subsequent market returns using the available predictor vintage.",size=10.7,leading=15,color=SUBTLE)
        self.end("WRDS CRSP S&P returns · Goyal–Welch predictor data",
                 "https://sites.google.com/view/agoyal145")

    def figures(self):
        fig_info = {
            7: ("Forecast accuracy and timing risk",
                "Twelve-month training windows reveal what happens when the number of features approaches the number of observations.",
                "Near P/T = 1, weak shrinkage produces a trough in predictive R² and spikes in coefficient size and timing volatility. Stronger shrinkage dampens those swings.",
                "The paper plots R² as a fraction and uses a broken horizontal axis. The WRDS panels report percent R² and use a logarithmic horizontal axis.",490),
            8: ("Market timing with a 12-month window",
                "Sharpe ratio, market alpha, information ratio and the alpha t-statistic across seven ridge penalties.",
                "Historically, Sharpe and market-relative information ratios generally rise as complexity increases. The holdout curves separate. Strong shrinkage can still deliver a positive Sharpe even as high-complexity market-relative information ratios fall below zero.",
                "Each curve summarizes results scored within individual draws before averaging. Table I instead scores the ensemble forecast.",491),
            9: ("Market timing with longer windows",
                "Market-relative information ratios and alpha t-statistics at training lengths of 60 and 120 months.",
                "At both training lengths, the original-sample curves rise toward the most complex models, echoing the published panels. The high-complexity endpoints in the two-year holdout have negative market-relative information ratios and alpha t-statistics.",
                "Compare the curves within each sample. The holdout has 24 observations at either training length.",492),
            10: ("How market positions evolved",
                 "Six-month trailing averages of the nonlinear ensemble’s monthly market positions for the three training windows.",
                 "The 12-month window gives the widest swings in the historical plot and during the 2024–2025 holdout. Longer windows smooth the positions. A positive value indicates long exposure to the volatility-standardized market.",
                 "The strategy is scored using the original monthly forecasts. Gray bands on the historical timeline mark NBER recession months.",493),
            11: ("Which predictors contributed most?",
                 "At T = 12, compare the full nonlinear model to 15 refits, each omitting one input while keeping the same draw IDs.",
                 "", "A positive difference means that including the predictor improved the full model. Contributions are conditional on the other inputs and need not add up to the model’s total R².",496),
        }
        names = {"lag_excess":"lagged market return","ltr":"long-term bond return","dfr":"default return spread",
                 "infl":"inflation","dfy":"default yield spread","svar":"stock variance","de":"dividend-earnings ratio",
                 "lty":"long-term yield","tms":"term spread","tbl":"Treasury bill rate","dp":"dividend-price ratio",
                 "dy":"dividend yield","ep":"earnings-price ratio","b/m":"book-to-market ratio","ntis":"net issuance"}
        for n,(title,subtitle,reading,note,page) in fig_info.items():
            self.page(f"Figure {n}",title,subtitle)
            self.text(LEFT,165,"Published figure",14,"Bold")
            self.image(n,"paper",LEFT,193,358,303,align="left")
            x, w = 425, RIGHT-425
            self.line(x,RIGHT,173,ACCENT,1.25)
            self.text(x,190,"Reading the comparison",13.4,"Bold")
            if n == 11:
                ranked = self.imp.loc["original"]["R² change (pp)"].sort_values(ascending=False)
                post = self.imp.loc["post"]["R² change (pp)"].sort_values(ascending=False)
                entries = (("lag_excess",1.9),("ltr",1.3),("dfr",.8))
                reading = ("The paper’s three leading historical omission costs, followed by their WRDS estimates "
                           "in percentage points, were " + ", ".join(
                               f"{names[k]} ({number(pub,1)} / {number(ranked.loc[k],2)})"
                               for k,pub in entries[:-1]) + f", and {names[entries[-1][0]]} "
                           f"({number(entries[-1][1],1)} / {number(ranked.loc[entries[-1][0]],2)}). "
                           f"The largest holdout R² loss came from dropping {names[post.index[0]]} "
                           f"({number(post.iloc[0],2)} points).")
            b = self.para(x,219,w,reading,size=11.6,leading=16.3)
            self.para(x,b+16,w,note,size=10.4,leading=14.9,color=SUBTLE)
            self.line(LEFT,RIGHT,514)
            self.text(LEFT,530,"WRDS replication and 2024–2025 test",14,"Bold")
            self.image(n,"wrds",LEFT,563,SPAN,280)
            self.end(f"Kelly, Malamud & Zhou · Figure {n}, p. {page} · WRDS panels from the frozen notebook")

    def write(self):
        self.first()
        self.historical()
        self.holdout()
        self.figures()
        self.c.save()


def build(notebook, expected_count, output, *, final=False):
    data = load_checkpoint(notebook, expected_count, final=final)
    register_fonts()
    output = Path(output).resolve()
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".pdf", delete=False) as f:
        staging = Path(f.name)
    try:
        report = Report(staging,data)
        report.write()
        reader = PdfReader(str(staging))
        pages = [page.extract_text() for page in reader.pages]
        header = f"{report.edition.upper()} / {expected_count:,} DRAWS"
        if (len(pages) != 8 or not all(header in " ".join(s.split()) for s in pages)
                or not all(f"Figure {i}" in pages[i-4] for i in range(7,12))
                or not all(len(page.images) == 2 for page in reader.pages[3:])):
            raise ValueError("Generated PDF failed exhibit and snapshot coverage checks.")
        os.replace(staging,output)
    finally:
        staging.unlink(missing_ok=True)
    print(f"Wrote {output} from {expected_count:,} draws.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook",required=True,type=Path)
    parser.add_argument("--expected-draws",required=True,type=int)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--final", action="store_true", help="Require an accepted final-cutoff notebook.")
    args = parser.parse_args()
    build(args.notebook,args.expected_draws,args.output,final=args.final)
