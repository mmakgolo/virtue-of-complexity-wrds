"""Table I and Figures 7–11 for the paper sample and a dated holdout."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


WINDOWS = (12, 60, 120)
MODELS = ("Linear ridgeless", "Linear ridge", "Nonlinear ridge")
METRICS = ["R² (%)", "Sharpe", "t(mean)", "IR vs market", "t(α market)",
           "IR vs linear", "t(α linear)", "Max loss", "Skew"]
FIGURE_PAGES = {7: 490, 8: 491, 9: 492, 10: 493, 11: 496}
PAPER_URL = "https://doi.org/10.1111/jofi.13298"
NBER_URL = "https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions"
PENALTIES = 10.0 ** np.arange(-3, 4)
WINDOW_COLORS = ("#13636e", "#b66520", "#564482")
SAMPLE_NAMES = {"original": "Original WRDS", "post": "Post-publication WRDS"}
RECESSIONS = (("1929-08","1933-03"), ("1937-05","1938-06"), ("1945-02","1945-10"),
              ("1948-11","1949-10"), ("1953-07","1954-05"), ("1957-08","1958-04"),
              ("1960-04","1961-02"), ("1969-12","1970-11"), ("1973-11","1975-03"),
              ("1980-01","1980-07"), ("1981-07","1982-11"), ("1990-07","1991-03"),
              ("2001-03","2001-11"), ("2007-12","2009-06"), ("2020-02","2020-04"))


def published_table():
    """The uncensored 12-month ridgeless R² is stated to integer precision in §V.D."""
    index = pd.MultiIndex.from_product([WINDOWS, MODELS], names=["T", "Model"])
    return pd.DataFrame([
        [-9764, -.11, -1.0, -.16, -1.6, np.nan, np.nan, 98.5, -.9],
        [-3.8, .46, 4.4, .33, 3.1, np.nan, np.nan, 2.4, -.1],
        [.6, .47, 4.5, .31, 2.9, .26, 2.5, 1.2, 2.5],
        [-96.6, .00, .0, -.07, -.6, np.nan, np.nan, 35.8, -11.1],
        [-.5, .44, 4.1, .10, .9, np.nan, np.nan, 1.4, -.3],
        [.5, .42, 3.9, .25, 2.3, .27, 2.5, .5, 1.7],
        [-26.6, .20, 1.8, .14, 1.2, np.nan, np.nan, 15.4, -6.5],
        [.1, .49, 4.4, .13, 1.2, np.nan, np.nan, .8, -.9],
        [.3, .41, 3.7, .24, 2.2, .24, 2.2, .3, .9],
    ], index=index, columns=METRICS, dtype=float)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else np.nan


def _alpha(strategy, benchmark):
    """OLS on an intercept and a benchmark, using the paper's ordinary standard error."""
    n = len(strategy)
    centered = benchmark - benchmark.mean()
    sxx = centered @ centered
    if sxx <= 0 or n <= 2:
        return np.nan, np.nan
    beta = (centered @ strategy) / sxx
    alpha = strategy.mean() - beta * benchmark.mean()
    residual = strategy - alpha - beta*benchmark
    se = np.sqrt((residual @ residual) / (n-2) * (1/n + benchmark.mean()**2/sxx))
    return _ratio(np.sqrt(12)*alpha, residual.std(ddof=1)), _ratio(alpha, se)


def _forecast_metrics(actual, prediction, linear=None):
    strategy = actual * prediction
    n = len(actual)
    mean = strategy.mean()
    sd = strategy.std(ddof=1)
    sr = _ratio(np.sqrt(12)*mean, sd)
    normalized = strategy - mean
    skew = _ratio(np.mean(normalized**3), np.mean(normalized**2)**1.5)
    against_linear = (np.nan, np.nan) if linear is None else _alpha(strategy, actual*linear)
    return [100*(1-_ratio(np.var(actual-prediction), np.var(actual))),
            sr, sr*np.sqrt(n/12), *_alpha(strategy, actual), *against_linear,
            -strategy.min(), skew]


def _sample_masks(months, T, holdout):
    targets = months[T:]
    return {"original": np.asarray(targets <= pd.Period("2020-12", freq="M")),
            "post": np.asarray((targets >= holdout[0]) & (targets <= holdout[1]))}


def _check_forecasts(months, forecasts, draws):
    for T in WINDOWS:
        for name in MODELS if draws else MODELS[:2]:
            f = np.asarray(forecasts[T, name], dtype=float)
            if f.shape != (len(months)-T,) or not np.isfinite(f).all():
                raise ValueError(f"{T}-month {name} forecast has missing or misaligned return months")


def _estimated_tables(months, y, forecasts, draws, holdout):
    index = published_table().index
    estimates = {name: pd.DataFrame(np.nan, index=index, columns=METRICS)
                 for name in SAMPLE_NAMES}
    for T in WINDOWS:
        for key, mask in _sample_masks(months, T, holdout).items():
            actual = y[T:][mask]
            linear = np.asarray(forecasts[T, "Linear ridge"])[mask]
            for name in MODELS if draws else MODELS[:2]:
                prediction = np.asarray(forecasts[T, name])[mask]
                estimates[key].loc[(T, name), :] = _forecast_metrics(
                    actual, prediction, linear if name == "Nonlinear ridge" else None)
    return estimates


def _holdout_evidence(months, y, forecasts, draws, holdout):
    """Conditional paired moving-block intervals for forecast and portfolio differences."""
    rng = np.random.default_rng(41717)
    columns = ["T", "Measure", "Months", "Nonlinear", "Linear ridge", "Difference",
               "95% low", "95% high"]
    if not draws:
        return pd.DataFrame(columns=columns).set_index(["T", "Measure"])
    n = len(pd.period_range(*holdout, freq="M"))
    block = 3
    starts = rng.integers(n, size=(4999, (n+block-1)//block))
    boot = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    paths = np.vstack((np.arange(n), boot))
    rows = []
    for T in WINDOWS:
        mask = _sample_masks(months, T, holdout)["post"]
        target = y[T:][mask][paths]
        estimates = {}
        for model in ("Nonlinear ridge", "Linear ridge"):
            prediction = np.asarray(forecasts[T, model])[mask][paths]
            returns = prediction * target
            with np.errstate(divide="ignore", invalid="ignore"):
                r2 = 100*(1-(target-prediction).var(axis=1)/target.var(axis=1))
                sharpe = np.sqrt(12)*returns.mean(axis=1)/returns.std(axis=1, ddof=1)
            estimates[model] = [r2, sharpe]
        for measure, nonlinear, linear in zip(("R² (pp)", "Sharpe"),
                                               estimates["Nonlinear ridge"],
                                               estimates["Linear ridge"]):
            diff = nonlinear-linear
            valid = np.isfinite(diff[1:])
            interval = np.percentile(diff[1:][valid], [2.5, 97.5]) if valid.any() else [np.nan]*2
            rows.append([T, measure, n, nonlinear[0], linear[0], diff[0], *interval])
    return pd.DataFrame(rows, columns=columns).set_index(["T", "Measure"])


def _importance_table(months, y, feature_names, drop, full, vi_draws, holdout):
    names = list(feature_names)
    records = []
    if vi_draws:
        for name in ["full", *names]:
            d = np.asarray(full if name == "full" else drop[name], dtype=float)
            if d.shape != (len(y)-12,) or not np.isfinite(d).all():
                raise ValueError(f"Invalid 12-month Figure 11 forecast for {name}")
        for sample, mask in _sample_masks(months, 12, holdout).items():
            actual = y[12:][mask]
            reference = _forecast_metrics(actual, np.asarray(full)[mask])
            for name in names:
                omitted = _forecast_metrics(actual, np.asarray(drop[name])[mask])
                records.append((sample, name, reference[0]-omitted[0], reference[1]-omitted[1]))
    cols = ["sample", "Omitted predictor", "R² change (pp)", "Sharpe change"]
    return pd.DataFrame.from_records(records, columns=cols).set_index(cols[:2])


def _count_label(count, goal, accepted_draws=None):
    if accepted_draws is not None and count == accepted_draws:
        return f"{count:,} / {goal:,} draws · final at user cutoff"
    return f"{count:,} / {goal:,} draws · " + (
        "complete" if count == goal else "partial" if count else "pending")


def _curve_figure(number, curves, count, label, holdout):
    specs = {
        7: [(12,"r2","A · Forecast R² (%)"), (12,"beta_norm2","B · Squared coefficient norm"),
            (12,"mean","C · Monthly mean"), (12,"vol","D · Monthly volatility")],
        8: [(12,"sr","A · Sharpe ratio"), (12,"alpha","B · Monthly alpha"),
            (12,"ir","C · Information ratio"), (12,"t_alpha","D · Alpha t-statistic")],
        9: [(60,"ir","A · IR, T = 60"), (60,"t_alpha","B · Alpha t, T = 60"),
            (120,"ir","C · IR, T = 120"), (120,"t_alpha","D · Alpha t, T = 120")],
    }
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.0), layout="constrained", squeeze=False)
    colors = plt.cm.viridis(np.linspace(.05, .91, len(PENALTIES)))
    periods = {"original":"Original sample", "post":f"{holdout[0]} to {holdout[1]}"}
    for row, sample in enumerate(periods):
        for col, (T, metric, title) in enumerate(specs[number]):
            ax = axes[row, col]
            if count and curves is not None and len(curves):
                chunk = curves.loc[(curves["sample"]==sample) & (curves["T"]==T)]
                if chunk.empty:
                    raise ValueError(f"Missing curve statistics for {sample}, T={T}")
                for z, color in zip(PENALTIES, colors):
                    line = chunk.loc[np.isclose(chunk["z"], z, atol=0, rtol=1e-10)].sort_values("P")
                    if line.empty or line["P"].duplicated().any():
                        raise ValueError(f"Expected seed-averaged curve at z={z}, {sample}, T={T}")
                    ax.plot(line["P"]/T, line[metric]*(100 if metric=="r2" else 1),
                            color=color, linewidth=1.3)
            else:
                ax.text(.5, .5, "Awaiting curve draws", ha="center", va="center", transform=ax.transAxes)
            ax.axvline(1, color=".45", ls=":", lw=1)
            ax.set_xscale("log")
            ax.grid(axis="y",color=".9",linewidth=.6)
            ax.set_title(title, fontsize=10)
            if row==1: ax.set_xlabel("Features / training months")
            if col==0: ax.set_ylabel(periods[sample], fontweight="bold", fontsize=9)
    handles = [plt.Line2D([], [], color=c, label=f"$10^{{{int(np.log10(z))}}}$")
               for c,z in zip(colors,PENALTIES)]
    fig.legend(handles=handles, loc="outside lower center", ncol=7,
               title="Ridge penalty z", frameon=False, fontsize=8)
    fig.suptitle(f"Figure {number}  ·  {label}",fontsize=14)
    return fig


def _positions_figure(months, forecasts, draws, label, holdout):
    fig, axes = plt.subplots(1,2,figsize=(13.5,3.6),layout="constrained", width_ratios=[1.5,1])
    for ax, sample in zip(axes, SAMPLE_NAMES):
        first, last = (months[12],pd.Period("2020-12",freq="M")) if sample=="original" else holdout
        if sample=="original":
            for peak,trough in RECESSIONS:
                ax.axvspan(pd.Period(peak,"M").start_time,pd.Period(trough,"M").end_time,
                           color=".9",linewidth=0)
        if draws:
            for T,color in zip(WINDOWS,WINDOW_COLORS):
                # Compute the trailing mean before restricting the display to the holdout.
                s = pd.Series(forecasts[T,"Nonlinear ridge"], index=months[T:]).rolling(6).mean()
                dates = s.loc[first:last]
                ax.plot(dates.index.to_timestamp(), dates, label=f"T = {T}", lw=1.25, color=color)
            ax.legend(frameon=False,ncol=3,fontsize=8)
        else:
            ax.text(.5,.5,"Awaiting nonlinear forecasts",ha="center",va="center",transform=ax.transAxes)
        ax.set_title(f"{first} to {last}",fontsize=10)
        ax.set_xlim(first.start_time,last.end_time)
        ax.axhline(0,color=".45",lw=.7)
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Market position, six-month average")
    fig.suptitle(f"Figure 10  ·  Timing positions  ·  {label}",fontsize=14)
    return fig


def _vi_figure(importance, draws, label, holdout):
    fig, axes = plt.subplots(2,2,figsize=(13.5,6.0),sharex="col",layout="constrained")
    order = (importance.loc["original"].sort_values("R² change (pp)",ascending=False).index
             if draws else [])
    for j, sample in enumerate(SAMPLE_NAMES):
        for i, field in enumerate(("R² change (pp)", "Sharpe change")):
            ax=axes[i,j]
            if draws:
                vals = importance.loc[sample].reindex(order)[field]
                color = "#23697b" if i==0 else "#b45c2f"
                ax.bar(np.arange(len(vals)), vals, color=color,width=.75)
                ax.set_xticks(np.arange(len(vals)),order,rotation=55,ha="right",fontsize=8)
            else:
                ax.text(.5,.5,"Awaiting matched leave-one-out draws",ha="center",va="center",
                        transform=ax.transAxes)
            ax.axhline(0,color=".45",lw=.7)
            ax.grid(axis="y",alpha=.15)
            if j==0: ax.set_ylabel(field)
        axes[0,j].set_title("Original sample" if j==0 else f"{holdout[0]} to {holdout[1]}",
                            fontsize=10)
    fig.suptitle(f"Figure 11  ·  Full model minus refit with one predictor omitted  ·  "
                 f"{label}",fontsize=13)
    return fig


def render_exhibits(months, y, feature_names, forecasts, curves, drop_forecasts, *,
                    draws, vi_draws, target_draws=10_000, accepted_draws=None,
                    holdout=("2024-01","2025-12"), vi_full_forecast=None):
    """Build exhibits from a consistent snapshot of original and post-publication forecasts.

    months indexes y and starts at 1930-01. Forecasts[(T, model)] starts at months[T].
    curves contains one row per sample ('original'/'post'), T, actual P and z, with
    statistics averaged across draws. beta_norm2 is time-averaged within each sample.
    drop_forecasts maps each predictor name to its mean omission-model forecast. The full
    Figure 11 forecast must use the same seed set as the leave-one-out models.
    """
    months = pd.PeriodIndex(months,freq="M")
    holdout = tuple(pd.Period(m,freq="M") for m in holdout)
    y = np.asarray(y,dtype=float)
    if (not months.equals(pd.period_range("1930-01",months[-1],freq="M"))
            or y.shape != (len(months),) or not np.isfinite(y).all()):
        raise ValueError("Expected finite monthly targets from January 1930")
    if not (0 <= vi_draws <= draws <= target_draws and target_draws > 0):
        raise ValueError("Inconsistent draw counts")
    if holdout[0] <= pd.Period("2020-12",freq="M") or holdout[1] > months[-1]:
        raise ValueError("Post-publication sample lies outside the supplied target months")
    if len(pd.period_range(*holdout,freq="M")) != 24:
        raise ValueError("The two-year holdout requires 24 consecutive target months")
    _check_forecasts(months, forecasts, draws)
    original, post = SAMPLE_NAMES.values()
    pub = published_table()
    estimated = _estimated_tables(months,y,forecasts,draws,holdout)
    table = pd.concat({"Table I, published":pub,original:estimated["original"],
                       post:estimated["post"]},names=["Source"])
    headline = table[["R² (%)","Sharpe"]].unstack("Source").reindex(
        columns=pd.MultiIndex.from_product([["R² (%)","Sharpe"],["Table I, published",original,post]]))
    if vi_draws and vi_full_forecast is None and vi_draws != draws:
        raise ValueError("Supply the full forecast averaged over the exact Figure 11 seed set")
    full = vi_full_forecast if vi_full_forecast is not None else forecasts.get((12,"Nonlinear ridge"))
    importance = _importance_table(months,y,feature_names,drop_forecasts,full,vi_draws,holdout)
    curve_draws = draws if curves is not None and len(curves) else 0
    if accepted_draws is not None and not (0 < accepted_draws == draws == curve_draws == vi_draws < target_draws):
        raise ValueError("All exhibit groups must use the same accepted final seed set")
    labels = [_count_label(c, target_draws, accepted_draws) for c in (draws, curve_draws, vi_draws)]
    figures = {n:_curve_figure(n,curves,curve_draws,labels[1],holdout) for n in (7,8,9)}
    figures[10] = _positions_figure(months,forecasts,draws,labels[0],holdout)
    figures[11] = _vi_figure(importance,vi_draws,labels[2],holdout)
    status = pd.DataFrame({
        "Exhibit":["Table I and Figure 10","Figures 7–9","Figure 11"],
        "Finished independent draws":[draws,curve_draws,vi_draws],
        ("Originally planned draws" if accepted_draws is not None else "Requested independent draws"):target_draws,
        "Run status":labels,
    }).set_index("Exhibit")
    reference_dir = Path(__file__).resolve().parent / "paper" / "group-draft" / "figures"
    return {"status":status, "table":table, "headline":headline,
            "original_gap":estimated["original"]-pub,
            "holdout_evidence":_holdout_evidence(months,y,forecasts,draws,holdout),
            "importance":importance, "figures":figures,
            "reference_paths":{n:reference_dir/f"journal-{n}.png" for n in FIGURE_PAGES}}
