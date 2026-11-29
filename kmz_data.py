"""Frozen original inputs and WRDS/Goyal–Welch extension through December 2025."""
from contextlib import closing
from getpass import getpass
import hashlib
import os
from pathlib import Path
import re
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy.io import loadmat

DATA = Path(__file__).resolve().parent / "data"
NAMES = ["dfy","infl","svar","de","lty","tms","tbl","dfr",
         "dp","dy","ltr","ep","b/m","ntis","lag_excess"]
VINTAGE = {
    "GYdata.mat":"7279bd1119b0aa111121e917b35320097b27da9f62a8ea90f7d8deec49e7e9d6",
    "PredictorData2020.xlsx":"906bc787f34314b12ad49392f8971bf17aba5100b1c8138fbd6e226350db84cf",
    "PredictorData2025.xlsx":"8d210b779442a5a9206702060aac67c1de4283186c0f167ebdb4488d149be872",
}
WRDS_HOST = "wrds-pgdata.wharton.upenn.edu"
LEGACY_FILE = DATA/"crsp_msp500_vwretd_1926_2020.csv"
UPDATED_FILE = DATA/"crsp_msp500_v2_2020_2025.csv"


def wrds_connection():
    import psycopg2
    username = os.environ.get("WRDS_USERNAME") or os.environ.get("PGUSER")
    files = [os.environ.get("PGPASSFILE")]
    if os.environ.get("APPDATA"):
        files.append(Path(os.environ["APPDATA"])/"postgresql"/"pgpass.conf")
    files.append(Path.home()/".pgpass")
    options = dict(host=WRDS_HOST,port=9737,dbname="wrds",sslmode="require",connect_timeout=30)
    for candidate in filter(None,files):
        path = Path(candidate).expanduser()
        if path.is_file():
            with path.open(encoding="utf-8-sig") as source:
                for line in source:
                    match = re.match(r"^([^:#]+):([^:]+):([^:]+):([^:]+):",line)
                    if not match:
                        continue
                    h,port,db,user = match.groups()
                    if h in (WRDS_HOST,"*") and port in ("9737","*") and db in ("wrds","*"):
                        if (username and user in (username,"*")) or (not username and user!="*"):
                            username = username or user
                            options["passfile"] = str(path)
                            break
        if "passfile" in options:
            break
    options["user"] = username or input("WRDS username: ").strip()
    if "passfile" not in options and not os.environ.get("PGPASSWORD"):
        options["password"] = getpass("WRDS password: ")
    return psycopg2.connect(**options)


def check_returns(frame, start, end):
    dates=pd.PeriodIndex(pd.to_datetime(frame["date"],errors="raise"),freq="M")
    values=pd.to_numeric(frame["vwretd"],errors="raise").to_numpy(dtype=float)
    if not dates.equals(pd.period_range(start,end,freq="M")):
        raise ValueError(f"Expected exactly one ordered CRSP return per month, {start} to {end}.")
    if not np.isfinite(values).all() or np.any(values < -1):
        raise ValueError("Invalid or missing CRSP return.")
    return pd.Series(values,index=dates)


def fetch_returns():
    """Use the legacy CRSP file to check the frozen baseline and CIZ for the extension."""
    with closing(wrds_connection()) as db, db.cursor() as cur:
        cur.execute("""select caldt as date, vwretd from crsp.msp500
                       where caldt >= %s and caldt < %s order by caldt""",
                    ("1926-01-01","2021-01-01"))
        historical=pd.DataFrame(cur.fetchall(),columns=["date","vwretd"])
        live_old=check_returns(historical,"1926-01","2020-12")
        cached_old=check_returns(pd.read_csv(LEGACY_FILE),"1926-01","2020-12")
        np.testing.assert_allclose(live_old, cached_old, atol=1e-12,rtol=0,
                                   err_msg="Legacy data changed; original replication remains frozen.")
        cur.execute("""select caldt as date, vwretd from crsp.msp500_v2
                       where caldt >= %s and caldt < %s order by caldt""",
                    ("2020-01-01","2026-01-01"))
        frame=pd.DataFrame(cur.fetchall(),columns=["date","vwretd"])
        check_returns(frame,"2020-01","2025-12")
    with tempfile.NamedTemporaryFile("w",dir=DATA,suffix=".csv",delete=False,newline="") as tmp:
        temp=Path(tmp.name)
        frame.to_csv(tmp,index=False)
    try:
        temp.replace(UPDATED_FILE)
    finally:
        temp.unlink(missing_ok=True)


def read_workbook(name):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Cannot parse header or footer")
        df=pd.read_excel(DATA/name,sheet_name="Monthly")
    df.index=pd.PeriodIndex(pd.to_datetime(df.pop("yyyymm").astype(str),format="%Y%m"),freq="M")
    if not df.index.equals(pd.period_range(df.index[0],df.index[-1],freq="M")):
        raise ValueError(f"Missing or duplicate months in {name}")
    return df


def monthly_signals(workbook):
    """Build each signal as observed in month s, before its one-month forecast lag."""
    w=workbook
    p,d,e=np.log(w["Index"]),np.log(w.D12),np.log(w.E12)
    return pd.DataFrame({"dfy":w.BAA-w.AAA,"infl":w.infl,"svar":w.svar,
        "de":d-e,"lty":w.lty,"tms":w.lty-w.tbl,"tbl":w.tbl,
        "dfr":w.corpr-w.ltr,"dp":d-p,"dy":d-p.shift(1),"ltr":w.ltr,
        "ep":e-p,"b/m":w["b/m"],"ntis":w.ntis})


def load_inputs(refresh_wrds=False):
    for name,checksum in VINTAGE.items():
        if hashlib.sha256((DATA/name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"{name} differs from the verified input vintage.")
    if refresh_wrds or not UPDATED_FILE.is_file():
        fetch_returns()
    original_months=pd.period_range("1927-01","2020-12",freq="M")
    original=loadmat(DATA/"GYdata.mat",squeeze_me=True)
    np.testing.assert_array_equal(original["dates"].astype(str), original_months.strftime("%Y%m"))
    past=read_workbook("PredictorData2020.xlsx")
    recent=read_workbook("PredictorData2025.xlsx")
    vintage=pd.concat([past.loc[:"2020-12"],recent.loc["2021-01":"2025-12"]])
    old=check_returns(pd.read_csv(LEGACY_FILE),"1926-01","2020-12")
    new=check_returns(pd.read_csv(UPDATED_FILE),"2020-01","2025-12")
    selected=pd.concat([old.reindex(original_months),new.loc["2021-01":"2025-12"]])
    excess=selected-vintage.Rfree.reindex(selected.index)
    np.testing.assert_allclose(past.loc[original_months,"CRSP_SPvw"]-past.loc[original_months,"Rfree"],
                               original["Y"],atol=1e-12,rtol=0)
    archived=pd.DataFrame(original["X"],index=original_months,columns=NAMES[:-1])
    constructed=monthly_signals(vintage).shift(1)
    np.testing.assert_allclose(constructed.loc[original_months],archived,atol=5e-8,rtol=0)
    signals=pd.concat([archived,constructed.loc["2021-01":"2025-12"]])
    signals["lag_excess"]=excess.shift(1)
    X=(signals/signals.expanding(min_periods=2).std(ddof=1)).iloc[36:]
    y=(excess/np.sqrt(excess.pow(2).shift(1).rolling(12,min_periods=12).mean())).iloc[36:]
    if not X.index.equals(y.index) or not np.isfinite(X).all().all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite or misaligned model inputs.")
    return X.index, X.to_numpy(dtype=float), y.to_numpy(dtype=float), list(NAMES)
