"""Shared paths, SQLite loader and the tiny SQL-block runner."""
import re
import sqlite3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, FIGS, SQL_DIR = ROOT / "data" / "raw", ROOT / "outputs", ROOT / "reports" / "figures", ROOT / "sql"
CONTRIBUTION_MARGIN = 0.55          # assumption: 55% of revenue is left after product, shipping, payment costs (before ads)
BREAK_EVEN_ROAS = 1 / CONTRIBUTION_MARGIN   # ~1.82: below this, an ad rupee loses money

NAVY, TEAL, AMBER, RED, GREY = "#1F3A5F", "#2A9D8F", "#E9A23B", "#D1495B", "#8D99AE"


def ensure_dirs():
    for d in (OUT, FIGS, ROOT / "powerbi" / "data"):
        d.mkdir(parents=True, exist_ok=True)


def get_db():
    con = sqlite3.connect(":memory:")
    pd.read_csv(RAW / "campaigns_daily.csv").to_sql("campaigns_daily", con, index=False)
    pd.read_csv(RAW / "social_posts.csv").to_sql("social_posts", con, index=False)
    pd.read_csv(RAW / "journeys.csv").to_sql("journeys", con, index=False)
    return con


def run_sql(con, file, name):
    text = (SQL_DIR / file).read_text()
    blocks = re.split(r"^-- name:\s*(\w+)[^\n]*$", text, flags=re.M)
    return pd.read_sql_query(dict(zip(blocks[1::2], blocks[2::2]))[name].strip().rstrip(";"), con)


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.figsize": (9, 4.5), "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25, "axes.titleweight": "bold"})
    return plt


def save_fig(fig, name):
    ensure_dirs()
    fig.tight_layout()
    fig.savefig(FIGS / f"{name}.png")
    fig.clf()
