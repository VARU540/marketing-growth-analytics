"""
MULTI-TOUCH ATTRIBUTION: last-click vs first-click vs linear vs Markov-chain (removal effect).

Why: platforms report ROAS using their own (usually last-click-ish) view. Search & retargeting 'harvest' demand
created earlier by awareness channels. Markov attribution asks: "if this channel disappeared, how many sales would we lose?"
"""
import numpy as np
import pandas as pd


def parse_paths(j: pd.DataFrame):
    j = j.copy()
    j["touches"] = j.path.str.split(" > ")
    return j


def heuristic_attribution(j: pd.DataFrame) -> pd.DataFrame:
    conv = j[j.converted == 1]
    last = conv.groupby(conv.touches.str[-1]).revenue.sum()
    first = conv.groupby(conv.touches.str[0]).revenue.sum()
    lin = {}
    for t, r in zip(conv.touches, conv.revenue):
        for ch in t:
            lin[ch] = lin.get(ch, 0) + r / len(t)
    return pd.DataFrame({"last_click": last, "first_click": first, "linear": pd.Series(lin)}).fillna(0)


def _transition_matrix(j: pd.DataFrame):
    chans = sorted({c for t in j.touches for c in t})
    states = ["START"] + chans + ["CONV", "NULL"]
    idx = {s: i for i, s in enumerate(states)}
    M = np.zeros((len(states), len(states)))
    for t, c in zip(j.touches, j.converted):
        seq = ["START"] + t + ["CONV" if c else "NULL"]
        for a, b in zip(seq[:-1], seq[1:]):
            M[idx[a], idx[b]] += 1
    M[idx["CONV"], idx["CONV"]] = 1; M[idx["NULL"], idx["NULL"]] = 1
    P = M / M.sum(axis=1, keepdims=True)
    return P, states, idx, chans


def _p_conv(P, idx):
    """Probability of ending in CONV starting from START (absorbing Markov chain)."""
    transient = [i for s, i in idx.items() if s not in ("CONV", "NULL")]
    Q = P[np.ix_(transient, transient)]
    R = P[np.ix_(transient, [idx["CONV"]])]
    N = np.linalg.inv(np.eye(len(Q)) - Q)
    return (N @ R)[transient.index(idx["START"]), 0]


def markov_attribution(j: pd.DataFrame):
    P, states, idx, chans = _transition_matrix(j)
    base = _p_conv(P, idx)
    re = {}
    for ch in chans:
        P2 = P.copy(); i = idx[ch]
        P2[i, :] = 0; P2[i, idx["NULL"]] = 1          # channel removed: everyone who reaches it is lost
        re[ch] = 1 - _p_conv(P2, idx) / base
    re = pd.Series(re)
    share = re / re.sum()
    total_rev = j.loc[j.converted == 1, "revenue"].sum()
    return pd.DataFrame({"removal_effect": re.round(3), "markov_share": share, "markov_revenue": share * total_rev}), base


def compare(j: pd.DataFrame, paid_spend: pd.Series):
    h = heuristic_attribution(j)
    m, base = markov_attribution(j)
    out = h.join(m[["removal_effect", "markov_revenue"]])
    shares = out[["last_click", "first_click", "linear", "markov_revenue"]].div(out[["last_click", "first_click", "linear", "markov_revenue"]].sum())
    shares.columns = [c + "_share" for c in shares.columns]
    out = out.join(shares)
    out["spend_share"] = paid_spend.reindex(out.index) / paid_spend.sum()
    # efficiency among PAID channels only: credit share vs spend share (>1 = deserves more budget)
    paid = out.dropna(subset=["spend_share"]).copy()
    for c in ["last_click", "markov_revenue"]:
        s = paid[c] / paid[c].sum()
        paid[f"{c}_efficiency"] = (s / paid.spend_share).round(2)
    return out, paid, base
