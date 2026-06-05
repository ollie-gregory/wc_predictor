"""
World Cup 2026 group stage prediction optimiser.

Scoring rule: correct pick scores 10 / k, where k = number of players who picked that outcome.

Usage:
    pip install requests scipy pandas tabulate
    python wc_predictor.py --api-key API_KEY
    python wc_predictor.py --api-key API_KEY --n 100 --participation 0.4 \
        --frac-quant 0.3 --beta-quant 0.9 --beta-trader 0.5
"""

import argparse
import math
import requests
import pandas as pd
from tabulate import tabulate


# ---------------------------------------------------------------------------
# Odds fetching
# ---------------------------------------------------------------------------

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
WC_SPORT_KEY = "soccer_fifa_world_cup"


def fetch_matches(api_key: str) -> list[dict]:
    url = f"{ODDS_API_BASE}/sports/{WC_SPORT_KEY}/odds"
    params = {
        "apiKey": api_key,
        "regions": "uk",
        "markets": "h2h",
        "oddsFormat": "decimal",
        "dateFormat": "iso",
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    remaining = resp.headers.get("x-requests-remaining", "?")
    print(f"  API requests remaining this month: {remaining}")
    return data


def extract_probabilities(match: dict) -> dict | None:
    """
    Return dict with keys: home, draw, away, home_team, away_team, commence_time.
    Picks the bookmaker with the most markets (usually most liquid).
    Strips the vig using the standard normalisation method.
    """
    bookmakers = match.get("bookmakers", [])
    if not bookmakers:
        return None

    preferred = ["bet365", "pinnacle", "williamhill"]
    bm = next((b for b in bookmakers if b["key"] in preferred), bookmakers[0])

    h2h = next((m for m in bm["markets"] if m["key"] == "h2h"), None)
    if not h2h or len(h2h["outcomes"]) != 3:
        return None

    outcomes = {o["name"]: o["price"] for o in h2h["outcomes"]}
    home_team = match["home_team"]
    away_team = match["away_team"]

    draw_key = next((k for k in outcomes if k not in (home_team, away_team)), None)
    if draw_key is None:
        return None

    raw = {
        "home": 1 / outcomes[home_team],
        "draw": 1 / outcomes[draw_key],
        "away": 1 / outcomes[away_team],
    }
    total = sum(raw.values())

    return {
        "home_team": home_team,
        "away_team": away_team,
        "commence_time": match["commence_time"],
        "home": raw["home"] / total,
        "draw": raw["draw"] / total,
        "away": raw["away"] / total,
    }


# ---------------------------------------------------------------------------
# Crowd model
# ---------------------------------------------------------------------------

def crowd_pick_distribution(
    p_home: float,
    p_draw: float,
    p_away: float,
    frac_quant: float,
    beta_quant: float,
    beta_trader: float,
) -> tuple[float, float, float]:
    """
    Model the crowd's probability of picking each outcome.

    Each group picks proportional to p^(1/beta):
      beta = 1  -> rational (picks = true probs)
      beta < 1  -> herds to favourites (over-picks high-p outcomes)
      beta > 1  -> contrarian / more uniform

    Returns (q_home, q_draw, q_away) summing to 1.
    """
    def biased(probs, beta):
        raw = [p ** (1.0 / beta) for p in probs]
        s = sum(raw)
        return [r / s for r in raw]

    probs = [p_home, p_draw, p_away]
    q_quant = biased(probs, beta_quant)
    q_trader = biased(probs, beta_trader)

    frac_trader = 1.0 - frac_quant
    q = [frac_quant * q_quant[i] + frac_trader * q_trader[i] for i in range(3)]
    return tuple(q)


# ---------------------------------------------------------------------------
# EV calculation
# ---------------------------------------------------------------------------

def ev_pick(p_correct: float, q: float, n_eff: int) -> float:
    """
    Expected score for picking an outcome with true probability p_correct,
    given estimated crowd pick-rate q and effective player count n_eff.

    E[score] = p_correct * E[10 / (1 + Bin(n_eff - 1, q))]

    E[1 / (1 + Bin(n, q))] = sum_{k=0}^{n} C(n,k) * q^k * (1-q)^(n-k) * 1/(1+k)

    This equals (1 - (1-q)^(n+1)) / (q * (n+1)) for q > 0, which is the
    closed-form solution via the beta-binomial identity.
    """
    n = n_eff - 1
    if n < 0:
        n = 0

    if q <= 0:
        return p_correct * 10.0

    if q >= 1:
        return p_correct * 10.0 / n_eff

    # closed form: E[1/(1+Bin(n,q))] = (1-(1-q)^(n+1)) / (q*(n+1))
    expected_inv_k = (1 - (1 - q) ** (n + 1)) / (q * (n + 1))
    return p_correct * 10.0 * expected_inv_k


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyse_matches(
    matches_data: list[dict],
    n: int,
    participation: float,
    frac_quant: float,
    beta_quant: float,
    beta_trader: float,
) -> pd.DataFrame:
    n_eff = max(1, round(n * participation))
    print(f"\n  Effective player count: {n_eff} (N={n}, participation={participation:.0%})\n")

    rows = []
    for match in matches_data:
        probs = extract_probabilities(match)
        if probs is None:
            continue

        p_h, p_d, p_a = probs["home"], probs["draw"], probs["away"]
        q_h, q_d, q_a = crowd_pick_distribution(
            p_h, p_d, p_a, frac_quant, beta_quant, beta_trader
        )

        ev_h = ev_pick(p_h, q_h, n_eff)
        ev_d = ev_pick(p_d, q_d, n_eff)
        ev_a = ev_pick(p_a, q_a, n_eff)

        best_outcome, best_ev = max(
            [("Home win", ev_h), ("Draw", ev_d), ("Away win", ev_a)],
            key=lambda x: x[1],
        )

        rows.append({
            "Match": f"{probs['home_team']} vs {probs['away_team']}",
            "Date": probs["commence_time"][:10],
            "P(home)": p_h,
            "P(draw)": p_d,
            "P(away)": p_a,
            "Q(home)": q_h,
            "Q(draw)": q_d,
            "Q(away)": q_a,
            "EV(home)": ev_h,
            "EV(draw)": ev_d,
            "EV(away)": ev_a,
            "Optimal pick": best_outcome,
            "EV": best_ev,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.sort_values("Date")
    return df

def generate_report(df: pd.DataFrame) -> str:
    display = df[[
        "Match", "Date",
        "P(home)", "P(draw)", "P(away)",
        "Q(home)", "Q(draw)", "Q(away)",
        "EV(home)", "EV(draw)", "EV(away)",
        "Optimal pick", "EV",
    ]].copy()

    pct_cols = ["P(home)", "P(draw)", "P(away)",
                "Q(home)", "Q(draw)", "Q(away)"]

    for c in pct_cols:
        display[c] = display[c].map(lambda x: f"{x:.1%}")

    ev_cols = ["EV(home)", "EV(draw)", "EV(away)", "EV"]

    for c in ev_cols:
        display[c] = display[c].map(lambda x: f"{x:.3f}")

    report = tabulate(
        display,
        headers="keys",
        tablefmt="rounded_outline",
        showindex=False
    )

    report += "\n\nPick summary:\n"
    report += df["Optimal pick"].value_counts().to_string()

    report += (
        f"\n\nMean EV per match: {df['EV'].mean():.3f}"
        f"\nTotal expected score (all correct): {df['EV'].sum():.2f}"
    )

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="WC 2026 prediction optimiser")
    p.add_argument("--api-key", required=True, help="Odds API key (the-odds-api.com)")
    p.add_argument("--n", type=int, default=100, help="Total eligible players")
    p.add_argument("--participation", type=float, default=0.6, help="Fraction who enter")
    p.add_argument("--frac-quant", type=float, default=0.25, help="Fraction who are quants")
    p.add_argument("--beta-quant", type=float, default=0.9,
                   help="Quant pick bias (1=rational, <1=herds to fav)")
    p.add_argument("--beta-trader", type=float, default=0.5,
                   help="Trader pick bias (1=rational, <1=herds to fav)")
    p.add_argument("--csv", type=str, default=None, help="Optional: save results to CSV path")
    p.add_argument("--txt", type=str, default=None, help="Optional: save formatted report to text file")
    p.add_argument("--xlsx", type=str, default=None, help="Optional: save results to Excel workbook")
    return p.parse_args()


def main():
    args = parse_args()

    print("Fetching World Cup odds...")
    raw = fetch_matches(args.api_key)
    print(f"  Found {len(raw)} matches with odds")

    df = analyse_matches(
        raw,
        n=args.n,
        participation=args.participation,
        frac_quant=args.frac_quant,
        beta_quant=args.beta_quant,
        beta_trader=args.beta_trader,
    )

    if df.empty:
        print("No matches found with 1X2 odds. The group stage may not be listed yet.")
        return

    report = generate_report(df)
    print(report)

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"\n  Full results saved to {args.csv}")
    if args.txt:
        with open(args.txt, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\nText report saved to {args.txt}")
    if args.xlsx:
        with pd.ExcelWriter(args.xlsx, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Predictions", index=False)
        print(f"\nExcel report saved to {args.xlsx}")


if __name__ == "__main__":
    main()
