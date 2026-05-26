import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .scoring_model import train_and_score


def compute_finance_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Compute key finance signals for corporate value analysis."""
    analysis = df.copy()
    analysis["ebitda_margin"] = analysis["ebitda_musd"] / analysis["revenue_musd"]
    analysis["net_income_margin"] = analysis["net_income_musd"] / analysis["revenue_musd"]
    analysis["return_on_assets"] = analysis["net_income_musd"] / analysis["total_assets_musd"]
    analysis["return_on_equity"] = analysis["net_income_musd"] / analysis["shareholders_equity_musd"]
    analysis["debt_to_equity"] = analysis["total_liabilities_musd"] / analysis["shareholders_equity_musd"]
    analysis["capex_ratio"] = analysis["capex_musd"] / analysis["revenue_musd"]
    analysis["cash_conversion_ratio"] = analysis["free_cash_flow_musd"] / analysis["ebitda_musd"]

    scaler = MinMaxScaler()
    normalized = scaler.fit_transform(
        analysis[
            [
                "ebitda_margin",
                "net_income_margin",
                "return_on_assets",
                "return_on_equity",
                "debt_to_equity",
                "capex_ratio",
                "cash_conversion_ratio",
            ]
        ]
    )

    analysis[[
        "score_ebitda_margin",
        "score_net_income_margin",
        "score_roa",
        "score_roe",
        "score_debt_to_equity",
        "score_capex_ratio",
        "score_cash_conversion",
    ]] = normalized

    analysis["strategy_signal_score"] = (
        analysis["score_ebitda_margin"] * 0.18
        + analysis["score_net_income_margin"] * 0.18
        + analysis["score_roa"] * 0.16
        + analysis["score_roe"] * 0.16
        + (1 - analysis["score_debt_to_equity"]) * 0.14
        + (1 - analysis["score_capex_ratio"]) * 0.1
        + analysis["score_cash_conversion"] * 0.08
    )
    analysis["neural_score"] = train_and_score(analysis)
    return analysis


def rank_companies(df: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    """Return the top-ranked companies by neural signal score."""
    ranked = df.sort_values(by="neural_score", ascending=False).reset_index(drop=True)
    return ranked.head(top_k)


def benchmark_peers(df: pd.DataFrame, group: str = None) -> pd.DataFrame:
    """Benchmark the peer group in the dataset."""
    if group is None:
        return df.describe().transpose()
    return df.groupby(group).describe().transpose()
