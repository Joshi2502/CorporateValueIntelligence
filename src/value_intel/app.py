import argparse
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from .analytics import compute_finance_signals, rank_companies
from .anomaly import detect_anomalies
from .data_ingest import create_sample_financial_data
from .llm_report import generate_corporate_finance_brief


def format_company_insights(row) -> str:
    return (
        f"Company: {row['company']}\n"
        f"  EBITDA margin: {row['ebitda_margin']:.2%}\n"
        f"  ROA: {row['return_on_assets']:.2%}\n"
        f"  ROE: {row['return_on_equity']:.2%}\n"
        f"  Debt/Equity: {row['debt_to_equity']:.2f}\n"
        f"  Cash conversion: {row['cash_conversion_ratio']:.2f}\n"
        f"  Neural signal score (PyTorch): {row['neural_score']:.3f}\n"
    )


def build_summary(df):
    top = df.iloc[0]
    return (
        f"This dataset includes {len(df)} sample companies intended to illustrate corporate finance strategy signals. "
        f"The top-ranked company is {top['company']} with a strong combination of profitability, return metrics, and cash conversion."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Corporate Value Intelligence Assistant proof-of-concept."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("report.txt"),
        help="Write the executive summary to a file.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Run analytics only without generating an LLM brief.",
    )
    args = parser.parse_args()

    df = create_sample_financial_data()
    analysis = compute_finance_signals(df)
    top_companies = rank_companies(analysis, top_k=3)

    report_lines = [
        "Corporate Value Intelligence Assistant\n",
        "Top 3 ranked companies by signal score:\n",
    ]
    report_lines.extend(format_company_insights(row) for _, row in top_companies.iterrows())
    report_lines.append("\nPeer benchmarking and narrative support can be added with enterprise data sources and LLM integration.\n")

    errors, flags = detect_anomalies(analysis)
    report_lines.append("\nAnomaly Detection (TensorFlow/Keras autoencoder):\n")
    for i, (_, row) in enumerate(analysis.iterrows()):
        status = "FLAGGED" if flags[i] else "normal"
        report_lines.append(f"  {row['company']}: reconstruction error={errors[i]:.5f}  [{status}]")

    if not args.no_llm:
        top = top_companies.iloc[0]
        signals = top[[
            "ebitda_margin",
            "return_on_assets",
            "return_on_equity",
            "debt_to_equity",
            "cash_conversion_ratio",
        ]].to_dict()
        summary = build_summary(analysis)
        brief = generate_corporate_finance_brief(
            company=top["company"],
            summary=summary,
            signals=signals,
        )
        report_lines.append("LLM-generated executive brief:\n")
        report_lines.append(brief)

    args.output.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Report written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
