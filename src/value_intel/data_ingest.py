import pandas as pd


def create_sample_financial_data() -> pd.DataFrame:
    """Create a sample fundamentals dataset for POC analysis."""
    companies = [
        "Novus Energy",
        "Apex Logistics",
        "Helix Health",
        "BluePeak Financial",
        "Veridian Tech",
    ]

    data = {
        "company": companies,
        "revenue_musd": [8_500, 4_200, 6_100, 9_300, 7_050],
        "ebitda_musd": [1_200, 520, 870, 1_100, 980],
        "net_income_musd": [680, 240, 340, 520, 450],
        "total_assets_musd": [14_500, 6_700, 9_200, 16_800, 12_400],
        "total_liabilities_musd": [8_700, 3_600, 5_100, 9_800, 7_000],
        "shareholders_equity_musd": [5_800, 3_100, 4_100, 7_000, 5_400],
        "capex_musd": [320, 115, 210, 295, 260],
        "free_cash_flow_musd": [510, 170, 220, 450, 320],
    }
    return pd.DataFrame(data)


def load_company_fundamentals(csv_path: str) -> pd.DataFrame:
    """Load company fundamentals from a CSV file."""
    df = pd.read_csv(csv_path)
    required_columns = [
        "company",
        "revenue_musd",
        "ebitda_musd",
        "net_income_musd",
        "total_assets_musd",
        "total_liabilities_musd",
        "shareholders_equity_musd",
        "capex_musd",
        "free_cash_flow_musd",
    ]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df
