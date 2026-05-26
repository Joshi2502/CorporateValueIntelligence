import os
from typing import Optional

try:
    import openai
except ImportError:  # pragma: no cover
    openai = None


def build_strategy_prompt(company: str, summary: str, signals: dict) -> str:
    return (
        f"Generate a concise corporate finance briefing for {company}. "
        f"Context: {summary} "
        f"Key signals include EBITDA margin {signals['ebitda_margin']:.2%}, "
        f"ROA {signals['return_on_assets']:.2%}, ROE {signals['return_on_equity']:.2%}, "
        f"debt-to-equity {signals['debt_to_equity']:.2f}, and cash conversion ratio {signals['cash_conversion_ratio']:.2f}. "
        "Provide a short recommendation for an executive audience."
    )


def generate_corporate_finance_brief(
    company: str,
    summary: str,
    signals: dict,
    model: str = "gpt-4o-mini",
    api_key: Optional[str] = None,
) -> str:
    """Generate an executive-style corporate finance brief using an LLM."""
    prompt = build_strategy_prompt(company, summary, signals)

    if openai is None:
        return (
            "[LLM not installed] "
            "Install openai and configure OPENAI_API_KEY to generate a full narrative. "
            f"Prompt used: {prompt}"
        )

    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY is required to generate a report.")

    client = openai.OpenAI(api_key=key)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=280,
    )
    return response.choices[0].message.content.strip()
