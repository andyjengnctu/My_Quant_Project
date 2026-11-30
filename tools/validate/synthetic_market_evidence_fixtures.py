"""Dependency-free synthetic publications; never production market evidence."""


def make_synthetic_premarket_evidence(tickers, *, effective_from="1990-01-01", market="twse", instrument_kind="stock"):
    return {
        "schema_version": 1,
        "sources": {"synthetic_original": {
            "authority": "TWSE", "source_url": "https://www.twse.com.tw/synthetic-validation-only",
            "source_sha256": "a" * 64, "kind": "historical_publication",
            "original_published_at": "1989-12-31T12:00:00+08:00",
            "original_publication_verified": True, "revision_review_complete": True,
            "revision_conflict": False,
        }},
        "memberships": [dict(record_id=f"synthetic_membership_{ticker}", source_id="synthetic_original",
                             stock_id=str(ticker), market=market, instrument_kind=instrument_kind,
                             effective_from=effective_from, effective_through=None) for ticker in tickers],
        "announcements": [], "outcomes": [],
    }
