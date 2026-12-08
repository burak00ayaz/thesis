"""Print OpenRouter usage and budgets using read-only API requests."""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import requests
from dotenv import load_dotenv

BASE_URL = "https://openrouter.ai/api/v1"


def fetch(endpoint, api_key, expected_type, **params):
    try:
        response = requests.get(
            f"{BASE_URL}/{endpoint}",
            headers={"Authorization": f"Bearer {api_key}"},
            params=params,
            timeout=30,
            allow_redirects=False,
        )
        if response.status_code != 200:
            print(f"/{endpoint}: HTTP {response.status_code}", file=sys.stderr)
            return None
        data = response.json()
        if isinstance(data, dict) and isinstance(data.get("data"), expected_type):
            return data["data"]
    except requests.RequestException as error:
        print(f"/{endpoint}: {type(error).__name__}", file=sys.stderr)
        return None
    print(f"/{endpoint}: unexpected response format", file=sys.stderr)
    return None


def show(title, data):
    print(f"\n{title}")
    print(json.dumps(data, indent=2, ensure_ascii=False))


def show_activity(rows):
    yesterday = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
    recent = [row for row in rows if row["date"] == yesterday]
    totals = {
        f"{field}_usd": str(sum((Decimal(str(row.get(field) or 0)) for row in recent), Decimal(0)))
        for field in ("usage", "byok_usage_inference")
    }
    for field in ("requests", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens"):
        totals[field] = sum(row.get(field) or 0 for row in recent)
    totals["activity_rows"] = len(recent)
    show(f"Yesterday's reported totals ({yesterday} UTC)", totals)
    show("Activity by model and provider (last 30 completed UTC days)", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-id", help="Scope activity and listed keys to this workspace")
    args = parser.parse_args()

    load_dotenv(Path(__file__).with_name(".env"))
    api_key = os.getenv("OPENROUTER_API_KEY")
    management_key = os.getenv("OPENROUTER_MANAGEMENT_KEY")
    if not api_key and not management_key:
        parser.error("Set OPENROUTER_API_KEY or OPENROUTER_MANAGEMENT_KEY in the environment or open_router/.env")

    failed = False
    if api_key:
        current = fetch("key", api_key, dict)
        if current is None:
            failed = True
        else:
            show("Current API key (spending amounts in USD)", current)
            if current.get("is_management_key") or current.get("is_provisioning_key"):
                management_key = management_key or api_key

    if not management_key:
        print("\nSet OPENROUTER_MANAGEMENT_KEY for account credits, key inventory, and yesterday's activity.")
        return int(failed)

    credits = fetch("credits", management_key, dict)
    if credits is None:
        failed = True
    else:
        remaining = Decimal(str(credits["total_credits"])) - Decimal(str(credits["total_usage"]))
        show("Account credits (USD)", {**credits, "remaining_credits_usd": str(remaining)})

    scope = {"workspace_id": args.workspace_id} if args.workspace_id else {}
    rows = fetch("activity", management_key, list, **scope)
    if rows is None:
        failed = True
    else:
        show_activity(rows)

    keys = []
    while True:
        page = fetch("keys", management_key, list, include_disabled="true", offset=len(keys), **scope)
        if page is None:
            failed = True
            show("API keys retrieved before the request failed", keys)
            break
        if not page:
            show("API keys in the selected or default workspace (spending amounts in USD)", keys)
            break
        keys.extend(page)

    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
