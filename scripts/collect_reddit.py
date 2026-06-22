#!/usr/bin/env python3
"""Collect public Reddit posts/comments for TakeMeter annotation.

Uses the PullPush archive API (no Reddit API key required).
Example:
    python scripts/collect_reddit.py --subreddit nba --limit 250 --output data/raw_posts.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import requests

PULLPUSH_BASE = "https://api.pullpush.io/reddit/search"
MIN_TEXT_LEN = 20
SKIP_PATTERNS = re.compile(r"^\[?(deleted|removed)\]?$", re.I)


def clean_text(text: str) -> str | None:
    text = text.strip()
    if len(text) < MIN_TEXT_LEN or SKIP_PATTERNS.match(text):
        return None
    return text


def extract_submission_text(item: dict) -> str | None:
    title = (item.get("title") or "").strip()
    body = (item.get("selftext") or "").strip()
    if body in ("", "[removed]", "[deleted]"):
        text = title
    else:
        text = f"{title}\n\n{body}".strip()
    return clean_text(text)


def pullpush_search(
    session: requests.Session,
    endpoint: str,
    subreddit: str,
    limit: int,
    sort: str = "desc",
    sort_type: str = "created_utc",
) -> list[dict]:
    """Paginate PullPush search until `limit` items are returned."""
    results: list[dict] = []
    before: int | None = None
    page_size = min(100, limit)

    while len(results) < limit:
        params: dict[str, str | int] = {
            "subreddit": subreddit,
            "size": page_size,
            "sort": sort,
            "sort_type": sort_type,
        }
        if before is not None:
            params["before"] = before

        resp = session.get(f"{PULLPUSH_BASE}/{endpoint}", params=params, timeout=60)
        resp.raise_for_status()
        batch = resp.json().get("data", [])
        if not batch:
            break

        results.extend(batch)
        before = batch[-1].get("created_utc")
        time.sleep(0.5)

    return results[:limit]


def collect_posts(session: requests.Session, subreddit: str, limit: int) -> list[str]:
    texts: list[str] = []
    for item in pullpush_search(session, "submission", subreddit, limit * 2):
        text = extract_submission_text(item)
        if text and text not in texts:
            texts.append(text)
        if len(texts) >= limit:
            break
    return texts


def collect_comments(session: requests.Session, subreddit: str, limit: int) -> list[str]:
    texts: list[str] = []
    for item in pullpush_search(session, "comment", subreddit, limit * 2):
        text = clean_text(item.get("body") or "")
        if text and text not in texts:
            texts.append(text)
        if len(texts) >= limit:
            break
    return texts


def collect_mixed(
    session: requests.Session, subreddit: str, limit: int, comment_ratio: float = 0.4
) -> list[str]:
    post_target = int(limit * (1 - comment_ratio))
    comment_target = limit - post_target

    texts = collect_posts(session, subreddit, post_target)
    comments = collect_comments(session, subreddit, comment_target)
    for c in comments:
        if c not in texts:
            texts.append(c)
    return texts[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Reddit text for TakeMeter")
    parser.add_argument("--subreddit", default="nba", help="Subreddit name (default: nba)")
    parser.add_argument("--limit", type=int, default=250, help="Number of examples to collect")
    parser.add_argument("--output", type=Path, default=Path("data/raw_posts.csv"))
    parser.add_argument(
        "--comments-only",
        action="store_true",
        help="Collect only from comment threads (good for reaction labels)",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    session = requests.Session()

    if args.comments_only:
        texts = collect_comments(session, args.subreddit, args.limit)
    else:
        texts = collect_mixed(session, args.subreddit, args.limit)

    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "notes"])
        writer.writeheader()
        for text in texts:
            writer.writerow({"text": text, "label": "", "notes": ""})

    print(f"Wrote {len(texts)} examples to {args.output}")
    print("Next: label each row in the CSV, then save as data/labeled_posts.csv")


if __name__ == "__main__":
    main()
