"""Scrape Billboard music news into JSON files for local indexing."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from dateutil import parser as dateparser

BASE = "https://www.billboard.com"
LISTING_ROOT = "https://www.billboard.com/c/music/music-news/"
LISTING_PAGE_TEMPLATE = "https://www.billboard.com/c/music/music-news/page/{page}/"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; MusicCRSNewsScraper/1.0)"}
REQUEST_SLEEP = 0.6


def parse_time_input(input_string: str, current_time: datetime | None = None) -> str | None:
    current_time = current_time or datetime.now()
    normalized = input_string.strip().upper()
    relative_match = re.match(
        r"(\d+)\s*(HR|HOUR|DAY|WK|WEEK|MIN|MINUTE|SEC|SECOND)S?\s+AGO",
        normalized,
    )
    if relative_match:
        value = int(relative_match.group(1))
        unit = relative_match.group(2)
        if unit.startswith("SEC"):
            delta = timedelta(seconds=value)
        elif unit.startswith("MIN"):
            delta = timedelta(minutes=value)
        elif unit.startswith(("HR", "HOUR")):
            delta = timedelta(hours=value)
        elif unit.startswith("D"):
            delta = timedelta(days=value)
        elif unit.startswith("W"):
            delta = timedelta(weeks=value)
        else:
            return None
        return (current_time - delta).strftime("%Y-%m-%dT%H")

    for fmt in ("%m/%d/%y", "%m/%d/%Y"):
        try:
            return datetime.strptime(input_string, fmt).strftime("%Y-%m-%dT%H")
        except ValueError:
            pass
    return None


def parse_listing_html(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    results = []
    for div in soup.find_all("div", class_="story-grid-secondary"):
        h3 = div.find("h3")
        time_tag = div.find("time")
        if not h3 or not time_tag:
            continue
        link = h3.find("a", href=True)
        if not link:
            continue
        date_text = time_tag.get_text(" ", strip=True)
        results.append(
            {
                "title": link.get_text(" ", strip=True),
                "url": urljoin(BASE, link["href"]),
                "date": date_text,
                "date_iso": parse_time_input(date_text),
            }
        )
    return results


def scrape_listing_pages(start_page: int = 1, max_pages: int = 5) -> list[dict]:
    all_items = []
    for page in range(start_page, max_pages + 1):
        url = LISTING_ROOT if page == 1 else LISTING_PAGE_TEMPLATE.format(page=page)
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        items = parse_listing_html(response.text)
        if not items:
            break
        all_items.extend(items)
        time.sleep(REQUEST_SLEEP)
    return all_items


def fetch_article_body(article_url: str) -> str:
    response = requests.get(article_url, headers=HEADERS, timeout=10)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    paragraphs = soup.select("div.article__content p, div.pm-cnt p, article p")
    return " ".join(paragraph.get_text(" ", strip=True) for paragraph in paragraphs)


def enrich_with_article_bodies(items: list[dict]) -> list[dict]:
    enriched = []
    for item in items:
        article = dict(item)
        try:
            article["body"] = fetch_article_body(item["url"])
            if article.get("date_iso"):
                article["date_parsed"] = dateparser.parse(article["date_iso"]).isoformat()
        except Exception as exc:
            article["body"] = ""
            article["error"] = str(exc)
        enriched.append(article)
        time.sleep(REQUEST_SLEEP)
    return enriched


def save_json(items: list[dict], path: str | Path) -> None:
    Path(path).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    pages = scrape_listing_pages(max_pages=5)
    save_json(pages, Path(__file__).resolve().parent / "billboard_pages.json")
