import asyncio
import logging
from collections import deque
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

from playwright.async_api import async_playwright

from graphitti.config import MAX_DEPTH, MAX_PAGES, REQUEST_TIMEOUT_MS

log = logging.getLogger("crawler")


def _same_domain(url: str, root_domain: str) -> bool:
    try:
        return urlparse(url).netloc == root_domain
    except Exception:
        return False

_NON_ARTICLE_PREFIXES = (
    "Special:", "Portal:", "Wikipedia:", "Help:", "Talk:", "User:",
    "User_talk:", "Category:", "File:", "Template:", "Template_talk:",
    "Module:", "MediaWiki:", "Draft:", "TimedText:",
)


_NON_ARTICLE_QUERY_KEYS = ("action=", "oldid=", "diff=", "printable=", "veaction=")


def _is_non_article_wiki_page(url: str) -> bool:
    parsed = urlparse(url)
    segment = parsed.path.rsplit("/", 1)[-1]
    if segment == "Main_Page":
        return True
    # MediaWiki "[edit]", history and diff links sit inside the article body, so
    # the nav/sidebar filtering doesn't catch them. They used up the page budget.
    if segment == "index.php" or any(k in parsed.query for k in _NON_ARTICLE_QUERY_KEYS):
        return True
    return segment.startswith(_NON_ARTICLE_PREFIXES)


def _clean_url(base: str, href: str) -> str | None:
    if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
        return None
    absolute = urljoin(base, href)
    parsed = urlparse(absolute)
    if parsed.scheme not in ("http", "https"):
        return None
    cleaned = parsed._replace(fragment="").geturl()
    if _is_non_article_wiki_page(cleaned):
        return None
    return cleaned


def _normalize_text(raw: str) -> str:
    """Collapse whitespace but keep block boundaries as sentence boundaries.

    Headings, list items and table rows have no closing punctuation. With all
    newlines collapsed, each one ran into the following sentence ("Corporate
    culture Co-founder Steve Wozniak ..."). A line without a terminal mark now
    gets a period, and a table-cell tab becomes ": ".
    """
    lines = []
    for raw_line in raw.splitlines():
        line = " ".join(raw_line.replace("\t", ": ").split()).strip(": ")
        if not line:
            continue
        if line[-1] not in ".!?:;":
            line += "."
        lines.append(line)
    return " ".join(lines)


async def _extract_page(page, url: str, depth: int) -> dict:
    title = await page.title()

    result = await page.evaluate(
        """() => {
            const kill = [
                'script', 'style', 'nav', 'footer', 'noscript', 'svg',
                // reference/citation/bibliography sections — kept separately
                // from the base kill list above so it's obvious why these
                // exist: this is what was letting footnote/ISBN/"Retrieved
                // on ..." boilerplate through into extraction & retrieval.
                'ol.references', '.reflist', '.mw-references-wrap',
                'sup.reference', '.citation', '[role="doc-endnotes"]',
                '[role="doc-bibliography"]', '.navbox', '.catlinks',
                // sidebar / chrome elements that aren't <nav>/<footer> tags
                // on every site (e.g. MediaWiki's Vector skin panel) but are
                // still just site furniture, not article content — these are
                // what was leaking Main_Page / Wikipedia:Contents /
                // Special:Random / Portal:Current_events style links into
                // the crawl queue instead of article-body links.
                '#mw-panel', '#mw-head', '#footer', '#siteSub',
                '.vector-header', '.vector-page-toolbar', '.mw-jump-link',
                '[role="banner"]', '[role="navigation"]', '[role="complementary"]',
                // language list, table of contents and "[edit]" labels: each
                // leaked into the text as one long run-on "entity".
                '.interlanguage-link', '#p-lang-btn', '#p-lang', '.vector-dropdown',
                '#vector-toc', '.vector-toc', '#toc', '.mw-editsection', '.mw-indicators',
            ];
            // Clean the LIVE document, not a detached clone. A detached node
            // has no layout, so innerText behaves like textContent and drops
            // every line break between blocks and table cells. That produced
            // glued text such as "Key peopleSatya Nadella" and merged section
            // headings into the next sentence. The page is navigated away
            // right after this, so changing its DOM is safe.
            kill.forEach(tag => document.querySelectorAll(tag).forEach(el => el.remove()));

            // Links come from the same cleaned DOM as the text, so
            // nav/sidebar/footer links never get queued.
            const links = Array.from(document.body.querySelectorAll('a[href]'))
                .map(e => e.getAttribute('href'));

            return { text: document.body.innerText, links };
        }"""
    )
    text = _normalize_text(result["text"])
    links = result["links"]

    meta_description = ""
    try:
        meta_description = await page.get_attribute(
            "meta[name='description']", "content"
        ) or ""
    except Exception:
        pass

    return {
        "url": url,
        "title": title,
        "text": text,
        "meta_description": meta_description,
        "links": links,
        "depth": depth,
        "crawled_at": datetime.now(timezone.utc).isoformat(),
    }


async def crawl(
    start_url: str,
    max_depth: int = MAX_DEPTH,
    max_pages: int = MAX_PAGES,
    same_domain_only: bool = True,
) -> list[dict]:
    root_domain = urlparse(start_url).netloc
    visited: set[str] = set()
    queued: set[str] = {start_url}
    queue: deque[tuple[str, int]] = deque([(start_url, 0)])
    pages: list[dict] = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Graphitti-Crawler/1.0 (+https://example.com/bot)"
        )
        page = await context.new_page()
        page.set_default_timeout(REQUEST_TIMEOUT_MS)

        while queue and len(pages) < max_pages:
            url, depth = queue.popleft()
            if url in visited or depth > max_depth:
                continue
            visited.add(url)

            try:
                log.info(f"Crawling (depth={depth}): {url}")
                await page.goto(url, wait_until="domcontentloaded")
                data = await _extract_page(page, url, depth)
            except Exception as e:
                log.warning(f"Failed {url}: {e}")
                continue

            pages.append(data)

            if depth < max_depth:
                for href in data["links"]:
                    nxt = _clean_url(url, href)
                    if not nxt or nxt in queued:
                        continue
                    if same_domain_only and not _same_domain(nxt, root_domain):
                        continue
                    queued.add(nxt)
                    queue.append((nxt, depth + 1))

        await browser.close()

    log.info(f"Crawl finished: {len(pages)} pages")
    return pages

def crawl_sync(start_url: str, max_depth: int = MAX_DEPTH, max_pages: int = MAX_PAGES) -> list[dict]:
    return asyncio.run(crawl(start_url, max_depth, max_pages))
