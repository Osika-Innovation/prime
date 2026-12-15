#!/usr/bin/env python3
"""Zero-dependency Single-Source Public Site Builder for PRIME (`_site/`).

Compiles canonical Markdown documents declared in `site/catalog.json` alongside
the landing page (`site/pages/index.html`) and publication-audited Interactive
HTML Atlases (`site/atlases/*.html`) into `_site/`. Never scans sibling repos.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = ROOT / "site"
OUT_DIR = ROOT / "_site"
WEBSITE_DIR = ROOT / "website"


def esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def slugify(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", "", text).lower()
    cleaned = re.sub(r"[^a-z0-9\s-]", "", cleaned).strip()
    return re.sub(r"[\s-]+", "-", cleaned) or "section"


def rel_url(target: str, current: str) -> str:
    cur_dir = posixpath.dirname(current) or "."
    return posixpath.relpath(target, cur_dir)


def build_sidebar(catalog: dict, current_url: str) -> str:
    groups: dict[str, list[dict]] = {}
    for doc in catalog["documents"]:
        groups.setdefault(doc["group"], []).append(doc)
    parts: list[str] = []
    for grp, items in groups.items():
        lis = "".join(
            f'<li><a href="{esc(rel_url(d["url"], current_url))}"'
            + (' aria-current="page"' if d["url"] == current_url else "")
            + f'>{esc(d["title"])}</a></li>'
            for d in items
        )
        parts.append(f"<section><h2>{esc(grp)}</h2><ul>{lis}</ul></section>")

    atlas_items = [
        f'<li><a href="{esc(rel_url("atlases/index.html", current_url))}"'
        + (' aria-current="page"' if current_url == "atlases/index.html" else "")
        + ">Atlas Index</a></li>"
    ]
    for atl in catalog.get("atlases", []):
        atlas_items.append(
            f'<li><a href="{esc(rel_url(atl["url"], current_url))}">{esc(atl["title"])}</a></li>'
        )
    parts.append(f"<section><h2>Interactive Atlases</h2><ul>{''.join(atlas_items)}</ul></section>")
    return "".join(parts)


def render_inline(text: str, source_file: str, current_url: str, source_map: dict[str, str], repo_url: str) -> str:
    code_spans: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_spans)
        code_spans.append(f"<code>{esc(m.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    s = re.sub(r"`([^`\n]+)`", _stash_code, text)
    s = esc(s)

    def _render_link(m: re.Match[str]) -> str:
        label = m.group(1)
        raw_href = html.unescape(m.group(2)).strip()
        if re.match(r"^(https?:|mailto:|#)", raw_href, re.I):
            ext = ' target="_blank" rel="noopener"' if raw_href.lower().startswith("http") else ""
            return f'<a href="{esc(raw_href)}"{ext}>{label}</a>'
        clean_path, _, frag = raw_href.partition("#")
        norm = posixpath.normpath(posixpath.join(posixpath.dirname(source_file), clean_path))
        suffix = f"#{frag}" if frag else ""
        if norm in source_map:
            mapped = rel_url(source_map[norm], current_url) + suffix
            return f'<a href="{esc(mapped)}">{label}</a>'
        blob = f"{repo_url}/blob/main/{norm.lstrip('./')}{suffix}"
        return f'<a href="{esc(blob)}" target="_blank" rel="noopener">{label}</a>'

    s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", _render_link, s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)

    for idx, span in enumerate(code_spans):
        s = s.replace(f"\x00CODE{idx}\x00", span)
    return s


def render_markdown(md_text: str, source_file: str, current_url: str, source_map: dict[str, str], repo_url: str) -> tuple[str, list[tuple[int, str, str]]]:
    lines = md_text.splitlines()
    out: list[str] = []
    toc: list[tuple[int, str, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            cls = f' class="language-{esc(lang)}"' if lang else ""
            out.append(f"<pre><code{cls}>{esc(chr(10).join(code_lines))}</code></pre>")
            continue

        if re.match(r"^-{3,}$", stripped):
            out.append("<hr>")
            i += 1
            continue

        hm = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            raw_title = hm.group(2).strip()
            hid = slugify(raw_title)
            rendered = render_inline(raw_title, source_file, current_url, source_map, repo_url)
            out.append(f'<h{lvl} id="{esc(hid)}">{rendered}</h{lvl}>')
            if lvl in (2, 3):
                toc.append((lvl, hid, re.sub(r"<[^>]+>", "", rendered)))
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|?[\s:-]+\|", lines[i + 1].strip()):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            th_html = "".join(
                f"<th>{render_inline(h, source_file, current_url, source_map, repo_url)}</th>" for h in headers
            )
            tr_html = "".join(
                "<tr>"
                + "".join(
                    f"<td>{render_inline(c, source_file, current_url, source_map, repo_url)}</td>" for c in r
                )
                + "</tr>"
                for r in rows
            )
            out.append(f"<table><thead><tr>{th_html}</tr></thead><tbody>{tr_html}</tbody></table>")
            continue

        if re.match(r"^([-*]|\d+\.)\s+", stripped):
            ordered = bool(re.match(r"^\d+\.\s+", stripped))
            tag = "ol" if ordered else "ul"
            items: list[str] = []
            while i < len(lines) and re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]):
                item_txt = re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i]).strip()
                items.append(f"<li>{render_inline(item_txt, source_file, current_url, source_map, repo_url)}</li>")
                i += 1
            out.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue

        para_lines: list[str] = []
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].strip().startswith(("```", "#", "|", "- ", "* "))
            and not re.match(r"^\d+\.\s+", lines[i].strip())
        ):
            para_lines.append(lines[i].strip())
            i += 1
        out.append(f"<p>{render_inline(' '.join(para_lines), source_file, current_url, source_map, repo_url)}</p>")

    return "\n".join(out), toc


def render_shell(
    template: str,
    *,
    title: str,
    description: str,
    current_url: str,
    repo_url: str,
    raw_url: str,
    sidebar_html: str,
    meta_html: str,
    content_html: str,
    guide_nav_html: str,
    toc_items: list[tuple[int, str, str]],
    body_class: str = "guide-page",
) -> str:
    base = "" if posixpath.dirname(current_url) in ("", ".") else rel_url(".", current_url) + "/"
    toc_html = (
        "<ul>"
        + "".join(
            f'<li class="toc-l{lvl}"><a href="#{esc(hid)}">{esc(lbl)}</a></li>' for lvl, hid, lbl in toc_items
        )
        + "</ul>"
        if toc_items
        else "<p>Overview</p>"
    )
    return (
        template.replace("{{TITLE}}", esc(title))
        .replace("{{DESCRIPTION}}", esc(description))
        .replace("{{BASE}}", base)
        .replace("{{BODY_CLASS}}", esc(body_class))
        .replace("{{REPO_URL}}", esc(repo_url))
        .replace("{{RAW_URL}}", esc(raw_url))
        .replace("{{SIDEBAR}}", sidebar_html)
        .replace("{{META}}", meta_html)
        .replace("{{CONTENT}}", content_html)
        .replace("{{GUIDE_NAV}}", guide_nav_html)
        .replace("{{TOC}}", toc_html)
    )


def main() -> int:
    # Prefer the canonical Astro Starlight website when website/ + npm are available
    if (WEBSITE_DIR / "package.json").is_file() and shutil.which("npm"):
        if not (WEBSITE_DIR / "node_modules").is_dir():
            subprocess.run(["npm", "install"], cwd=str(WEBSITE_DIR), check=True)
        subprocess.run(["npm", "run", "build"], cwd=str(WEBSITE_DIR), check=True)
        subprocess.run([sys.executable, str(ROOT / "tools" / "finalize_site.py")], cwd=str(ROOT), check=True)
        return 0

    catalog = json.loads((SITE_DIR / "catalog.json").read_text(encoding="utf-8"))
    template = (SITE_DIR / "theme" / "shell.html").read_text(encoding="utf-8")
    repo_url = catalog["repo_url"]
    docs = catalog["documents"]
    source_map = {d["source"]: d["url"] for d in docs}

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    (OUT_DIR / "assets").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "guides").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "atlases").mkdir(parents=True, exist_ok=True)

    for asset in (SITE_DIR / "assets").glob("*"):
        if asset.is_file():
            shutil.copyfile(asset, OUT_DIR / "assets" / asset.name)

    search_index: list[dict[str, str]] = []

    # 1. Landing page
    landing = catalog["landing"]
    landing_html = (ROOT / landing["source"]).read_text(encoding="utf-8")
    (OUT_DIR / "index.html").write_text(
        render_shell(
            template,
            title=landing["title"],
            description=landing["description"],
            current_url="index.html",
            repo_url=repo_url,
            raw_url=f"{repo_url}/blob/main/README.md",
            sidebar_html=build_sidebar(catalog, "index.html"),
            meta_html='<span class="badge">Apache-2.0 · Open Research</span>',
            content_html=landing_html,
            guide_nav_html="",
            toc_items=[(2, "primitives", "Four Primitives"), (2, "atlases", "Interactive Atlases"), (2, "ecosystem", "Four-Programme Ecosystem")],
            body_class="landing-page",
        ),
        encoding="utf-8",
    )
    search_index.append({"title": landing["title"], "url": "index.html", "group": "Start Here", "summary": landing["description"]})

    # 2. Markdown Guides
    by_id = {d["id"]: d for d in docs}
    for idx, doc in enumerate(docs):
        md_raw = (ROOT / doc["source"]).read_text(encoding="utf-8")
        body_html, toc = render_markdown(md_raw, doc["source"], doc["url"], source_map, repo_url)
        conn_links = "".join(
            f'<a href="{esc(rel_url(by_id[cid]["url"], doc["url"]))}">{esc(by_id[cid]["title"])}</a>'
            for cid in doc.get("connects", [])
            if cid in by_id
        )
        steps = ""
        if idx > 0:
            prev_d = docs[idx - 1]
            steps += f'<a class="prev" href="{esc(rel_url(prev_d["url"], doc["url"]))}"><span>Previous</span> {esc(prev_d["title"])}</a>'
        if idx + 1 < len(docs):
            next_d = docs[idx + 1]
            steps += f'<a class="next" href="{esc(rel_url(next_d["url"], doc["url"]))}"><span>Next</span> {esc(next_d["title"])}</a>'
        nav_html = f'<nav class="guide-nav" aria-label="Connected guides"><div class="connects">{conn_links}</div><div class="steps">{steps}</div></nav>'
        meta_html = f'<span class="badge">{esc(doc["group"])} · {esc(doc["status"])}</span>'

        out_fp = OUT_DIR / doc["url"]
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        out_fp.write_text(
            render_shell(
                template,
                title=doc["title"],
                description=doc["description"],
                current_url=doc["url"],
                repo_url=repo_url,
                raw_url=f"{repo_url}/blob/main/{doc['source']}",
                sidebar_html=build_sidebar(catalog, doc["url"]),
                meta_html=meta_html,
                content_html=body_html,
                guide_nav_html=nav_html,
                toc_items=toc,
            ),
            encoding="utf-8",
        )
        search_index.append({"title": doc["title"], "url": doc["url"], "group": doc["group"], "summary": doc["description"]})

    # 3. Interactive HTML Atlases + atlases/index.html
    atlas_cards: list[str] = []
    for atl in catalog.get("atlases", []):
        src_atl = SITE_DIR / atl["url"]
        dst_atl = OUT_DIR / atl["url"]
        shutil.copyfile(src_atl, dst_atl)
        rel_leaf = posixpath.basename(atl["url"])
        atlas_cards.append(
            f'<li><a href="{esc(rel_leaf)}"><strong>{esc(atl["title"])}</strong></a> — {esc(atl["description"])}</li>'
        )
        search_index.append({"title": atl["title"], "url": atl["url"], "group": "Interactive Atlases", "summary": atl["description"]})

    atlas_index_content = (
        "<h1>PRIME Interactive Research Atlases</h1>"
        "<p>Self-contained interactive visual monographs accompanying the canonical Python &amp; Lean 4 repository (<a href=\"../index.html\">&larr; Back to PRIME Docs</a>):</p>"
        f"<ul>{''.join(atlas_cards)}</ul>"
    )
    (OUT_DIR / "atlases" / "index.html").write_text(
        render_shell(
            template,
            title="Interactive Research Atlases",
            description="Interactive PRIME visual research atlases.",
            current_url="atlases/index.html",
            repo_url=repo_url,
            raw_url=f"{repo_url}/tree/main/site/atlases",
            sidebar_html=build_sidebar(catalog, "atlases/index.html"),
            meta_html='<span class="badge">Interactive Atlases</span>',
            content_html=atlas_index_content,
            guide_nav_html="",
            toc_items=[],
        ),
        encoding="utf-8",
    )

    # 4. search-index.json, llms.txt & .nojekyll
    (OUT_DIR / "search-index.json").write_text(json.dumps(search_index, indent=2), encoding="utf-8")
    llms_lines = [
        f"# {catalog['site_title']}",
        f"> {catalog['site_subtitle']}",
        "",
        "## Canonical Guides",
        *[f"- [{d['title']}]({catalog['site_url']}{d['url']}): {d['description']}" for d in docs],
        "",
        "## Interactive Atlases",
        *[f"- [{a['title']}]({catalog['site_url']}{a['url']}): {a['description']}" for a in catalog.get("atlases", [])],
        "",
        "## Sister Programmes",
        f"- KIN Sovereign OS: {catalog['sister_sites']['kin']}",
        f"- Replicator Physical Engineering: {catalog['sister_sites']['replicator']}",
        f"- Karma Mathematical Foundations: {catalog['sister_sites']['karma']}",
    ]
    (OUT_DIR / "llms.txt").write_text("\n".join(llms_lines) + "\n", encoding="utf-8")
    (OUT_DIR / ".nojekyll").write_text("", encoding="utf-8")

    print(f"Built PRIME _site/ cleanly ({len(search_index)} indexed pages + 6 interactive atlases).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
