"""Render the manual shipped with this installation without browser scripts."""

from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader

from gmxbuilder import VERSION

manual_router = APIRouter(include_in_schema=False)
_WEB = Path(__file__).resolve().parents[1]
_FILES = {"zh-CN": "USER_MANUAL.zh-CN.md", "en": "USER_MANUAL.md"}


def _source(name: str) -> Path:
    # Editable installs use the checkout. Wheel data files are recorded relative
    # to the installed distribution, including for user and virtualenv installs.
    if _WEB.parents[1].name == "src":
        return _WEB.parents[2] / "docs" / name
    for item in metadata.files("gmxbuilder") or ():
        if item.parts[-4:] == ("share", "gmxbuilder", "docs", name):
            return Path(item.locate())
    raise FileNotFoundError(name)


@lru_cache(maxsize=2)
def _render(lang: str) -> str:
    from markdown_it import MarkdownIt

    source = _source(_FILES[lang]).read_text(encoding="utf-8")
    # The HTML shell owns the title, language switch and installation version.
    body = source[source.index("\n## 1. ") :]
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = parser.parse(body)
    contents = []
    for i, token in enumerate(tokens):
        if token.type == "heading_open" and token.tag == "h2":
            title = tokens[i + 1].content
            anchor = "api" if title.startswith("5. HTTP API") else f"section-{len(contents) + 1}"
            token.attrSet("id", anchor)
            contents.append((anchor, title))
        for child in token.children or ():
            if child.type == "link_open":
                href = child.attrGet("href") or ""
                if href.endswith(".md") and ":" not in href:
                    child.attrSet(
                        "href",
                        "https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/main/docs/" + href,
                    )
    env = Environment(loader=FileSystemLoader(_WEB / "templates"), autoescape=True)
    return env.get_template("manual.html").render(
        lang=lang,
        version=VERSION,
        contents=contents,
        body=parser.renderer.render(tokens, parser.options, {}),
    )


@manual_router.api_route("/docs", methods=["GET", "HEAD"], response_class=HTMLResponse)
@manual_router.api_route("/redoc", methods=["GET", "HEAD"], response_class=HTMLResponse)
def user_manual(lang: Literal["zh-CN", "en"] = "en") -> HTMLResponse:
    try:
        page = _render(lang)
    except (OSError, metadata.PackageNotFoundError, ValueError) as exc:
        raise HTTPException(503, "The user manual is unavailable in this installation.") from exc
    return HTMLResponse(page, headers={"Cache-Control": "no-cache"})
