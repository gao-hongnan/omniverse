"""Choose the text that link previews and search results show for each page.

`sphinxext.opengraph` takes this text from the top of the page. On most pages the
top is a row of badges and a contents list, so a shared link used to say
"Twitter Handle LinkedIn Profile GitHub Profile Tag ...".

This extension hands over the first of these that exists:

1. `og:description` in the front matter
2. `description` under `myst: html_meta:` in the front matter
3. the sentences that the page opens with
4. the names of the chapters or sections on the page
"""

import itertools
import re
import textwrap
from typing import Any

from docutils import nodes
from sphinx.application import Sphinx

LIMIT = 200
ENOUGH = 40
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?![a-z])")
# Starts and ends like a sentence. "where x is the input" and "For example:" do not.
WHOLE_SENTENCE = re.compile(r"[^a-z\0][^\0]*[.!?][)\"'”’]*")
NOT_A_TOPIC = re.compile(r"Table of Contents|Introduction|(References|Further Readings?)\b.*", re.IGNORECASE)


def plain(node: nodes.Node) -> str:
    """Return the text of a node, with a NUL in place of math that needs LaTeX."""
    if isinstance(node, (nodes.image, nodes.footnote_reference, nodes.raw)):
        return ""
    if isinstance(node, nodes.math) and re.search(r"[\\{}]", node.astext()):
        return "\0"
    return str(node) if isinstance(node, nodes.Text) else "".join(map(plain, node.children))


def written(page: nodes.document) -> str:
    """Return the description from the page's front matter."""
    return next((meta["content"] for meta in page.findall(nodes.meta) if meta.get("name") == "description"), "")


def opening(page: nodes.document) -> str:
    """Return the sentences at the top of a page, up to the first one that needs LaTeX, a list or code."""
    sentences: list[str] = []
    for paragraph in page.findall(nodes.paragraph):
        # Lists, tables, admonitions and captions have other parents.
        if isinstance(paragraph.parent, (nodes.section, nodes.document)):
            sentences += filter(None, SENTENCE_BREAK.split(" ".join(plain(paragraph).split())))
    whole = list(itertools.takewhile(WHOLE_SENTENCE.fullmatch, sentences))
    text = " ".join(whole)
    return text if len(text) >= ENOUGH else ""


def topics(page: nodes.document) -> str:
    """Return the names of the chapters that a page lists, or else of its sections."""
    lists = [node for node in page.findall(nodes.compound) if "toctree-wrapper" in node["classes"]]
    chapters = [link for node in lists for link in node.findall(nodes.reference)]
    sections = [title for title in page.findall(nodes.title) if isinstance(title.parent, nodes.section)]
    names = dict.fromkeys(map(plain, chapters or sections[1:]))
    return ", ".join(name for name in names if "\0" not in name and not NOT_A_TOPIC.fullmatch(name))


def hand_over(_app: Sphinx, _pagename: str, _template: str, context: dict[str, Any], page: nodes.document) -> None:
    """Leave only the chosen text for `sphinxext.opengraph`, which runs after this."""
    if page is None:
        return
    text = (context["meta"] or {}).get("og:description") or written(page) or opening(page) or topics(page)
    # The HTML of the page is already written, so this changes the preview and nothing else.
    page.clear()
    if text:
        # A card image would show a straight apostrophe as "&#x27;".
        text = textwrap.shorten(text, LIMIT, placeholder="…").replace("'", "’").replace(",…", "…")
        page += nodes.paragraph("", text)


def setup(app: Sphinx) -> dict[str, bool]:
    app.connect("html-page-context", hand_over, priority=400)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
