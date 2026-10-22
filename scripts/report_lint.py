#!/usr/bin/env python3
"""Text-level checks on a rendered report, without printing its content.

    python scripts/report_lint.py PATH
    python scripts/report_lint.py PATH --format md
    python scripts/report_lint.py PATH --only R06,R12
    python scripts/report_lint.py PATH --skip R09

Reads a rendered report.md or report.html and prints only rule ids, counts
and line numbers. It never echoes a matched line or any surrounding context,
so it is safe to run on a real report locally. Real reports are gitignored;
CI runs the test module, not this script, against them.

Exit 0 when clean, 1 on any violation, 2 on a usage error (missing file,
unknown format, unknown rule id).

Rules (ids are stable):

- R06-MEDICINES-ONCE -- at most one Medicines section; reference-allele
  sentence at most once.
- R09-ORDER -- H2 / section-label sequence is a subsequence of
  EXPECTED_H2_ORDER (absent sections are fine); no empty H2; drug index
  last (markdown only).
- R10-CAVEATS -- no shared caveat more than once per section slice.
- R11-COVER -- no DR2, GRCh or rsID before the first section heading.
- R12-HYGIENE -- markdown only: ### followed by a blank line, no joined
  bullet, no run of three blank lines.

How it works: each rule is a pure function returning Violation values.
HTML is split on details.report-section / div.briefing ids; tags are
stripped with a simple regex before the text counts. The script imports
SHARED_CAVEATS from gene_analyser.recommend and nothing else from the
package.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gene_analyser import recommend  # noqa: E402


# Copied from gene_analyser.pgx.REFERENCE_ALLELE_SENTENCE so this script
# does not import pgx. tests/test_report_quality.py asserts the two match.
REFERENCE_ALLELE_SENTENCE = (
    "A star allele is assigned the reference form when nothing "
    "contradicts it, so a diplotype built from the remaining "
    "positions would report positions that were never assayed as normal."
)

EXPECTED_H2_ORDER: tuple[str, ...] = (
    "In brief",
    "Look into this",
    "Worth knowing",
    "Cancer",
    "Heart, blood and circulation",
    "Metabolism",
    "Kidney and urinary",
    "Brain and nervous system",
    "Eyes and senses",
    "Immunity and infection",
    "Nutrition",
    "Fitness, appearance and other traits",
    "Medicines",
    "Carrier screening",
    "Ancestry and haplogroups",
    "Appendix",
)

RULE_IDS: tuple[str, ...] = (
    "R06-MEDICINES-ONCE",
    "R09-ORDER",
    "R10-CAVEATS",
    "R11-COVER",
    "R12-HYGIENE",
)

_H2_LINE = re.compile(r"^## (?!#)")
_H3_LINE = re.compile(r"^### .*\S$")
_JOINED_BULLET = re.compile(r"\S- (?:What |Your |Source|\*\*)")
_HTML_SECTION = re.compile(
    r'(?:<div class="briefing" id="([^"]+)"'
    r'|<details class="report-section" id="([^"]+)")'
)
_H2_HTML = re.compile(r"<h2>([^<]+)</h2>")
_RSID = re.compile(r"rs\d+")
_TAGS = re.compile(r"<[^>]+>")
_SCRIPT_OR_STYLE = re.compile(
    r"<(script|style)\b.*?</\1>", re.IGNORECASE | re.DOTALL
)


@dataclass(frozen=True)
class Violation:
    rule: str
    line: int | None = None
    count: int | None = None


def format_violation(v: Violation) -> str:
    parts = [v.rule]
    if v.line is not None:
        parts.append(f"line={v.line}")
    if v.count is not None:
        parts.append(f"count={v.count}")
    return "  ".join(parts)


def _strip_html(text: str) -> str:
    body = _SCRIPT_OR_STYLE.sub(" ", text)
    return _TAGS.sub(" ", body)


def _markdown_h2s(md: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for i, line in enumerate(md.splitlines(), start=1):
        if _H2_LINE.match(line):
            out.append((i, line[3:].strip()))
    return out


def html_section_ids(html: str) -> list[str]:
    ids: list[str] = []
    for match in _HTML_SECTION.finditer(html):
        sec_id = match.group(1) or match.group(2)
        if sec_id:
            ids.append(sec_id)
    return ids


def html_section_slices(html: str) -> dict[str, str]:
    ids = html_section_ids(html)
    positions: list[tuple[str, int]] = []
    for sid in ids:
        briefing = re.search(
            rf'<div class="briefing" id="{re.escape(sid)}"', html
        )
        if briefing:
            positions.append((sid, briefing.start()))
            continue
        details = re.search(
            rf'<details class="report-section" id="{re.escape(sid)}"', html
        )
        if details:
            positions.append((sid, details.start()))
    slices: dict[str, str] = {}
    for i, (sid, start) in enumerate(positions):
        if i + 1 < len(positions):
            end = positions[i + 1][1]
        else:
            footer = html.find("<footer", start)
            end = footer if footer != -1 else len(html)
        slices[sid] = html[start:end]
    return slices


def markdown_section_slices(md: str) -> dict[str, str]:
    matches = list(re.finditer(r"^##\s+(.+)$", md, re.MULTILINE))
    slices: dict[str, str] = {}
    for i, match in enumerate(matches):
        label = match.group(1).strip()
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        slices[label] = md[start:end]
    return slices


def check_medicines_once(text: str, *, is_html: bool) -> list[Violation]:
    if is_html:
        n_meds = len(re.findall(r"<h2>Medicines</h2>", text))
        body = _strip_html(text)
    else:
        n_meds = sum(
            1 for line in text.splitlines() if _H2_LINE.match(line)
            and line[3:].strip() == "Medicines"
        )
        body = text
    out: list[Violation] = []
    if n_meds > 1:
        out.append(Violation("R06-MEDICINES-ONCE", count=n_meds))
    n_ref = body.count(REFERENCE_ALLELE_SENTENCE)
    if n_ref > 1:
        out.append(Violation("R06-MEDICINES-ONCE", count=n_ref))
    return out


def _order_violations(titles: list[tuple[int, str]]) -> list[Violation]:
    index = {name: i for i, name in enumerate(EXPECTED_H2_ORDER)}
    last = -1
    out: list[Violation] = []
    for line_no, title in titles:
        if title not in index:
            out.append(Violation("R09-ORDER", line=line_no))
            continue
        idx = index[title]
        if idx <= last:
            out.append(Violation("R09-ORDER", line=line_no))
        last = idx
    return out


def _empty_markdown_h2s(md: str, h2s: list[tuple[int, str]]) -> list[Violation]:
    lines = md.splitlines()
    out: list[Violation] = []
    for i, (line_no, _title) in enumerate(h2s):
        start = line_no  # 0-based index of the line after this H2
        end = h2s[i + 1][0] - 1 if i + 1 < len(h2s) else len(lines)
        between = lines[start:end]
        if not any(part.strip() for part in between):
            out.append(Violation("R09-ORDER", line=line_no))
    return out


def _drug_index_last(md: str, h2s: list[tuple[int, str]]) -> list[Violation]:
    if not h2s:
        return []
    last_h2_line = h2s[-1][0]
    last_drug = 0
    for i, line in enumerate(md.splitlines(), start=1):
        if "Look up a drug" in line:
            last_drug = i
    if last_drug and last_h2_line > last_drug:
        return [Violation("R09-ORDER", line=last_h2_line)]
    return []


def check_order(text: str, *, is_html: bool) -> list[Violation]:
    if is_html:
        titles = [
            (text[: m.start()].count("\n") + 1, m.group(1).strip())
            for m in _H2_HTML.finditer(text)
        ]
        return _order_violations(titles)
    h2s = _markdown_h2s(text)
    return (
        _order_violations(h2s)
        + _empty_markdown_h2s(text, h2s)
        + _drug_index_last(text, h2s)
    )


def check_caveats(text: str, *, is_html: bool) -> list[Violation]:
    if is_html:
        slices = html_section_slices(text)
        bodies = {k: _strip_html(v) for k, v in slices.items()}
    else:
        bodies = markdown_section_slices(text)
    out: list[Violation] = []
    for _key, body in bodies.items():
        for caveat in recommend.SHARED_CAVEATS:
            n = body.count(caveat)
            if n > 1:
                out.append(Violation("R10-CAVEATS", count=n))
    return out


def _cover(text: str, *, is_html: bool) -> tuple[str, int]:
    """Text before the first section heading, and the heading's line number."""
    if is_html:
        starts: list[int] = []
        briefing = re.search(r'<div class="briefing"', text)
        if briefing:
            starts.append(briefing.start())
        details = re.search(r'<details class="report-section"', text)
        if details:
            starts.append(details.start())
        h2 = text.find("<h2>")
        if h2 != -1:
            starts.append(h2)
        end = min(starts) if starts else len(text)
        return text[:end], text[:end].count("\n") + 1
    for i, line in enumerate(text.splitlines(), start=1):
        if _H2_LINE.match(line):
            cover = "\n".join(text.splitlines()[: i - 1])
            return cover, i
    return text, 1


def check_cover(text: str, *, is_html: bool) -> list[Violation]:
    cover, line = _cover(text, is_html=is_html)
    body = _strip_html(cover) if is_html else cover
    out: list[Violation] = []
    if "DR2" in body:
        out.append(Violation("R11-COVER", line=line, count=body.count("DR2")))
    if "GRCh" in body:
        out.append(Violation("R11-COVER", line=line, count=body.count("GRCh")))
    n_rs = len(_RSID.findall(body))
    if n_rs:
        out.append(Violation("R11-COVER", line=line, count=n_rs))
    return out


def check_hygiene(md: str) -> list[Violation]:
    lines = md.splitlines()
    out: list[Violation] = []
    for i, line in enumerate(lines):
        if _H3_LINE.match(line):
            following = lines[i + 1] if i + 1 < len(lines) else None
            if following is None or following.strip():
                out.append(Violation("R12-HYGIENE", line=i + 1))
        if _JOINED_BULLET.search(line):
            out.append(Violation("R12-HYGIENE", line=i + 1))
    run = 0
    for i, line in enumerate(lines, start=1):
        if line.strip():
            run = 0
        else:
            run += 1
            if run > 2:
                out.append(Violation("R12-HYGIENE", line=i, count=run))
                break
    return out


_RULE_FNS = {
    "R06-MEDICINES-ONCE": check_medicines_once,
    "R09-ORDER": check_order,
    "R10-CAVEATS": check_caveats,
    "R11-COVER": check_cover,
    "R12-HYGIENE": None,  # markdown only; handled in lint()
}


def _parse_rule_list(raw: str) -> list[str]:
    if not raw.strip():
        return []
    wanted = [part.strip() for part in raw.split(",") if part.strip()]
    resolved: list[str] = []
    unknown: list[str] = []
    for token in wanted:
        matches = [rid for rid in RULE_IDS if rid == token or rid.startswith(token + "-")]
        if not matches and token in {rid.split("-")[0] for rid in RULE_IDS}:
            matches = [rid for rid in RULE_IDS if rid.startswith(token)]
        if not matches:
            unknown.append(token)
        else:
            resolved.extend(matches)
    if unknown:
        raise ValueError(
            "unknown rule id(s): " + ", ".join(unknown)
        )
    # Preserve RULE_IDS order, unique.
    return [rid for rid in RULE_IDS if rid in set(resolved)]


def lint(
    text: str,
    *,
    is_html: bool,
    only: list[str] | None = None,
    skip: list[str] | None = None,
) -> list[Violation]:
    active = list(RULE_IDS)
    if only:
        active = [rid for rid in active if rid in only]
    if skip:
        skip_set = set(skip)
        active = [rid for rid in active if rid not in skip_set]
    if is_html:
        active = [rid for rid in active if rid != "R12-HYGIENE"]
    out: list[Violation] = []
    for rid in active:
        if rid == "R12-HYGIENE":
            out.extend(check_hygiene(text))
            continue
        fn = _RULE_FNS[rid]
        out.extend(fn(text, is_html=is_html))
    return out


def _detect_format(path: Path, requested: str) -> bool:
    """True when HTML."""
    if requested == "html":
        return True
    if requested == "md":
        return False
    suffix = path.suffix.lower()
    if suffix in {".html", ".htm"}:
        return True
    if suffix in {".md", ".markdown"}:
        return False
    raise ValueError(
        f"cannot detect format from suffix {path.suffix!r}; pass --format"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Lint a rendered report without printing its content. "
            "Safe on a real report."
        )
    )
    parser.add_argument("path", type=Path, help="Rendered report.md or report.html")
    parser.add_argument(
        "--format",
        choices=("auto", "md", "html"),
        default="auto",
        help="auto picks by suffix (default: auto)",
    )
    parser.add_argument(
        "--only",
        default="",
        help="Comma-separated rule ids to run (e.g. R06,R12)",
    )
    parser.add_argument(
        "--skip",
        default="",
        help="Comma-separated rule ids to skip",
    )
    args = parser.parse_args(argv)

    path: Path = args.path
    if not path.is_file():
        print(f"usage: file not found: {path}", file=sys.stderr)
        return 2
    try:
        is_html = _detect_format(path, args.format)
        only = _parse_rule_list(args.only) or None
        skip = _parse_rule_list(args.skip) or None
    except ValueError as exc:
        print(f"usage: {exc}", file=sys.stderr)
        return 2

    text = path.read_text(encoding="utf-8")
    violations = lint(text, is_html=is_html, only=only, skip=skip)
    for v in violations:
        print(format_violation(v))
    if violations:
        print(f"FAIL {len(violations)} violation(s)")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
