"""Shared project-wide console-report formatting."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Callable, Iterable, Sequence
from zoneinfo import ZoneInfo

from core.display_common import _display_width, _strip_ansi, console_color_enabled
from core.path_utils import project_relative_display_path
from core.report_style import terminal_tone

DEFAULT_REPORT_WIDTH = 100
COMPACT_CONSOLE_ENV = "BREAKOUT_QUALITY_COMPACT_CONSOLE"


def compact_console_enabled() -> bool:
    """Return whether interactive workflow output should hide internal artifacts."""

    value = os.environ.get(COMPACT_CONSOLE_ENV, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def paint(text: object, tone: str, *, enabled: bool, bold: bool = False) -> str:
    """Backward-compatible report API; the palette is owned by report_style."""

    return terminal_tone(text, tone, enabled=enabled, bold=bold)


def pad_display_cell(
    text: object, width: int, *, align: str = "left",
    display_width: Callable[[str], int] = _display_width,
) -> str:
    """Pad a cell while preserving the renderer's existing width policy."""
    raw = str(text)
    padding = max(0, int(width) - display_width(raw))
    if align == "right":
        return " " * padding + raw
    if align == "center":
        left = padding // 2
        return " " * left + raw + " " * (padding - left)
    return raw + " " * padding


def render_title(title: str, *, width: int = DEFAULT_REPORT_WIDTH) -> str:
    line = "=" * int(width)
    return f"{line}\n {title}\n{line}"


def render_menu_item(index: int, label: object, *, default: bool = False) -> str:
    """Render one interactive menu row using the project-wide Enter convention."""

    number = int(index)
    if number < 0:
        raise ValueError("menu index不得小於0")
    text = str(label)
    if default:
        return f"[{number}]  {text}  (Enter)"
    return f"[{number}]  {text}"


def render_menu_inline(items: Iterable[str], *, max_width: int = 110) -> str:
    """Render menu options horizontally and wrap by actual terminal display width."""

    if int(max_width) <= 0:
        raise ValueError("menu width must be positive")
    separator = "   "
    lines: list[str] = []
    current = ""
    for item in items:
        text = str(item)
        if current and _display_width(current) + _display_width(separator) + _display_width(text) > max_width:
            lines.append(current)
            current = text
        else:
            current = current + separator + text if current else text
    if current:
        lines.append(current)
    return "\n".join(lines)


def render_section(title: str, *, number: int | None = None) -> str:
    label = f"{int(number)}. {title}" if number is not None else str(title)
    return f"\n{label}\n{'-' * _display_width(label)}"


def render_key_values(
    rows: Iterable[tuple[object, object]],
    *,
    separator: str = "：",
) -> str:
    normalized = [(str(label), str(value)) for label, value in rows]
    if not normalized:
        return ""
    label_width = max(_display_width(label) for label, _value in normalized)
    return "\n".join(
        f"{pad_display_cell(label, label_width, align='left')}{separator}{value}"
        for label, value in normalized
    )


def _wrap_display_cell(text: str, max_width: int) -> list[str]:
    """Wrap one plain-text cell by display width without discarding characters."""

    limit = int(max_width)
    if limit < 2:
        raise ValueError("wrapped table欄寬不得小於2")
    lines = []
    for source_line in str(text).split("\n"):
        remaining = source_line
        while _display_width(remaining) > limit:
            prefix_width = 0
            cut = 0
            last_space_cut = 0
            last_space_width = 0
            for index, char in enumerate(remaining):
                char_width = _display_width(char)
                if prefix_width + char_width > limit:
                    break
                prefix_width += char_width
                cut = index + 1
                if char.isspace():
                    last_space_cut = cut
                    last_space_width = prefix_width
            # Prefer word boundaries, but also support long unbroken identities.
            if last_space_cut and last_space_width >= limit // 2:
                cut = last_space_cut
            lines.append(remaining[:cut])
            remaining = remaining[cut:]
        lines.append(remaining)
    return lines


def render_table(
    headers: Sequence[object],
    rows: Iterable[Sequence[object]],
    *,
    alignments: Sequence[str] | None = None,
    max_column_widths: Sequence[int | None] | None = None,
) -> str:
    header_text = [str(value) for value in headers]
    body = [[str(value) for value in row] for row in rows]
    column_count = len(header_text)
    if any(len(row) != column_count for row in body):
        raise ValueError("console table row欄數必須與header一致")
    aligns = list(alignments or ("left",) * column_count)
    if len(aligns) != column_count:
        raise ValueError("console table alignments欄數必須與header一致")
    if max_column_widths is not None and len(max_column_widths) != column_count:
        raise ValueError("console table max_column_widths欄數必須與header一致")
    widths = []
    for index in range(column_count):
        natural_width = max(
            [_display_width(header_text[index])]
            + [_display_width(row[index]) for row in body]
        )
        max_width = None if max_column_widths is None else max_column_widths[index]
        widths.append(min(natural_width, int(max_width)) if max_width is not None else natural_width)
    header_line = "  ".join(
        pad_display_cell(value, widths[index], align="left")
        for index, value in enumerate(header_text)
    )
    separator_line = "  ".join("-" * width for width in widths)
    body_lines = []
    for row in body:
        if max_column_widths is None:
            body_lines.append("  ".join(
                pad_display_cell(value, widths[index], align=aligns[index])
                for index, value in enumerate(row)
            ))
            continue
        wrapped_cells = [
            _wrap_display_cell(value, widths[index])
            if max_column_widths[index] is not None else [value]
            for index, value in enumerate(row)
        ]
        for line_index in range(max(map(len, wrapped_cells))):
            body_lines.append("  ".join(
                pad_display_cell(
                    cell_lines[line_index] if line_index < len(cell_lines) else "",
                    widths[index],
                    align=aligns[index],
                )
                for index, cell_lines in enumerate(wrapped_cells)
            ))
    return "\n".join([header_line, separator_line, *body_lines])


def render_artifact_paths(
    artifacts: Iterable[tuple[str, str | os.PathLike[str]]],
    *,
    project_root: str | os.PathLike[str],
    title: str = "工件輸出",
) -> str:
    rows = [
        (str(label), project_relative_display_path(path, project_root=project_root))
        for label, path in artifacts
    ]
    if not rows:
        return ""
    return f"{render_section(title)}\n{render_key_values(rows)}"


def print_artifact_paths(
    artifacts: Iterable[tuple[str, str | os.PathLike[str]]],
    *,
    project_root: str | os.PathLike[str],
    title: str = "工件輸出",
) -> None:
    if compact_console_enabled():
        return
    rendered = render_artifact_paths(
        artifacts,
        project_root=project_root,
        title=title,
    )
    if rendered:
        print(rendered)


def render_status_paths(
    artifacts: Iterable[tuple[str, str | os.PathLike[str], bool]],
    *,
    project_root: str | os.PathLike[str],
    color: bool = False,
) -> str:
    rows = []
    for label, path, exists in artifacts:
        status = "存在" if bool(exists) else "缺少"
        status_tone = "green" if bool(exists) else "red"
        rows.append(
            (
                paint(f"[{status}]", status_tone, enabled=color),
                str(label),
                project_relative_display_path(path, project_root=project_root),
            )
        )
    return render_table(
        ("狀態", "工件", "路徑"),
        rows,
        alignments=("left", "left", "left"),
    )


def format_datetime_in_timezone(
    value: object,
    *,
    timezone_name: str,
    empty: str = "-",
    output_format: str = "%Y-%m-%d %H:%M",
) -> str:
    """Format an ISO datetime in an explicitly declared display timezone."""

    text = str(value or "").strip()
    if not text:
        return str(empty)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return text
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(ZoneInfo(str(timezone_name)))
    return parsed.strftime(str(output_format))


def strip_ansi(text: object) -> str:
    return _strip_ansi(str(text))


__all__ = [
    "DEFAULT_REPORT_WIDTH",
    "COMPACT_CONSOLE_ENV",
    "compact_console_enabled",
    "console_color_enabled",
    "paint",
    "pad_display_cell",
    "project_relative_display_path",
    "render_title",
    "render_menu_item", "render_menu_inline",
    "render_section",
    "render_key_values",
    "render_table",
    "render_artifact_paths",
    "print_artifact_paths",
    "render_status_paths",
    "format_datetime_in_timezone",
    "strip_ansi",
]
