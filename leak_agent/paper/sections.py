"""Find the paper sections relevant to a data leakage audit."""

import re


_SECTION_TITLES = {
    "experiments": (
        r"(?:(?:additional|empirical) )*experiments?(?: and results| on .+)?"
        r"|experimental (?:setup|results|evaluation)"
    ),
    "methodology": r"(?:(?:our|proposed) )?(?:methods?|methodology)|materials and methods",
    "dataset": r"data ?sets?(?: details| description| and metrics)?|data",
    "preprocessing": r"(?:data )?pre[- ]?processing",
}
_OTHER_TITLES = r"abstract|introduction|related works?|results|discussion|conclusions?|references|appendix"
_PLAIN_TITLES = "|".join((*_SECTION_TITLES.values(), _OTHER_TITLES))
_HEADING = re.compile(
    r"^[ \t]*(?:"
    r"\\(?P<command>(?:sub){0,2}section)\*?(?:\[[^\]\r\n]*\])?\{(?P<tex>[^{}\r\n]+)\}"
    r"|(?:(?P<number>\d+(?:\.\d+)*|[A-Z](?:\.\d+)+|[A-Z](?=[ \t]+[A-Z]{2}))"
    r"\.?[ \t]+(?P<numbered>[A-Z][^\r\n]{0,99}?)"
    rf"|(?P<plain>(?i:{_PLAIN_TITLES}))):?[ \t]*\r?$)",
    re.MULTILINE,
)


def extract_sections(text: str) -> dict[str, str]:
    """Return excerpts by section name, retaining any nested subsections."""
    headings = []
    for match in _HEADING.finditer(text):
        title = match["tex"] or match["numbered"] or match["plain"]
        number = match["number"] or ""
        command = match["command"] or ""
        level = 1 + number.count(".") + command.count("sub")
        headings.append((match, level, " ".join(title.rstrip(":").split())))

    excerpts: dict[str, list[str]] = {}
    for index, (heading, level, title) in enumerate(headings):
        for name, pattern in _SECTION_TITLES.items():
            if not re.fullmatch(pattern, title, re.IGNORECASE):
                continue
            end = next(
                (later.start() for later, depth, _ in headings[index + 1:] if depth <= level),
                len(text),
            )
            if excerpt := text[heading.end():end].strip():
                excerpts.setdefault(name, []).append(excerpt)
            break

    return {name: "\n\n".join(parts) for name, parts in excerpts.items()}
