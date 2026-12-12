"""Find repository URLs in paper text."""

import re


REPOSITORY_URL = re.compile(
    r"(?<![\w./@])(?P<scheme>https?)://(?:www\.)?"
    r"(?P<host>github\.com|gitlab\.com)"
    r"(?P<path>(?:/[a-z0-9_.-]+){2,})",
    re.IGNORECASE | re.ASCII,
)

SITE_ROUTES = {
    "github.com": {
        "apps", "collections", "explore", "features", "marketplace", "orgs",
        "search", "settings", "sponsors", "topics", "trending", "users",
    },
    "gitlab.com": {
        "-", "admin", "api", "dashboard", "explore", "groups", "help", "oauth",
        "profile", "projects", "search", "users",
    },
}


def extract_repo_urls(text: str) -> list[str]:
    """Return unique GitHub and GitLab repository roots in order of mention."""
    urls: dict[tuple[str, str], str] = {}
    for match in REPOSITORY_URL.finditer(text):
        host = match["host"].lower()
        path = match["path"][1:]
        if host == "github.com":
            path = "/".join(path.split("/", maxsplit=2)[:2])
        else:
            path = path.partition("/-/")[0]

        path = path.rstrip(".").removesuffix(".git")
        segments = path.split("/")
        if len(segments) < 2 or any(segment in {"", ".", ".."} for segment in segments):
            continue
        if segments[0].lower() in SITE_ROUTES[host]:
            continue

        key = (host, path.lower())
        urls.setdefault(key, f"{match['scheme'].lower()}://{host}/{path}")

    return list(urls.values())
