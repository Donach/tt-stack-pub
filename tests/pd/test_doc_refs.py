"""Published sources and docs must not point at files this repository does not ship."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PD = ROOT / "pd"

# Private design notes and lab paths the earlier sources cited. Nothing under pd/ may name them again.
PRIVATE = (
    "PD-SPLIT-DESIGN",
    "PD-BUILD-CONTRACT",
    "PD-TRAFFIC-BENCH",
    "tools/pd-split/",
    "bench/runs/",
    "docs/STATUS.md",
    "pdsplit",
)


def test_pd_sources_name_no_private_docs():
    bad = [f"{p.name}: {m}" for p in sorted(PD.glob("*.py")) for m in PRIVATE if m in p.read_text(encoding="utf-8")]
    assert not bad, bad


def test_pd_docs_references_exist():
    """Every ``docs/<name>.md`` named in pd/*.py exists."""
    missing = []
    for p in sorted(PD.glob("*.py")):
        for m in re.finditer(r"docs/([A-Za-z0-9_.-]+\.md)", p.read_text(encoding="utf-8")):
            if not (ROOT / "docs" / m.group(1)).exists():
                missing.append(f"{p.name}: docs/{m.group(1)}")
    assert not missing, missing


def test_markdown_relative_links_resolve():
    broken = []
    for md in sorted(p for p in ROOT.rglob("*.md") if ".git" not in p.parts):
        for m in re.finditer(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", md.read_text(encoding="utf-8")):
            link = m.group(1)
            if re.match(r"(https?:|mailto:)", link):
                continue
            if not (md.parent / link).resolve().exists():
                broken.append(f"{md.relative_to(ROOT)} -> {link}")
    assert not broken, broken


def test_agent_guide_names_every_pd_source():
    """The manual decode-host path lists the pd/ files to copy; none may be missing."""
    guide = (ROOT / "docs" / "agent-guide.md").read_text(encoding="utf-8")
    missing = [p.name for p in sorted(PD.glob("*.py")) if p.name not in guide]
    assert not missing, missing


def test_router_flags_in_configs_are_defined():
    import json

    src = (PD / "router.py").read_text(encoding="utf-8")
    defined = set(re.findall(r"add_argument\(\s*\"(--[a-z0-9-]+)\"", src))
    used = {a for a in json.loads((ROOT / "configs" / "router.args.json").read_text()) if a.startswith("--")}
    assert used <= defined, sorted(used - defined)


def test_config_placeholders_are_documented():
    """Every ${NAME} placeholder in configs/ must be explained in docs/configuration.md."""
    conf = (ROOT / "docs" / "configuration.md").read_text(encoding="utf-8")
    missing = set()
    for p in sorted((ROOT / "configs").iterdir()):
        for name in re.findall(r"\$\{([A-Za-z0-9_]+)\}", p.read_text(encoding="utf-8")):
            if "${" + name + "}" not in conf:
                missing.add(f"{p.name}: ${{{name}}}")
    assert not missing, sorted(missing)
