#!/usr/bin/env python3
"""Post-build finalizer for PRIME's Astro Starlight public website (`_site/`).

Runs immediately after `cd website && npm run build`:
  1. Copies all publication-audited Interactive HTML Atlases from `site/atlases/*.html`
     into `_site/atlases/` (preserving every live interactive HTML5 observatory).
  2. Emits a styled `_site/atlases/index.html` directory linking back to `/prime/`.
  3. Emits machine-readable `_site/search-index.json`, `_site/llms.txt`, and `_site/.nojekyll`.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
SITE_ATLASES = ROOT / "site" / "atlases"
OUT_DIR = ROOT / "_site"
CATALOG_PATH = ROOT / "site" / "catalog.json"

ATLAS_METADATA: dict[str, tuple[str, str]] = {
    "prime_living_organism_atlas.html": (
        "PRIME Living Biomimetic Organism Atlas",
        "Interactive 5-observatory atlas unifying 4-way obstruction morphogenesis (FEEL→MOVE→REMAP), Appendix A 12-port spherical MDS holonomic memory, Appendix B Toroidal Heart coupling regulation, Plato's Key intertwining, and biological-to-computational anatomy.",
    ),
    "prime_telos_atlas.html": (
        "PROJECT TELOS — Geometry of Intention Observatory (12 Panels)",
        "12-panel interactive observatory covering counter-propagating Temporal Pincer frontiers, moving seam, 5-level milestone hierarchy, INTACT displacement, Arnold/Fibonacci mod-3^k return-jet tower, Golden degeneracy vs Roberts R2, epsilon-machine + VIVA dual quotient, 7-arm laboratory, and live KIN/Hub pincer map.",
    ),
    "prime_anthropos_atlas.html": (
        "PROJECT ANTHROPOS — The Computational Anatomy of PRIME (15-Plate Observatory)",
        "15-plate interactive observatory uniting 12 biological systems, 12-port icosahedral observer, Toroidal Heart, clean-room Cadence semantic patches, Plato's Key voice, 6-arm CPU lab, and 12 competing brain theories.",
    ),
    "prime_viva_causal_dna_atlas.html": (
        "PROJECT VIVA — 9-Plate Causal DNA & Temporal Compression Atlas",
        "Interactive 9-plate observatory exploring causal DNA compression, executable inheritance, and temporal state reduction.",
    ),
    "prime_viva_living_voice_atlas.html": (
        "PROJECT VIVA — Living Voice of PRIME Observatory",
        "Interactive acoustic & vocal synthesis observatory connecting Plato's Key toroidal filter banks with real-time living voice dynamics.",
    ),
    "prime_moving_observer_2026_atlas.html": (
        "PRIME Genesis — The Moving Observer & 2026 Evolution Atlas",
        "Interactive 2026 provenance timeline, live two-clock Moving Observer & 5/7 topology growth simulator, SIMD-32 compaction heatmap, and verified 8-arm shootout.",
    ),
    "prime_geometric_atlas.html": (
        "PRIME Geometric Atlas (Chapters 1–24)",
        "Live interactive visual monograph spanning observable intertwining, Two Cats, Butterfly & Cathedral, Project Interstellar, and Apple M5 Project Native.",
    ),
    "prime_plato_research_atlas.html": (
        "Project Plato Research Atlas (60 Live Figures)",
        "Interactive mathematical observatory covering the Five-Pillar Discoverability Law, cyclotomic Z[zeta_15] & E8 charts, Chemistry of Intelligence, Kummer Wall, and canonical Chvatal 472/440 invariants.",
    ),
    "architecture_explorer_v2.html": (
        "PRIME Architecture Explorer v2",
        "Interactive diagram and full-cost benchmark explorer for PATCH/GENE/GATE/PINCER, Bank-1/Bank-2 memory, and Zone A SiblingFoundry.",
    ),
    "prime_topological_observer.html": (
        "Topological Observer Lab",
        "Interactive discrete Hodge holonomy, scar projector residuals, and boundary-invariant observer dynamics.",
    ),
    "prime_crypto_mining_atlas.html": (
        "Hash & Carry Barrier Atlas",
        "Empirical and algebraic boundary audit documenting why ripple-carry SHA-256 resists continuous wave relaxation past R >= 7.",
    ),
    "prime_rsa_factoring_atlas.html": (
        "Integer Lattice & Factoring Barrier Atlas",
        "Honest complexity-relocation audit across algebraic number fields, bounded tensor networks, and elliptic-curve coordinates.",
    ),
    "prime_adaptive_nervous_system_atlas.html": (
        "PRIME Adaptive Nervous System Atlas",
        "Interactive Silicon-Native Adaptive Nervous System observatory documenting prequential online learning, substrate routing, and Theorem X fast-forwarding.",
    ),
}

STARLIGHT_PAGES: list[dict[str, str]] = [
    {
        "title": "PRIME — Home & Live Dual-Torus Observatory",
        "url": "/prime/",
        "group": "Start Here",
        "description": "Intelligence as verified representation discovery, live Dual-Torus Cracked-Seam simulator, 4 primitives, and interactive atlases.",
    },
    {
        "title": "Vision & Epistemic Contract",
        "url": "/prime/foundations/vision/",
        "group": "Foundations",
        "description": "Crystallize-Before-Evict thesis, epistemic badges, complexity honesty (p_vs_np_claim = NONE), and transparent GPM terminology audit.",
    },
    {
        "title": "PATCH, GENE, GATE & PINCER",
        "url": "/prime/architecture/four-primitives/",
        "group": "Core Architecture",
        "description": "Four irreducible primitives and 48-task benchmark proving Executable Genes beat Prose RAG (0.0% Phase-2 frontier tokens, 13.45x speedup).",
    },
    {
        "title": "Heart–Mind, Three Shells, FERN & LOGOS DNA",
        "url": "/prime/architecture/heart-mind-fern/",
        "group": "Core Architecture",
        "description": "Pleroma equilibrium, dual-hemisphere architecture, multirate Three Shells, FERN Bank-1/Bank-2 split, and heritable mathematical DNA.",
    },
    {
        "title": "Two Cats, Toroidal States & Cracked Seam",
        "url": "/prime/geometry/two-cats-torus-seam/",
        "group": "Geometric Dynamics",
        "description": "Arnold-cat reciprocal identities, counter-rotating toroidal waves, 5/7 dislocations, and moving selective cracked-seam observer.",
    },
    {
        "title": "Project Plato, E8, Hopf & Cyclotomics",
        "url": "/prime/geometry/project-plato/",
        "group": "Geometric Dynamics",
        "description": "Phases I–XVIII (Theorems I–XVII), Five-Pillar Discoverability Law, Z[zeta_15] & E8 charts, Adaptive Language, Weierstrass Bridge, Descent Gluing, and Canonical Graph Registry.",
    },
    {
        "title": "The Ship of Theseus — Self-Compiling Intelligence",
        "url": "/prime/frontier/ship-of-theseus/",
        "group": "Architectural Frontier",
        "description": "Unified self-compiling PRIME runtime closing the loop across recurring KIN workflows, Zone A SiblingFoundry synthesis, zero-shot compositions, canary rollback, and explicit opt-in sensory consent.",
    },
    {
        "title": "The Moving Observer — Canonical Organism",
        "url": "/prime/frontier/moving-observer-organism/",
        "group": "Architectural Frontier",
        "description": "Two-clock non-freezing dual-torus wave SSM, FastSeams O(1) recall, tied-feedback EqProp + 5/7 growth, SIMD-32 compaction, and chiral voice-vs-echo.",
    },
    {
        "title": "Project TELOS — The Geometry of Intention",
        "url": "/prime/frontier/project-telos/",
        "group": "Architectural Frontier",
        "description": "Temporal Pincer reachability/viability/seam, 5-level milestone hierarchy, INTACT + epsilon-machine + VIVA dual quotient, behavioral return jets, 7-arm lab & live KIN pincer.",
    },
    {
        "title": "Project Anthropos — The Computational Anatomy of PRIME",
        "url": "/prime/frontier/project-anthropos/",
        "group": "Architectural Frontier",
        "description": "Heart-Mind-Observer artificial organism, clean-room Cadence v0.110.1 integration, 9 Pure-Init Lean 4 proofs, 6-arm CPU lab receipts, and 15-plate observatory.",
    },
    {
        "title": "Ultimate JEPA & Neuromorphic SSMs",
        "url": "/prime/frontier/jepa-neuromorphic-ssm/",
        "group": "Architectural Frontier",
        "description": "Spherical JEPA, earliest binary neuromorphic PRIME archaeology, synthesis of Mamba-1/2/3 + Falcon Mamba + C-SiLIF + CIM-SSM, and 6-arm benchmark.",
    },
    {
        "title": "Physical PRIME, EML, M5 & Replicator",
        "url": "/prime/physical/eml-replicator-native/",
        "group": "Embodiment & Silicon",
        "description": "Apple M5 Metal 4 TensorOps (27.32 G cell-ticks/s), ARM64 Accelerate, ANE, live chiral echo suppression, Live Eye, KIN & Replicator Rev F2.",
    },
    {
        "title": "Interactive Atlases, Demos & Lean 4",
        "url": "/prime/demos/interactive-atlas/",
        "group": "Observatory & Proofs",
        "description": "All 13 preserved live HTML5 Interactive Atlases, all 20 Pure-Init Lean 4 proof modules (0 Mathlib, 0 sorry), and reproducible CLI commands.",
    },
    {
        "title": "Quickstart, Runtime Contracts & Roadmap",
        "url": "/prime/developers/quickstart-roadmap/",
        "group": "Developers",
        "description": "60-second installation, :8770 loopback Bearer daemon, PRIME_ROOT seam, four-repo acyclic DAG, release gates, and roadmap.",
    },
]


def _extract_html_title(fp: Path) -> str:
    txt = fp.read_text(encoding="utf-8", errors="ignore")[:8192]
    m = re.search(r"<title>([^<]+)</title>", txt, re.I)
    return html.unescape(m.group(1)).strip() if m else fp.stem.replace("_", " ").title()


_FLOATING_ATLAS_NAV_TEMPLATE = """
<style id="prime-atlas-return-style">
.prime-atlas-return-bar{position:fixed;top:12px;right:14px;z-index:99999;display:inline-flex;gap:8px;align-items:center;padding:6px 12px;border-radius:999px;background:rgba(7,10,18,0.88);backdrop-filter:blur(8px);border:1px solid rgba(229,185,103,0.42);font:600 12px/1 ui-monospace,Menlo,monospace;box-shadow:0 6px 20px rgba(0,0,0,0.45)}
.prime-atlas-return-bar a{color:#fae2af;text-decoration:none}
.prime-atlas-return-bar a:hover{color:#38bdf8;text-decoration:underline}
.prime-atlas-return-bar span{color:rgba(148,163,184,0.6)}
</style>
<nav class="prime-atlas-return-bar" aria-label="PRIME Navigation"><a href="/prime/">&larr; PRIME</a><span>&middot;</span><a href="/prime/atlases/index.html">All __COUNT__ Atlases</a></nav>
"""


def _sync_atlas_html(src: Path, dst: Path, atlas_count: int) -> None:
    """Copy standalone HTML5 atlas into `_site/atlases/`, ensuring favicon and `/prime/` return nav."""
    raw = src.read_text(encoding="utf-8", errors="ignore")
    if 'rel="icon"' not in raw and "rel='icon'" not in raw and "</head>" in raw:
        raw = raw.replace("</head>", '  <link rel="icon" type="image/svg+xml" href="/prime/favicon.svg">\n</head>', 1)
    has_back_link = ('href="/prime/"' in raw) or ("href='/prime/'" in raw) or ('href="../index.html"' in raw)
    if not has_back_link and "</body>" in raw:
        nav_html = _FLOATING_ATLAS_NAV_TEMPLATE.replace("__COUNT__", str(atlas_count))
        raw = raw.replace("</body>", f"{nav_html}\n</body>", 1)
    dst.write_text(raw, encoding="utf-8")


def main() -> int:
    if not OUT_DIR.is_dir():
        raise SystemExit("_site/ does not exist. Run `cd website && npm run build` first.")

    lean_files = sorted((ROOT / "lean").glob("*.lean"))
    lean_count = len(lean_files)

    out_atlases = OUT_DIR / "atlases"
    out_atlases.mkdir(parents=True, exist_ok=True)

    atlas_sources = sorted(SITE_ATLASES.glob("*.html"))
    atlas_entries: list[dict[str, str]] = []
    for src in atlas_sources:
        dst = out_atlases / src.name
        _sync_atlas_html(src, dst, len(atlas_sources))
        title, desc = ATLAS_METADATA.get(
            src.name,
            (_extract_html_title(src), "Interactive HTML5 observatory preserved live from the PRIME research archive."),
        )
        atlas_entries.append(
            {
                "title": title,
                "url": f"/prime/atlases/{src.name}",
                "file": src.name,
                "group": "Interactive Atlases",
                "description": desc,
            }
        )

    # Emit single-source site_metrics.json (preventing cross-page count drift!)
    site_metrics = {
        "lean_module_count": lean_count,
        "lean_modules": [p.name for p in lean_files],
        "atlas_count": len(atlas_entries),
        "monograph_page_count": len(STARLIGHT_PAGES),
        "p_vs_np_claim": "NONE",
        "coherence_equals_truth": False,
    }
    metrics_src = ROOT / "website" / "src" / "data" / "site_metrics.json"
    metrics_src.parent.mkdir(parents=True, exist_ok=True)
    metrics_src.write_text(json.dumps(site_metrics, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "site-metrics.json").write_text(json.dumps(site_metrics, indent=2) + "\n", encoding="utf-8")

    # Emit styled _site/atlases/index.html with balanced 2-column (4x2) grid & favicon
    cards_html = "\n".join(
        f"""      <a class="card" href="./{html.escape(a['file'])}">
        <span class="tag">LIVE HTML5 CANVAS</span>
        <h2>{html.escape(a['title'])}</h2>
        <p>{html.escape(a['description'])}</p>
      </a>"""
        for a in atlas_entries
    )
    atlas_index_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PRIME Interactive Research Atlases ({len(atlas_entries)} Live Observatories)</title>
  <link rel="icon" type="image/svg+xml" href="/prime/favicon.svg">
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #060913; color: #e2e8f0; line-height: 1.6;
    }}
    main {{ max-width: 1040px; margin: 0 auto; padding: 3rem 1.5rem 4rem; }}
    .nav {{ font-family: ui-monospace, Menlo, monospace; font-size: 0.85rem; margin-bottom: 1.5rem; }}
    .nav a {{ color: #e5b967; text-decoration: none; }}
    h1 {{ font-family: Georgia, serif; font-size: 2.3rem; margin: 0 0 0.75rem; color: #fae2af; }}
    .lede {{ color: #94a3b8; max-width: 68ch; margin-bottom: 2rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1.15rem; }}
    @media (max-width: 720px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .card {{
      display: block; text-decoration: none; color: inherit;
      background: linear-gradient(155deg, rgba(16, 23, 42, 0.92), rgba(9, 13, 26, 0.96));
      border: 1px solid rgba(229, 185, 103, 0.24); border-radius: 14px; padding: 1.35rem;
      transition: border-color 0.16s ease, transform 0.16s ease;
    }}
    .card:hover {{ border-color: #38bdf8; transform: translateY(-2px); }}
    .tag {{ font-family: ui-monospace, Menlo, monospace; font-size: 0.72rem; color: #38bdf8; letter-spacing: 0.08em; }}
    .card h2 {{ font-family: Georgia, serif; font-size: 1.2rem; margin: 0.45rem 0 0.5rem; color: #f8fafc; }}
    .card p {{ margin: 0; font-size: 0.92rem; color: #cbd5e1; }}
  </style>
</head>
<body>
  <main>
    <div class="nav"><a href="/prime/">&larr; Back to PRIME Monograph</a> &nbsp;&middot;&nbsp; <a href="/prime/demos/interactive-atlas/">Observatory &amp; Lean 4 Guide ({lean_count} Modules)</a></div>
    <h1>PRIME Interactive Research Atlases</h1>
    <p class="lede">All {len(atlas_entries)} interactive visualizations built across PRIME are preserved live as executable HTML5 Canvas observatories &mdash; zero external CDNs, never flattened into static screenshots.</p>
    <section class="grid">
{cards_html}
    </section>
  </main>
</body>
</html>
"""
    (out_atlases / "index.html").write_text(atlas_index_html, encoding="utf-8")

    # Emit machine-readable search-index.json
    search_index = STARLIGHT_PAGES + [
        {k: v for k, v in a.items() if k != "file"} for a in atlas_entries
    ]
    (OUT_DIR / "search-index.json").write_text(
        json.dumps(search_index, indent=2) + "\n", encoding="utf-8"
    )

    # Emit llms.txt (dynamically synced with exact lean_count and atlas_count!)
    llms_lines = [
        "# PRIME — Intelligence That Learns by Building Verified Skills",
        "",
        f"> Open-source intelligence architecture (Apache-2.0): Ship of Theseus self-compiling runtime,",
        f"> 4-layer adaptive resolution memory, Dual-Torus Moving Observer, Universal Geometry Compiler",
        f"> (Phases I–XVIII), standalone Live Eye & :8770 loopback daemon, {lean_count} pure-Init Lean 4 proof modules,",
        f"> and {len(atlas_entries)} offline-capable interactive HTML5 Canvas atlases.",
        "",
        "Site: https://osika-innovation.github.io/prime/",
        "Repository: https://github.com/Osika-Innovation/prime",
        "Epistemic Guardrails: p_vs_np_claim = NONE | coherence_equals_truth = false | paper_only = true",
        "",
        "## Scientific Monograph",
        *[f"- {p['title']}: https://osika-innovation.github.io{p['url']} — {p['description']}" for p in STARLIGHT_PAGES],
        "",
        "## Live Interactive Atlases",
        *[f"- {a['title']}: https://osika-innovation.github.io{a['url']} — {a['description']}" for a in atlas_entries],
        "",
    ]
    (OUT_DIR / "llms.txt").write_text("\n".join(llms_lines), encoding="utf-8")
    (OUT_DIR / ".nojekyll").write_text("", encoding="utf-8")

    print(
        f"PRIME site finalized: {len(STARLIGHT_PAGES)} monograph pages + "
        f"{len(atlas_entries)} interactive atlases + {lean_count} Lean 4 modules synced into _site/."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
