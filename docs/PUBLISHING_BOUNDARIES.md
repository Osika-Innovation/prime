# Publication Boundaries & Single-Source Site Verification

**Status:** Enforced in CI (`.github/workflows/ci.yml` & `.github/workflows/pages.yml`)

---

## 1. Allowlist-Only Public Site Generation

PRIME's public website (`https://osika-innovation.github.io/prime/`) is built exclusively from canonical files declared in [`site/catalog.json`](../site/catalog.json) into `_site/` via `python3 tools/build_site.py`:

- **No whole-repository Pages uploads:** `.github/workflows/pages.yml` uploads only `_site` (never `path: '.'`), preventing accidental publication of local scratch artifacts, test caches, or untracked working files.
- **No shadow documentation:** Every guide on the website is compiled directly from `README.md` or `docs/*.md`, paired with publication-audited interactive HTML Atlases in `_site/atlases/`.
- **Machine-readable index:** Every build emits `_site/search-index.json`, `_site/llms.txt`, and `_site/.nojekyll`.

---

## 2. Automated Zero-Leak Release Gates (`tools/audit_public.py`)

Every pull request and Pages deployment must pass `python3 tools/audit_public.py` with zero errors across four checks:

1. **Zero Secret or Environment Leaks:** Rejects `.env` files, JWTs, OpenAI/Anthropic/GitHub PAT patterns, and private keys.
2. **Zero Local Workstation Paths:** Rejects `/Users/<name>` or machine-specific filesystem paths across all tracked sources and generated `_site/` pages.
3. **Zero Private Intake or Disclosure Material:** Rejects internal disclosure notes, partner briefs, or unverified intake scratchpads.
4. **100% Internal Link & Asset Resolution:** Parses every `href` and `src` attribute across all generated HTML pages and interactive Atlases, failing the build on any broken relative reference.
