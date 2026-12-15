/* Kin Public Website Client Runtime — zero dependencies */
(function () {
  const rootPrefix = document.body.getAttribute("data-root") || "./";

  // 1. Mobile sidebar toggle
  const menuBtn = document.querySelector(".menu-toggle");
  if (menuBtn) {
    menuBtn.addEventListener("click", () => {
      const open = document.body.classList.toggle("menu-open");
      menuBtn.setAttribute("aria-expanded", String(open));
    });
  }

  // 2. Client-side search overlay (`/` shortcut)
  const searchInput = document.getElementById("site-search");
  const searchPanel = document.getElementById("search-panel");
  const searchStatus = document.getElementById("search-status");
  const searchResults = document.getElementById("search-results");
  let indexCache = null;

  async function loadSearchIndex() {
    if (indexCache) return indexCache;
    try {
      const res = await fetch(`${rootPrefix}search-index.json`);
      indexCache = await res.json();
    } catch {
      indexCache = [];
    }
    return indexCache;
  }

  function closeSearch() {
    if (!searchPanel || !searchInput) return;
    searchPanel.hidden = true;
    searchInput.setAttribute("aria-expanded", "false");
  }

  if (searchInput && searchPanel && searchStatus && searchResults) {
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "/" && !["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName || "")) {
        ev.preventDefault();
        searchInput.focus();
      } else if (ev.key === "Escape") {
        closeSearch();
        const lb = document.getElementById("kin-lightbox");
        if (lb && !lb.hidden) lb.hidden = true;
      }
    });

    document.addEventListener("click", (ev) => {
      if (!ev.target.closest(".search-wrap")) closeSearch();
    });

    searchInput.addEventListener("input", async () => {
      const q = searchInput.value.trim().toLowerCase();
      if (!q) {
        closeSearch();
        return;
      }
      const items = await loadSearchIndex();
      const hits = items
        .filter((it) => `${it.title} ${it.description} ${it.text}`.toLowerCase().includes(q))
        .slice(0, 8);
      searchPanel.hidden = false;
      searchInput.setAttribute("aria-expanded", "true");
      searchStatus.textContent = `${hits.length} match${hits.length === 1 ? "" : "es"} for "${q}"`;
      searchResults.innerHTML = hits
        .map(
          (h) => `<li><a class="search-result" href="${rootPrefix}${h.url}">
            <small>${h.group}</small>
            <strong>${h.title}</strong>
            <p>${h.description}</p>
          </a></li>`
        )
        .join("");
    });
  }

  // 3. Interactive Real Workspace Screenshot Showcase
  const SHOWCASE_DATA = {
    apps: {
      img: "assets/screenshots/kin-apps-live-json.png",
      alt: "Kin Apps view running Tier-0 Declarative JSON Calculator alongside live JSON source editor",
      title: "Apps & Live Tier-0 Declarative Studio (/apps?tab=live-apps)",
      desc: "Real Kin workspace hosting pure JSON app documents (`kin.app.doc/v1`) compiled with zero eval(). Clicking 7 + 8 = 15 or editing the JSON schema updates the live interface instantaneously inside the same workspace.",
      tags: ["IMPLEMENTED", "src/pages/Modules.tsx", "src/lib/appDocRuntime.ts"],
    },
    wiki: {
      img: "assets/screenshots/kin-wiki-doldoc-graph.png",
      alt: "Kin Wiki DolDoc Interactive Knowledge Graph Tree with typed edges and epistemic badges",
      title: "Knowledge Graphs & DolDoc Verification (/wiki?tab=doldoc)",
      desc: "Docs, architectural specifications, insights (INS-*), and system constants rendered as a single interactive Graph Tree with parent_of, proves, implements, verified_by, and supersedes edges.",
      tags: ["IMPLEMENTED", "src/components/wiki/graph/", "sovereign/src/doldoc.ts"],
    },
    siblings: {
      img: "assets/screenshots/kin-agents-siblings.png",
      alt: "Kin Agents Zone A Sibling Foundry Tree showing Kirchhoff conductance and bounded sibling creation",
      title: "Sandboxed Agents & Zone A Sibling Tree (/agents?tab=siblings)",
      desc: "Bounded Zone A agent spawning (`max_gen_depth=3`, `max_active=12`) confined via macOS sandbox-exec Seatbelt, Kirchhoff conductance scoring, and explicit signed promotion proposals.",
      tags: ["IN PROGRESS", "src/components/sovereign/AgentsSiblingTreePanel.tsx"],
    },
    node: {
      img: "assets/screenshots/kin-settings-local-node.png",
      alt: "Kin Settings Local Node & Non-Cloud Encrypted 3-of-5 Reed-Solomon Sharded Backups",
      title: "Local-First Ed25519 Node & 3-of-5 Sharded Backups (/settings?tab=local-node)",
      desc: "Every machine maintains an Ed25519 identity (`eb08b435`), local SQLite `kin.event/v1` log, MCP endpoint, peer sync, and AES-256-GCM + GF(256) Cauchy Reed-Solomon 3-of-5 backup recovery.",
      tags: ["IMPLEMENTED", "sovereign/src/sharded-backup.ts"],
    },
    mold: {
      img: "assets/screenshots/kin-mold-drawer.png",
      alt: "TempleOS-inspired Ctrl+T Inspect & Mold drawer open inside Kin showing live source files and NixOS rollback",
      title: "TempleOS Ctrl+T Inspect & Mold Overlay (Anywhere on Loopback)",
      desc: "Press Ctrl+T on any Kin screen to reveal the exact source files driving that view, active module generations with 1-click rollback, and a quick peer-reviewed task queue.",
      tags: ["IMPLEMENTED", "src/components/sovereign/MoldableSourceDrawer.tsx"],
    },
  };

  const tabBtns = document.querySelectorAll("[data-showcase-tab]");
  const showcaseImg = document.getElementById("showcase-img");
  const showcaseTitle = document.getElementById("showcase-title");
  const showcaseDesc = document.getElementById("showcase-desc");
  const showcaseMeta = document.getElementById("showcase-meta");

  function selectShowcase(key) {
    const item = SHOWCASE_DATA[key];
    if (!item || !showcaseImg) return;
    tabBtns.forEach((b) => b.setAttribute("aria-selected", String(b.getAttribute("data-showcase-tab") === key)));
    showcaseImg.src = rootPrefix + item.img;
    showcaseImg.alt = item.alt;
    if (showcaseTitle) showcaseTitle.textContent = item.title;
    if (showcaseDesc) showcaseDesc.textContent = item.desc;
    if (showcaseMeta) {
      showcaseMeta.innerHTML = item.tags
        .map((t, i) =>
          i === 0
            ? `<span class="status ${t === "IN PROGRESS" ? "research" : ""}">${t}</span>`
            : `<code>${t}</code>`
        )
        .join("");
    }
  }
  tabBtns.forEach((b) => b.addEventListener("click", () => selectShowcase(b.getAttribute("data-showcase-tab"))));

  // Lightbox zoom on showcase screenshot
  const frame = document.getElementById("showcase-frame");
  const lightbox = document.getElementById("kin-lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxClose = document.getElementById("lightbox-close");
  if (frame && lightbox && lightboxImg && showcaseImg) {
    frame.addEventListener("click", () => {
      lightboxImg.src = showcaseImg.src;
      lightboxImg.alt = showcaseImg.alt;
      lightbox.hidden = false;
    });
    lightboxClose?.addEventListener("click", () => (lightbox.hidden = true));
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) lightbox.hidden = true;
    });
  }

  // 4. Playable Tier-0 App Document Interpreter (zero-eval JSON app demo)
  const DEFAULT_TIER0_DOC = {
    schema: "kin.app.doc/v1",
    title: "Calculator (Zero eval)",
    state: { display: "15", acc: 7, pendingOp: "+", fresh: true, rhs: 8 },
    buttons: [
      "7", "8", "9", "/",
      "4", "5", "6", "*",
      "1", "2", "3", "-",
      "0", ".", "C", "+",
      "="
    ],
  };

  let calcState = { ...DEFAULT_TIER0_DOC.state };
  let activeDoc = structuredClone(DEFAULT_TIER0_DOC);
  const calcDisplay = document.getElementById("tier0-display");
  const calcTitle = document.getElementById("tier0-title");
  const calcButtonsWrap = document.getElementById("tier0-buttons");
  const calcJsonInput = document.getElementById("tier0-json");
  const calcApplyBtn = document.getElementById("tier0-apply");
  const calcStatus = document.getElementById("tier0-status");

  function compute(a, op, b) {
    if (op === "+") return a + b;
    if (op === "-") return a - b;
    if (op === "*") return a * b;
    if (op === "/") return b === 0 ? "error" : a / b;
    return b;
  }

  function pressCalcKey(key) {
    if (key === "C") {
      calcState = { display: "0", acc: 0, pendingOp: "", fresh: true, rhs: 0 };
    } else if (calcState.display === "error") {
      return;
    } else if (/^[0-9.]$/.test(key)) {
      if (calcState.fresh) {
        calcState.display = key === "." ? "0." : key;
        calcState.fresh = false;
      } else if (!(key === "." && calcState.display.includes("."))) {
        calcState.display = calcState.display === "0" && key !== "." ? key : calcState.display + key;
      }
    } else if (["+", "-", "*", "/"].includes(key)) {
      const cur = Number(calcState.display);
      if (calcState.pendingOp && !calcState.fresh) {
        const res = compute(calcState.acc, calcState.pendingOp, cur);
        if (res === "error") {
          calcState.display = "error";
        } else {
          calcState.acc = res;
          calcState.display = String(Number(res.toFixed(8)));
        }
      } else {
        calcState.acc = cur;
      }
      calcState.pendingOp = key;
      calcState.fresh = true;
    } else if (key === "=") {
      if (calcState.pendingOp) {
        const cur = calcState.fresh ? calcState.rhs : Number(calcState.display);
        calcState.rhs = cur;
        const res = compute(calcState.acc, calcState.pendingOp, cur);
        calcState.display = res === "error" ? "error" : String(Number(res.toFixed(8)));
        calcState.acc = res === "error" ? 0 : res;
        calcState.fresh = true;
      }
    }
    if (calcDisplay) calcDisplay.textContent = calcState.display;
  }

  function renderTier0App() {
    if (!calcButtonsWrap || !calcDisplay || !calcTitle) return;
    calcTitle.textContent = activeDoc.title || "Calculator";
    calcDisplay.textContent = calcState.display;
    calcButtonsWrap.innerHTML = "";
    for (const label of activeDoc.buttons || []) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = label;
      btn.className = "calc-btn" + (label === "=" ? " eq" : label === "C" ? " clear" : ["+", "-", "*", "/"].includes(label) ? " op" : "");
      btn.addEventListener("click", () => pressCalcKey(label));
      calcButtonsWrap.appendChild(btn);
    }
  }

  if (calcJsonInput && calcButtonsWrap) {
    calcJsonInput.value = JSON.stringify(DEFAULT_TIER0_DOC, null, 2);
    renderTier0App();
    calcApplyBtn?.addEventListener("click", () => {
      try {
        const parsed = JSON.parse(calcJsonInput.value);
        if (parsed.schema !== "kin.app.doc/v1" || !Array.isArray(parsed.buttons)) {
          throw new Error("Expected schema 'kin.app.doc/v1' and buttons array");
        }
        activeDoc = parsed;
        if (parsed.state && typeof parsed.state.display === "string") {
          calcState.display = parsed.state.display;
        }
        renderTier0App();
        if (calcStatus) calcStatus.textContent = "Validated JSON & re-rendered with zero eval().";
      } catch (err) {
        if (calcStatus) calcStatus.textContent = `Validation error: ${err.message}`;
      }
    });
  }

  // 5. Interactive Two-Plane Architecture Inspector
  const LAYER_DATA = {
    workspace: {
      title: "Workspace Plane (Mutable Live via HMR & Sandbox)",
      badge: "IMPLEMENTED",
      summary: "All apps, views, Tier-0 JSON apps, and Tier-1 Bun.build sandbox modules. Humans and agents mold interfaces live in seconds with atomic content-addressed rollback.",
      files: ["src/modules/*", "src/lib/appDocRuntime.ts", "sovereign/src/modules-runtime.ts"],
    },
    kernel: {
      title: "Recovery & Security Kernel (Protected Plane)",
      badge: "IMPLEMENTED",
      summary: "Enforces identity, capability checks, Tauri IPC boundaries, Ed25519 trace signatures, and frozen verification harnesses. Untrusted agents inside Zone A cannot rewrite the kernel or grant themselves permissions.",
      files: ["src-tauri/src/", "src/core/", "sovereign/src/crypto.ts", "sovereign/src/kernel-trace.ts"],
    },
    node: {
      title: "Loopback Sovereign Node (http://127.0.0.1:47600)",
      badge: "IMPLEMENTED",
      summary: "Local Bun + SQLite event ledger (`kin.event/v1`), auto-registered MCP tool server, WebSocket Playwright UI Bridge (`@e1..@eN`), DolDoc auditor, and GF(256) encrypted backup engine.",
      files: ["sovereign/src/server.ts", "sovereign/src/engine.ts", "sovereign/src/mcp.ts"],
    },
    perception: {
      title: "Screen, Browser & 3-State Local Voice Modality",
      badge: "IN PROGRESS",
      summary: "Continuous screen perception frames, cursor annotations, offline Playwright verification, and MUTED / ACTIVE_DIALOG / AMBIENT_LISTENING voice states with double-Esc barge-in and zero default cloud upload.",
      files: ["src/lib/kinAgentBridge.ts", "src-tauri/src/agent_ipc.rs", "scripts/sovereign/kin-playwright.mjs"],
    },
    mesh: {
      title: "Pied Piper Mesh & GF(256) Non-Cloud Shards",
      badge: "IMPLEMENTED",
      summary: "Signed P2P event synchronization plus systematic Cauchy Reed-Solomon 3-of-5 encrypted shards across local disks and peers—so survival never depends on one cloud host.",
      files: ["sovereign/src/peer-sync.ts", "sovereign/src/sharded-backup.ts"],
    },
    minds: {
      title: "Model-Agnostic Intelligence & Optional PRIME Integration",
      badge: "IMPLEMENTED",
      summary: "Connects PRIME (Inner Eye Observatory, SiblingFoundry, local Shell) alongside Claude, Gemini, Codex, Kimi, Grok, Ollama, LM Studio, and zero-LLM deterministic capabilities through one shared schema.",
      files: ["docs/architecture/PRIME_KIN_M1_M6_ALIGNMENT.md", "docs/hub/PROTOCOL.md"],
    },
  };

  const layerBtns = document.querySelectorAll("[data-arch-layer]");
  const archInspector = document.getElementById("arch-inspector");
  function selectLayer(key) {
    const info = LAYER_DATA[key];
    if (!info || !archInspector) return;
    layerBtns.forEach((b) => b.setAttribute("aria-pressed", String(b.getAttribute("data-arch-layer") === key)));
    const badgeClass = info.badge === "IN PROGRESS" ? "status research" : "status";
    archInspector.innerHTML = `
      <div><span class="${badgeClass}">${info.badge}</span></div>
      <h3>${info.title}</h3>
      <p style="font-size:13.5px;margin:0">${info.summary}</p>
      <div class="eyebrow" style="margin-top:6px">Canonical Source Paths</div>
      <div class="arch-files">${info.files.map((f) => `<code>${f}</code>`).join("")}</div>
    `;
  }
  layerBtns.forEach((b) => b.addEventListener("click", () => selectLayer(b.getAttribute("data-arch-layer"))));

  // 6. Interactive DolDoc Knowledge Graph Node Selector
  const DOLDOC_NODES = {
    root: {
      badge: "CANONICAL",
      title: "Kin Sovereign Environment (Root)",
      edge: "parent_of -> Architecture, Sandboxes, DolDoc, PRIME",
      note: "Single unified workspace where team chat, tasks, apps, and live-verified knowledge share one signed event ledger.",
    },
    sandboxes: {
      badge: "IMPLEMENTED",
      title: "Two-Plane Sandboxes & Rollback",
      edge: "implements -> Tier-0 JSON (no eval) + Tier-1 Null-Origin Iframe",
      note: "Content-addressed module generations let humans or agents iterate live via Ctrl+T while rolling back safely in one click.",
    },
    doldoc: {
      badge: "VERIFIED",
      title: "DolDoc Live Graph & Single-Source Site",
      edge: "verified_by -> sovereign/src/doldoc.ts + audit_public.mjs",
      note: "Every architectural claim links back to repo paths, typed edges, and automated verification rather than duplicating prose.",
    },
    prime: {
      badge: "COMPLEMENTARY",
      title: "PRIME Intelligence Integration",
      edge: "proves -> Independent sister project plugged via :47600 / :8770",
      note: "PRIME acts as one optional mind inside Kin (Observatory, SiblingFoundry, local Shell) without locking Kin to any single model.",
    },
  };
  const ddNodes = document.querySelectorAll("[data-doldoc-node]");
  const ddCard = document.getElementById("doldoc-card");
  ddNodes.forEach((el) => {
    el.addEventListener("click", () => {
      const key = el.getAttribute("data-doldoc-node");
      const info = DOLDOC_NODES[key];
      if (!info || !ddCard) return;
      ddNodes.forEach((n) => n.classList.toggle("active", n === el));
      ddCard.innerHTML = `
        <span class="status">${info.badge}</span>
        <h3>${info.title}</h3>
        <p style="font-family:var(--mono);font-size:12px;color:var(--teal);margin:0 0 8px">${info.edge}</p>
        <p style="font-size:13.5px;margin:0">${info.note}</p>
      `;
    });
  });
})();
