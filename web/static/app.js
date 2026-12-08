(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const state = {
    stats: null,
    result: null,
    evalData: null,
    graphData: null,
    currentCase: "CN116390940A",
    graphSelected: null,
    lastFocus: null,
  };

  const TYPE_COLORS = {
    material: "#56d6ff",
    component: "#6aa8ff",
    process: "#f7c45c",
    application: "#34d9b4",
    technology: "#8b7bff",
    target: "#ff9d6c",
    protein: "#ff7b93",
    concept: "#b9c8df",
    property: "#e879f9",
    algorithm: "#4ade80",
    patent: "#f59e0b",
  };
  const TYPE_LABELS = {
    material: "材料",
    component: "部件",
    process: "工艺",
    application: "应用",
    technology: "技术",
    target: "靶点",
    protein: "蛋白",
    concept: "概念",
    property: "性质",
    algorithm: "算法",
    patent: "专利",
  };
  const MODE_LABELS = {
    bm25: "BM25",
    dense: "Dense",
    hybrid: "BM25 + Dense + RRF",
    graph: "Hybrid + 图谱扩展",
    full: "Graph + CrossEncoder",
  };

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmt(value, digits = 0) {
    if (value == null || Number.isNaN(Number(value))) return "—";
    return Number(value).toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function pct(value) {
    return `${Math.round((Number(value) || 0) * 100)}%`;
  }

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    let data = null;
    try {
      data = await response.json();
    } catch (err) {
      data = null;
    }
    if (!response.ok) {
      const detail = data && (data.detail || data.error) ? data.detail || JSON.stringify(data.error) : response.statusText;
      throw new Error(detail || `HTTP ${response.status}`);
    }
    return data;
  }

  let toastTimer = null;
  function showToast(message, ok = false) {
    const el = $("#toast");
    el.textContent = message;
    el.classList.toggle("ok", ok);
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 4200);
  }

  function setStatus(ready, text) {
    const dot = $("#statusDot");
    dot.classList.toggle("ready", ready === true);
    dot.classList.toggle("error", ready === false);
    $("#statusText").textContent = text;
  }

  function setTab(name, updateHash = true) {
    $$(".tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.tab === name));
    $$(".tab-panel").forEach((panel) => panel.classList.toggle("active", panel.id === `tab-${name}`));
    if (updateHash) history.replaceState(null, "", `#${name}`);
    if (name === "multimodal" && !$("#pageGallery").dataset.loaded) loadCase(state.currentCase);
    if (name === "eval" && !state.evalData) loadEval();
    if (name === "graph" && !state.graphData) loadGraph();
  }

  // ------------------------------------------------------------------ stats
  async function loadStats() {
    try {
      const stats = await api("/api/stats");
      state.stats = stats;
      const index = stats.index || {};
      const graph = index.graph || stats.graph || {};
      $("#kpiPatents").textContent = fmt(index.patents);
      $("#kpiChunks").textContent = fmt(index.chunks);
      $("#kpiDim").textContent = fmt(index.embedder && index.embedder.dim);
      $("#kpiIndexType").textContent = (index.vector_store && index.vector_store.index_type) || "IVF_FLAT";
      $("#kpiGraph").textContent = `${fmt(graph.nodes)} / ${fmt(graph.edges)}`;
      const modalities = index.modalities || {};
      $("#kpiModalities").textContent = Object.keys(modalities).length ? `${Object.keys(modalities).length} 类` : "—";
      $("#kpiModalities").nextElementSibling.textContent = Object.entries(modalities).map(([k, v]) => `${k} ${v}`).join(" · ") || "text · table · figure";
      const emb = index.embedder || {};
      const rer = index.reranker || {};
      const runtime = $("#runtimeBadge");
      runtime.textContent = `${emb.provider || "?"} ${emb.dim || ""}d · ${rer.provider || "?"}`;
      runtime.className = `badge ${emb.provider === "fastembed" && rer.provider === "fastembed" ? "badge-soft" : "badge-amber"}`;
      setStatus(true, "服务就绪");
    } catch (err) {
      setStatus(false, "服务异常");
      showToast(`统计加载失败：${err.message}`);
    }
  }

  // ----------------------------------------------------------------- search
  function renderAnalysis(result) {
    const analysis = result.analysis || {};
    const route = result.route || {};
    $("#analysisEmpty").classList.add("hidden");
    $("#analysisBody").classList.remove("hidden");
    const mode = route.mode || {};
    $("#routeBadge").textContent = `${route.complexity || "—"} · ${Object.entries(mode).filter(([, v]) => v).map(([k]) => k).join("+") || "fast"}`;
    $("#analysisIntent").textContent = analysis.intent || "—";
    $("#analysisComplexity").textContent = analysis.complexity || "—";
    $("#analysisLanguage").textContent = analysis.language || "—";

    const entities = analysis.entities || [];
    $("#entityCount").textContent = entities.length ? `${entities.length} 个` : "";
    $("#entityChips").innerHTML = entities.length
      ? entities
          .map(
            (e) =>
              `<span class="chip chip-accent" title="${escapeHtml(e.node_id)}"><strong>${escapeHtml(e.matched)}</strong> · ${escapeHtml(e.type || "")}</span>`
          )
          .join("")
      : '<span class="soft small">未链接到图谱实体</span>';

    const terms = (result.graph && result.graph.terms) || [];
    $("#expansionChips").innerHTML = terms.length
      ? terms
          .slice(0, 14)
          .map(
            (t) =>
              `<span class="chip" title="${escapeHtml(t.relation)} · ${escapeHtml(t.source_node)} → ${escapeHtml(t.target_node)}">${escapeHtml(t.text)} <span class="soft">${Number(t.weight).toFixed(2)}</span></span>`
          )
          .join("")
      : '<span class="soft small">无扩展词</span>';

    const ipc = analysis.predicted_ipc || [];
    $("#ipcChips").innerHTML = ipc.length
      ? ipc.map((c) => `<span class="chip chip-green">${escapeHtml(c)}</span>`).join("")
      : '<span class="soft small">未预测 IPC</span>';

    $("#modeRow").innerHTML = ["dense", "bm25", "graph", "rerank"]
      .map(
        (key) =>
          `<span class="mode-pill ${mode[key] ? "on" : ""}">${key === "bm25" ? "BM25" : key === "rerank" ? "CE rerank" : key}</span>`
      )
      .join("");
  }

  function renderAnswer(answer) {
    const text = String(answer || "").trim();
    if (!text) return '<p class="answer-note">无回答</p>';
    return text
      .split(/\n+/)
      .filter(Boolean)
      .map((line) => {
        const escaped = escapeHtml(line)
          .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
          .replace(/\[(C\d+)\]/g, '<span class="cite-link" data-cite="$1">[$1]</span>');
        const isNote = /^(图谱扩展|说明)[：:]/.test(line);
        return `<p class="${isNote ? "answer-note" : ""}">${escaped}</p>`;
      })
      .join("");
  }

  function groundClass(score) {
    if (score >= 0.9) return "badge-green";
    if (score >= 0.75) return "badge-amber";
    return "badge-red";
  }

  function renderGround(ground) {
    const g = ground || {};
    const quality = Number(g.quality_score || 0);
    const degree = Math.round(quality * 360);
    const ring = $("#scoreRing");
    ring.style.background = `conic-gradient(var(--green) 0deg, var(--green) ${degree}deg, rgba(86,214,255,0.08) ${degree}deg)`;
    $("#scoreValue").textContent = quality.toFixed(2);
    const badge = $("#groundBadge");
    badge.className = `badge ${groundClass(quality)}`;
    badge.textContent = quality >= 0.9 ? "通过" : quality >= 0.75 ? "需复核" : "风险";
    const dimensions = [
      ["数值一致性", g.numeric_consistency, "0.35"],
      ["引用一致性", g.citation_consistency, "0.30"],
      ["事实支撑", g.factual_support, "0.20"],
      ["逻辑一致性", g.logical_consistency, "0.15"],
    ];
    $("#groundMeters").innerHTML = dimensions
      .map(([label, value, weight]) => {
        const v = Number(value || 0);
        return `<div>
          <div class="meter-head"><span>${label} <span class="soft">×${weight}</span></span><strong>${v.toFixed(2)}</strong></div>
          <div class="meter-track"><div class="meter-fill" style="width:${Math.max(0, Math.min(100, v * 100))}%"></div></div>
        </div>`;
      })
      .join("");
    const issues = (g.issues || []).length;
    $("#groundNote").textContent = issues ? `检测到 ${issues} 条待复核项（数值/引用/事实/逻辑）。` : "回答为抽取式生成，全部句子可回溯到引用证据。";
  }

  function renderCitations(citations) {
    const list = $("#citationList");
    if (!citations || !citations.length) {
      list.innerHTML = '<div class="empty-state"><p>没有引用证据</p></div>';
      return;
    }
    list.innerHTML = citations
      .map((c) => {
        const thumb = c.image_url
          ? `<img class="citation-thumb" src="${escapeHtml(c.image_url)}" alt="page ${escapeHtml(c.page)}" loading="lazy" />`
          : "";
        return `<div class="citation" data-cite-card="${escapeHtml(c.id)}" data-image="${escapeHtml(c.image_url || "")}" data-caption="${escapeHtml(`${c.patent_id} · 第${c.page || "?"}页 · ${c.section}`)}">
          <div class="citation-id">${escapeHtml(c.id)}</div>
          <div class="citation-main">
            <strong>${escapeHtml(c.patent_id)} · ${escapeHtml(c.title || "")}</strong>
            <p>${escapeHtml(c.snippet || "")}</p>
          </div>
          <div class="citation-side">
            ${thumb}
            <span>第${escapeHtml(c.page || "?")}页</span>
            <span>${escapeHtml(c.section || "")}</span>
            <span class="tag tag-${escapeHtml(c.modality || "text")}">${escapeHtml(c.modality || "text")}</span>
          </div>
        </div>`;
      })
      .join("");
  }

  function renderFunnel(retrieval) {
    const funnel = (retrieval && retrieval.funnel) || {};
    const rows = [
      ["allowed", "可检索切片", funnel.allowed_chunks || 0],
      ["dense", "Dense", funnel.dense_candidates || 0],
      ["bm25", "BM25", funnel.bm25_candidates || 0],
      ["graph", "Graph", funnel.graph_candidates || 0],
      ["fused", "RRF 融合", funnel.fused_candidates || 0],
      ["returned", "返回", funnel.returned || 0],
    ];
    const max = Math.max(1, ...rows.map(([, , v]) => v));
    $("#funnel").innerHTML = rows
      .map(
        ([key, label, value]) =>
          `<div class="funnel-row"><span>${label}</span><div class="funnel-bar"><span style="width:${(value / max) * 100}%"></span></div><strong>${fmt(value)}</strong></div>`
      )
      .join("");

    const timings = retrieval && retrieval.timings ? retrieval.timings : {};
    const keys = [
      ["dense_ms", "Dense"],
      ["bm25_ms", "BM25"],
      ["graph_ms", "图谱"],
      ["rrf_ms", "RRF"],
      ["rerank_ms", "CE 重排"],
      ["total_ms", "总耗时"],
    ];
    $("#timings").innerHTML = keys
      .map(([key, label]) => {
        const value = Number(timings[key] || 0);
        if (!value && key !== "total_ms") return "";
        return `<div class="timing ${key === "total_ms" ? "total" : ""}"><span>${label}</span><strong>${value.toFixed(1)} ms</strong></div>`;
      })
      .join("");
  }

  function renderEvidence(hits) {
    if (!hits || !hits.length) {
      $("#evidenceGrid").innerHTML = '<div class="empty-state"><p>没有命中证据</p></div>';
      return;
    }
    $("#evidenceGrid").innerHTML = hits
      .map((hit, index) => {
        const chunk = hit.chunk || {};
        const scores = hit.scores || {};
        const thumb = chunk.image_url
          ? `<img class="evidence-thumb" src="${escapeHtml(chunk.image_url)}" alt="page ${escapeHtml(chunk.page)}" loading="lazy" />`
          : '<div class="evidence-thumb placeholder">▤</div>';
        const scoreChips = ["rrf", "ce", "bm25", "dense", "graph"]
          .filter((k) => scores[k] != null && Number(scores[k]) !== 0)
          .map((k) => `<span class="score-chip">${k}: ${Number(scores[k]).toFixed(3)}</span>`)
          .join("");
        const ocr = chunk.ocr_confidence != null && Number(chunk.ocr_confidence) > 0
          ? `<span class="tag tag-ocr">OCR ${Math.round(Number(chunk.ocr_confidence) * 100)}%</span>`
          : "";
        return `<article class="evidence-card">
          <div>${thumb}</div>
          <div class="evidence-main">
            <div class="evidence-top">
              <span class="tag">#${index + 1}</span>
              <span class="tag tag-${escapeHtml(chunk.modality || "text")}">${escapeHtml(chunk.modality || "text")}</span>
              <span class="tag">${escapeHtml(chunk.section || "")} · p${escapeHtml(chunk.page || "?")}</span>
              ${ocr}
            </div>
            <div class="evidence-title">${escapeHtml(chunk.patent_id)} · ${escapeHtml(chunk.title || "")}</div>
            <p class="evidence-snippet">${escapeHtml(chunk.content || "")}</p>
            <div class="score-chips">${scoreChips}</div>
            <div class="evidence-foot"><span>${escapeHtml(chunk.chunk_id)}</span><span>${escapeHtml(chunk.language || "")}</span></div>
          </div>
        </article>`;
      })
      .join("");
  }

  function renderPatents(patents) {
    if (!patents || !patents.length) {
      $("#patentList").innerHTML = '<span class="soft small">无命中专利</span>';
      return;
    }
    $("#patentList").innerHTML = patents
      .map(
        (p) => `<div class="patent-card" data-patent="${escapeHtml(p.patent_id)}">
          <strong>${escapeHtml(p.title || p.patent_id)}</strong>
          <span>${escapeHtml(p.patent_id)} · ${escapeHtml(p.domain || "")} · ${escapeHtml(p.language || "")}</span>
          <span>best ${Number(p.best_score || 0).toFixed(3)} · ${escapeHtml(p.best_chunk || "")}</span>
        </div>`
      )
      .join("");
  }

  function renderResult(result) {
    state.result = result;
    $("#resultRoot").classList.remove("hidden");
    renderAnalysis(result);
    $("#answerText").innerHTML = renderAnswer(result.answer || "");
    const cache = result.cache || {};
    const timings = result.timings || {};
    const route = result.route || {};
    $("#resultMeta").innerHTML = [
      `<span class="badge badge-accent">${escapeHtml(route.complexity || "—")}</span>`,
      `<span class="badge">${cache.hit ? `cache hit · ${cache.level}` : "cache miss"}</span>`,
      `<span class="badge">${Number(timings.total_ms || 0).toFixed(1)} ms</span>`,
      `<span class="badge">${(result.hits || []).length} hits</span>`,
    ].join("");
    $("#cacheBadge").textContent = cache.hit ? `cache hit · ${cache.level}` : "cache miss";
    $("#cacheBadge").className = `badge ${cache.hit ? "badge-green" : ""}`;
    renderCitations(result.citations || []);
    renderGround(result.groundedness || {});
    renderFunnel(result.retrieval || {});
    renderEvidence(result.hits || []);
    renderPatents(result.patents || []);
  }

  function collectSearchPayload() {
    return {
      query: $("#queryInput").value.trim(),
      top_k: Number($("#topKSelect").value || 10),
      domain: $("#domainSelect").value || null,
      language: $("#languageSelect").value || null,
      ipc: $("#ipcInput").value.trim() || null,
      enable_graph: $("#graphToggle").checked,
      enable_rerank: $("#rerankToggle").checked,
      use_cache: $("#cacheToggle").checked,
    };
  }

  async function runSearch(event, options = {}) {
    if (event && event.preventDefault) event.preventDefault();
    const payload = collectSearchPayload();
    if (!payload.query) {
      showToast("请输入检索问题");
      return;
    }
    const button = $("#searchBtn");
    const original = button.innerHTML;
    button.disabled = true;
    button.innerHTML = "检索中…";
    try {
      const result = await api("/api/search", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      renderResult(result);
      if (options.scroll) $("#resultRoot").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      showToast(`检索失败：${err.message}`);
    } finally {
      button.disabled = false;
      button.innerHTML = original;
    }
  }

  // ------------------------------------------------------------- multimodal
  async function loadCase(patentId) {
    state.currentCase = patentId;
    $$(".case-btn").forEach((btn) => btn.classList.toggle("active", btn.dataset.patent === patentId));
    $("#pageGallery").dataset.loaded = "1";
    $("#pageGallery").innerHTML = '<div class="empty-state"><div class="empty-icon">▤</div><p>正在加载页面证据…</p></div>';
    try {
      const detail = await api(`/api/patent/${encodeURIComponent(patentId)}`);
      const patent = detail.patent || {};
      const chunks = detail.chunks || [];
      const byPage = new Map();
      chunks.forEach((chunk) => {
        const key = chunk.page || 0;
        const current = byPage.get(key);
        if (!current || (chunk.content || "").length > (current.content || "").length) byPage.set(key, chunk);
      });
      const pages = Array.from(byPage.values()).sort((a, b) => (a.page || 0) - (b.page || 0));
      const modalities = {};
      chunks.forEach((c) => { modalities[c.modality || "text"] = (modalities[c.modality || "text"] || 0) + 1; });
      const confs = pages.map((p) => Number(p.ocr_confidence || 0)).filter((v) => v > 0);
      const avgConf = confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : 0;
      $("#caseSummary").innerHTML = `
        <div class="case-stat"><span>专利</span><strong>${escapeHtml(patent.patent_id || patentId)}</strong></div>
        <div class="case-stat"><span>页 / 切片</span><strong>${pages.length} / ${chunks.length}</strong></div>
        <div class="case-stat"><span>模态分布</span><strong>${Object.entries(modalities).map(([k, v]) => `${k} ${v}`).join(" · ")}</strong></div>
        <div class="case-stat"><span>平均 OCR 置信度</span><strong>${avgConf ? `${Math.round(avgConf * 100)}%` : "文本层"}</strong></div>`;
      $("#pageGallery").innerHTML = pages
        .map((chunk) => {
          const image = chunk.image_url
            ? `<img src="${escapeHtml(chunk.image_url)}" alt="page ${escapeHtml(chunk.page)}" loading="lazy" />`
            : '<div class="empty-state" style="min-height:240px"><p>无页面图像</p></div>';
          const conf = Number(chunk.ocr_confidence || 0);
          return `<article class="page-card" data-image="${escapeHtml(chunk.image_url || "")}" data-caption="${escapeHtml(`${patent.patent_id || patentId} · 第${chunk.page}页 · ${chunk.section} · ${chunk.modality}`)}">
            ${image}
            <div class="page-card-body">
              <div class="page-card-top">
                <strong>第 ${escapeHtml(chunk.page)} 页</strong>
                <span class="tag tag-${escapeHtml(chunk.modality || "text")}">${escapeHtml(chunk.modality || "text")}</span>
              </div>
              <p>${escapeHtml(chunk.content || "")}</p>
              <div class="evidence-foot">
                <span>${escapeHtml(chunk.section || "")}</span>
                ${conf ? `<span class="tag tag-ocr">OCR ${Math.round(conf * 100)}%</span>` : ""}
              </div>
            </div>
          </article>`;
        })
        .join("");
    } catch (err) {
      $("#pageGallery").innerHTML = `<div class="empty-state"><div class="empty-icon">!</div><p>加载失败：${escapeHtml(err.message)}</p></div>`;
    }
  }

  // ------------------------------------------------------------------- eval
  async function loadEval() {
    try {
      const data = await api("/api/eval");
      state.evalData = data;
      if (!data.available) {
        $("#evalStamp").textContent = "未生成";
        $("#evalBody").innerHTML = `<div class="empty-state"><div class="empty-icon">◫</div><p>${escapeHtml(data.hint || "还没有评测结果")}</p><p class="small">运行 <code>python scripts/evaluate_patent_rag.py</code> 后刷新。</p></div>`;
        return;
      }
      $("#evalStamp").textContent = `top-${data.top_k} · ${data.queries.length} queries`;
      const modes = data.modes || {};
      const order = Object.keys(modes);
      $("#evalBody").innerHTML = `
        <div class="eval-cards">
          ${order.map((mode) => {
            const agg = modes[mode].aggregate || {};
            return `<div class="eval-card">
              <h3>${escapeHtml(MODE_LABELS[mode] || mode)}</h3>
              <div class="eval-mode">${escapeHtml(mode)}</div>
              <div class="eval-score">${Number(agg["ndcg@10"] || 0).toFixed(3)}</div>
              <div class="eval-sub">NDCG@10 · MRR ${Number(agg.mrr || 0).toFixed(3)}</div>
            </div>`;
          }).join("")}
        </div>
        <div class="eval-bars">
          ${order.map((mode) => {
            const agg = modes[mode].aggregate || {};
            const value = Number(agg["ndcg@10"] || 0);
            return `<div class="eval-bar-row"><span>${escapeHtml(MODE_LABELS[mode] || mode)}</span><div class="eval-bar"><span style="width:${Math.max(0, Math.min(100, value * 100))}%"></span></div><strong>${value.toFixed(3)}</strong></div>`;
          }).join("")}
        </div>
        <table class="eval-table">
          <thead><tr><th>模式</th><th>Hit@10</th><th>MRR</th><th>NDCG@10</th><th>引用命中</th><th>Groundedness</th><th>平均耗时</th></tr></thead>
          <tbody>
            ${order.map((mode) => {
              const agg = modes[mode].aggregate || {};
              return `<tr><td>${escapeHtml(MODE_LABELS[mode] || mode)}</td>
                <td class="num">${Number(agg["hit@10"] || 0).toFixed(3)}</td>
                <td class="num">${Number(agg.mrr || 0).toFixed(3)}</td>
                <td class="num">${Number(agg["ndcg@10"] || 0).toFixed(3)}</td>
                <td class="num">${Number(agg.citation_hit || 0).toFixed(3)}</td>
                <td class="num">${Number(agg.groundedness || 0).toFixed(3)}</td>
                <td class="num">${Number(agg.latency_ms || 0).toFixed(1)} ms</td></tr>`;
            }).join("")}
          </tbody>
        </table>
        <div class="eval-caveat">${escapeHtml(data.caveat || "小规模演示集，不代表生产 benchmark。")}</div>
        <details class="query-detail">
          <summary>逐查询结果（${data.queries.length} 条）</summary>
          <div class="detail-grid">
            ${data.queries.map((q) => `<div class="detail-item">
              <strong>${escapeHtml(q.query)}</strong>
              <span>期望：${q.expected.map(escapeHtml).join(" / ")}</span>
              <div style="margin-top:6px">${order.map((mode) => {
                const row = (modes[mode].queries || []).find((r) => r.query === q.query) || {};
                return `<span class="score-chip" title="${escapeHtml(mode)}">${escapeHtml(mode)}: rank ${row.rank || 0}</span>`;
              }).join(" ")}</div>
            </div>`).join("")}
          </div>
        </details>`;
    } catch (err) {
      $("#evalBody").innerHTML = `<div class="empty-state"><p>评测加载失败：${escapeHtml(err.message)}</p></div>`;
    }
  }

  // ------------------------------------------------------------------ graph
  function svgEl(name, attrs = {}) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", name);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
    return el;
  }

  function loadGraph() {
    api("/api/graph")
      .then((data) => {
        state.graphData = data;
        renderGraph(data);
      })
      .catch((err) => showToast(`图谱加载失败：${err.message}`));
  }

  function renderGraph(data) {
    const svg = $("#graphSvg");
    svg.innerHTML = "";
    const nodes = data.nodes || [];
    const edges = data.edges || [];
    const layers = data.layers || {};
    $("#graphBadge").textContent = `${layers.patents || 0} 专利 · ${layers.terms || 0} 术语 · ${edges.length} 边`;
    const width = 980, height = 620, cx = width / 2, cy = height / 2;
    const positions = {};
    const patentNodes = nodes.filter((node) => node.type === "patent");
    const termNodes = nodes.filter((node) => node.type !== "patent");
    const placeRing = (list, rx, ry, offset = -Math.PI / 2) => {
      list.forEach((node, index) => {
        const angle = (index / Math.max(1, list.length)) * Math.PI * 2 + offset;
        positions[node.id] = { x: cx + rx * Math.cos(angle), y: cy + ry * Math.sin(angle) };
      });
    };
    // Two explicit layers: patent numbers inner, terminology outer.
    placeRing(patentNodes, 245, 155);
    placeRing(termNodes, 425, 265);
    const edgeLayer = svgEl("g", { opacity: "0.62" });
    const nodeLayer = svgEl("g");
    svg.appendChild(edgeLayer);
    svg.appendChild(nodeLayer);
    const edgeEls = [];
    edges.forEach((edge) => {
      const a = positions[edge.source], b = positions[edge.target];
      if (!a || !b) return;
      const isPatentEdge = edge.type.startsWith("same_") || edge.type === "shared_terms";
      const isMention = edge.type === "mentions";
      const stroke = isPatentEdge
        ? "rgba(245,158,11,0.34)"
        : isMention
          ? "rgba(245,158,11,0.18)"
          : "rgba(126,158,205,0.28)";
      const line = svgEl("line", {
        x1: a.x, y1: a.y, x2: b.x, y2: b.y,
        stroke,
        "stroke-width": isPatentEdge ? "1.5" : "1.1",
      });
      edgeLayer.appendChild(line);
      const text = svgEl("text", {
        x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 - 3,
        fill: "rgba(148,167,198,0.65)", "font-size": "8", "text-anchor": "middle",
      });
      // Classification/mention edges are numerous; only label term-term edges.
      text.textContent = isPatentEdge || isMention ? "" : edge.type;
      edgeLayer.appendChild(text);
      edgeEls.push({ edge, line, text });
    });
    nodes.forEach((node) => {
      const p = positions[node.id];
      const color = TYPE_COLORS[node.type] || "#9fb0cc";
      const isPatent = node.type === "patent";
      const radius = isPatent
        ? 5 + Math.min(5, Math.sqrt(node.frequency || 10) / 4)
        : 5 + Math.min(8, Math.sqrt(node.frequency || 10) / 2.2);
      node._baseRadius = radius;
      const group = svgEl("g", { style: "cursor:pointer" });
      const circle = svgEl("circle", {
        cx: p.x, cy: p.y, r: radius,
        fill: color, "fill-opacity": isPatent ? "0.3" : "0.24", stroke: color,
        "stroke-width": isPatent ? "1.5" : "1.8",
      });
      const label = svgEl("text", {
        x: p.x, y: p.y + radius + (isPatent ? 11 : 12),
        fill: isPatent ? "#ffd89a" : "#c9d7ee",
        "font-size": isPatent ? "8" : "9.5",
        "text-anchor": "middle",
      });
      const fullLabel = node.label || node.id;
      label.textContent = isPatent && fullLabel.length > 10
        ? `${fullLabel.slice(0, 4)}…${fullLabel.slice(-4)}`
        : fullLabel;
      group.appendChild(circle);
      group.appendChild(label);
      group.addEventListener("click", () => selectGraphNode(node.id));
      group.addEventListener("mouseenter", () => { circle.setAttribute("fill-opacity", "0.55"); });
      group.addEventListener("mouseleave", () => { if (state.graphSelected !== node.id) circle.setAttribute("fill-opacity", "0.24"); });
      nodeLayer.appendChild(group);
      node._el = { group, circle, label };
    });

    const types = Array.from(new Set(nodes.map((n) => n.type)));
    $("#graphLegend").innerHTML = types
      .map((type) => `<span class="legend-item"><span class="legend-dot" style="background:${TYPE_COLORS[type] || "#9fb0cc"}"></span>${escapeHtml(TYPE_LABELS[type] || type)}</span>`)
      .join("");

    state.graphRender = { nodes, edges, positions, edgeEls, nodeLayer, edgeLayer };
    if (nodes.length) selectGraphNode((patentNodes[0] || nodes[0]).id);
  }

  function selectGraphNode(nodeId) {
    const render = state.graphRender;
    if (!render) return;
    state.graphSelected = nodeId;
    const node = render.nodes.find((n) => n.id === nodeId);
    if (!node) return;
    render.nodes.forEach((n) => {
      const active = n.id === nodeId;
      n._el.circle.setAttribute("fill-opacity", active ? "0.85" : "0.18");
      n._el.circle.setAttribute("r", active ? Math.max(11, n._baseRadius) : n._baseRadius);
      n._el.label.setAttribute("fill", active ? "#ffffff" : (n.type === "patent" ? "#ffd89a" : "#c9d7ee"));
      n._el.label.setAttribute("font-weight", active ? "700" : "400");
    });
    render.edgeEls.forEach(({ edge, line, text }) => {
      const active = edge.source === nodeId || edge.target === nodeId;
      line.setAttribute("stroke", active ? "rgba(86,214,255,0.85)" : "rgba(126,158,205,0.2)");
      line.setAttribute("stroke-width", active ? "2.4" : "1.1");
      text.setAttribute("fill", active ? "rgba(86,214,255,0.9)" : "rgba(148,167,198,0.45)");
    });
    const neighbors = render.edges
      .filter((e) => e.source === nodeId || e.target === nodeId)
      .map((e) => {
        const otherId = e.source === nodeId ? e.target : e.source;
        const other = render.nodes.find((n) => n.id === otherId);
        return { edge: e, other };
      })
      .filter((x) => x.other);
    const isPatent = node.type === "patent";
    const meta = node.metadata || {};
    const patentNeighbors = neighbors.filter(({ other }) => other.type === "patent");
    const termNeighbors = neighbors.filter(({ other }) => other.type !== "patent");
    const neighborLabel = (other) => (other.type === "patent" ? `${other.id} · 专利` : `${other.label || other.id} · ${TYPE_LABELS[other.type] || other.type}`);
    $("#graphDetail").className = "node-detail";
    $("#graphDetail").innerHTML = `
      <h3>${escapeHtml(node.label || node.id)}</h3>
      <div class="node-en">${escapeHtml(isPatent ? (meta.title || node.label_en || "") : (node.label_en || ""))} · ${escapeHtml(TYPE_LABELS[node.type] || node.type)}</div>
      <div class="node-block"><h4>IPC</h4><p>${(node.ipc || []).map(escapeHtml).join(" · ") || "—"}</p></div>
      ${isPatent ? `
        <div class="node-block"><h4>领域 / 语言</h4><p>${escapeHtml(meta.domain || "—")} · ${escapeHtml(meta.language || "—")}</p></div>
        <div class="node-block"><h4>切片数</h4><p>${fmt(node.frequency)}</p></div>
      ` : `
        <div class="node-block"><h4>频次</h4><p>${fmt(node.frequency)}</p></div>
        <div class="node-block"><h4>关联专利</h4><p>${(node.patents || []).map(escapeHtml).join(" · ") || "—"}</p></div>
      `}
      <div class="node-block"><h4>1-hop 邻居（${neighbors.length}）</h4>
        ${isPatent ? `<p class="small">术语 ${termNeighbors.length} · 同分类/相似专利 ${patentNeighbors.length}</p>` : ""}
        <div class="edge-list">
          ${neighbors.map(({ edge, other }) => `<div class="edge-item" data-node="${escapeHtml(other.id)}"><span>${escapeHtml(neighborLabel(other))}</span><span>${escapeHtml(edge.type)} · ${Number(edge.weight).toFixed(2)}</span></div>`).join("") || '<span class="soft small">无</span>'}
        </div>
      </div>`;
    $$(".edge-item", $("#graphDetail")).forEach((el) => el.addEventListener("click", () => selectGraphNode(el.dataset.node)));
  }

  // ------------------------------------------------------------------ modal
  function openModal(src, caption) {
    if (!src) {
      showToast("该证据没有页面图像");
      return;
    }
    state.lastFocus = document.activeElement;
    $("#modalImage").src = src;
    $("#modalCaption").textContent = caption || "";
    $("#modal").classList.remove("hidden");
    $("#modalClose").focus();
  }

  function closeModal() {
    $("#modal").classList.add("hidden");
    $("#modalImage").src = "";
    if (state.lastFocus && state.lastFocus.focus) state.lastFocus.focus();
  }

  async function openPatent(patentId) {
    try {
      const detail = await api(`/api/patent/${encodeURIComponent(patentId)}`);
      const chunks = detail.chunks || [];
      const withImage = chunks.find((c) => c.image_url);
      if (withImage) {
        openModal(withImage.image_url, `${patentId} · 第${withImage.page}页 · ${withImage.section}`);
      } else {
        showToast(`${patentId} 暂无页面图像（示例结构化数据）`, true);
      }
    } catch (err) {
      showToast(`专利详情加载失败：${err.message}`);
    }
  }

  // ------------------------------------------------------------------ init
  function bindEvents() {
    $("#tabs").addEventListener("click", (event) => {
      const tab = event.target.closest(".tab");
      if (tab) setTab(tab.dataset.tab);
    });
    $("#searchForm").addEventListener("submit", (event) => runSearch(event, { scroll: true }));
    $("#examples").addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-q]");
      if (!btn) return;
      $("#queryInput").value = btn.dataset.q;
      runSearch(null, { scroll: true });
    });
    $("#caseSwitch").addEventListener("click", (event) => {
      const btn = event.target.closest(".case-btn");
      if (btn) loadCase(btn.dataset.patent);
    });
    $("#citationList").addEventListener("click", (event) => {
      const card = event.target.closest(".citation");
      if (card) openModal(card.dataset.image, card.dataset.caption);
    });
    $("#answerText").addEventListener("click", (event) => {
      const cite = event.target.closest(".cite-link");
      if (!cite) return;
      const card = $(`[data-cite-card="${cite.dataset.cite}"]`);
      if (card) {
        card.scrollIntoView({ behavior: "smooth", block: "center" });
        card.classList.add("citation-flash");
        setTimeout(() => card.classList.remove("citation-flash"), 1200);
      }
    });
    $("#evidenceGrid").addEventListener("click", (event) => {
      const card = event.target.closest(".evidence-card");
      if (!card) return;
      const image = $(".evidence-thumb", card);
      if (!image || image.classList.contains("placeholder")) return;
      const hitIndex = $$(".evidence-card").indexOf(card);
      const hit = (state.result && state.result.hits || [])[hitIndex];
      if (hit && hit.chunk) openModal(hit.chunk.image_url, `${hit.chunk.patent_id} · 第${hit.chunk.page}页 · ${hit.chunk.section}`);
    });
    $("#patentList").addEventListener("click", (event) => {
      const card = event.target.closest(".patent-card");
      if (card) openPatent(card.dataset.patent);
    });
    $("#pageGallery").addEventListener("click", (event) => {
      const card = event.target.closest(".page-card");
      if (card) openModal(card.dataset.image, card.dataset.caption);
    });
    $("#modal").addEventListener("click", (event) => {
      if (event.target.dataset.close || event.target.id === "modalClose") closeModal();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !$("#modal").classList.contains("hidden")) closeModal();
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") runSearch(event, { scroll: true });
    });
  }

  function init() {
    bindEvents();
    const hash = (location.hash || "#search").replace("#", "");
    setTab(["search", "multimodal", "eval", "graph"].includes(hash) ? hash : "search", false);
    loadStats().then(() => {
      if (window.location.hash === "#search" || !window.location.hash) runSearch(null, { scroll: false });
    });
  }

  init();
})();
