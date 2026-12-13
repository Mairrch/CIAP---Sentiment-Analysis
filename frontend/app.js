document.addEventListener("DOMContentLoaded", () => {
  const chatScrollArea = document.getElementById("chatScrollArea");
  const chatMessages = document.getElementById("chatMessages");
  const welcomeState = document.getElementById("welcomeState");
  const chatForm = document.getElementById("chatForm");
  const reviewInput = document.getElementById("reviewInput");
  const sendBtn = document.getElementById("sendBtn");
  const newChatBtn = document.getElementById("newChatBtn");
  const mobileNewChatBtn = document.getElementById("mobileNewChatBtn");
  const sidebar = document.getElementById("sidebar");
  const sidebarOverlay = document.getElementById("sidebarOverlay");
  const menuToggleBtn = document.getElementById("menuToggleBtn");
  const sidebarCloseBtn = document.getElementById("sidebarCloseBtn");

  let isBusy = false;

  function openSidebar() {
    if (sidebar) sidebar.classList.add("open");
    if (sidebarOverlay) sidebarOverlay.classList.add("open");
  }

  function closeSidebar() {
    if (sidebar) sidebar.classList.remove("open");
    if (sidebarOverlay) sidebarOverlay.classList.remove("open");
  }

  if (menuToggleBtn) menuToggleBtn.addEventListener("click", openSidebar);
  if (sidebarCloseBtn) sidebarCloseBtn.addEventListener("click", closeSidebar);
  if (sidebarOverlay) sidebarOverlay.addEventListener("click", closeSidebar);

  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.view).classList.add("active");
      closeSidebar();
    });
  });

  reviewInput.addEventListener("input", () => {
    reviewInput.style.height = "auto";
    reviewInput.style.height = Math.min(reviewInput.scrollHeight, 140) + "px";
  });

  reviewInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      analyzeReview(reviewInput.value);
    }
  });

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    analyzeReview(reviewInput.value);
  });

  document.querySelectorAll(".quick-btn, .suggestion-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      const chatTab = document.querySelector('[data-view="chatView"]');
      if (chatTab) chatTab.click();
      closeSidebar();
      analyzeReview(btn.dataset.text || "");
    });
  });

  function resetChat() {
    const chatTab = document.querySelector('[data-view="chatView"]');
    if (chatTab) chatTab.click();
    chatMessages.innerHTML = "";
    chatMessages.appendChild(welcomeState);
    welcomeState.style.display = "block";
    reviewInput.value = "";
    reviewInput.style.height = "auto";
    closeSidebar();
  }

  if (newChatBtn) newChatBtn.addEventListener("click", resetChat);
  if (mobileNewChatBtn) mobileNewChatBtn.addEventListener("click", resetChat);

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str == null ? "" : String(str);
    return div.innerHTML;
  }

  function getStyleKey(label) {
    const lower = String(label).toLowerCase().trim();
    if (lower.includes("pos") || lower === "2") return "pos";
    if (lower.includes("neg") || lower === "0" || lower === "-1") return "neg";
    return "neu";
  }

  function formatSentimentName(label) {
    const key = getStyleKey(label);
    if (key === "pos") return "Positive";
    if (key === "neg") return "Negative";
    return "Neutral";
  }

  function scrollToBottom() {
    if (chatScrollArea) {
      chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
    }
  }

  function appendUserMessage(text) {
    if (welcomeState) welcomeState.style.display = "none";
    const row = document.createElement("div");
    row.className = "msg-row user";
    row.innerHTML = `<div class="user-bubble">${escapeHtml(text)}</div>`;
    chatMessages.appendChild(row);
    scrollToBottom();
  }

  function appendLoadingBubble() {
    const row = document.createElement("div");
    row.className = "msg-row bot";
    row.innerHTML = `
      <div class="avatar bot">AI</div>
      <div class="bot-bubble">
        <div class="typing"><span></span><span></span><span></span></div>
      </div>`;
    chatMessages.appendChild(row);
    scrollToBottom();
    return row;
  }

  function buildGaugeSvg(posVal, negVal) {
    const score = (posVal - negVal) / 100;
    const angle = Math.max(-105, Math.min(105, score * 105));

    return `
      <div class="gauge-box">
        <span class="gauge-title">Sentiment</span>
        <svg class="gauge-svg" viewBox="0 0 160 124" aria-label="Sentiment gauge">
          <path d="M 31.5 110 A 56 56 0 0 1 44 39.1" fill="none" stroke="#fb7185" stroke-width="18" stroke-linecap="butt" />
          <path d="M 44 39.1 A 56 56 0 0 1 116 39.1" fill="none" stroke="#fbbf24" stroke-width="18" stroke-linecap="butt" />
          <path d="M 116 39.1 A 56 56 0 0 1 128.5 110" fill="none" stroke="#2dd4bf" stroke-width="18" stroke-linecap="butt" />
          <g class="gauge-needle" style="transform: rotate(${angle.toFixed(1)}deg);">
            <polygon points="76.5,82 80,35 83.5,82" fill="#f5f3ff" />
            <circle cx="80" cy="82" r="6.5" fill="#f5f3ff" />
            <circle cx="80" cy="82" r="2.8" fill="#150d2b" />
          </g>
        </svg>
      </div>`;
  }

  function renderBotResult(row, data) {
    const rawSentiment = data.sentiment ?? data.sentimiento ?? "Neutral";
    const sentimentName = formatSentimentName(rawSentiment);
    const confidence = data.confidence ?? data.confianza ?? 0;
    const latency = data.latency_ms ?? data.tiempo_ms ?? 0;
    const probabilities = data.probabilities ?? data.probabilidades ?? {};
    const styleKey = getStyleKey(rawSentiment);

    const entries = Object.entries(probabilities);
    const getVal = (key) => {
      const found = entries.find(([k]) => getStyleKey(k) === key);
      return found ? Number(found[1]) : 0;
    };

    const posVal = getVal("pos");
    const neuVal = getVal("neu");
    const negVal = getVal("neg");

    const orderedBars = [
      { name: "Positive", key: "pos", val: posVal },
      { name: "Neutral", key: "neu", val: neuVal },
      { name: "Negative", key: "neg", val: negVal },
    ];

    const barsHtml = orderedBars
      .map(
        (b) => `
        <div class="prob-item">
          <span class="prob-name">${b.name}</span>
          <div class="prob-track">
            <div class="prob-fill fill-${b.key}" style="width: ${b.val}%"></div>
          </div>
          <span class="prob-val">${b.val.toFixed(1)}%</span>
        </div>`
      )
      .join("");

    row.innerHTML = `
      <div class="avatar bot">AI</div>
      <div class="bot-bubble">
        <div class="verdict-row">
          <span class="verdict-pill pill-${styleKey}">${sentimentName}</span>
          <div class="meta-stats">
            <span>Confidence: <strong>${confidence}%</strong></span>
            <span>Latency: <strong>${latency} ms</strong></span>
          </div>
        </div>
        <div class="stacked-bar" title="Sentiment Distribution">
          <div class="seg-pos" style="width: ${posVal}%"></div>
          <div class="seg-neu" style="width: ${neuVal}%"></div>
          <div class="seg-neg" style="width: ${negVal}%"></div>
        </div>
        <div class="result-visuals">
          ${buildGaugeSvg(posVal, negVal)}
          <div class="bars-column">
            <div class="prob-list">${barsHtml}</div>
          </div>
        </div>
      </div>`;

    scrollToBottom();
  }

  async function analyzeReview(rawText) {
    const text = rawText.trim();
    if (!text || isBusy) return;

    isBusy = true;
    reviewInput.value = "";
    reviewInput.style.height = "auto";
    sendBtn.disabled = true;

    appendUserMessage(text);
    const loadingRow = appendLoadingBubble();

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text }),
      });

      const data = await res.json();
      if (!res.ok) {
        const msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
        throw new Error(msg || "Prediction failed");
      }

      renderBotResult(loadingRow, data);
    } catch (err) {
      loadingRow.innerHTML = `
        <div class="avatar bot">AI</div>
        <div class="bot-bubble" style="color: #fb7185;">
          <strong>Error analyzing opinion:</strong> ${escapeHtml(err.message)}
        </div>`;
    } finally {
      isBusy = false;
      sendBtn.disabled = false;
    }
  }

  async function loadDashboard() {
    try {
      const res = await fetch("/api/dashboard");
      const data = await res.json();

      const metrics = data.baseline_metrics || data.bert_metrics || data.metricas_bert || {};
      const metricsGrid = document.getElementById("metricsGrid");
      const entries = Object.entries(metrics);

      const metricConfig = {
        modelo: { label: "Model", fmt: (v) => String(v) },
        n_test: { label: "Test Samples", fmt: (v) => Math.round(v).toLocaleString("en-US") },
        accuracy: { label: "Accuracy", fmt: (v) => `${(v * 100).toFixed(2)}%` },
        macro_f1: { label: "Macro F1-Score", fmt: (v) => `${(v * 100).toFixed(2)}%` },
        recall_negativo: { label: "Negative Recall", fmt: (v) => `${(v * 100).toFixed(2)}%` },
        infer_ms_per_comment: {
          label: "Inference Speed",
          fmt: (v) => `${Number(v) < 0.1 ? Number(v).toFixed(3) : Number(v).toFixed(2)} ms/review`,
        },
        device_infer: { label: "Compute Device", fmt: (v) => String(v) },
      };

      if (entries.length > 0) {
        metricsGrid.innerHTML = entries
          .map(([k, v]) => {
            const cfg = metricConfig[k.toLowerCase()];
            const title = cfg ? cfg.label : k.replace(/_/g, " ");
            const val = cfg ? cfg.fmt(v) : v;
            return `<div class="metric-card"><div class="m-title">${escapeHtml(title)}</div><div class="m-value">${escapeHtml(val)}</div></div>`;
          })
          .join("");
      }

      const topics = data.negative_topics || data.topicos_negativos || [];
      const topicsGrid = document.getElementById("topicsGrid");
      topicsGrid.innerHTML = topics
        .map(
          (t) => `
          <div class="topic-item">
            <span>Topic #${t.id}</span>
            <h4>${escapeHtml(t.title || t.titulo)}</h4>
            <p><strong>Keywords:</strong> ${escapeHtml(t.keywords || t.palabras_clave)}</p>
          </div>`
        )
        .join("");

      const errors = data.error_samples || data.errores_muestra || [];
      if (errors.length > 0) {
        const colLabels = {
          Comment: "Comment",
          y_true: "True Label",
          y_pred_baseline: "Baseline Pred",
          word_count: "Words",
        };
        const labelCols = new Set(["y_true", "y_pred_baseline"]);
        const cols = Object.keys(errors[0]).slice(0, 4);

        document.getElementById("errorsHead").innerHTML = `<tr>${cols
          .map((c) => `<th>${escapeHtml(colLabels[c] || c.replace(/_/g, " "))}</th>`)
          .join("")}</tr>`;

        document.getElementById("errorsBody").innerHTML = errors
          .map(
            (r) =>
              `<tr>${cols
                .map((c) => {
                  const val = labelCols.has(c)
                    ? `${formatSentimentName(r[c])} (${r[c]})`
                    : String(r[c]);
                  return `<td>${escapeHtml(val)}</td>`;
                })
                .join("")}</tr>`
          )
          .join("");
      }
    } catch (err) {
      console.error("Dashboard load error:", err);
    }
  }

  loadDashboard();
});
