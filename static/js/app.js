/**
 * ResearchMind – frontend controller
 *
 * Flow:
 *  1. User submits query → POST /api/research → receive job_id
 *  2. Open SSE stream GET /api/stream/<job_id> → render each step live
 *  3. On "done" event → GET /api/result/<job_id> → render full report
 *  4. Export button → GET /api/export/<job_id>
 */

(function () {
  "use strict";

  // ── DOM refs ────────────────────────────────────────────────
  const queryInput  = document.getElementById("query-input");
  const modelSelect = document.getElementById("model-select");
  const runBtn      = document.getElementById("run-btn");
  const btnLabel    = runBtn.querySelector(".btn-label");
  const btnSpinner  = runBtn.querySelector(".btn-spinner");
  const errorBanner = document.getElementById("error-banner");

  const tracePanel  = document.getElementById("trace-panel");
  const traceList   = document.getElementById("trace-list");
  const subqPanel   = document.getElementById("subq-panel");
  const subqList    = document.getElementById("subq-list");
  const reportPanel = document.getElementById("report-panel");

  const reportTitle = document.getElementById("report-title");
  const modelBadge  = document.getElementById("model-badge");
  const execSummary = document.getElementById("exec-summary");
  const reportSecs  = document.getElementById("report-sections");
  const tkList      = document.getElementById("takeaways-list");
  const limText     = document.getElementById("limitations-text");
  const critiqueBlk = document.getElementById("critique-block");
  const critiqueText = document.getElementById("critique-text");
  const exportBtn   = document.getElementById("export-btn");

  let currentJobId = null;
  let eventSource  = null;

  // ── Utilities ───────────────────────────────────────────────

  function setLoading(on) {
    runBtn.disabled = on;
    btnLabel.hidden  = on;
    btnSpinner.hidden = !on;
  }

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.hidden = true;
    errorBanner.textContent = "";
  }

  function escHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  // ── Trace rendering ─────────────────────────────────────────

  function appendTraceStep(step) {
    tracePanel.hidden = false;
    const li = document.createElement("li");
    li.className = `trace-item trace-item--${step.status}`;
    li.innerHTML = `
      <span class="trace-agent">${escHtml(step.agent)}</span>
      <span class="trace-status status--${step.status}">${escHtml(step.status)}</span>
      <span class="trace-output">${escHtml(step.output)}</span>
    `;
    traceList.appendChild(li);
  }

  // ── Sub-query rendering ──────────────────────────────────────

  function renderSubQueries(qs) {
    if (!qs || qs.length === 0) return;
    subqPanel.hidden = false;
    subqList.innerHTML = "";
    qs.forEach((q, i) => {
      const li = document.createElement("li");
      li.className = "subq-item";
      li.innerHTML = `<span class="subq-num">Q${i + 1}</span><span>${escHtml(q)}</span>`;
      subqList.appendChild(li);
    });
  }

  // ── Report rendering ─────────────────────────────────────────

  function renderReport(result) {
    if (!result || !result.report) return;

    const r = result.report;
    reportPanel.hidden = false;

    reportTitle.textContent = r.title || "Research Report";
    modelBadge.textContent  = r.model_used || result.model || "";
    execSummary.textContent = r.executive_summary || "";

    // Sections
    reportSecs.innerHTML = "";
    (r.sections || []).forEach(sec => {
      const div = document.createElement("div");
      div.className = "report-section";
      div.innerHTML = `
        <h3 class="section-heading">${escHtml(sec.heading)}</h3>
        <p class="section-content">${escHtml(sec.content)}</p>
      `;
      reportSecs.appendChild(div);
    });

    // Takeaways
    tkList.innerHTML = "";
    (r.key_takeaways || []).forEach(t => {
      const li = document.createElement("li");
      li.textContent = t;
      tkList.appendChild(li);
    });

    // Limitations
    limText.textContent = r.limitations
      ? `Limitations: ${r.limitations}`
      : "";

    // Critique
    if (result.critique) {
      critiqueBlk.hidden  = false;
      critiqueText.textContent = result.critique;
    }
  }

  // ── SSE streaming ────────────────────────────────────────────

  function openStream(jobId) {
    if (eventSource) eventSource.close();

    eventSource = new EventSource(`/api/stream/${jobId}`);

    eventSource.onmessage = function (evt) {
      let payload;
      try { payload = JSON.parse(evt.data); }
      catch { return; }

      const { event, data } = payload;

      if (event === "step" && data) {
        appendTraceStep(data);
      }

      if (event === "error") {
        showError(data.message || "An error occurred.");
        setLoading(false);
        eventSource.close();
      }

      if (event === "done") {
        eventSource.close();
        fetchResult(jobId);
      }
    };

    eventSource.onerror = function () {
      // If SSE drops, fall back to polling result
      if (eventSource.readyState === EventSource.CLOSED) {
        setTimeout(() => fetchResult(jobId), 1500);
      }
    };
  }

  // ── Result fetch ─────────────────────────────────────────────

  function fetchResult(jobId) {
    fetch(`/api/result/${jobId}`)
      .then(r => r.json())
      .then(data => {
        if (data.status === "running") {
          // Still running – retry after short delay
          setTimeout(() => fetchResult(jobId), 1500);
          return;
        }
        setLoading(false);
        if (data.status === "error") {
          showError(data.error || "Pipeline failed.");
          return;
        }
        renderSubQueries(data.sub_queries);
        renderReport(data);
        exportBtn.onclick = () => {
          window.location.href = `/api/export/${jobId}`;
        };
      })
      .catch(err => {
        showError("Could not fetch result: " + err.message);
        setLoading(false);
      });
  }

  // ── Submit ───────────────────────────────────────────────────

  function resetUI() {
    clearError();
    tracePanel.hidden  = true;
    subqPanel.hidden   = true;
    reportPanel.hidden = true;
    traceList.innerHTML  = "";
    subqList.innerHTML   = "";
    reportSecs.innerHTML = "";
    tkList.innerHTML     = "";
    critiqueBlk.hidden   = true;
    currentJobId = null;
  }

  async function handleSubmit() {
    const query = queryInput.value.trim();
    if (!query) {
      showError("Please enter a research question.");
      return;
    }

    resetUI();
    setLoading(true);

    try {
      const res = await fetch("/api/research", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, model: modelSelect.value }),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${res.status}`);
      }

      const { job_id } = await res.json();
      currentJobId = job_id;
      openStream(job_id);

    } catch (err) {
      showError(err.message);
      setLoading(false);
    }
  }

  runBtn.addEventListener("click", handleSubmit);
  queryInput.addEventListener("keydown", e => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) handleSubmit();
  });

})();
