(() => {
  "use strict";

  // Navigation horizontale entre sections
  const navTriggers = document.querySelectorAll("[data-nav]");
  const navButtons = document.querySelectorAll(".nav-link");
  const sections = document.querySelectorAll(".page-section");

  function showSection(sectionId) {
    sections.forEach((sec) => {
      sec.classList.toggle("active", sec.id === `section-${sectionId}`);
    });
    navButtons.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.nav === sectionId);
    });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  navTriggers.forEach((el) => {
    el.addEventListener("click", (event) => {
      event.preventDefault();
      showSection(el.dataset.nav);
    });
  });

  // --- Détection de langue unitaire ---
  const textInput = document.getElementById("text-input");
  const charCounter = document.getElementById("char-counter");
  const btnAnalyze = document.getElementById("btn-analyze");
  const btnClear = document.getElementById("btn-clear");
  const detectError = document.getElementById("detect-error");

  const resultEmpty = document.getElementById("result-empty");
  const resultContent = document.getElementById("result-content");
  const resLanguage = document.getElementById("res-language");
  const resCode = document.getElementById("res-code");
  const resRawLabel = document.getElementById("res-raw-label");
  const resConfidence = document.getElementById("res-confidence");
  const resLatency = document.getElementById("res-latency");
  const resWarnings = document.getElementById("res-warnings");
  const top3Bars = document.getElementById("top3-bars");

  function updateCharCounter() {
    const count = textInput.value.length;
    charCounter.textContent = `${count} ${count > 1 ? "caractères" : "caractère"}`;
  }

  textInput.addEventListener("input", updateCharCounter);

  document.querySelectorAll(".example-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      textInput.value = pill.dataset.example || "";
      updateCharCounter();
      textInput.focus();
    });
  });

  btnClear.addEventListener("click", () => {
    textInput.value = "";
    updateCharCounter();
    detectError.classList.add("hidden");
    resultContent.classList.add("hidden");
    resultEmpty.classList.remove("hidden");
  });

  function formatPct(value) {
    return `${Number(value).toFixed(2).replace(".", ",")} %`;
  }

  function renderTop3(predictions) {
    const barClasses = ["bar-terracotta", "bar-dusty", "bar-rose"];
    top3Bars.innerHTML = "";
    predictions.forEach((item, index) => {
      const row = document.createElement("div");
      row.className = "bar-item";
      const pct = Math.max(0, Math.min(100, Number(item.confidence_pct)));
      row.innerHTML = `
        <div class="bar-item-meta">
          <span>
            <span class="bar-item-name">${escapeHtml(item.name_fr)}</span>
            <span class="bar-item-code">${escapeHtml(item.code)}</span>
          </span>
          <span class="bar-item-val">${formatPct(pct)}</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill ${barClasses[index] || "bar-rose"}" style="width: ${pct}%;"></div>
        </div>
      `;
      top3Bars.appendChild(row);
    });
  }

  async function runSingleAnalysis() {
    detectError.classList.add("hidden");
    const text = textInput.value;
    if (!text.trim()) {
      detectError.textContent = "Veuillez saisir un texte avant de lancer l'analyse.";
      detectError.classList.remove("hidden");
      return;
    }

    btnAnalyze.disabled = true;
    const labelSpan = btnAnalyze.querySelector("span");
    const originalLabel = labelSpan.textContent;
    labelSpan.textContent = "Analyse en cours...";

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Erreur lors de l'analyse.");
      }

      resLanguage.textContent = data.language_fr;
      resCode.textContent = data.code;
      resRawLabel.textContent =
        data.language !== data.language_fr ? `Label du corpus : ${data.language}` : "";
      resConfidence.textContent = formatPct(data.confidence_pct);
      resLatency.textContent = `${Number(data.latency_ms).toFixed(1).replace(".", ",")} ms`;

      const warnings = [];
      if (data.short_text_warning) {
        warnings.push("Texte très court (moins de 10 caractères) : la prédiction peut manquer de contexte.");
      }
      if (data.low_confidence_warning) {
        warnings.push("Confiance inférieure à 60 % : texte potentiellement ambigu ou hors des 17 langues.");
      }

      if (warnings.length > 0) {
        resWarnings.innerHTML = warnings
          .map((w) => `<div class="warning-item">${escapeHtml(w)}</div>`)
          .join("");
        resWarnings.classList.remove("hidden");
      } else {
        resWarnings.classList.add("hidden");
      }

      renderTop3(data.top_predictions || []);
      resultEmpty.classList.add("hidden");
      resultContent.classList.remove("hidden");
    } catch (err) {
      detectError.textContent = err.message;
      detectError.classList.remove("hidden");
    } finally {
      btnAnalyze.disabled = false;
      labelSpan.textContent = originalLabel;
    }
  }

  btnAnalyze.addEventListener("click", runSingleAnalysis);
  textInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      runSingleAnalysis();
    }
  });

  // --- Analyse de fichiers (CSV / TXT) ---
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const batchError = document.getElementById("batch-error");
  const previewPanel = document.getElementById("preview-panel");
  const previewFilename = document.getElementById("preview-filename");
  const previewCount = document.getElementById("preview-count");
  const columnSelectorWrap = document.getElementById("column-selector-wrap");
  const columnSelect = document.getElementById("column-select");
  const previewTable = document.getElementById("preview-table");
  const btnRunBatch = document.getElementById("btn-run-batch");

  const batchResults = document.getElementById("batch-results");
  const batchTotal = document.getElementById("batch-total");
  const batchTime = document.getElementById("batch-time");
  const batchAvg = document.getElementById("batch-avg");
  const batchDistribution = document.getElementById("batch-distribution");
  const batchTableBody = document.getElementById("batch-table-body");
  const batchTruncatedNote = document.getElementById("batch-truncated-note");
  const btnExportCsv = document.getElementById("btn-export-csv");

  let currentFile = null;
  let lastCsvContent = "";

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelection(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files.length > 0) {
      handleFileSelection(fileInput.files[0]);
    }
  });

  async function handleFileSelection(file) {
    batchError.classList.add("hidden");
    batchResults.classList.add("hidden");
    currentFile = file;

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("/api/preview-file", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Impossible de lire ce fichier.");
      }

      previewFilename.textContent = file.name;
      previewCount.textContent = `${data.total_rows} ligne(s) détectée(s) — aperçu des 5 premières`;

      if (data.file_type === "csv" && data.columns.length > 0) {
        columnSelect.innerHTML = data.columns
          .map(
            (c) =>
              `<option value="${escapeHtml(c)}" ${c === data.default_column ? "selected" : ""}>${escapeHtml(c)}</option>`
          )
          .join("");
        columnSelectorWrap.classList.remove("hidden");
      } else {
        columnSelect.innerHTML = `<option value="texte" selected>texte</option>`;
        columnSelectorWrap.classList.add("hidden");
      }

      const headerHtml = `<thead><tr>${data.columns
        .map((c) => `<th>${escapeHtml(c)}</th>`)
        .join("")}</tr></thead>`;
      const bodyHtml = `<tbody>${data.preview_rows
        .map(
          (row) =>
            `<tr>${data.columns
              .map((c) => `<td>${escapeHtml(String(row[c] ?? "").slice(0, 120))}</td>`)
              .join("")}</tr>`
        )
        .join("")}</tbody>`;
      previewTable.innerHTML = headerHtml + bodyHtml;
      previewPanel.classList.remove("hidden");
    } catch (err) {
      previewPanel.classList.add("hidden");
      batchError.textContent = err.message;
      batchError.classList.remove("hidden");
    }
  }

  btnRunBatch.addEventListener("click", async () => {
    if (!currentFile) return;
    batchError.classList.add("hidden");
    btnRunBatch.disabled = true;
    const prevText = btnRunBatch.textContent;
    btnRunBatch.textContent = "Analyse en cours...";

    const formData = new FormData();
    formData.append("file", currentFile);
    formData.append("column", columnSelect.value || "texte");

    try {
      const response = await fetch("/api/predict-file", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Erreur lors de l'analyse du fichier.");
      }

      lastCsvContent = data.csv_content || "";
      batchTotal.textContent = data.total_texts.toLocaleString("fr-FR");
      batchTime.textContent = `${Number(data.total_ms).toFixed(1).replace(".", ",")} ms`;
      batchAvg.textContent = `${Number(data.avg_ms).toFixed(2).replace(".", ",")} ms/texte`;

      batchDistribution.innerHTML = "";
      (data.distribution || []).forEach((item, idx) => {
        const cls = idx === 0 ? "bar-terracotta" : idx === 1 ? "bar-dusty" : "bar-rose";
        const div = document.createElement("div");
        div.className = "bar-item";
        div.innerHTML = `
          <div class="bar-item-meta">
            <span>
              <span class="bar-item-name">${escapeHtml(item.name_fr)}</span>
              <span class="bar-item-code">${escapeHtml(item.code)}</span>
            </span>
            <span class="bar-item-val">${item.count} (${String(item.share_pct).replace(".", ",")} %)</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill ${cls}" style="width: ${item.share_pct}%;"></div>
          </div>
        `;
        batchDistribution.appendChild(div);
      });

      batchTableBody.innerHTML = (data.rows || [])
        .map(
          (r) => `
            <tr>
              <td>${r.index}</td>
              <td>${escapeHtml(r.text)}</td>
              <td>${escapeHtml(r.language_fr)}</td>
              <td><span class="code-badge">${escapeHtml(r.code)}</span></td>
              <td>${formatPct(r.confidence_pct)}</td>
            </tr>
          `
        )
        .join("");

      if (data.truncated) {
        batchTruncatedNote.textContent = "Aperçu limité aux 200 premières lignes. L'export CSV contient l'intégralité des résultats.";
        batchTruncatedNote.classList.remove("hidden");
      } else {
        batchTruncatedNote.classList.add("hidden");
      }

      batchResults.classList.remove("hidden");
    } catch (err) {
      batchError.textContent = err.message;
      batchError.classList.remove("hidden");
    } finally {
      btnRunBatch.disabled = false;
      btnRunBatch.textContent = prevText;
    }
  });

  btnExportCsv.addEventListener("click", () => {
    if (!lastCsvContent) return;
    const blob = new Blob(["\uFEFF" + lastCsvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "langdetect_predictions.csv";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  });

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }
})();
