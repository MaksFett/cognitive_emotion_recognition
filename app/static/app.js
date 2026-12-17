const EXAMPLE = [
  "I won the scholarship I had worked toward for two years.",
  "Then I learned that my closest friend had been rejected and stopped speaking to me.",
  "I felt awful, because I knew I had celebrated in front of them.",
  "The next morning I avoided their messages and stayed in my room.",
].join(" ");

const state = {
  result: null,
  selected: 0,
  checkpoints: [],
};

const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function hexAlpha(hex, alpha) {
  const n = Number.parseInt(hex.slice(1), 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function percent(value) {
  return `${Math.round(value * 1000) / 10}%`;
}

function score(value) {
  return value.toFixed(3);
}

function bindSlider(inputId, outputId) {
  const input = $(inputId);
  const output = $(outputId);
  const sync = () => {
    output.textContent = Number(input.value).toFixed(2);
  };
  input.addEventListener("input", sync);
  sync();
}

function setStatus(message, isError) {
  const node = $("status");
  node.hidden = !message;
  node.textContent = message || "";
  node.classList.toggle("error", Boolean(isError));
}

function filename(ext) {
  const stamp = new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-");
  return `razbor-${stamp}.${ext}`;
}

function download(name, content, type) {
  const blob = new Blob([content], { type });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  URL.revokeObjectURL(link.href);
}

function appraisalBars(items, ticks) {
  return items.map((item) => {
    const marks = ticks
      ? `<i class="tick" style="left:${state.result.low_threshold * 100}%"></i>
         <i class="tick" style="left:${state.result.high_threshold * 100}%"></i>`
      : "";
    return `<div class="bar-row">
      <span>${escapeHtml(item.ru)}</span>
      <span class="track">${marks}<i class="fill" style="width:${item.value * 100}%"></i></span>
      <span class="score">${score(item.value)}</span>
    </div>`;
  }).join("");
}

function probabilityBars(items) {
  return items.map((item) => `
    <div class="bar-row">
      <span>${escapeHtml(item.ru)}</span>
      <span class="track"><i class="fill" style="width:${item.value * 100}%; --c:${item.color}"></i></span>
      <span class="score">${percent(item.value)}</span>
    </div>
  `).join("");
}

function segmentCard(segment, title) {
  const notes = [];
  if (segment.uncertain) {
    notes.push("Уверенность ниже заданного порога.");
  }
  if (segment.truncated) {
    notes.push(
      `Модель видит первые ${segment.max_length} токенов из ${segment.n_tokens}.`,
    );
  }
  const probs = $("show-probs").checked
    ? `<h3>Вероятности эмоций</h3><div class="bars">${probabilityBars(segment.probabilities)}</div>`
    : "";
  const interpretation = segment.interpretation.length
    ? segment.interpretation.map((line) => `<li>${escapeHtml(line)}</li>`).join("")
    : "<li>Нет выраженных оценок за выбранными порогами.</li>";

  return `<article class="card">
    <h2>${escapeHtml(title)}</h2>
    ${notes.map((line) => `<p class="warn">${escapeHtml(line)}</p>`).join("")}
    <p class="emotion-name" style="color:${segment.color}">${escapeHtml(segment.emotion_ru)}</p>
    <p class="meta">${escapeHtml(segment.emotion)} · ${percent(segment.confidence)} · ${segment.n_tokens} токенов</p>
    ${probs}
    <h3>Когнитивные оценки</h3>
    <div class="bars">${appraisalBars(segment.appraisals, true)}</div>
    <h3>Интерпретация</h3>
    <ul class="prose">${interpretation}</ul>
  </article>`;
}

function renderText(result) {
  let html = "";
  let cursor = 0;
  result.segments.forEach((segment, index) => {
    html += escapeHtml(result.text.slice(cursor, segment.start));
    const alpha = 0.22 + segment.confidence * 0.38;
    const classes = [
      "sent",
      segment.uncertain ? "uncertain" : "",
      index === state.selected ? "selected" : "",
    ].filter(Boolean).join(" ");
    html += `<button type="button" class="${classes}" data-index="${index}"
      style="--bg:${hexAlpha(segment.color, alpha)}; --edge:${segment.color}">${escapeHtml(result.text.slice(segment.start, segment.end))}</button>`;
    cursor = segment.end;
  });
  html += escapeHtml(result.text.slice(cursor));
  return html;
}

function tooltipHtml(segment) {
  const flag = segment.uncertain ? " · неуверенно" : "";
  return `<strong>${escapeHtml(segment.emotion_ru)} · ${percent(segment.confidence)}</strong>
    <div class="sub">${escapeHtml(segment.emotion)}${flag}</div>
    <div class="bars">${appraisalBars(segment.appraisals, false)}</div>`;
}

function placeTip(event) {
  const tip = $("tip");
  const pad = 12;
  let x = event.clientX + 16;
  let y = event.clientY + 18;
  tip.hidden = false;
  if (x + tip.offsetWidth > window.innerWidth - pad) {
    x = event.clientX - tip.offsetWidth - 16;
  }
  if (y + tip.offsetHeight > window.innerHeight - pad) {
    y = event.clientY - tip.offsetHeight - 12;
  }
  tip.style.left = `${Math.max(pad, x)}px`;
  tip.style.top = `${Math.max(pad, y)}px`;
}

function render() {
  const result = state.result;
  if (!result) {
    $("output").innerHTML = "";
    return;
  }

  const legend = result.segments.some((segment) => segment.emotion)
    ? `<ul class="legend">${
      [...new Map(result.segments.map((segment) => [segment.emotion, segment])).values()]
        .map((segment) => `<li><i class="swatch" style="--c:${segment.color}"></i>${escapeHtml(segment.emotion_ru)}</li>`)
        .join("")
    }</ul>`
    : "";

  let summary = "";
  if (result.summary) {
    const summaryData = result.summary;
    const mix = summaryData.emotions
      .filter((item) => item.count > 0)
      .map((item) => `<span style="width:${item.share * 100}%; --c:${item.color}" title="${escapeHtml(item.ru)}: ${item.count}"></span>`)
      .join("");
    const counts = summaryData.emotions
      .filter((item) => item.count > 0)
      .map((item) => `<li><i class="swatch" style="--c:${item.color}"></i>${escapeHtml(item.ru)} · ${item.count}</li>`)
      .join("");
    summary = `<article class="card">
      <h2>Сводка по предложениям</h2>
      <p class="meta">${summaryData.n_sentences} предложений, ниже порога: ${summaryData.n_uncertain}. Чаще всего — ${escapeHtml(summaryData.dominant_emotion_ru)} (${summaryData.dominant_count}).</p>
      <div class="stack">${mix}</div>
      <ul class="mix">${counts}</ul>
      <h3>Средние когнитивные оценки</h3>
      <div class="bars">${appraisalBars(summaryData.mean_appraisals, true)}</div>
    </article>`;
  }

  const selected = result.segments[state.selected] || result.segments[0];
  const detailTitle = result.mode === "sentences"
    ? `Предложение ${selected.index + 1}`
    : "Весь текст";
  const documentCard = result.document
    ? segmentCard(result.document, "Оценка текста целиком")
    : "";
  const banner = result.appraisal_trained
    ? ""
    : `<p class="status">У этого чекпоинта голова когнитивных оценок не обучалась. Эмоции считать можно, оценки — нет.</p>`;

  $("output").innerHTML = `
    ${banner}
    <article class="card">
      <h2>${result.mode === "sentences" ? "Текст по эмоциям" : "Текст"}</h2>
      <p class="meta">${escapeHtml(result.checkpoint)} · ${result.device} · окно ${result.max_length} токенов. Наведите на предложение или нажмите его.</p>
      <p class="text-view">${renderText(result)}</p>
      ${legend}
    </article>
    ${summary}
    ${segmentCard(selected, detailTitle)}
    ${documentCard}
  `;
}

function readOptions() {
  const mode = document.querySelector("input[name='mode']:checked").value;
  return {
    text: $("text").value,
    mode,
    checkpoint: $("checkpoint").value,
    include_document: $("include-document").checked,
    uncertainty_threshold: Number($("uncertainty").value),
    high_threshold: Number($("high").value),
    low_threshold: Number($("low").value),
    top_k: Number($("top-k").value),
  };
}

async function analyze() {
  const options = readOptions();
  if (options.low_threshold >= options.high_threshold) {
    setStatus("Нижний порог оценки должен быть меньше верхнего.", true);
    return;
  }
  if (!options.checkpoint) {
    setStatus("Нет чекпоинта с файлом весов.", true);
    return;
  }

  $("analyze").disabled = true;
  $("analyze").textContent = "Считаю…";
  setStatus("Идёт разбор. При первом запуске модель ещё загружается — это может занять минуту.", false);

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(options),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Не удалось разобрать текст.");
    }
    state.result = payload;
    state.selected = 0;
    $("save-md").disabled = false;
    $("save-json").disabled = false;
    setStatus("");
    render();
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    $("analyze").disabled = false;
    $("analyze").textContent = "Разобрать";
  }
}

function updateCheckpointNote() {
  const name = $("checkpoint").value;
  const item = state.checkpoints.find((checkpoint) => checkpoint.name === name);
  const note = $("checkpoint-note");
  const ready = state.checkpoints.filter((checkpoint) => checkpoint.available);
  if (!ready.length) {
    note.textContent = "Папки прогонов есть, но ни в одной нет файла best_model.pt.";
    return;
  }
  if (!item) {
    note.textContent = "";
    return;
  }
  if (!item.available) {
    note.textContent = "Файл весов для этого прогона не найден.";
    return;
  }
  if (item.appraisal_loss_weight === 0) {
    note.textContent = "Голова когнитивных оценок у этого прогона не обучалась.";
    return;
  }
  note.textContent = `Вес оценок в обучении: ${item.appraisal_loss_weight}. Окно: ${item.max_length} токенов.`;
}

function syncMode() {
  const sentences = document.querySelector("input[name='mode']:checked").value === "sentences";
  $("whole-option").hidden = !sentences;
}

async function init() {
  bindSlider("uncertainty", "uncertainty-out");
  bindSlider("high", "high-out");
  bindSlider("low", "low-out");

  $("example").addEventListener("click", () => {
    $("text").value = EXAMPLE;
    $("text").focus();
  });
  $("analyze").addEventListener("click", analyze);
  $("text").addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      analyze();
    }
  });
  $("save-md").addEventListener("click", () => {
    if (!state.result) return;
    download(filename("md"), state.result.report_markdown, "text/markdown;charset=utf-8");
  });
  $("save-json").addEventListener("click", () => {
    if (!state.result) return;
    const copy = { ...state.result };
    delete copy.report_markdown;
    download(filename("json"), JSON.stringify(copy, null, 2), "application/json;charset=utf-8");
  });
  $("show-probs").addEventListener("change", render);
  document.querySelectorAll("input[name='mode']").forEach((node) => {
    node.addEventListener("change", syncMode);
  });
  $("checkpoint").addEventListener("change", updateCheckpointNote);

  $("output").addEventListener("click", (event) => {
    const button = event.target.closest(".sent");
    if (!button || !state.result) return;
    state.selected = Number(button.dataset.index);
    render();
  });
  $("output").addEventListener("mouseover", (event) => {
    const button = event.target.closest(".sent");
    if (!button || !state.result) return;
    const segment = state.result.segments[Number(button.dataset.index)];
    $("tip").innerHTML = tooltipHtml(segment);
    placeTip(event);
  });
  $("output").addEventListener("mousemove", (event) => {
    if ($("tip").hidden) return;
    if (!event.target.closest(".sent")) {
      $("tip").hidden = true;
      return;
    }
    placeTip(event);
  });
  $("output").addEventListener("mouseout", (event) => {
    if (!event.target.closest || !event.target.closest(".sent")) return;
    $("tip").hidden = true;
  });

  try {
    const response = await fetch("/api/meta");
    const meta = await response.json();
    state.checkpoints = meta.checkpoints;
    const select = $("checkpoint");
    select.innerHTML = "";
    meta.checkpoints.forEach((checkpoint) => {
      const option = document.createElement("option");
      option.value = checkpoint.name;
      option.textContent = checkpoint.available
        ? checkpoint.name
        : `${checkpoint.name} (нет весов)`;
      option.disabled = !checkpoint.available;
      select.appendChild(option);
    });
    const firstReady = meta.checkpoints.find((checkpoint) => checkpoint.available);
    if (firstReady) {
      select.value = firstReady.name;
    } else {
      const missing = document.createElement("option");
      missing.value = "";
      missing.textContent = "Нет файла весов";
      missing.selected = true;
      select.insertBefore(missing, select.firstChild);
      $("analyze").disabled = true;
      setStatus(
        "Весов модели нет. Обучите её или положите best_model.pt в checkpoints/<имя прогона>/.",
        true,
      );
    }
    updateCheckpointNote();
    syncMode();
  } catch (error) {
    setStatus("Не удалось получить настройки программы.", true);
  }
}

init();
