"use strict";

const $ = (id) => document.getElementById(id);
const svgNS = "http://www.w3.org/2000/svg";
const statuses = ["all", "unreviewed", "keep", "exclude", "later"];
const statusLabel = (status) => t(`status_${status}`);
const decisionLabel = (decision) => t(`decision_${decision}`);
const pageSize = 48;
const locale = () => state.language === "en" ? "en-US" : "ru-RU";
const format = (value) => new Intl.NumberFormat(locale()).format(value);
const percent = (value) => `${new Intl.NumberFormat(locale(), { minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(value * 100)}%`;
const copyReview = (review) => ({ ...review, tags: [...review.tags] });
const state = {
  items: [], byId: new Map(), filtered: [], status: "all", page: 0, token: "", goal: 1000,
  snapshot: [], index: -1, detail: null, detailRequest: 0, loadingDetail: false,
  showBoxes: true, zoom: false, busy: false, imageReady: false, history: [], saveQueue: Promise.resolve(),
  draftTimer: null, toastTimer: null, error: false, thumbnails: true,
  language: "ru", loaded: false, saveStatus: "loading", noteStatus: "", toastMessage: null, detailFailed: false, loadError: null,
};

function t(key, values = {}) {
  const template = messages[key] && messages[key][state.language];
  if (template === undefined) throw new Error(`Missing interface translation: ${key}`);
  return template.replace(/\{(\w+)\}/g, (match, name) => values[name] === undefined ? match : String(values[name]));
}

function localizedError(key, values = {}) {
  const error = new Error(t(key, values));
  error.translationKey = key;
  error.translationValues = values;
  return error;
}

function setSaveStatus(key, error = false) {
  state.saveStatus = key;
  state.error = error;
  $("save-status").textContent = t(key);
  $("save-status").classList.toggle("error", error);
}

function setNoteStatus(key) {
  state.noteStatus = key;
  $("note-status").textContent = key ? t(key) : "";
}

function renderViewerLabels() {
  const item = currentItem();
  if (!item || !$("viewer").open) return;
  $("viewer-counter").textContent = t("viewer_count", { index: format(state.index + 1), total: format(state.snapshot.length) });
  $("viewer-image").alt = item.caption || t("photo_alt", { id: item.sample_id });
  $("detail-caption").textContent = item.caption || t("missing_caption");
  $("detail-faces").textContent = format(item.face_count);
  $("detail-area").textContent = percent(item.max_face_area_ratio);
  refreshReviewBadge();
  setNoteStatus(state.noteStatus);
  if (state.detail) {
    const confidences = state.detail.faces.map((face) => face.confidence).filter(Number.isFinite);
    $("detail-confidence").textContent = confidences.length ? `${Math.round(Math.min(...confidences) * 100)}–${Math.round(Math.max(...confidences) * 100)}%` : t("no_data");
  } else {
    $("raw-metadata").textContent = t(state.detailFailed ? "metadata_failed" : "loading");
  }
}

function setLanguage(language) {
  state.language = language === "en" ? "en" : "ru";
  savePref("language", state.language);
  document.documentElement.lang = state.language;
  document.title = t("title");
  $("language").value = state.language;
  $("viewer-language").value = state.language;
  document.querySelectorAll("[data-i18n]").forEach((node) => { node.textContent = t(node.dataset.i18n); });
  ["placeholder", "title", "aria-label"].forEach((attr) => {
    document.querySelectorAll(`[data-i18n-${attr}]`).forEach((node) => { node.setAttribute(attr, t(node.getAttribute(`data-i18n-${attr}`))); });
  });
  setSaveStatus(state.saveStatus, state.error);
  if (state.loaded) renderCollection();
  if (state.loadError) renderLoadError();
  renderViewerLabels();
  updateQuickTags();
  if (state.toastMessage && !$("toast").hidden) $("toast").textContent = typeof state.toastMessage === "string" ? state.toastMessage : t(state.toastMessage.key, state.toastMessage.values);
}

function renderLoadError() {
  $("collection-subtitle").textContent = t("unavailable_collection");
  $("error-banner").hidden = false;
  const error = state.loadError;
  $("error-banner").textContent = error.translationKey ? t(error.translationKey, error.translationValues) : error.message || t("connection_failed");
  const retry = element("button", "button", t("retry"));
  retry.addEventListener("click", () => location.reload());
  $("error-banner").append(retry);
}

function pref(key, fallback) {
  try { const value = localStorage.getItem(`laion-review:${key}`); return value === null ? fallback : JSON.parse(value); }
  catch (_) { return fallback; }
}

function savePref(key, value) {
  try { localStorage.setItem(`laion-review:${key}`, JSON.stringify(value)); } catch (_) { /* Selection lives on the server. */ }
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function currentItem() { return state.byId.get(state.snapshot[state.index]); }
function photoUrl(id, thumbnail = false) { return `/media/${encodeURIComponent(id)}${thumbnail && state.thumbnails ? "?size=thumb" : ""}`; }
function editable(target) { return target && (target.closest("input, textarea, select") || target.isContentEditable); }

async function api(url, options = {}) {
  let response;
  try { response = await fetch(url, { cache: "no-store", ...options }); }
  catch (_) { throw localizedError("connection_failed"); }
  let body;
  try { body = await response.json(); } catch (_) { throw localizedError("unexpected_response"); }
  if (!response.ok) {
    const error = messages[body.error_code] ? localizedError(body.error_code) : new Error(body.error || t("server_error", { status: response.status }));
    error.body = body;
    error.status = response.status;
    throw error;
  }
  return body;
}

function toast(message, error = false) {
  // A modal dialog is in the browser's top layer, so move the toast into it while reviewing.
  const node = $("toast");
  if ($("viewer").open) $("viewer").append(node); else document.body.append(node);
  state.toastMessage = message;
  node.textContent = typeof message === "string" ? message : t(message.key, message.values);
  node.classList.toggle("error", error);
  node.hidden = false;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => { node.hidden = true; }, error ? 7000 : 3000);
}

function report(error) {
  state.error = true;
  setSaveStatus("not_saved", true);
  toast(error.translationKey ? { key: error.translationKey, values: error.translationValues } : error.message || { key: "connection_failed" }, true);
}

function updateCounts() {
  const counts = { all: state.items.length, unreviewed: 0, keep: 0, exclude: 0, later: 0 };
  state.items.forEach((item) => { counts[item.review.decision] += 1; });
  Object.entries(counts).forEach(([key, value]) => { $(`count-${key}`).textContent = format(value); });
  $("goal-text").textContent = `${format(counts.keep)} / ${format(state.goal)}`;
  $("goal-label").textContent = t(counts.keep >= state.goal ? "goal_reached" : "goal_label");
  $("goal-progress").max = state.goal;
  $("goal-progress").value = Math.min(counts.keep, state.goal);
  $("start-review").disabled = state.filtered.length === 0;
  $("start-review").textContent = `${t(counts.unreviewed < counts.all ? "continue_review" : "start_review")} →`;
  $("undo-button").disabled = state.history.length === 0 || state.busy;
}

function filterItems() {
  const query = $("search").value.trim().toLocaleLowerCase();
  const face = $("face-filter").value;
  const area = Number($("area-filter").value);
  const resolution = Number($("resolution-filter").value);
  let result = state.items.filter((item) => {
    if (state.status !== "all" && item.review.decision !== state.status) return false;
    if (face === "3+" && item.face_count < 3) return false;
    if (face !== "all" && face !== "3+" && item.face_count !== Number(face)) return false;
    if (item.max_face_area_ratio < area || Math.min(item.width, item.height) < resolution) return false;
    if (query && !`${item.caption} ${item.sample_id} ${item.review.note} ${item.review.tags.join(" ")}`.toLocaleLowerCase().includes(query)) return false;
    return true;
  });
  const sort = $("sort").value;
  result.sort((a, b) => {
    if (sort === "face") return b.max_face_area_ratio - a.max_face_area_ratio || a.order - b.order;
    if (sort === "resolution") return b.width * b.height - a.width * a.height || a.order - b.order;
    if (sort === "recent") return (b.review.updated_at || "").localeCompare(a.review.updated_at || "") || a.order - b.order;
    return a.order - b.order;
  });
  state.filtered = result;
  state.page = Math.max(0, Math.min(state.page, Math.ceil(result.length / pageSize) - 1));
}

function drawBoxes(svg, boxes, width, height, confidence = false) {
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${Math.max(width, 1)} ${Math.max(height, 1)}`);
  boxes.forEach((face, index) => {
    const coords = Array.isArray(face) ? face : face.bbox_xyxy;
    if (!coords || coords.length !== 4 || !coords.every(Number.isFinite)) return;
    const [x1, y1, x2, y2] = coords;
    const rect = document.createElementNS(svgNS, "rect");
    Object.entries({ x: x1, y: y1, width: Math.max(0, x2 - x1), height: Math.max(0, y2 - y1) }).forEach(([key, value]) => rect.setAttribute(key, value));
    svg.append(rect);
    if (confidence) {
      const label = document.createElementNS(svgNS, "text");
      label.setAttribute("x", x1 + 3);
      const fontSize = Math.max(width / 80, 12);
      label.setAttribute("y", Math.max(fontSize, y1 - fontSize / 3));
      label.setAttribute("font-size", fontSize);
      label.textContent = `${index + 1}${Number.isFinite(face.confidence) ? ` · ${Math.round(face.confidence * 100)}%` : ""}`;
      svg.append(label);
    }
  });
}

function buildCard(item) {
  const card = element("article", `photo-card ${item.review.decision}`);
  card.dataset.id = item.sample_id;
  const open = element("button", "photo-open");
  open.type = "button";
  open.setAttribute("aria-label", t("photo_label", { id: item.sample_id, caption: item.caption.slice(0, 120) }));
  const stage = element("div", "thumbnail-stage");
  const frame = element("div", "thumbnail-frame");
  const image = element("img");
  image.loading = "lazy";
  image.decoding = "async";
  image.alt = "";
  image.src = photoUrl(item.sample_id, true);
  image.addEventListener("error", () => {
    frame.replaceChildren(element("span", "broken-thumbnail", t("unavailable_photo")));
  }, { once: true });
  const overlay = document.createElementNS(svgNS, "svg");
  overlay.classList.add("face-overlay");
  overlay.setAttribute("aria-hidden", "true");
  overlay.style.display = $("grid-boxes").checked ? "" : "none";
  drawBoxes(overlay, item.boxes || [], item.width, item.height);
  frame.append(image, overlay);
  stage.append(frame, element("span", "thumbnail-number", `#${format(item.order + 1)}`));
  if (item.review.decision !== "unreviewed") stage.append(element("span", `thumbnail-badge decision-badge ${item.review.decision}`, decisionLabel(item.review.decision)));
  const info = element("div", "card-info");
  info.append(element("p", "card-caption", item.caption || t("no_caption")));
  const metadata = element("div", "card-metadata");
  metadata.append(element("span", "", `${item.width} × ${item.height}`), element("span", "", t("card_faces", { count: format(item.face_count) })), element("span", "", percent(item.max_face_area_ratio)));
  info.append(metadata);
  if (item.review.tags.length) info.append(element("p", "card-tags", item.review.tags.map((tag) => `#${tag}`).join(" ")));
  open.append(stage, info);
  open.addEventListener("click", () => openViewer(state.filtered.map((row) => row.sample_id), item.sample_id));
  const actions = element("div", "card-actions");
  [["keep", decisionLabel("keep"), "keep-action"], ["exclude", t("card_reject"), "exclude-action"], ["later", "…", "later-action"]].forEach(([decision, text, cls]) => {
    const button = element("button", `${cls}${item.review.decision === decision ? " selected" : ""}`, text);
    button.type = "button";
    button.title = decision === "later" ? t("defer_title") : decisionLabel(decision);
    button.setAttribute("aria-pressed", String(item.review.decision === decision));
    button.addEventListener("click", () => {
      button.disabled = true;
      saveReview(item, { decision: item.review.decision === decision ? "unreviewed" : decision })
        .then(() => { renderCollection(); toast({ key: "saved" }); })
        .catch(report).finally(() => { button.disabled = false; });
    });
    actions.append(button);
  });
  card.append(open, actions);
  return card;
}

function renderCollection() {
  filterItems();
  updateCounts();
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.classList.toggle("active", button.dataset.status === state.status);
    button.setAttribute("aria-current", button.dataset.status === state.status ? "true" : "false");
  });
  $("collection-title").textContent = statusLabel(state.status);
  $("collection-subtitle").textContent = t("collection_count", { filtered: format(state.filtered.length), total: format(state.items.length) });
  const start = state.page * pageSize;
  $("grid").replaceChildren(...state.filtered.slice(start, start + pageSize).map(buildCard));
  $("empty-state").hidden = state.filtered.length > 0;
  $("pagination").hidden = state.filtered.length === 0;
  $("page-info").textContent = t("page_range", { start: format(start + 1), end: format(Math.min(start + pageSize, state.filtered.length)), total: format(state.filtered.length) });
  $("page-number").textContent = `${state.page + 1} / ${Math.max(1, Math.ceil(state.filtered.length / pageSize))}`;
  $("prev-page").disabled = state.page === 0;
  $("next-page").disabled = start + pageSize >= state.filtered.length;
}

function setStatus(status) {
  state.status = status;
  state.page = 0;
  savePref("status", status);
  renderCollection();
}

function resetFilters() {
  $("search").value = "";
  $("face-filter").value = "all";
  $("area-filter").value = "0";
  $("resolution-filter").value = "0";
  $("sort").value = "original";
  setStatus("all");
}

function saveReview(item, changes, recordHistory = true) {
  const task = state.saveQueue.then(async () => {
    const before = copyReview(item.review);
    setSaveStatus("saving");
    try {
      const body = await api("/api/review", { method: "POST", headers: { "Content-Type": "application/json", "X-Gallery-Token": state.token },
        body: JSON.stringify({ sample_id: item.sample_id, expected_revision: item.review.revision, ...changes }) });
      item.review = body.review;
      if (recordHistory) state.history.push({ id: item.sample_id, before, after: copyReview(item.review) });
      if (state.history.length > 200) state.history.shift();
      state.error = false;
      setSaveStatus("all_saved");
      updateCounts();
      if (currentItem() && currentItem().sample_id === item.sample_id) refreshReviewBadge();
      return body.review;
    } catch (error) {
      if (error.status === 409 && error.body.review) {
        item.review = error.body.review;
        updateCounts();
        if (currentItem() && currentItem().sample_id === item.sample_id) refreshReviewBadge();
      }
      throw error;
    }
  });
  state.saveQueue = task.catch(() => {});
  return task;
}

function setBusy(busy) {
  state.busy = busy;
  ["keep-button", "reject-button", "later-button", "clear-button"].forEach((id) => { $(id).disabled = busy || state.loadingDetail || !state.imageReady; });
  $("save-note").disabled = busy || state.loadingDetail;
  $("close-viewer").disabled = busy;
  $("undo-button").disabled = busy || state.history.length === 0 || state.loadingDetail;
  $("previous-photo").disabled = busy || state.index <= 0;
  $("next-photo").disabled = busy || state.index >= state.snapshot.length - 1;
}

function refreshReviewBadge() {
  const item = currentItem();
  if (!item) return;
  $("detail-status").className = `decision-badge ${item.review.decision}`;
  $("detail-status").textContent = decisionLabel(item.review.decision);
  ["keep-button", "reject-button", "later-button", "clear-button"].forEach((id, i) => {
    $(id).setAttribute("aria-pressed", String(item.review.decision === ["keep", "exclude", "later", "unreviewed"][i]));
  });
}

function fitImage() {
  const item = currentItem();
  if (!item || !$("viewer").open) return;
  const container = $("image-scroll");
  const image = $("viewer-image");
  const width = image.naturalWidth || item.width || 1;
  const height = image.naturalHeight || item.height || 1;
  const scale = state.zoom ? 1 : Math.min(container.clientWidth / width, container.clientHeight / height, 1);
  $("image-frame").style.width = `${Math.max(1, width * scale)}px`;
  $("image-frame").style.height = `${Math.max(1, height * scale)}px`;
  image.style.width = `${Math.max(1, width * scale)}px`;
  image.style.height = `${Math.max(1, height * scale)}px`;
  container.classList.toggle("zoomed", state.zoom);
}

function updateQuickTags() {
  const tags = parseTags();
  document.querySelectorAll("#quick-tags button").forEach((button) => { button.classList.toggle("selected", tagAliases(button).some((tag) => tags.includes(tag))); });
}

function tagAliases(button) { return Object.values(messages[button.dataset.tagKey]); }

function parseTags() { return [...new Set($("tags").value.split(",").map((tag) => tag.trim()).filter(Boolean))]; }

function loadDraft(item) {
  $("note").value = item.review.note;
  $("tags").value = item.review.tags.join(", ");
  setNoteStatus(item.review.updated_at ? "note_saved" : "");
  updateQuickTags();
}

function draftChanges(item) {
  const note = $("note").value;
  const tags = parseTags();
  return note !== item.review.note || JSON.stringify(tags) !== JSON.stringify(item.review.tags) ? { note, tags } : null;
}

async function saveDraft() {
  clearTimeout(state.draftTimer);
  const item = currentItem();
  if (!item || state.loadingDetail) return;
  const changes = draftChanges(item);
  if (!changes) return;
  setNoteStatus("saving");
  try {
    await saveReview(item, changes);
    if (currentItem() && currentItem().sample_id === item.sample_id) setNoteStatus("note_saved");
  } catch (error) {
    setNoteStatus("note_failed");
    throw error;
  }
}

function markDraft() {
  setNoteStatus("note_dirty");
  updateQuickTags();
  clearTimeout(state.draftTimer);
  state.draftTimer = setTimeout(() => { saveDraft().catch(report); }, 900);
}

async function showPhoto(index) {
  if (index < 0 || index >= state.snapshot.length) return;
  clearTimeout(state.draftTimer);
  state.index = index;
  state.detail = null;
  state.detailFailed = false;
  state.loadingDetail = true;
  state.imageReady = false;
  state.zoom = false;
  const item = currentItem();
  savePref("last-id", item.sample_id);
  $("viewer-counter").textContent = t("viewer_count", { index: format(index + 1), total: format(state.snapshot.length) });
  $("zoom-toggle").setAttribute("aria-pressed", "false");
  $("image-error").hidden = true;
  $("viewer-image").alt = item.caption || t("photo_alt", { id: item.sample_id });
  $("viewer-image").src = photoUrl(item.sample_id);
  $("face-overlay").style.display = state.showBoxes ? "" : "none";
  drawBoxes($("face-overlay"), item.boxes || [], item.width, item.height);
  $("image-dimensions").textContent = `${item.width} × ${item.height} px`;
  $("original-link").href = photoUrl(item.sample_id);
  $("detail-id").textContent = `ID ${item.sample_id}`;
  $("detail-caption").textContent = item.caption || t("missing_caption");
  $("detail-resolution").textContent = `${item.width} × ${item.height}`;
  $("detail-faces").textContent = format(item.face_count);
  $("detail-area").textContent = percent(item.max_face_area_ratio);
  $("detail-confidence").textContent = "…";
  $("raw-metadata").textContent = t("loading");
  $("source-link").hidden = true;
  $("note").disabled = true;
  $("tags").disabled = true;
  refreshReviewBadge();
  loadDraft(item);
  setBusy(state.busy);
  requestAnimationFrame(fitImage);
  const request = ++state.detailRequest;
  try {
    const detail = await api(`/api/items/${encodeURIComponent(item.sample_id)}`);
    if (request !== state.detailRequest || !$("viewer").open) return;
    state.detail = detail;
    // The detail request may finish after a queued save. Never roll back a newer revision.
    if (detail.review.revision >= item.review.revision) item.review = detail.review;
    state.loadingDetail = false;
    $("note").disabled = false;
    $("tags").disabled = false;
    loadDraft(item);
    refreshReviewBadge();
    drawBoxes($("face-overlay"), detail.faces || [], item.width, item.height, true);
    const confidences = detail.faces.map((face) => face.confidence).filter(Number.isFinite);
    $("detail-confidence").textContent = confidences.length ? `${Math.round(Math.min(...confidences) * 100)}–${Math.round(Math.max(...confidences) * 100)}%` : t("no_data");
    $("raw-metadata").textContent = JSON.stringify(detail.original, null, 2);
    const source = detail.original.url;
    if (source && /^https?:\/\//i.test(source)) { $("source-link").href = source; $("source-link").hidden = false; }
    setBusy(state.busy);
    updateCounts();
  } catch (error) {
    if (request !== state.detailRequest) return;
    state.detailFailed = true;
    $("raw-metadata").textContent = t("metadata_failed");
    toast(error.translationKey ? { key: error.translationKey, values: error.translationValues } : error.message, true);
  }
  // Warm up the next thumbnail; original files are loaded only when opened.
  const next = state.snapshot[index + 1];
  if (next) { const preload = new Image(); preload.src = photoUrl(next, true); }
}

function openViewer(snapshot, id) {
  if (!snapshot.length) return;
  state.snapshot = [...snapshot];
  state.busy = false;
  $("viewer").showModal();
  showPhoto(Math.max(0, state.snapshot.indexOf(id)));
}

async function navigate(delta) {
  if (state.busy) return;
  const next = state.index + delta;
  if (next < 0 || next >= state.snapshot.length) return;
  setBusy(true);
  try { await saveDraft(); await showPhoto(next); }
  catch (error) { report(error); }
  finally { setBusy(false); }
}

async function decide(decision) {
  if (state.busy || state.loadingDetail || !state.imageReady) return;
  const item = currentItem();
  const changes = { ...(draftChanges(item) || {}), decision };
  clearTimeout(state.draftTimer);
  setBusy(true);
  try {
    await saveReview(item, changes);
    setNoteStatus("note_saved");
    if ($("auto-next").checked && decision !== "unreviewed" && state.index < state.snapshot.length - 1) await showPhoto(state.index + 1);
    else toast({ key: state.index === state.snapshot.length - 1 && decision !== "unreviewed" ? "saved_last" : "saved" });
  } catch (error) { report(error); }
  finally { setBusy(false); }
}

async function undo() {
  if (state.busy || !state.history.length) return;
  setBusy(true);
  try {
    await saveDraft();
    const change = state.history[state.history.length - 1];
    const item = state.byId.get(change.id);
    if (["decision", "note", "tags"].some((key) => JSON.stringify(item.review[key]) !== JSON.stringify(change.after[key]))) {
      throw localizedError("undo_conflict");
    }
    await saveReview(item, { decision: change.before.decision, note: change.before.note, tags: change.before.tags }, false);
    state.history.pop();
    const index = state.snapshot.indexOf(change.id);
    if ($("viewer").open && index !== -1) await showPhoto(index);
    else renderCollection();
    toast({ key: "undone" });
  } catch (error) { report(error); }
  finally { setBusy(false); }
}

async function closeViewer() {
  if (state.busy) return;
  setBusy(true);
  try {
    await saveDraft();
    ++state.detailRequest;
    $("viewer").close();
    state.loadingDetail = false;
    document.body.append($("toast"));
    renderCollection();
  } catch (error) { report(error); }
  finally { setBusy(false); }
}

function toggleBoxes() {
  state.showBoxes = !state.showBoxes;
  savePref("viewer-boxes", state.showBoxes);
  $("face-overlay").style.display = state.showBoxes ? "" : "none";
  $("viewer-box-toggle").setAttribute("aria-pressed", String(state.showBoxes));
}

function toggleZoom() {
  state.zoom = !state.zoom;
  $("zoom-toggle").setAttribute("aria-pressed", String(state.zoom));
  fitImage();
}

function bindEvents() {
  ["language", "viewer-language"].forEach((id) => $(id).addEventListener("change", () => setLanguage($(id).value)));
  document.querySelectorAll(".nav-item").forEach((button) => button.addEventListener("click", () => setStatus(button.dataset.status)));
  ["face-filter", "area-filter", "resolution-filter", "sort"].forEach((id) => $(id).addEventListener("change", () => { state.page = 0; renderCollection(); }));
  let searchTimer;
  $("search").addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(() => { state.page = 0; renderCollection(); }, 150); });
  $("grid-boxes").addEventListener("change", () => {
    savePref("grid-boxes", $("grid-boxes").checked);
    $("grid").querySelectorAll(".face-overlay").forEach((svg) => { svg.style.display = $("grid-boxes").checked ? "" : "none"; });
  });
  ["reset-filters", "empty-reset"].forEach((id) => $(id).addEventListener("click", resetFilters));
  ["prev-page", "next-page"].forEach((id, index) => $(id).addEventListener("click", () => {
    state.page += index ? 1 : -1; renderCollection(); $("collection-title").scrollIntoView({ block: "start" });
  }));
  $("start-review").addEventListener("click", () => {
    let items = state.filtered;
    if (state.status === "all") {
      const fresh = items.filter((item) => item.review.decision === "unreviewed");
      if (fresh.length) items = fresh;
    }
    const previous = state.byId.get(pref("last-id", null));
    const resume = previous && items.find((item) => item.sample_id === previous.sample_id);
    const next = resume || (previous && items.find((item) => item.order > previous.order)) || items[0];
    openViewer(items.map((item) => item.sample_id), next && next.sample_id);
  });
  $("viewer-image").addEventListener("load", () => { state.imageReady = true; $("image-error").hidden = true; fitImage(); setBusy(state.busy); });
  $("viewer-image").addEventListener("error", () => { state.imageReady = false; $("image-error").hidden = false; setBusy(state.busy); });
  new ResizeObserver(fitImage).observe($("image-scroll"));
  $("viewer-box-toggle").addEventListener("click", toggleBoxes);
  $("zoom-toggle").addEventListener("click", toggleZoom);
  $("auto-next").addEventListener("change", () => savePref("auto-next", $("auto-next").checked));
  $("previous-photo").addEventListener("click", () => navigate(-1));
  $("next-photo").addEventListener("click", () => navigate(1));
  $("close-viewer").addEventListener("click", closeViewer);
  $("viewer").addEventListener("cancel", (event) => { event.preventDefault(); closeViewer(); });
  [["keep-button", "keep"], ["reject-button", "exclude"], ["later-button", "later"], ["clear-button", "unreviewed"]].forEach(([id, decision]) => $(id).addEventListener("click", () => decide(decision)));
  $("undo-button").addEventListener("click", undo);
  ["note", "tags"].forEach((id) => $(id).addEventListener("input", markDraft));
  $("save-note").addEventListener("click", () => saveDraft().then(() => toast({ key: "note_saved_toast" })).catch(report));
  document.querySelectorAll("#quick-tags button").forEach((button) => button.addEventListener("click", () => {
    if (state.loadingDetail || state.busy) return;
    const tags = parseTags();
    const aliases = tagAliases(button);
    $("tags").value = (aliases.some((tag) => tags.includes(tag)) ? tags.filter((value) => !aliases.includes(value)) : [...tags, t(button.dataset.tagKey)]).join(", ");
    markDraft();
  }));
  $("help-button").addEventListener("click", () => $("help-dialog").showModal());
  $("export-button").addEventListener("click", () => $("export-dialog").showModal());
  document.querySelectorAll("[data-close]").forEach((button) => button.addEventListener("click", () => $(button.dataset.close).close()));
  ["csv", "jsonl"].forEach((type) => $(`export-${type}`).addEventListener("click", async () => {
    const button = $(`export-${type}`);
    button.disabled = true;
    try {
      await state.saveQueue;
      const decision = $("export-decision").value;
      const response = await fetch(`/api/export?decision=${encodeURIComponent(decision)}&format=${type}`);
      if (!response.ok) throw localizedError("export_failed");
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = element("a");
      link.href = url;
      link.download = `laion-face-${decision}.${type}`;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
    } catch (error) { report(error); }
    finally { button.disabled = false; }
  }));
  document.addEventListener("keydown", (event) => {
    if (editable(event.target) || event.altKey) return;
    if ($("help-dialog").open || $("export-dialog").open) return;
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") { event.preventDefault(); undo(); return; }
    if (event.ctrlKey || event.metaKey) return;
    if (!$("viewer").open) {
      if (event.key === "/") { event.preventDefault(); $("search").focus(); }
      return;
    }
    const actions = { KeyA: () => decide("keep"), KeyR: () => decide("exclude"), KeyL: () => decide("later"), KeyU: () => decide("unreviewed"),
      KeyB: toggleBoxes, KeyZ: toggleZoom, ArrowRight: () => navigate(1), ArrowLeft: () => navigate(-1) };
    if (actions[event.code]) { event.preventDefault(); if (!event.repeat) actions[event.code](); }
  });
  window.addEventListener("beforeunload", (event) => {
    if (state.busy || ($("viewer").open && currentItem() && !state.loadingDetail && draftChanges(currentItem()))) {
      event.preventDefault(); event.returnValue = "";
    }
  });
}

async function init() {
  setLanguage(pref("language", "ru"));
  bindEvents();
  try {
    const catalog = await api("/api/catalog");
    state.items = catalog.items;
    state.byId = new Map(catalog.items.map((item) => [item.sample_id, item]));
    state.goal = catalog.goal;
    state.token = catalog.token;
    state.thumbnails = catalog.thumbnails;
    const status = pref("status", "all");
    state.status = statuses.includes(status) ? status : "all";
    state.showBoxes = pref("viewer-boxes", true);
    $("viewer-box-toggle").setAttribute("aria-pressed", String(state.showBoxes));
    $("grid-boxes").checked = pref("grid-boxes", true);
    $("auto-next").checked = pref("auto-next", true);
    state.loaded = true;
    setSaveStatus("all_saved");
    renderCollection();
  } catch (error) {
    $("grid").replaceChildren();
    state.loadError = error;
    renderLoadError();
    state.error = true;
    setSaveStatus("offline", true);
  }
}

init();
