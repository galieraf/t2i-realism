/* Persistent FIFO, idempotent events, optimistic revision check, same-origin cookie auth. */
(function (root) {
  "use strict";
  const KEY = "image-study-online-v1";
  let store = {attemptId: null, revision: 0, queue: []};
  let busy = null;
  let memoryWarning = false;
  let blocked = false;
  let status = "saving";
  const messages = {
    en: {saved:"Saved online", saving:"Saving…", offline:"Connection lost — saved on this device; retrying…", conflict:"Another tab changed this attempt. Keep this tab open and reload to reconcile.", storage:"Device storage unavailable. Keep this page open until saved online."},
    cs: {saved:"Uloženo online", saving:"Ukládání…", offline:"Spojení ztraceno — uloženo v zařízení; opakuji…", conflict:"Jiná karta změnila tento pokus. Nechte kartu otevřenou a obnovte stránku.", storage:"Úložiště zařízení není dostupné. Nechte stránku otevřenou do uložení online."}
  };
  function show(value) {
    status = value;
    const element = document.getElementById("save-status");
    if (element) {
      element.textContent = messages[document.documentElement.lang === "cs" ? "cs" : "en"][memoryWarning && value !== "saved" ? "storage" : value];
      element.dataset.status = value;
    }
  }
  function write() {
    try { localStorage.setItem(KEY, JSON.stringify(store)); memoryWarning = false; }
    catch (_) { memoryWarning = true; }
  }
  async function request(path, body) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 12000);
    try {
      const response = await fetch(path, {method:"POST", credentials:"same-origin", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body), signal:controller.signal});
      const result = await response.json();
      if (!response.ok) { const error = new Error(result.error || "Save failed"); error.status = response.status; throw error; }
      return result;
    } finally { clearTimeout(timer); }
  }
  async function drain() {
    if (blocked) return false;
    if (busy) return busy;
    busy = (async () => {
      while (store.queue.length) {
        show("saving");
        const event = store.queue[0];
        try {
          await request("/api/save", event);
          // Persist dequeue only after the durable server acknowledgement.
          store.queue.shift(); store.revision = event.revision; write();
        } catch (error) {
          if (error.status >= 400 && error.status < 500 && error.status !== 429) { blocked = true; show("conflict"); }
          else show("offline");
          return false;
        }
      }
      show("saved"); return true;
    })();
    try { return await busy; } finally { busy = null; }
  }
  function persist(state) {
    const snapshot = JSON.parse(JSON.stringify(state));
    const last = store.queue.at(-1);
    if (last && JSON.stringify(last.state) === JSON.stringify(snapshot)) return;
    const revision = (last?.revision ?? store.revision) + 1;
    store.queue.push({attemptId:state.id, eventId:crypto.randomUUID(), revision, state:snapshot});
    write(); show("saving"); void drain();
  }
  async function open(language) {
    try { const value = JSON.parse(localStorage.getItem(KEY)); if (value?.queue && Array.isArray(value.queue)) store = value; } catch (_) {}
    const result = await request("/api/bootstrap", {language});
    if (store.attemptId === result.state.id && store.queue.length) {
      // Retry first, including a possibly already-acknowledged event. Never silently drop an offline edit.
      const local = store.queue.at(-1).state;
      await drain();
      if (blocked) {
        // Preserve the conflicting offline queue for manual recovery; do not overwrite server data.
        throw new Error("Conflicting edits in another tab. Export localStorage '" + KEY + "' before clearing it and reloading.");
      }
      result.state = local;
    } else if (store.queue.length) {
      throw new Error("Unsent answers belong to an older attempt/browser session. Restore the browser cookie before retrying; local answers have been preserved.");
    } else { store = {attemptId:result.state.id, revision:result.revision, queue:[]}; write(); show("saved"); }
    return result;
  }
  async function newAttempt(language) {
    if (!(await drain())) throw new Error("Wait until your previous answers are saved online.");
    const result = await request("/api/attempts", {language});
    store = {attemptId:result.state.id, revision:result.revision, queue:[]}; write();show("saved");
    return result;
  }
  window.addEventListener("online", () => void drain());
  setInterval(() => { if (store.queue.length) void drain(); else show(status); }, 4000);
  root.StudyTransport = {open, persist, newAttempt, drain, refresh:() => show(status)};
})(globalThis);
