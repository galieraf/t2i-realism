(function () {
  "use strict";
  const C = globalThis.StudyCore;
  const STORAGE_KEY = "image-perception-study-prototype-v2";
  const main = document.getElementById("main");
  const imageDialog = document.getElementById("image-dialog");
  const overviewDialog = document.getElementById("overview-dialog");
  const arrow = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" class="button-icon" aria-hidden="true"><path d="M5 12h14m-5-5 5 5-5 5"/></svg>';
  const zoom = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5M10.5 7.5v6m-3-3h6"/></svg>';
  const check = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="m5 12 4 4L19 6"/></svg>';

  const copy = {
    ru: {
      overview: "Задания", eyebrow: "Исследование восприятия",
      headline: "Сравните изображения",
      description: "10 коротких заданий. В каждом выбирайте A или B.",
      introTitle: "Как отвечать",
      introQuality: "Качество: Выберите более естественное и качественное изображение.",
      introPrompt: "Описание: Выберите изображение, которое точнее соответствует тексту.",
      introSets: "Наборы: Сравните A и B с исходными изображениями под теми же номерами.",
      introChoices: "Выберите A или B, даже если разница небольшая. Любую картинку можно увеличить.",
      fact1: "10 заданий", fact1sub: "короткий опрос", fact2: "Без шкал", fact2sub: "сравниваем пары", fact3: "Без имени", fact3sub: "важно ваше мнение",
      consent: "Я согласен / согласна участвовать. Можно остановиться в любой момент.",
      start: "Начать опрос", resume: "Продолжить", restart: "Начать заново", local: "Локальный прототип",
      artNote: "Один сюжет · два изображения", artFoot: "Иногда всё решают детали.", image: "Изображение", example: "Пример сравнения",
      step1: "Посмотрите внимательно", step1body: "Сравните варианты по указанному критерию. Любую картинку можно увеличить.",
      step2: "Выберите один ответ", step2body: "Выберите A или B, даже если разница небольшая.",
      step3: "Двигайтесь в своём темпе", step3body: "К ответам можно вернуться. Специальные знания не нужны.",
      savedProgress: "Сохранён ваш прогресс", footerLeft: "Прототип исследования",
      footerRight: "Ответы остаются на этом устройстве.", completed: "выполнено",
      task: "Задание", of: "из", prompt: "Описание", enlarge: "Увеличить",
      choose: "Выберите один ответ", answerA: "A", answerB: "B",
      previous: "Назад", next: "Продолжить", finish: "Завершить", keyboard: "<kbd>1–2</kbd> — выбор · <kbd>Enter</kbd> — далее",
      quality: "Качество", correspondence: "Описание", resemblance: "Сходство", coverage: "Разнообразие", attention: "Инструкция",
      qualityTitle: "Какое изображение качественнее?",
      qualityInstruction: "Оцените естественность, детали и заметные дефекты.",
      correspondenceTitle: "Какое изображение точнее соответствует описанию?",
      correspondenceInstruction: "",
      resemblanceTitle: "Какой набор больше похож на исходные изображения?",
      resemblanceInstruction: "A и B сгенерированы по описаниям исходных изображений.",
      coverageTitle: "Какой набор лучше сохраняет разнообразие исходных изображений?",
      coverageInstruction: "Сравните различия между людьми и объектами, сценами и ракурсами.",
      attentionTitle: "В этом задании выберите B.",
      attentionInstruction: "",
      reference: "Исходные изображения", referenceSource: "LAION-Face", set: "Набор", images: "изображений",
      collectionHelp: "Одинаковые номера соответствуют одному источнику. Нажмите на картинку, чтобы увеличить.",
      thanks: "Спасибо за участие.", thanksBody: "",
      thanksLocal: "Ответы сохранены на этом устройстве. Их можно скачать.",
      feedbackLabel: "Ваш отзыв", feedbackOptional: "необязательно",
      feedbackHelp: "Поделитесь впечатлениями, замечаниями или предложениями.",
      feedbackPlaceholder: "Напишите здесь…",
      answersStat: "ответов", timeStat: "время прохождения", storageStat: "хранение ответов", storageValue: "Локально",
      json: "Скачать JSON", csv: "Скачать CSV", reviewAnswers: "Посмотреть свои ответы", newRound: "Пройти ещё раз",
      overviewTitle: "Обзор заданий", overviewBody: "Откройте любое задание, чтобы посмотреть прототип.",
      overviewFoot: "Ответы сохраняются в этом браузере.",
      close: "Закрыть", downloaded: "Файл с ответами сохранён", picked: "Ответ выбран", noAnswer: "Нет ответа",
      storageError: "Автосохранение в браузере недоступно. Вы сможете скачать ответы в конце.",
      loadError: "Не удалось загрузить примеры", loadErrorBody: "Запустите локальный сервер из README и обновите страницу.",
      imageError: "Не удалось загрузить часть изображений. Обновите страницу перед выбором ответа.",
      resetConfirm: "Начать новый проход? Текущие ответы в браузере будут заменены. Сначала скачайте их, если хотите сохранить.",
      minutes: "мин", seconds: "с", reviewMode: "Режим просмотра", draft: "Черновик", submitIncomplete: "Сначала ответьте на все задания. Откройте пропущенные через обзор.",
    },
    en: {
      overview: "Preview tasks", eyebrow: "An image perception study",
      headline: "Compare images",
      description: "10 short tasks. Choose A or B in each comparison.",
      introTitle: "How to answer",
      introQuality: "Quality: Choose the more natural, higher-quality image.",
      introPrompt: "Description: Choose the image that matches the text better.",
      introSets: "Sets: Compare A and B with the same-numbered originals.",
      introChoices: "Choose A or B, even if the difference is small. Click any image to enlarge it.",
      fact1: "10 tasks", fact1sub: "a short survey", fact2: "No scales", fact2sub: "pairwise choices", fact3: "No name", fact3sub: "just your perspective",
      consent: "I agree to take part. I can stop at any time.",
      start: "Start the survey", resume: "Continue", restart: "Start again", local: "Local prototype",
      artNote: "One scene · two images", artFoot: "Sometimes it is all in the details.", image: "Image", example: "Example comparison",
      step1: "Take a closer look", step1body: "Compare the options using the stated criterion. You can enlarge any image.",
      step2: "Choose one answer", step2body: "Choose A or B, even if the difference is small.",
      step3: "Go at your own pace", step3body: "You can revisit your answers. No specialist knowledge is needed.",
      savedProgress: "Your progress is saved", footerLeft: "Research prototype",
      footerRight: "Responses stay on this device.", completed: "completed",
      task: "Task", of: "of", prompt: "Description", enlarge: "Enlarge",
      choose: "Choose one answer", answerA: "A", answerB: "B",
      previous: "Back", next: "Continue", finish: "Finish", keyboard: "<kbd>1–2</kbd> to choose · <kbd>Enter</kbd> to continue",
      quality: "Quality", correspondence: "Description", resemblance: "Similarity", coverage: "Variety", attention: "Instruction",
      qualityTitle: "Which image has better quality?",
      qualityInstruction: "Judge naturalness, details and visible defects.",
      correspondenceTitle: "Which image matches the description better?",
      correspondenceInstruction: "",
      resemblanceTitle: "Which set is closer to the originals?",
      resemblanceInstruction: "A and B were generated from descriptions of the original images.",
      coverageTitle: "Which set preserves the variety of the originals better?",
      coverageInstruction: "Compare the differences in subjects, scenes and framing.",
      attentionTitle: "Select B for this question.",
      attentionInstruction: "",
      reference: "Original images", referenceSource: "LAION-Face", set: "Set", images: "images",
      collectionHelp: "Matching numbers refer to the same source. Click any image to enlarge it.",
      thanks: "Thank you for taking part.", thanksBody: "",
      thanksLocal: "Your answers are saved on this device. You can download them below.",
      feedbackLabel: "Feedback", feedbackOptional: "optional",
      feedbackHelp: "Share your impressions, comments, or suggestions.",
      feedbackPlaceholder: "Write here…",
      answersStat: "responses", timeStat: "time spent", storageStat: "response storage", storageValue: "Local",
      json: "Download JSON", csv: "Download CSV", reviewAnswers: "Review your answers", newRound: "Take the survey again",
      overviewTitle: "Task preview", overviewBody: "Open any task to review the prototype.",
      overviewFoot: "Responses are saved in this browser.",
      close: "Close", downloaded: "Response file downloaded", picked: "Answer selected", noAnswer: "No response",
      storageError: "Browser autosave is unavailable. You can download responses at the end.",
      loadError: "The examples could not be loaded", loadErrorBody: "Start the local server using the README instructions and refresh this page.",
      imageError: "Some images could not be loaded. Refresh the page before choosing an answer.",
      resetConfirm: "Start a new session? This replaces the responses saved in this browser. Download them first if you want to keep them.",
      minutes: "min", seconds: "s", reviewMode: "Review mode", draft: "Draft", submitIncomplete: "Please answer every task first. Use the overview to open missing tasks.",
    },
  };

  let study;
  let session;
  let language = "en";
  let activeTrialAt = null;
  let toastTimeout;
  let storageWarningShown = false;
  let gallery = [];
  let galleryIndex = 0;
  let zoomItems = [];
  let consentChecked = false;

  const t = key => copy[language][key] ?? key;
  function esc(value) { return String(value ?? "").replace(/[&<>"']/g, character => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[character])); }
  function uid() { return globalThis.crypto?.randomUUID ? crypto.randomUUID() : "p-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2); }
  function now() { return new Date().toISOString(); }
  function answeredCount() { return Object.keys(session.answers).length; }
  function currentTrial() { return C.presentedTrial(study, session, session.currentIndex); }

  function toast(message) {
    const element = document.getElementById("toast");
    element.textContent = message;
    element.classList.add("is-visible");
    clearTimeout(toastTimeout);
    toastTimeout = setTimeout(() => element.classList.remove("is-visible"), 3500);
  }

  function persist() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(session)); }
    catch (_) { if (!storageWarningShown) { storageWarningShown = true; toast(t("storageError")); } }
  }

  function flushTime() {
    if (activeTrialAt !== null && session?.view === "survey") {
      const id = study.trials[session.currentIndex].id;
      session.durations[id] = (session.durations[id] || 0) + Math.max(0, performance.now() - activeTrialAt);
    }
    activeTrialAt = null;
  }

  function beginTime() {
    if (activeTrialAt === null && session.view === "survey" && !document.hidden && !overviewDialog.open) activeTrialAt = performance.now();
  }

  function syncHeader() {
    document.documentElement.lang = language;
    document.getElementById("overview-button").textContent = t("overview");
    document.querySelectorAll("[data-language]").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.language === language)));
    document.getElementById("site-footer").innerHTML = `<span>${esc(t("footerLeft"))}</span><span>${esc(t("footerRight"))}</span>`;
    document.getElementById("close-image").setAttribute("aria-label", t("close"));
  }

  function render(focus = false) {
    syncHeader();
    zoomItems = [];
    if (session.view === "intro") renderIntro();
    else if (session.view === "complete") renderComplete();
    else renderSurvey();
    if (focus) {
      window.scrollTo({top: 0, behavior: "instant"});
      (document.getElementById("question-title") || main.querySelector("h1") || main).focus({preventScroll: true});
    }
    beginTime();
  }

  function renderIntro() {
    const saved = answeredCount() > 0;
    const hero = study.hero;
    const instructions = ["introQuality", "introPrompt", "introSets"].map(key => {
      const text = t(key);
      const separator = text.indexOf(":");
      return `<li><strong>${esc(text.slice(0, separator))}</strong><span>${esc(text.slice(separator + 1).trim())}</span></li>`;
    }).join("");
    main.innerHTML = `<div class="intro"><section class="hero">
      <div class="hero-copy">
        <h1 tabindex="-1">${t("headline")}</h1><p class="hero-description">${esc(t("description"))}</p>
        <section class="intro-instructions" aria-labelledby="instructions-title"><h2 id="instructions-title">${esc(t("introTitle"))}</h2><ul>${instructions}</ul><p>${esc(t("introChoices"))}</p></section>
        <label class="consent"><input type="checkbox" id="consent-checkbox" ${consentChecked ? "checked" : ""}><span>${esc(t("consent"))}</span></label>
        <div class="start-actions"><button class="button button-primary" id="start-button" type="button" ${consentChecked ? "" : "disabled"}>${esc(saved ? t("resume") : t("start"))}${arrow}</button></div>
        ${saved ? `<div class="resume-note"><span>${esc(t("savedProgress"))}: ${answeredCount()} / ${study.trials.length}</span><button class="text-button" data-action="reset" type="button">${esc(t("restart"))}</button></div>` : ""}
      </div>
      <aside class="intro-example" aria-label="${esc(t("example"))}"><span class="example-label">${esc(t("example"))}</span><div class="intro-example-pair">
        <figure><figcaption>A</figcaption><img src="${esc(hero.baseline.src)}" alt="${esc(t("example"))} A" width="512" height="512"></figure>
        <figure><figcaption>B</figcaption><img src="${esc(hero.modified.src)}" alt="${esc(t("example"))} B" width="512" height="512"></figure>
      </div></aside></section></div>`;
    document.getElementById("consent-checkbox").addEventListener("change", event => {
      consentChecked = event.target.checked;
      document.getElementById("start-button").disabled = !consentChecked;
    });
    document.getElementById("start-button").addEventListener("click", () => {
      if (!document.getElementById("consent-checkbox").checked) return;
      session.consentAt = session.consentAt || now();
      session.startedAt = session.startedAt || now();
      session.view = "survey";
      const missing = study.trials.findIndex(trial => !session.answers[trial.id]);
      if (saved && missing >= 0) session.currentIndex = missing;
      persist(); render(true);
    });
    bindResetButtons();
  }

  function imageButton(asset, label, group, number) {
    const index = zoomItems.length;
    zoomItems.push({asset, label, group});
    return `<button type="button" class="image-zoom" data-zoom="${index}" aria-label="${esc(t("enlarge") + ": " + label)}"><img src="${esc(asset.src)}" alt="${esc(label)}" width="${asset.width}" height="${asset.height}" draggable="false">${number ? `<span class="item-number" aria-hidden="true">${number}</span>` : ""}<span class="zoom-hint">${zoom}</span></button>`;
  }

  function pairMarkup(trial) {
    return `<div class="image-pair">${["A","B"].map(side => `<article class="image-card" data-side="${side}"><div class="image-topline"><span class="image-letter">${side}</span></div>${imageButton(trial[side][0], t("image") + " " + side, "pair")}</article>`).join("")}</div>`;
  }

  function collectionMarkup(trial) {
    return `<div class="collection-boards">${["reference","A","B"].map(side => {
      const isReference = side === "reference";
      const label = isReference ? t("reference") : side;
      return `<section class="collection-board ${isReference ? "is-reference" : ""}" ${isReference ? "" : `data-side="${side}"`}><div class="board-heading">${esc(label)}</div><div class="board-grid">${trial[side].map((image, index) => imageButton(image, label + " · " + (index + 1), side, index + 1)).join("")}</div></section>`;
    }).join("")}</div><p class="collection-help">${esc(t("collectionHelp"))}</p>`;
  }

  function choiceMarkup(trial) {
    const labels = [t("answerA"), t("answerB")];
    return `<fieldset class="choices"><legend class="sr-only">${esc(t("choose"))}</legend><div class="choice-grid">${C.CHOICES.map((choice, index) => `<label class="choice" data-choice="${choice}"><input class="visually-hidden" type="radio" name="answer" value="${choice}"><span class="radio-dot" aria-hidden="true"></span><span>${esc(labels[index])}</span></label>`).join("")}</div></fieldset>`;
  }

  function renderSurvey() {
    const trial = currentTrial();
    const isCollection = ["coverage", "resemblance"].includes(trial.criterion);
    const index = session.currentIndex;
    const progress = study.trials.map((item, i) => `<span class="progress-segment ${session.answers[item.id] ? "is-answered" : ""} ${i === index ? "is-current" : ""}"></span>`).join("");
    main.innerHTML = `<section class="survey ${isCollection ? "is-collection" : ""}">
      <div class="survey-top"><span class="criterion-tag">${esc(t(trial.criterion))}</span><span class="counter">${esc(t("task"))} <b>${index + 1}</b> ${esc(t("of"))} ${study.trials.length}</span></div>
      <div class="progress-track" role="progressbar" aria-label="${esc(t("completed"))}" aria-valuenow="${answeredCount()}" aria-valuemin="0" aria-valuemax="10">${progress}</div>
      <h1 class="question-title" id="question-title" tabindex="-1">${esc(t(trial.criterion + "Title"))}</h1>${t(trial.criterion + "Instruction") ? `<p class="question-instruction">${esc(t(trial.criterion + "Instruction"))}</p>` : ""}
      ${trial.criterion === "correspondence" ? `<div class="prompt-panel"><span class="prompt-label">${esc(t("prompt"))}</span><p lang="en">${esc(trial.prompt)}</p></div>` : ""}
      ${isCollection ? collectionMarkup(trial) : pairMarkup(trial)}
      <div id="image-error" class="image-error" role="status" ${session.imageErrors[trial.id] ? "" : "hidden"}>${esc(t("imageError"))}</div>
      ${choiceMarkup(trial)}
      <div class="survey-controls"><button class="text-button" type="button" id="back-button">← ${esc(t("previous"))}</button><div class="control-right"><button class="button button-primary" type="button" id="next-button" disabled>${esc(index === study.trials.length - 1 ? t("finish") : t("next"))}${arrow}</button></div></div>
    </section>`;
    main.querySelectorAll('input[name="answer"]').forEach(input => input.addEventListener("change", () => pickAnswer(input.value)));
    document.getElementById("back-button").addEventListener("click", goBack);
    document.getElementById("next-button").addEventListener("click", goNext);
    main.querySelectorAll("[data-zoom]").forEach(button => button.addEventListener("click", () => openImage(Number(button.dataset.zoom))));
    main.querySelectorAll(".image-zoom img").forEach(image => {
      const onError = () => {
        session.imageErrors[trial.id] = true;
        const banner = document.getElementById("image-error");
        if (banner) banner.hidden = false;
        persist();
      };
      image.addEventListener("error", onError, {once: true});
      if (image.complete && !image.naturalWidth) onError();
    });
    syncAnswer();
  }

  function syncAnswer() {
    const trial = study.trials[session.currentIndex];
    const answer = session.answers[trial.id]?.choice;
    main.querySelectorAll("[data-choice]").forEach(label => {
      const selected = label.dataset.choice === answer;
      label.classList.toggle("is-selected", selected);
      label.querySelector("input").checked = selected;
    });
    main.querySelectorAll("[data-side]").forEach(card => card.classList.toggle("is-selected", card.dataset.side === answer));
    const next = document.getElementById("next-button");
    if (next) next.disabled = !answer;
    const progress = main.querySelector('[role="progressbar"]');
    if (progress) progress.setAttribute("aria-valuenow", String(answeredCount()));
  }

  function pickAnswer(choice) {
    if (session.view !== "survey") return;
    C.setAnswer(study, session, session.currentIndex, choice, now());
    persist(); syncAnswer();
    document.getElementById("announcement").textContent = t("picked") + ": " + answerLabel(choice);
  }

  function goBack() {
    flushTime();
    if (session.currentIndex > 0) session.currentIndex--;
    else session.view = "intro";
    persist(); render(true);
  }

  function goNext() {
    if (session.view !== "survey" || !session.answers[study.trials[session.currentIndex].id]) return;
    flushTime();
    if (session.currentIndex < study.trials.length - 1) session.currentIndex++;
    else if (C.isComplete(study, session)) { session.completedAt = now(); session.view = "complete"; }
    else { toast(t("submitIncomplete")); openOverview(); return; }
    persist(); render(true);
  }

  function answerLabel(choice) {
    return ({A: t("answerA"), B: t("answerB")})[choice] || t("noAnswer");
  }

  function timeLabel() {
    const seconds = Math.round(Object.values(session.durations).reduce((sum, value) => sum + Number(value || 0), 0) / 1000);
    return seconds < 60 ? seconds + " " + t("seconds") : Math.floor(seconds / 60) + " " + t("minutes") + " " + seconds % 60 + " " + t("seconds");
  }

  function renderComplete() {
    main.innerHTML = `<section class="result-page"><div class="completion-symbol">${check}</div><h1 tabindex="-1">${esc(t("thanks"))}</h1>
      <p class="result-description">${esc(t("thanksLocal"))}</p>
      <section class="feedback-section"><label for="participant-feedback">${esc(t("feedbackLabel"))}<span>${esc(t("feedbackOptional"))}</span></label><p id="feedback-help">${esc(t("feedbackHelp"))}</p><textarea id="participant-feedback" rows="5" aria-describedby="feedback-help" placeholder="${esc(t("feedbackPlaceholder"))}"></textarea></section>
      <div class="download-actions"><button class="button button-primary" type="button" data-download="json">${esc(t("json"))} ↓</button><button class="button button-secondary" type="button" data-download="csv">${esc(t("csv"))} ↓</button></div>
      <details class="result-details"><summary>${esc(t("reviewAnswers"))}</summary>${study.trials.map((trial, index) => `<div class="answer-row"><span class="overview-number">${String(index + 1).padStart(2, "0")}</span><span>${esc(t(trial.criterion))}</span><span class="answer-value">${esc(answerLabel(session.answers[trial.id]?.choice))}</span></div>`).join("")}</details>
      <div class="result-restart"><button class="text-button" data-action="reset" type="button">${esc(t("newRound"))} ↗</button></div>
    </section>`;
    const feedback = document.getElementById("participant-feedback");
    feedback.value = session.feedback || "";
    feedback.addEventListener("input", () => {
      session.feedback = feedback.value;
      persist();
    });
    main.querySelectorAll("[data-download]").forEach(button => button.addEventListener("click", () => download(button.dataset.download)));
    bindResetButtons();
  }

  function bindResetButtons() {
    main.querySelectorAll('[data-action="reset"]').forEach(button => button.addEventListener("click", () => {
      if (answeredCount() && !window.confirm(t("resetConfirm"))) return;
      flushTime(); session = C.createSession(study, language, uid(), now()); consentChecked = false;
      persist(); render(true);
    }));
  }

  function download(format) {
    flushTime(); persist();
    const content = format === "csv" ? C.csv(study, session) : JSON.stringify(C.exportData(study, session), null, 2);
    const blob = new Blob([content], {type: format === "csv" ? "text/csv;charset=utf-8" : "application/json;charset=utf-8"});
    const href = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = href; anchor.download = "image-study-prototype-" + session.id.slice(0, 8) + "." + format;
    document.body.appendChild(anchor); anchor.click(); anchor.remove();
    setTimeout(() => URL.revokeObjectURL(href), 1500);
    toast(t("downloaded")); beginTime();
  }

  function openOverview() {
    if (!study) return;
    flushTime(); persist();
    document.getElementById("overview-content").innerHTML = `<div class="overview-top"><div><h2 id="overview-title">${esc(t("overviewTitle"))}</h2><p>${esc(t("overviewBody"))}</p></div><button class="icon-button" type="button" id="close-overview" aria-label="${esc(t("close"))}">×</button></div>
      <div class="overview-grid">${study.trials.map((trial, index) => `<button class="overview-item ${session.view === "survey" && session.currentIndex === index ? "is-current" : ""}" type="button" data-jump="${index}"><span class="overview-number">${String(index + 1).padStart(2, "0")}</span><span><b>${esc(t(trial.criterion))}</b><small>${esc(trial.criterion === "attention" ? t("attentionInstruction") : trial.generator + " · " + trial.modifier)}</small></span>${session.answers[trial.id] ? `<span class="overview-answer" aria-label="${esc(t("completed"))}">✓</span>` : ""}</button>`).join("")}</div>
      <div class="overview-foot"><span>${esc(t("overviewFoot"))}</span><button class="text-button" type="button" id="overview-export">${esc(t("json"))} ↓</button></div>`;
    document.getElementById("close-overview").addEventListener("click", () => overviewDialog.close());
    document.getElementById("overview-export").addEventListener("click", () => download("json"));
    overviewDialog.querySelectorAll("[data-jump]").forEach(button => button.addEventListener("click", () => {
      session.currentIndex = Number(button.dataset.jump);
      session.reviewMode = true;
      session.startedAt = session.startedAt || now();
      session.view = "survey";
      overviewDialog.close(); persist(); render(true);
    }));
    overviewDialog.showModal();
  }

  function openImage(index) {
    const selected = zoomItems[index];
    gallery = zoomItems.filter(item => item.group === selected.group);
    galleryIndex = gallery.indexOf(selected);
    renderImage(); imageDialog.showModal();
  }

  function renderImage() {
    const item = gallery[galleryIndex];
    const image = document.getElementById("full-image");
    image.src = item.asset.src; image.alt = item.label;
    document.getElementById("image-dialog-title").textContent = item.label;
    document.getElementById("image-counter").textContent = (galleryIndex + 1) + " / " + gallery.length;
    document.getElementById("previous-image").disabled = galleryIndex === 0;
    document.getElementById("next-image").disabled = galleryIndex === gallery.length - 1;
  }

  function moveImage(direction) {
    const next = galleryIndex + direction;
    if (next < 0 || next >= gallery.length) return;
    galleryIndex = next; renderImage();
  }

  document.getElementById("close-image").addEventListener("click", () => imageDialog.close());
  document.getElementById("previous-image").addEventListener("click", () => moveImage(-1));
  document.getElementById("next-image").addEventListener("click", () => moveImage(1));
  [imageDialog, overviewDialog].forEach(dialog => {
    dialog.addEventListener("click", event => {
      if (event.target === dialog) {
        const box = dialog.getBoundingClientRect();
        if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) dialog.close();
      }
    });
    dialog.addEventListener("close", () => beginTime());
  });
  document.getElementById("overview-button").addEventListener("click", openOverview);
  document.getElementById("home-link").addEventListener("click", event => {
    event.preventDefault(); if (!session) return;
    flushTime(); session.view = "intro"; persist(); render(true);
  });
  document.querySelectorAll("[data-language]").forEach(button => button.addEventListener("click", () => {
    if (!session) return;
    flushTime(); language = button.dataset.language; session.language = language;
    persist(); render(false);
  }));
  document.addEventListener("keydown", event => {
    if (imageDialog.open) {
      if (event.key === "ArrowRight") { event.preventDefault(); moveImage(1); }
      if (event.key === "ArrowLeft") { event.preventDefault(); moveImage(-1); }
      return;
    }
    if (overviewDialog.open || !session || session.view !== "survey" || event.altKey || event.ctrlKey || event.metaKey) return;
    if (/^[12]$/.test(event.key)) {
      event.preventDefault(); const choice = C.CHOICES[Number(event.key) - 1];
      pickAnswer(choice); main.querySelector(`input[value="${choice}"]`).focus({preventScroll: true});
    } else if (event.key === "Enter" && !["BUTTON", "A", "SUMMARY"].includes(document.activeElement.tagName)) {
      event.preventDefault(); goNext();
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (!session) return;
    if (document.hidden) { flushTime(); persist(); } else beginTime();
  });
  window.addEventListener("pagehide", () => { if (session) { flushTime(); persist(); } });

  async function initialize() {
    try {
      const response = await fetch("data/study.json", {cache: "no-store"});
      if (!response.ok) throw new Error("Could not load study data: " + response.status);
      study = await response.json();
      try { session = C.restoreSession(JSON.parse(localStorage.getItem(STORAGE_KEY) || "null"), study); } catch (_) { session = null; }
      const requestedLanguage = new URLSearchParams(location.search).get("lang");
      language = ["ru", "en"].includes(requestedLanguage) ? requestedLanguage : session?.language || "en";
      if (!session) session = C.createSession(study, language, uid(), now());
      session.language = language;
      consentChecked = !!session.consentAt;
      persist(); render();
    } catch (error) {
      console.error(error);
      syncHeader();
      main.innerHTML = `<div class="loading-state"><h1>${esc(t("loadError"))}</h1><p>${esc(t("loadErrorBody"))}</p></div>`;
    }
  }
  initialize();
})();
