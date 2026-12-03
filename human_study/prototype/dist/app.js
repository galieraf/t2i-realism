(function () {
  "use strict";
  const C = globalThis.StudyCore;
  const transport = globalThis.StudyTransport;
  const main = document.getElementById("main");
  const imageDialog = document.getElementById("image-dialog");
  const overviewDialog = document.getElementById("overview-dialog");
  const arrow = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" class="button-icon" aria-hidden="true"><path d="M5 12h14m-5-5 5 5-5 5"/></svg>';
  const zoom = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5M10.5 7.5v6m-3-3h6"/></svg>';
  const check = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="m5 12 4 4L19 6"/></svg>';

  const copy = {
    cs: {
      overview: "Přehled úloh", eyebrow: "Studie vnímání obrázků",
      headline: "Porovnejte obrázky",
      description: "10 krátkých úloh. V každém porovnání vyberte A nebo B.",
      introTitle: "Jak odpovídat",
      introQuality: "Kvalita: Posuďte celkovou vizuální kvalitu — přirozenost, detaily a rušivé vady.",
      introPrompt: "Shoda s popisem: Posuďte pouze shodu obsahu s textem, nikoli krásu nebo technickou kvalitu obrázku.",
      introReal: "Fotografie: Vyberte skutečnou fotografii, ne obrázek vygenerovaný AI.",
      introChoices: "Vyberte A nebo B, i když je rozdíl malý. Kliknutím můžete kterýkoli obrázek zvětšit.",
      fact1: "10 úloh", fact1sub: "krátký dotazník", fact2: "Bez stupnic", fact2sub: "porovnání dvojic", fact3: "Bez jména", fact3sub: "zajímá nás váš názor",
      consent: "Souhlasím s dobrovolnou účastí. Anonymní odpovědi, změny, čas a nepovinná zpětná vazba se ukládají online i u nedokončených pokusů. Prohlížeč propojuje opakované pokusy. Mohu kdykoli skončit. Do zpětné vazby prosím neuvádějte osobní údaje.",
      start: "Začít dotazník", resume: "Pokračovat", restart: "Začít znovu", local: "Pilotní studie",
      artNote: "Jedna scéna · dva obrázky", artFoot: "Rozhodují i detaily.", image: "Obrázek", example: "Ukázka porovnání",
      step1: "Prohlédněte si obrázky", step1body: "Porovnejte varianty podle uvedeného kritéria. Obrázky lze zvětšit.",
      step2: "Vyberte jednu odpověď", step2body: "Vyberte A nebo B, i když je rozdíl malý.",
      step3: "Postupujte vlastním tempem", step3body: "K odpovědím se můžete vrátit. Odborné znalosti nejsou potřeba.",
      savedProgress: "Váš postup je uložen", footerLeft: "Pilotní studie · anonymní ID prohlížeče",
      footerRight: "Odpovědi, změny a nedokončené pokusy se ukládají online.", completed: "dokončeno",
      task: "Úloha", of: "z", prompt: "Popis", enlarge: "Zvětšit",
      choose: "Vyberte jednu odpověď", answerA: "A", answerB: "B",
      previous: "Zpět", next: "Pokračovat", finish: "Dokončit", keyboard: "<kbd>1–2</kbd> pro volbu · <kbd>Enter</kbd> pro pokračování",
      quality: "Kvalita", correspondence: "Shoda s popisem", real_photo: "Skutečná fotografie", attention: "Pokyn",
      qualityTitle: "Který obrázek působí kvalitněji?",
      qualityInstruction: "Posuzujte celkovou vizuální kvalitu: přirozenost, přesvědčivost detailů a rušivé vady či deformace. Přirozené rozostření nebo zrno nejsou samy o sobě vadou.",
      correspondenceTitle: "Který obrázek lépe odpovídá popisu?",
      correspondenceInstruction: "Posuzujte pouze významovou shodu s popisem: objekty, jejich vlastnosti, činnosti a vztahy. Krásu ani technickou kvalitu nehodnoťte; vady zohledněte jen tehdy, pokud mění nebo znejasňují popsaný obsah.",
      real_photoTitle: "Který obrázek je skutečná fotografie?",
      real_photoInstruction: "Jeden obrázek je skutečná fotografie, druhý vygenerovala AI.",
      attentionTitle: "V této úloze vyberte B.",
      attentionInstruction: "",
      thanks: "Děkujeme za účast.", thanksBody: "",
      thanksLocal: "Děkujeme. Před zavřením stránky zkontrolujte stav uložení. Níže můžete napsat nepovinnou zpětnou vazbu.",
      feedbackLabel: "Zpětná vazba", feedbackOptional: "nepovinné",
      feedbackHelp: "Podělte se o své dojmy, připomínky nebo návrhy.",
      feedbackSubmit: "Odeslat zpětnou vazbu", feedbackSubmitting: "Odesílání…",
      feedbackDraft: "Koncept — zatím neodesláno. Pro odeslání klikněte na tlačítko.",
      feedbackSendError: "Zpětnou vazbu se nepodařilo odeslat. Nechte stránku otevřenou a zkuste to znovu.",
      feedbackPlaceholder: "Napište sem…",
      answersStat: "odpovědi", timeStat: "čas vyplňování", storageStat: "uložení odpovědí", storageValue: "Lokálně",
      reviewAnswers: "Zobrazit své odpovědi", newRound: "Vyplnit znovu",
      newRoundTitle: "Chcete porovnat další obrázky?",
      newRoundHelp: "Začněte dalších 10 úloh s novým vzorkem obrázků. Vaše předchozí odpovědi zůstanou uložené.",
      overviewTitle: "Přehled úloh", overviewBody: "Po souhlasu s účastí se můžete vrátit k úlohám.",
      overviewFoot: "Odpovědi se ukládají online; prohlížeč propojuje opakované pokusy.",
      close: "Zavřít", picked: "Odpověď vybrána", noAnswer: "Bez odpovědi",
      loadError: "Dotazník se nepodařilo načíst", loadErrorBody: "Zkontrolujte připojení a zkuste to znovu. Povolte cookies a místní úložiště.",
      collectionClosed: "Sběr odpovědí byl ukončen.", collectionClosedBody: "Děkujeme za váš zájem. Nové pokusy již nepřijímáme.",
      imageError: "Některé obrázky se nepodařilo načíst. Před výběrem odpovědi obnovte stránku.",
      resetConfirm: "Začít nový pokus s jiným vzorkem? Předchozí pokusy zůstanou uložené.",
      resetConfirmDraft: "Začít nový pokus? Rozepsaná zpětná vazba se neodešle. Předchozí odpovědi zůstanou uložené.",
      minutes: "min", seconds: "s", reviewMode: "Režim náhledu", draft: "Koncept", submitIncomplete: "Nejprve odpovězte na všechny úlohy. Chybějící najdete v náhledu úloh.",
    },
    en: {
      overview: "Task overview", eyebrow: "An image perception study",
      headline: "Compare images",
      description: "10 short tasks. Choose A or B in each comparison.",
      introTitle: "How to answer",
      introQuality: "Quality: Judge overall visual quality — naturalness, details and distracting defects.",
      introPrompt: "Description match: Judge only how well the content matches the text, rather than attractiveness or technical quality.",
      introReal: "Photographs: Choose the real photograph rather than the AI-generated image.",
      introChoices: "Choose A or B, even if the difference is small. Click any image to enlarge it.",
      fact1: "10 tasks", fact1sub: "a short survey", fact2: "No scales", fact2sub: "pairwise choices", fact3: "No name", fact3sub: "just your perspective",
      consent: "I agree to take part voluntarily. My anonymous answers, edits, timing and optional feedback are stored online, including unfinished attempts. This browser links repeat attempts. I can stop at any time. Please do not include personal information in feedback.",
      start: "Start the survey", resume: "Continue", restart: "Start again", local: "Pilot study",
      artNote: "One scene · two images", artFoot: "Sometimes it is all in the details.", image: "Image", example: "Example comparison",
      step1: "Take a closer look", step1body: "Compare the options using the stated criterion. You can enlarge any image.",
      step2: "Choose one answer", step2body: "Choose A or B, even if the difference is small.",
      step3: "Go at your own pace", step3body: "You can revisit your answers. No specialist knowledge is needed.",
      savedProgress: "Your progress is saved", footerLeft: "Pilot study · anonymous browser ID",
      footerRight: "Answers, edits and partial attempts are saved online.", completed: "completed",
      task: "Task", of: "of", prompt: "Description", enlarge: "Enlarge",
      choose: "Choose one answer", answerA: "A", answerB: "B",
      previous: "Back", next: "Continue", finish: "Finish", keyboard: "<kbd>1–2</kbd> to choose · <kbd>Enter</kbd> to continue",
      quality: "Quality", correspondence: "Description", real_photo: "Real photograph", attention: "Instruction",
      qualityTitle: "Which image has better quality?",
      qualityInstruction: "Judge overall visual quality: naturalness, convincing details and distracting defects or distortions. Natural blur or grain is not automatically a defect.",
      correspondenceTitle: "Which image matches the description better?",
      correspondenceInstruction: "Judge only how well the content matches the description: objects, attributes, actions and relationships. Ignore attractiveness and technical quality; consider defects only if they change or obscure the described content.",
      real_photoTitle: "Which image is a real photograph?",
      real_photoInstruction: "One image is a real photograph; the other is AI-generated.",
      attentionTitle: "Select B for this question.",
      attentionInstruction: "",
      thanks: "Thank you for taking part.", thanksBody: "",
      thanksLocal: "Thank you. Check the saving status before closing this page. You may leave optional feedback below.",
      feedbackLabel: "Feedback", feedbackOptional: "optional",
      feedbackHelp: "Share your impressions, comments, or suggestions.",
      feedbackSubmit: "Submit feedback", feedbackSubmitting: "Submitting…",
      feedbackDraft: "Draft — not submitted yet. Click Submit feedback to send it.",
      feedbackSendError: "Feedback could not be submitted. Keep this page open and try again.",
      feedbackPlaceholder: "Write here…",
      answersStat: "responses", timeStat: "time spent", storageStat: "response storage", storageValue: "Local",
      reviewAnswers: "Review your answers", newRound: "Take the survey again",
      newRoundTitle: "Want to compare more images?",
      newRoundHelp: "Start another 10 tasks with a new image sample. Your previous responses stay saved.",
      overviewTitle: "Task overview", overviewBody: "You can revisit tasks after agreeing to take part.",
      overviewFoot: "Responses are saved online; this browser links your repeated attempts.",
      close: "Close", picked: "Answer selected", noAnswer: "No response",
      loadError: "The survey could not be loaded", loadErrorBody: "Check your connection and retry. Please keep browser cookies and local storage enabled.",
      collectionClosed: "The survey is now closed.", collectionClosedBody: "Thank you for your interest. We are no longer accepting new attempts.",
      imageError: "Some images could not be loaded. Refresh the page before choosing an answer.",
      resetConfirm: "Start a new attempt with another sample? Earlier attempts will remain saved.",
      resetConfirmDraft: "Start a new attempt? Your feedback draft will not be submitted. Previous answers will remain saved.",
      minutes: "min", seconds: "s", reviewMode: "Review mode", draft: "Draft", submitIncomplete: "Please answer every task first. Use the overview to open missing tasks.",
    },
  };

  let study;
  let session;
  let language = "en";
  let activeTrialAt = null;
  let toastTimeout;
  let gallery = [];
  let galleryIndex = 0;
  let zoomItems = [];
  let consentChecked = false;
  let collectionClosedView = false;

  const t = key => copy[language][key] ?? key;
  function esc(value) { return String(value ?? "").replace(/[&<>"']/g, character => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[character])); }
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

  function persist() { transport.persist(session); }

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
    transport.refresh();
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
    const instructions = ["introQuality", "introPrompt", "introReal"].map(key => {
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
        ${saved ? `<div class="resume-note"><span>${esc(t("savedProgress"))}: ${answeredCount()} / ${study.trials.length}</span>${study.collectionClosed ? "" : `<button class="text-button" data-action="reset" type="button">${esc(t("restart"))}</button>`}</div>` : ""}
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

  function imageButton(asset, label, group) {
    const index = zoomItems.length;
    zoomItems.push({asset, label, group});
    return `<button type="button" class="image-zoom" data-zoom="${index}" aria-label="${esc(t("enlarge") + ": " + label)}"><img src="${esc(asset.src)}" alt="${esc(label)}" width="${asset.width}" height="${asset.height}" draggable="false"><span class="zoom-hint">${zoom}</span></button>`;
  }

  function pairMarkup(trial) {
    return `<div class="image-pair">${["A","B"].map(side => `<article class="image-card" data-side="${side}"><div class="image-topline"><span class="image-letter">${side}</span></div>${imageButton(trial[side][0], t("image") + " " + side, "pair")}</article>`).join("")}</div>`;
  }

  function choiceMarkup(trial) {
    const labels = [t("answerA"), t("answerB")];
    return `<fieldset class="choices"><legend class="sr-only">${esc(t("choose"))}</legend><div class="choice-grid">${C.CHOICES.map((choice, index) => `<label class="choice" data-choice="${choice}"><input class="visually-hidden" type="radio" name="answer" value="${choice}"><span class="radio-dot" aria-hidden="true"></span><span>${esc(labels[index])}</span></label>`).join("")}</div></fieldset>`;
  }

  function renderSurvey() {
    const trial = currentTrial();
    const index = session.currentIndex;
    const progress = study.trials.map((item, i) => `<span class="progress-segment ${session.answers[item.id] ? "is-answered" : ""} ${i === index ? "is-current" : ""}"></span>`).join("");
    main.innerHTML = `<section class="survey">
      <div class="survey-top"><span class="criterion-tag">${esc(t(trial.criterion))}</span><span class="counter">${esc(t("task"))} <b>${index + 1}</b> ${esc(t("of"))} ${study.trials.length}</span></div>
      <div class="progress-track" role="progressbar" aria-label="${esc(t("completed"))}" aria-valuenow="${answeredCount()}" aria-valuemin="0" aria-valuemax="10">${progress}</div>
      <h1 class="question-title" id="question-title" tabindex="-1">${esc(t(trial.criterion + "Title"))}</h1>${t(trial.criterion + "Instruction") ? `<p class="question-instruction">${esc(t(trial.criterion + "Instruction"))}</p>` : ""}
      ${trial.criterion === "correspondence" ? `<div class="prompt-panel"><span class="prompt-label">${esc(t("prompt"))}</span><p lang="en">${esc(trial.prompt)}</p></div>` : ""}
      ${pairMarkup(trial)}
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
    flushTime(); persist(); beginTime(); syncAnswer();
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
    const draft = transport.feedbackDraft(session);
    main.innerHTML = `<section class="result-page"><div class="completion-symbol">${check}</div><h1 tabindex="-1">${esc(t("thanks"))}</h1>
      <p class="result-description">${esc(t("thanksLocal"))}</p>
      ${study.collectionClosed ? "" : `<section class="result-restart" aria-labelledby="new-round-title"><div><h2 id="new-round-title">${esc(t("newRoundTitle"))}</h2><p>${esc(t("newRoundHelp"))}</p></div><button class="button button-primary" data-action="reset" type="button"><span aria-hidden="true">↻</span>${esc(t("newRound"))}</button></section>`}
      <section class="feedback-section"><label for="participant-feedback">${esc(t("feedbackLabel"))}<span>${esc(t("feedbackOptional"))}</span></label><p id="feedback-help">${esc(t("feedbackHelp"))}</p><textarea id="participant-feedback" rows="5" maxlength="10000" aria-describedby="feedback-help feedback-save-status" placeholder="${esc(t("feedbackPlaceholder"))}"></textarea><div class="feedback-actions"><button id="submit-feedback" class="button button-primary" type="button">${esc(t("feedbackSubmit"))}</button></div><p id="feedback-save-status" class="feedback-save-status" role="status" aria-live="polite"></p></section>
      <details class="result-details"><summary>${esc(t("reviewAnswers"))}</summary>${study.trials.map((trial, index) => `<div class="answer-row"><span class="overview-number">${String(index + 1).padStart(2, "0")}</span><span>${esc(t(trial.criterion))}</span><span class="answer-value">${esc(answerLabel(session.answers[trial.id]?.choice))}</span></div>`).join("")}</details>
    </section>`;
    const feedback = document.getElementById("participant-feedback");
    const submit = document.getElementById("submit-feedback");
    const saved = document.getElementById("feedback-save-status");
    function syncFeedback() {
      submit.disabled = draft.submitting || !draft.dirty;
      submit.textContent = t(draft.submitting ? "feedbackSubmitting" : "feedbackSubmit");
      saved.hidden = !draft.dirty && !session.feedback && !draft.submitting && !draft.submitted;
      saved.toggleAttribute("data-save-status", !draft.dirty);
      if (draft.dirty) {
        saved.dataset.status = "draft";
        saved.textContent = t("feedbackDraft");
      } else transport.refresh();
    }
    feedback.value = draft.text;
    feedback.addEventListener("input", () => {
      draft.edit(feedback.value);
      syncFeedback();
    });
    submit.addEventListener("click", async () => {
      if (submit.disabled) return;
      const request = draft.submit();
      syncFeedback();
      try { await request; }
      catch (error) { toast(t("feedbackSendError")); }
      finally { syncFeedback(); }
    });
    syncFeedback();
    bindResetButtons();
  }

  function bindResetButtons() {
    main.querySelectorAll('[data-action="reset"]').forEach(button => button.addEventListener("click", async () => {
      const hasFeedbackDraft = transport.feedbackDraft(session).dirty;
      if (!window.confirm(t(hasFeedbackDraft ? "resetConfirmDraft" : "resetConfirm"))) return;
      button.disabled = true;
      flushTime(); persist();
      try {
        const result = await transport.newAttempt(language);
        study = result.study; session = result.state; consentChecked = false;
        render(true);
      } catch (error) { toast(error.message); button.disabled = false; }
    }));
  }

  function openOverview() {
    if (!study) return;
    flushTime(); persist();
    document.getElementById("overview-content").innerHTML = `<div class="overview-top"><div><h2 id="overview-title">${esc(t("overviewTitle"))}</h2><p>${esc(t("overviewBody"))}</p></div><button class="icon-button" type="button" id="close-overview" aria-label="${esc(t("close"))}">×</button></div>
      <div class="overview-grid">${study.trials.map((trial, index) => `<button class="overview-item ${session.view === "survey" && session.currentIndex === index ? "is-current" : ""}" type="button" data-jump="${index}"><span class="overview-number">${String(index + 1).padStart(2, "0")}</span><span><b>${esc(t(trial.criterion))}</b><small>${esc(trial.criterion === "attention" ? t("attentionInstruction") : t("choose"))}</small></span>${session.answers[trial.id] ? `<span class="overview-answer" aria-label="${esc(t("completed"))}">✓</span>` : ""}</button>`).join("")}</div>
      <div class="overview-foot"><span>${esc(t("overviewFoot"))}</span></div>`;
    document.getElementById("close-overview").addEventListener("click", () => overviewDialog.close());
    overviewDialog.querySelectorAll("[data-jump]").forEach(button => button.addEventListener("click", () => {
      if (!session.consentAt) return;
      session.currentIndex = Number(button.dataset.jump);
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
    if (!session) {
      if (collectionClosedView) { language = button.dataset.language; renderCollectionClosed(); }
      return;
    }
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

  function renderCollectionClosed() {
    syncHeader();
    document.getElementById("overview-button").hidden = true;
    document.getElementById("save-status").hidden = true;
    main.innerHTML = `<section class="result-page"><h1 tabindex="-1">${esc(t("collectionClosed"))}</h1><p class="result-description">${esc(t("collectionClosedBody"))}</p></section>`;
  }

  async function initialize() {
    try {
      const requestedLanguage = new URLSearchParams(location.search).get("lang");
      const result = await transport.open(["en", "cs"].includes(requestedLanguage) ? requestedLanguage : "en");
      study = result.study; session = result.state;
      language = ["en", "cs"].includes(requestedLanguage) ? requestedLanguage : session.language;
      session.language = language;
      consentChecked = !!session.consentAt;
      persist(); render();
    } catch (error) {
      if (error.status === 410) {
        collectionClosedView = true;
        const requestedLanguage = new URLSearchParams(location.search).get("lang");
        if (["en", "cs"].includes(requestedLanguage)) language = requestedLanguage;
        renderCollectionClosed();
        return;
      }
      console.error(error);
      syncHeader();
      main.innerHTML = `<div class="loading-state"><h1>${esc(t("loadError"))}</h1><p>${esc(t("loadErrorBody"))}</p><button class="button button-primary" id="retry-load">Retry / Zkusit znovu</button></div>`;
      document.getElementById("retry-load").addEventListener("click", () => location.reload());
    }
  }
  initialize();
})();
