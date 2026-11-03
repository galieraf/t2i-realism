(function (root) {
  "use strict";
  const CHOICES = ["A", "B"];
  const clone = value => JSON.parse(JSON.stringify(value));

  function seedNumber(text) {
    let value = 2166136261;
    for (const character of text) value = Math.imul(value ^ character.charCodeAt(0), 16777619);
    return value >>> 0;
  }

  function randomGenerator(seed) {
    return function () {
      seed += 0x6D2B79F5;
      let value = seed;
      value = Math.imul(value ^ value >>> 15, value | 1);
      value ^= value + Math.imul(value ^ value >>> 7, value | 61);
      return ((value ^ value >>> 14) >>> 0) / 4294967296;
    };
  }

  function shuffled(values, random) {
    const output = values.slice();
    for (let index = output.length - 1; index > 0; index--) {
      const other = Math.floor(random() * (index + 1));
      [output[index], output[other]] = [output[other], output[index]];
    }
    return output;
  }

  function createSession(study, language, id, now) {
    const random = randomGenerator(seedNumber(id));
    const ordinary = study.trials.filter(trial => ["quality", "correspondence"].includes(trial.criterion));
    const sides = shuffled(ordinary.map((_, index) => index % 2 ? "A" : "B"), random);
    const realTrials = study.trials.filter(trial => trial.criterion === "real_photo");
    const realSides = shuffled(realTrials.map((_, index) => index % 2 ? "A" : "B"), random);
    let index = 0;
    let realIndex = 0;
    const assignments = study.trials.map(trial => ({
      trialId: trial.id,
      modifiedSide: ["quality", "correspondence"].includes(trial.criterion) ? sides[index++] : null,
      realSide: trial.criterion === "real_photo" ? realSides[realIndex++] : null,
    }));
    return {studyVersion: study.version, prototype: true, id,
      language: ["en", "cs"].includes(language) ? language : "en",
      createdAt: now, startedAt: null, completedAt: null, consentAt: null,
      currentIndex: 0, view: "intro", reviewMode: false, assignments,
      answers: {}, durations: {}, imageErrors: {}, feedback: ""};
  }

  function restoreSession(value, study) {
    if (!value || value.studyVersion !== study.version || value.prototype !== true ||
        typeof value.id !== "string" || typeof value.language !== "string" ||
        !Array.isArray(value.assignments) || value.assignments.length !== study.trials.length ||
        !value.answers || typeof value.answers !== "object" || Array.isArray(value.answers)) return null;
    for (let index = 0; index < study.trials.length; index++) {
      const trial = study.trials[index];
      const assignment = value.assignments[index];
      if (!assignment || assignment.trialId !== trial.id) return null;
      if (trial.criterion === "real_photo") {
        if (assignment.modifiedSide !== null || !CHOICES.includes(assignment.realSide)) return null;
      } else if (trial.criterion === "attention") {
        if (assignment.modifiedSide !== null || assignment.realSide !== null) return null;
      } else if (!CHOICES.includes(assignment.modifiedSide) || assignment.realSide !== null) return null;
      if (value.answers[trial.id] && !CHOICES.includes(value.answers[trial.id].choice)) return null;
    }
    if (Object.keys(value.answers).some(id => !study.trials.some(trial => trial.id === id))) return null;
    if (!["intro", "survey", "complete"].includes(value.view)) return null;
    if (!Number.isInteger(value.currentIndex) || value.currentIndex < 0 || value.currentIndex >= study.trials.length) return null;
    const restored = clone(value);
    restored.language = ["en", "cs"].includes(restored.language) ? restored.language : "en";
    restored.durations = restored.durations || {};
    restored.imageErrors = restored.imageErrors || {};
    restored.feedback = typeof restored.feedback === "string" ? restored.feedback : "";
    if (restored.view === "complete" && Object.keys(restored.answers).length !== study.trials.length) restored.view = "survey";
    return restored;
  }

  function presentedTrial(study, session, index) {
    const trial = study.trials[index];
    const assignment = session.assignments[index];
    const random = randomGenerator(seedNumber(session.id + ":" + trial.id));
    if (trial.criterion === "real_photo") {
      const realSide = assignment.realSide;
      return {...trial, modifiedSide: null, realSide,
        A: realSide === "A" ? trial.real : trial.generated,
        B: realSide === "A" ? trial.generated : trial.real};
    }
    const baseline = shuffled(trial.baseline, random);
    const modified = shuffled(trial.modified, random);
    const modifiedSide = assignment.modifiedSide;
    return {...trial, modifiedSide, realSide: null,
      A: modifiedSide === "A" ? modified : baseline,
      B: modifiedSide === "A" ? baseline : modified};
  }

  function setAnswer(study, session, index, choice, now) {
    if (!CHOICES.includes(choice)) throw new Error("Invalid answer");
    const trial = study.trials[index];
    session.answers[trial.id] = {choice, updatedAt: now};
    session.completedAt = null;
    return session;
  }

  function isComplete(study, session) {
    return study.trials.every(trial => session.answers[trial.id] &&
      CHOICES.includes(session.answers[trial.id].choice));
  }

  function responseRows(study, session) {
    return study.trials.map((trial, index) => {
      const display = presentedTrial(study, session, index);
      const answer = session.answers[trial.id];
      const choice = answer ? answer.choice : "";
      let modifiedPreference = null;
      if (CHOICES.includes(display.modifiedSide) && CHOICES.includes(choice)) {
        modifiedPreference = choice === display.modifiedSide ? 1 : 0;
      }
      return {participant_id: session.id, prototype: true, study_version: study.version,
        language: session.language, review_mode: !!session.reviewMode,
        response_format: study.responseFormat,
        trial_number: index + 1, trial_id: trial.id, criterion: trial.criterion,
        condition_id: trial.conditionId || "", generator: trial.generator || "",
        modifier: trial.modifier || "", scene_id: trial.sceneId || "",
        generation_seed: trial.seed || "", experiment: trial.experiment || "",
        base_prompt: trial.prompt || "", modified_side: display.modifiedSide || "",
        prompt_shown: trial.criterion === "correspondence",
        answer: choice, modified_preference: modifiedPreference,
        real_side: display.realSide || "",
        real_photo_correct: trial.criterion === "real_photo" && choice ? choice === display.realSide : null,
        generated_chosen_as_real: trial.criterion === "real_photo" && choice ? choice !== display.realSide : null,
        is_attention_check: trial.criterion === "attention",
        attention_pass: trial.criterion === "attention" && choice ? choice === trial.expectedAnswer : null,
        time_spent_ms: Math.round(session.durations[trial.id] || 0),
        image_error: !!session.imageErrors[trial.id], answered_at: answer ? answer.updatedAt : "",
        image_ids_a: display.A.map(image => image.id).join("|"),
        image_ids_b: display.B.map(image => image.id).join("|")};
    });
  }

  function exportData(study, session) {
    return {prototype: true, notice: "Design prototype responses; not main-study data.",
      study_version: study.version, participant_id: session.id, language: session.language,
      response_format: study.responseFormat,
      review_mode: !!session.reviewMode, created_at: session.createdAt,
      consent_at: session.consentAt, started_at: session.startedAt,
      completed_at: session.completedAt, complete: isComplete(study, session),
      feedback: session.feedback || "",
      responses: responseRows(study, session)};
  }

  function csv(study, session) {
    const rows = responseRows(study, session).map(row => ({...row, feedback: session.feedback || ""}));
    const columns = Object.keys(rows[0]);
    function escape(value) {
      const text = value === null || value === undefined ? "" : String(value);
      return '"' + text.replaceAll('"', '""') + '"';
    }
    return "\uFEFF" + [columns, ...rows.map(row => columns.map(key => row[key]))]
      .map(row => row.map(escape).join(",")).join("\r\n") + "\r\n";
  }

  root.StudyCore = {CHOICES, createSession, restoreSession, presentedTrial,
    setAnswer, isComplete, responseRows, exportData, csv};
})(globalThis);
