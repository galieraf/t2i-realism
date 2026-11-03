(function (root) {
  "use strict";
  const CHOICES = ["A", "B"];
  function presentedTrial(study, session, index) { return study.trials[index]; }
  function setAnswer(study, session, index, choice, now) {
    if (!CHOICES.includes(choice)) throw new Error("Invalid answer");
    session.answers[study.trials[index].id] = {choice, updatedAt: now};
    session.completedAt = null;
    return session;
  }
  function isComplete(study, session) { return study.trials.every(t => CHOICES.includes(session.answers[t.id]?.choice)); }
  // Participant downloads contain only their own displayed tasks/answers.
  function exportData(study, session) { return {studyVersion: study.version, sampleVersion: study.sampleVersion, phase: study.phase, ...session}; }
  function csv(study, session) {
    const rows = [["attempt_id", "study_version", "sample_version", "phase", "trial_id", "criterion", "answer", "feedback"],
      ...study.trials.map(t => [session.id, study.version, study.sampleVersion, study.phase, t.id, t.criterion, session.answers[t.id]?.choice || "", session.feedback])];
    return "\uFEFF" + rows.map(row => row.map(value => '"' + String(value ?? "").replaceAll('"', '""') + '"').join(",")).join("\r\n");
  }
  root.StudyCore = {CHOICES, presentedTrial, setAnswer, isComplete, exportData, csv};
})(globalThis);
