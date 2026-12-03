/* Real transport queue with controlled acknowledgements; no browser/network needed. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {randomUUID} = require("node:crypto");

async function main() {
  const header = {textContent: "", dataset: {}};
  const targets = [header];
  const pending = [];
  const local = new Map();
  const document = {
    baseURI: "https://cmp.felk.cvut.cz/~galieraf/index.cgi/",
    documentElement: {lang: "en"},
    querySelector: () => ({content: "criteria-2026-11-18-v1"}),
    querySelectorAll: () => targets
  };
  const context = {
    document, URL, AbortController, setTimeout, clearTimeout,
    setInterval: () => 0, crypto: {randomUUID},
    localStorage: {getItem: key => local.get(key), setItem: (key,value) => local.set(key,value), removeItem: key => local.delete(key)},
    window: {addEventListener() {}},
    fetch: (url, options) => {
      if (url === "api/bootstrap") return Promise.resolve({ok:true, json:async () => ({state:{id:"attempt"}, revision:0})});
      return new Promise((resolve,reject) => pending.push({resolve,reject,body:JSON.parse(options.body)}));
    }
  };
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(path.join(__dirname,"../prototype/dist/transport.js"),"utf8"), context);
  const transport = context.StudyTransport;
  const tick = () => new Promise(resolve => setImmediate(resolve));
  const acknowledge = request => request.resolve({ok:true, json:async () => ({revision:request.body.revision})});
  await transport.open("en");
  const feedback = {textContent:"", dataset:{}};
  targets.push(feedback); transport.refresh();
  assert.equal(feedback.textContent,"Saved online");

  transport.persist({id:"attempt",feedback:"first edit"});
  assert.equal(feedback.dataset.status,"saving");
  assert.equal(feedback.textContent,"Saving…");
  transport.persist({id:"attempt",feedback:"newer edit while first is pending"});
  acknowledge(pending.shift()); await tick();
  assert.equal(feedback.dataset.status,"saving", "An old acknowledgement must not mark the newer edit saved");
  assert.equal(pending.length,1);
  acknowledge(pending.shift()); await tick();
  assert.equal(feedback.textContent,"Saved online");
  assert.equal(header.dataset.status,"saved");

  transport.persist({id:"attempt",feedback:"offline edit"});
  pending.shift().reject(new Error("network unavailable")); await tick();
  assert.equal(feedback.dataset.status,"offline");
  assert.notEqual(feedback.textContent,"Saved online");
  assert.equal(JSON.parse([...local.values()][0]).queue.length,1);
  const retry = transport.drain();
  assert.equal(feedback.dataset.status,"saving");
  acknowledge(pending.shift()); await retry;
  assert.equal(feedback.textContent,"Saved online");
  assert.equal(JSON.parse([...local.values()][0]).queue.length,0);
  document.documentElement.lang="cs"; transport.refresh();
  assert.equal(feedback.textContent,"Uloženo online");

  const session = {id:"attempt",feedback:"previously submitted",language:"en"};
  const draft = transport.feedbackDraft(session);
  draft.edit("unsent text");
  assert.equal(pending.length,0,"Typing must not send feedback");
  assert.equal(session.feedback,"previously submitted");
  transport.persist({...session,language:"cs"});
  assert.equal(pending[0].body.state.feedback,"previously submitted","Other saves must not include draft text");
  acknowledge(pending.shift()); await tick();

  const submission = draft.submit();
  assert.equal(draft.submitting,true);
  assert.equal(draft.submit(),submission,"Repeated click must not duplicate the submission");
  assert.equal(pending[0].body.state.feedback,"unsent text");
  draft.edit("new draft while submission is pending");
  acknowledge(pending.shift()); await submission;
  assert.equal(draft.dirty,true);
  assert.equal(session.feedback,"unsent text");
  transport.persist(session);
  assert.equal(pending[0].body.state.feedback,"unsent text","Later navigation must not leak the new draft");
  acknowledge(pending.shift()); await tick();

  const freshContext = {...context};
  vm.createContext(freshContext);
  vm.runInContext(fs.readFileSync(path.join(__dirname,"../prototype/dist/transport.js"),"utf8"),freshContext);
  const restored = freshContext.StudyTransport.feedbackDraft({...session});
  assert.equal(restored.text,"new draft while submission is pending","Unsubmitted draft must survive reload");
  const anotherAttempt = transport.feedbackDraft({id:"different-attempt",feedback:""});
  assert.equal(anotherAttempt.text,"","Drafts must stay scoped to their attempt");

  draft.edit("");
  const cleared = draft.submit();
  assert.equal(pending[0].body.state.feedback,"");
  pending.shift().reject(new Error("offline on submission")); await cleared;
  assert.equal(feedback.dataset.status,"offline");
  assert.equal(JSON.parse(local.get("image-study-online-v1:/~galieraf/index.cgi/")).queue.length,1);
  const retryClear = transport.drain(); acknowledge(pending.shift()); await retryClear;
  assert.equal(feedback.dataset.status,"saved");
  console.log("Transport passed: acknowledgements, offline retry, EN/CS, explicit feedback submit, draft isolation/restoration, duplicate clicks and clearing.");
}

main().catch(error => {console.error(error); process.exitCode=1;});
