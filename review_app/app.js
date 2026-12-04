(() => {
  const data = window.REVIEW_DATA;
  const loadingView = document.querySelector("#loadingView");
  const quizView = document.querySelector("#quizView");
  const resultsView = document.querySelector("#resultsView");
  const errorView = document.querySelector("#errorView");
  const builderView = document.querySelector("#builderView");

  if (data && !Array.isArray(data.modes) && Array.isArray(data.cases)) {
    data.defaultMode = "recent";
    data.modes = [{
      id: "recent",
      label: "Recent holdout",
      description: "The latest 15% of sessions, tested only against earlier examples.",
      cases: data.cases,
    }];
  }

  if (!data || !Array.isArray(data.modes) || !data.modes.some((mode) => mode.cases?.length)) {
    loadingView.hidden = true;
    errorView.hidden = false;
    return;
  }

  data.modes.forEach((mode) => {
    mode.sourceOne ||= "luna";
    mode.sourceTwo ||= "human";
    mode.sourceLabels ||= { luna: "Luna", human: "Real Roland" };
    mode.cases.forEach((testCase) => {
      if (!testCase.sourceA && testCase.lunaOption) {
        testCase.sourceA = testCase.lunaOption === "A" ? "luna" : "human";
        testCase.sourceB = testCase.lunaOption === "B" ? "luna" : "human";
      }
    });
  });

  const modes = Object.fromEntries(data.modes.map((mode) => [mode.id, mode]));
  const defaultMode = modes[data.defaultMode] ? data.defaultMode : data.modes[0].id;
  const emptyReview = () => ({ index: 0, votes: {}, complete: false, revealReview: false });
  const session = new URLSearchParams(window.location.search).get("session");
  const storageKey = `roland-or-robot:${data.datasetId}${session ? `:${session}` : ""}`;
  const freshState = () => ({
    datasetId: data.datasetId,
    activeMode: defaultMode,
    reviews: Object.fromEntries(data.modes.map((mode) => [mode.id, emptyReview()])),
  });

  function parseStored(key) {
    try {
      return JSON.parse(localStorage.getItem(key) || "null");
    } catch {
      return null;
    }
  }

  function storedVoteCount(candidate) {
    if (candidate?.reviews) {
      return Object.values(candidate.reviews).reduce(
        (total, item) => total + Object.keys(item?.votes || {}).length,
        0,
      );
    }
    return Object.keys(candidate?.votes || {}).length;
  }

  function previousStates() {
    const prefix = "roland-or-robot:";
    const candidates = [];
    for (let index = 0; index < localStorage.length; index += 1) {
      const key = localStorage.key(index);
      if (!key?.startsWith(prefix) || key === storageKey) continue;
      const tail = key.slice(prefix.length);
      const sameSession = session ? tail.endsWith(`:${session}`) : !tail.includes(":");
      if (!sameSession) continue;
      const candidate = parseStored(key);
      if (candidate) candidates.push(candidate);
    }
    return candidates.sort((left, right) => storedVoteCount(right) - storedVoteCount(left));
  }

  function reviewFrom(candidate, modeId) {
    if (candidate?.reviews) return candidate.reviews[modeId];
    if (modeId !== "recent" || !candidate) return null;
    return {
      index: candidate.index,
      votes: candidate.votes,
      complete: candidate.complete,
      revealReview: candidate.revealReview,
    };
  }

  function migrateStates(candidates) {
    const migrated = freshState();
    const activeCandidate = candidates.find((candidate) => modes[candidate?.activeMode]);
    if (activeCandidate) migrated.activeMode = activeCandidate.activeMode;
    data.modes.forEach((mode) => {
      const source = candidates
        .map((candidate) => reviewFrom(candidate, mode.id))
        .filter(Boolean)
        .sort(
          (left, right) => Object.keys(right.votes || {}).length - Object.keys(left.votes || {}).length,
        )[0];
      if (!source) return;
      const validIds = new Set(mode.cases.map((testCase) => testCase.id));
      const votes = Object.fromEntries(
        Object.entries(source.votes || {}).filter(([id]) => validIds.has(id)),
      );
      migrated.reviews[mode.id] = {
        index: Math.min(Number(source.index) || 0, mode.cases.length - 1),
        votes,
        complete: Boolean(source.complete) && Object.keys(votes).length === mode.cases.length,
        revealReview: Boolean(source.revealReview) && Object.keys(votes).length === mode.cases.length,
      };
    });
    return migrated;
  }

  const stored = parseStored(storageKey);
  const state = migrateStates([stored, ...previousStates()].filter(Boolean));
  if (!modes[state.activeMode]) state.activeMode = defaultMode;
  data.modes.forEach((mode) => { state.reviews[mode.id] ||= emptyReview(); });
  localStorage.setItem(storageKey, JSON.stringify(state));

  const elements = {
    modeSwitch: document.querySelector("#modeSwitch"),
    modeDescription: document.querySelector("#modeDescription"),
    resultsModeSwitch: document.querySelector("#resultsModeSwitch"),
    resultsModeDescription: document.querySelector("#resultsModeDescription"),
    resultsSummary: document.querySelector("#resultsSummary"),
    progressLabel: document.querySelector("#progressLabel"),
    answeredLabel: document.querySelector("#answeredLabel"),
    progressBar: document.querySelector("#progressBar"),
    conversationLabel: document.querySelector("#conversationLabel"),
    caseNumber: document.querySelector("#caseNumber"),
    modeHint: document.querySelector("#modeHint"),
    conversation: document.querySelector("#conversation"),
    choiceA: document.querySelector("#choiceA"),
    choiceB: document.querySelector("#choiceB"),
    choiceNeither: document.querySelector("#choiceNeither"),
    notes: document.querySelector("#notes"),
    backButton: document.querySelector("#backButton"),
    nextButton: document.querySelector("#nextButton"),
    lunaScore: document.querySelector("#lunaScore"),
    humanScore: document.querySelector("#humanScore"),
    tieScore: document.querySelector("#tieScore"),
    candidateOneLabel: document.querySelector("#candidateOneLabel"),
    candidateTwoLabel: document.querySelector("#candidateTwoLabel"),
    resultsTitle: document.querySelector("#resultsTitle"),
    breakdownLegend: document.querySelector("#breakdownLegend"),
    lunaRate: document.querySelector("#lunaRate"),
    humanRate: document.querySelector("#humanRate"),
    breakdown: document.querySelector("#breakdown"),
    reviewButton: document.querySelector("#reviewButton"),
    downloadButton: document.querySelector("#downloadButton"),
    resetButton: document.querySelector("#resetButton"),
    workspaceButtons: document.querySelectorAll("[data-workspace]"),
    promptForm: document.querySelector("#promptForm"),
    promptConversation: document.querySelector("#promptConversation"),
    promptLimit: document.querySelector("#promptLimit"),
    promptQuery: document.querySelector("#promptQuery"),
    buildPromptButton: document.querySelector("#buildPromptButton"),
    generateButton: document.querySelector("#generateButton"),
    builderStatus: document.querySelector("#builderStatus"),
    builderError: document.querySelector("#builderError"),
    replyPanel: document.querySelector("#replyPanel"),
    generatedReply: document.querySelector("#generatedReply"),
    replyMeta: document.querySelector("#replyMeta"),
    copyReplyButton: document.querySelector("#copyReplyButton"),
    promptOutput: document.querySelector("#promptOutput"),
    retrievedCount: document.querySelector("#retrievedCount"),
    retrievedExamples: document.querySelector("#retrievedExamples"),
    promptMessages: document.querySelector("#promptMessages"),
  };

  const activeMode = () => modes[state.activeMode];
  const cases = () => activeMode().cases;
  const review = () => state.reviews[state.activeMode];

  function save() {
    localStorage.setItem(storageKey, JSON.stringify(state));
  }

  function resultFor(testCase) {
    const vote = review().votes[testCase.id]?.choice;
    if (vote === "N") return "tie";
    if (vote === "A") return testCase.sourceA;
    if (vote === "B") return testCase.sourceB;
    return "unanswered";
  }

  function sourceLabel(source) {
    return activeMode().sourceLabels?.[source] || source;
  }

  function switchMode(modeId) {
    if (!modes[modeId] || modeId === state.activeMode) return;
    state.activeMode = modeId;
    save();
    render();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function renderModeSwitch(container) {
    container.replaceChildren();
    data.modes.forEach((mode) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `mode-button${mode.id === state.activeMode ? " active" : ""}`;
      button.textContent = mode.label;
      button.setAttribute("aria-pressed", String(mode.id === state.activeMode));
      button.addEventListener("click", () => switchMode(mode.id));
      container.append(button);
    });
  }

  function renderModeChrome() {
    renderModeSwitch(elements.modeSwitch);
    renderModeSwitch(elements.resultsModeSwitch);
    elements.modeDescription.textContent = activeMode().description;
    elements.resultsModeDescription.textContent = activeMode().description;
  }

  function setChoice(choice) {
    const current = review();
    if (current.complete && !current.revealReview) return;
    const testCase = cases()[current.index];
    current.votes[testCase.id] = { choice, notes: elements.notes.value };
    save();
    renderCase();
  }

  function addBubble(message, conversationName) {
    const mine = message.role === "assistant";
    const wrapper = document.createElement("div");
    wrapper.className = `bubble-wrap${mine ? " mine" : ""}`;
    const label = document.createElement("span");
    label.className = "bubble-label";
    label.textContent = mine ? "Roland" : conversationName;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = message.content;
    wrapper.append(label, bubble);
    elements.conversation.append(wrapper);
  }

  function updateChoice(button, choice, vote, source) {
    const current = review();
    const selected = vote === choice;
    button.classList.toggle("selected", selected);
    button.classList.toggle("revealed", current.complete && current.revealReview);
    button.setAttribute("aria-pressed", String(selected));
    const badge = button.querySelector(".source-badge");
    badge.textContent = sourceLabel(source);
    badge.className = `source-badge ${source === activeMode().sourceOne ? "luna" : "human"}`;
  }

  function renderCase() {
    const current = review();
    const modeCases = cases();
    const testCase = modeCases[current.index];
    if (!testCase) {
      quizView.hidden = true;
      resultsView.hidden = true;
      errorView.hidden = false;
      return;
    }
    loadingView.hidden = true;
    errorView.hidden = true;
    resultsView.hidden = true;
    quizView.hidden = false;
    renderModeChrome();
    const vote = current.votes[testCase.id] || {};
    const answered = Object.keys(current.votes).length;
    const conversationName = testCase.conversation.charAt(0).toUpperCase() + testCase.conversation.slice(1);

    elements.progressLabel.textContent = `Case ${current.index + 1} of ${modeCases.length}`;
    elements.answeredLabel.textContent = `${answered} answered`;
    elements.progressBar.style.width = `${(answered / modeCases.length) * 100}%`;
    elements.conversationLabel.textContent = `${conversationName} conversation`;
    elements.caseNumber.textContent = String(current.index + 1).padStart(2, "0");
    elements.modeHint.textContent = current.complete && current.revealReview
      ? "Sources revealed. Your original choice is still highlighted."
      : "Pick instinctively. The source stays hidden until the end.";
    elements.conversation.replaceChildren();
    testCase.context.forEach((message) => addBubble(message, conversationName));
    elements.conversation.scrollTop = elements.conversation.scrollHeight;

    elements.choiceA.querySelector(".choice-copy").textContent = testCase.optionA;
    elements.choiceB.querySelector(".choice-copy").textContent = testCase.optionB;
    updateChoice(elements.choiceA, "A", vote.choice, testCase.sourceA);
    updateChoice(elements.choiceB, "B", vote.choice, testCase.sourceB);
    elements.choiceNeither.classList.toggle("selected", vote.choice === "N");
    elements.choiceNeither.setAttribute("aria-pressed", String(vote.choice === "N"));
    elements.notes.value = vote.notes || "";
    elements.backButton.disabled = current.index === 0;
    elements.nextButton.disabled = !vote.choice;
    elements.nextButton.textContent = current.index === modeCases.length - 1 ? "See results →" : "Next →";
  }

  function renderResults() {
    const modeCases = cases();
    quizView.hidden = true;
    loadingView.hidden = true;
    errorView.hidden = true;
    resultsView.hidden = false;
    renderModeChrome();
    const sourceOne = activeMode().sourceOne;
    const sourceTwo = activeMode().sourceTwo;
    const totals = { [sourceOne]: 0, [sourceTwo]: 0, tie: 0 };
    const byConversation = {};
    modeCases.forEach((testCase) => {
      const result = resultFor(testCase);
      if (result === "unanswered") return;
      totals[result] += 1;
      byConversation[testCase.conversation] ||= { [sourceOne]: 0, [sourceTwo]: 0, tie: 0 };
      byConversation[testCase.conversation][result] += 1;
    });
    const decisive = totals[sourceOne] + totals[sourceTwo];
    elements.resultsTitle.textContent = activeMode().resultsTitle || "So… did Luna pass?";
    elements.resultsSummary.textContent = activeMode().resultsSummary || `${activeMode().label}: ${modeCases.length} real replies compared blind against Luna.`;
    elements.candidateOneLabel.textContent = `${sourceLabel(sourceOne)} preferred`;
    elements.candidateTwoLabel.textContent = `${sourceLabel(sourceTwo)} preferred`;
    elements.breakdownLegend.textContent = `${sourceLabel(sourceOne)} / ${sourceLabel(sourceTwo)} / Tie`;
    elements.lunaScore.textContent = totals[sourceOne];
    elements.humanScore.textContent = totals[sourceTwo];
    elements.tieScore.textContent = totals.tie;
    elements.lunaRate.textContent = `${decisive ? Math.round((totals[sourceOne] / decisive) * 100) : 0}% of decisive picks`;
    elements.humanRate.textContent = `${decisive ? Math.round((totals[sourceTwo] / decisive) * 100) : 0}% of decisive picks`;
    elements.breakdown.replaceChildren();
    Object.entries(byConversation).sort().forEach(([name, counts]) => {
      const row = document.createElement("div");
      row.className = "breakdown-row";
      const title = document.createElement("span");
      title.className = "breakdown-name";
      title.textContent = name;
      const numbers = document.createElement("span");
      numbers.className = "breakdown-counts";
      numbers.textContent = `${counts[sourceOne]} / ${counts[sourceTwo]} / ${counts.tie}`;
      row.append(title, numbers);
      elements.breakdown.append(row);
    });
  }

  function goNext() {
    const current = review();
    const modeCases = cases();
    const testCase = modeCases[current.index];
    if (!current.votes[testCase.id]?.choice) return;
    current.votes[testCase.id].notes = elements.notes.value;
    if (current.index === modeCases.length - 1) {
      current.complete = true;
      current.revealReview = false;
      save();
      renderResults();
      return;
    }
    current.index += 1;
    save();
    renderCase();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function goBack() {
    const current = review();
    if (current.index === 0) return;
    const testCase = cases()[current.index];
    if (current.votes[testCase.id]) current.votes[testCase.id].notes = elements.notes.value;
    current.index -= 1;
    save();
    renderCase();
  }

  function downloadResults() {
    const modeCases = cases();
    const results = modeCases.map((testCase) => ({
      id: testCase.id,
      conversation: testCase.conversation,
      targetAt: testCase.targetAt,
      choice: review().votes[testCase.id]?.choice || null,
      preferredSource: resultFor(testCase),
      sourceA: testCase.sourceA,
      sourceB: testCase.sourceB,
      notes: review().votes[testCase.id]?.notes || "",
    }));
    const output = { datasetId: data.datasetId, model: activeMode().model || data.model, mode: state.activeMode, results };
    const blob = new Blob([JSON.stringify(output, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `model-review-${state.activeMode}-${data.datasetId}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  function render() {
    const current = review();
    if (current.complete && !current.revealReview) renderResults();
    else renderCase();
  }

  function showWorkspace(name) {
    const builderActive = name === "builder";
    builderView.hidden = !builderActive;
    elements.workspaceButtons.forEach((button) => {
      const active = button.dataset.workspace === name;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", String(active));
    });
    if (builderActive) {
      loadingView.hidden = true;
      quizView.hidden = true;
      resultsView.hidden = true;
      errorView.hidden = true;
      window.history.replaceState(null, "", `${window.location.pathname}${window.location.search}#try`);
    } else {
      window.history.replaceState(null, "", `${window.location.pathname}${window.location.search}`);
      render();
    }
  }

  function populateConversations() {
    const conversations = [...new Set(
      data.modes.flatMap((mode) => mode.cases.map((testCase) => testCase.conversation)),
    )].sort();
    elements.promptConversation.replaceChildren();
    conversations.forEach((conversation) => {
      const option = document.createElement("option");
      option.value = conversation;
      option.textContent = conversation.charAt(0).toUpperCase() + conversation.slice(1);
      elements.promptConversation.append(option);
    });
  }

  function setBuilderBusy(busy, generating = false) {
    elements.buildPromptButton.disabled = busy;
    elements.generateButton.disabled = busy;
    elements.builderStatus.textContent = busy
      ? (generating ? "Luna is writing…" : "Retrieving examples…")
      : "";
  }

  function showBuilderError(message) {
    elements.builderError.textContent = message;
    elements.builderError.hidden = !message;
  }

  function renderPromptMessage(message) {
    const row = document.createElement("div");
    row.className = "prompt-message";
    const role = document.createElement("span");
    role.className = "prompt-role";
    if (message.role === "system") {
      role.textContent = "Instructions";
    } else if (message.role === "assistant") {
      role.textContent = "Roland · example reply";
    } else if (message.content.includes("CURRENT CONVERSATION")) {
      role.textContent = "Current · reply to this";
    } else {
      role.textContent = "Few-shot example";
    }
    const content = document.createElement("pre");
    content.className = "prompt-content";
    content.textContent = message.content;
    row.append(role, content);
    return row;
  }

  function renderRetrievedExample(example, index) {
    const item = document.createElement("article");
    item.className = "retrieved-example";
    const header = document.createElement("div");
    header.className = "retrieved-example-header";
    const rank = document.createElement("strong");
    rank.textContent = `Match ${index + 1}`;
    const meta = document.createElement("span");
    meta.textContent = `${example.contextMessageCount || 0} messages · ${String(example.targetAt || "").slice(0, 10)} · score ${example.score}`;
    const context = document.createElement("p");
    context.className = "retrieved-context";
    context.textContent = example.context || "No visible context";
    const response = document.createElement("p");
    response.className = "retrieved-response";
    response.textContent = `Roland (you): ${example.response}`;
    header.append(rank, meta);
    item.append(header, context, response);
    return item;
  }

  function renderPromptOutput(payload) {
    elements.promptOutput.hidden = false;
    elements.retrievedExamples.replaceChildren();
    payload.retrieved.forEach((example, index) => {
      elements.retrievedExamples.append(renderRetrievedExample(example, index));
    });
    elements.retrievedCount.textContent = `${payload.retrieved.length} ${payload.retrieved.length === 1 ? "match" : "matches"}`;
    elements.promptMessages.replaceChildren();
    payload.messages.forEach((message) => {
      elements.promptMessages.append(renderPromptMessage(message));
    });
    if (Object.hasOwn(payload, "reply")) {
      elements.replyPanel.hidden = false;
      elements.generatedReply.textContent = payload.reply || "Luna returned an empty reply.";
      const usage = payload.usage || {};
      elements.replyMeta.textContent = `${payload.model} · ${usage.inputTokens || 0} input tokens · ${usage.outputTokens || 0} output tokens · store=False`;
    }
  }

  async function runPromptBuilder(generate) {
    const query = elements.promptQuery.value.trim();
    if (!query) {
      showBuilderError("Paste an incoming message or some recent context first.");
      elements.promptQuery.focus();
      return;
    }
    showBuilderError("");
    setBuilderBusy(true, generate);
    if (generate) elements.replyPanel.hidden = true;
    try {
      const response = await fetch(generate ? "/api/generate" : "/api/prompt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          conversation: elements.promptConversation.value,
          query,
          limit: Number(elements.promptLimit.value),
        }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || "The prompt builder failed.");
      renderPromptOutput(payload);
      const contextCount = payload.currentMessageCount || 1;
      const contextLabel = contextCount < 10
        ? `${contextCount} current messages · 10+ recommended`
        : `${contextCount} current messages`;
      elements.builderStatus.textContent = generate
        ? `Reply generated from ${contextLabel}`
        : `Prompt built locally · ${contextLabel}`;
    } catch (error) {
      showBuilderError(error instanceof Error ? error.message : String(error));
      elements.builderStatus.textContent = "";
    } finally {
      elements.buildPromptButton.disabled = false;
      elements.generateButton.disabled = false;
    }
  }

  [elements.choiceA, elements.choiceB, elements.choiceNeither].forEach((button) => {
    button.addEventListener("click", () => setChoice(button.dataset.choice));
  });
  elements.notes.addEventListener("input", () => {
    const current = review();
    const testCase = cases()[current.index];
    if (current.votes[testCase.id]) {
      current.votes[testCase.id].notes = elements.notes.value;
      save();
    }
  });
  elements.nextButton.addEventListener("click", goNext);
  elements.backButton.addEventListener("click", goBack);
  elements.reviewButton.addEventListener("click", () => {
    const current = review();
    current.index = 0;
    current.revealReview = true;
    save();
    renderCase();
  });
  elements.downloadButton.addEventListener("click", downloadResults);
  elements.resetButton.addEventListener("click", () => {
    if (!window.confirm(`Reset all answers in ${activeMode().label}?`)) return;
    state.reviews[state.activeMode] = emptyReview();
    save();
    renderCase();
  });
  elements.workspaceButtons.forEach((button) => {
    button.addEventListener("click", () => showWorkspace(button.dataset.workspace));
  });
  elements.promptForm.addEventListener("submit", (event) => {
    event.preventDefault();
    runPromptBuilder(false);
  });
  elements.generateButton.addEventListener("click", () => runPromptBuilder(true));
  elements.copyReplyButton.addEventListener("click", async () => {
    await navigator.clipboard.writeText(elements.generatedReply.textContent || "");
    elements.copyReplyButton.textContent = "Copied";
    window.setTimeout(() => { elements.copyReplyButton.textContent = "Copy"; }, 1200);
  });
  window.addEventListener("keydown", (event) => {
    if (!builderView.hidden || event.target instanceof HTMLTextAreaElement || resultsView.hidden === false) return;
    const key = event.key.toUpperCase();
    if (["A", "B", "N"].includes(key)) setChoice(key);
    if (event.key === "Enter" && !elements.nextButton.disabled) goNext();
    if (event.key === "ArrowLeft") goBack();
    if (event.key === "ArrowRight" && !elements.nextButton.disabled) goNext();
  });

  populateConversations();
  showWorkspace(window.location.hash === "#try" ? "builder" : "review");
})();
