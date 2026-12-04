(() => {
  const data = window.TICK_DATA;
  const storageKey = `tick:${data.setId}`;
  const $ = (id) => document.getElementById(id);
  const elements = {
    rateView: $("rateView"), resultsView: $("resultsView"), saveState: $("saveState"),
    progressLabel: $("progressLabel"), ratedLabel: $("ratedLabel"), progressBar: $("progressBar"),
    conversationLabel: $("conversationLabel"), momentLabel: $("momentLabel"), caseNumber: $("caseNumber"),
    conversation: $("conversation"), replies: $("replies"), notes: $("notes"),
    backButton: $("backButton"), nextButton: $("nextButton"), sourceTable: $("sourceTable"),
    resultsCount: $("resultsCount"), reviewButton: $("reviewButton"), downloadButton: $("downloadButton"),
  };

  // ratings[caseId] is the list of ticked reply keys; a case is done once it has an
  // entry, so an empty list means "none of these" rather than "not looked at yet".
  let state = { index: 0, ratings: {}, notes: {} };
  let draft = new Set();
  let saveTimer = null;

  const label = (conversation) =>
    conversation.replace(/_/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
  const currentCase = () => data.cases[state.index];
  const doneCount = () => data.cases.filter((testCase) => state.ratings[testCase.id]).length;

  function setSaveState(text) {
    elements.saveState.innerHTML = "<span></span> " + text;
  }

  function persist() {
    try { localStorage.setItem(storageKey, JSON.stringify(state)); } catch { /* best effort */ }
    clearTimeout(saveTimer);
    setSaveState("Saving…");
    saveTimer = setTimeout(async () => {
      try {
        const response = await fetch("/api/ratings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ setId: data.setId, ratings: state.ratings, notes: state.notes }),
        });
        if (!response.ok) throw new Error(await response.text());
        setSaveState(`Saved to disk · ${doneCount()}/${data.cases.length}`);
      } catch (error) {
        setSaveState("Not saved to disk — browser copy only");
        console.error(error);
      }
    }, 300);
  }

  async function restore() {
    let local = null;
    try { local = JSON.parse(localStorage.getItem(storageKey) || "null"); } catch { local = null; }
    let server = null;
    let reachable = false;
    try {
      const response = await fetch(`/api/ratings?setId=${encodeURIComponent(data.setId)}`);
      reachable = response.ok || response.status === 404; // 404: nothing saved yet
      if (response.ok) server = await response.json();
    } catch { server = null; }
    // The file on disk is the record; the browser copy only fills in if the server is unreachable.
    const source = server?.ratings ? server : local;
    if (source) {
      state.ratings = source.ratings || {};
      state.notes = source.notes || {};
    }
    const firstOpen = data.cases.findIndex((testCase) => !state.ratings[testCase.id]);
    state.index = firstOpen === -1 ? 0 : firstOpen;
    setSaveState(
      reachable
        ? `Saving to disk · ${doneCount()}/${data.cases.length}`
        : "Server unreachable — browser copy only",
    );
  }

  function addBubble(message, name) {
    const mine = message.role === "assistant";
    const wrapper = document.createElement("div");
    wrapper.className = `bubble-wrap${mine ? " mine" : ""}`;
    const bubbleLabel = document.createElement("span");
    bubbleLabel.className = "bubble-label";
    bubbleLabel.textContent = mine ? "Roland" : name;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = message.content;
    wrapper.append(bubbleLabel, bubble);
    elements.conversation.append(wrapper);
  }

  function toggle(replyIndex) {
    const reply = currentCase().replies[replyIndex];
    if (!reply) return;
    if (draft.has(reply.key)) draft.delete(reply.key);
    else draft.add(reply.key);
    renderCase(false);
  }

  function renderCase(loadDraft = true) {
    const testCase = currentCase();
    if (loadDraft) draft = new Set(state.ratings[testCase.id] || []);
    const name = label(testCase.conversation);
    elements.progressLabel.textContent = `Case ${state.index + 1} of ${data.cases.length}`;
    elements.ratedLabel.textContent = `${doneCount()} cases done`;
    elements.progressBar.style.width = `${(doneCount() / data.cases.length) * 100}%`;
    elements.conversationLabel.textContent = `${name} conversation`;
    elements.momentLabel.textContent = (testCase.header.split("\n")[1] || "").trim();
    elements.caseNumber.textContent = String(state.index + 1).padStart(2, "0");

    if (loadDraft) {
      elements.conversation.replaceChildren();
      testCase.context.forEach((message) => addBubble(message, name));
      elements.conversation.scrollTop = elements.conversation.scrollHeight;
    }

    elements.replies.replaceChildren();
    testCase.replies.forEach((reply, index) => {
      const ticked = draft.has(reply.key);
      const card = document.createElement("article");
      card.className = `reply-card tick-card${ticked ? " active" : ""}`;
      card.setAttribute("role", "checkbox");
      card.setAttribute("aria-checked", String(ticked));
      card.addEventListener("click", () => toggle(index));
      const number = document.createElement("span");
      number.className = "reply-number";
      number.textContent = ticked ? "✓" : String(index + 1);
      const text = document.createElement("p");
      text.className = "reply-text";
      text.textContent = reply.text || "(empty reply)";
      card.append(number, text);
      elements.replies.append(card);
    });

    elements.notes.value = state.notes[testCase.id] || "";
    elements.backButton.disabled = state.index === 0;
    const last = state.index === data.cases.length - 1;
    elements.nextButton.textContent = draft.size
      ? `Send-worthy: ${draft.size} ${last ? "· results" : "→"}`
      : `None of these ${last ? "· results" : "→"}`;
  }

  function commit() {
    state.ratings[currentCase().id] = [...draft];
    persist();
    if (state.index === data.cases.length - 1) { showResults(); return; }
    state.index += 1;
    renderCase();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function back() {
    if (state.index === 0) return;
    state.index -= 1;
    renderCase();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function cell(row, value, header = false) {
    const element = document.createElement(header ? "th" : "td");
    element.textContent = value;
    row.append(element);
  }

  function showResults() {
    const open = data.cases.findIndex((testCase) => !state.ratings[testCase.id]);
    if (open !== -1) { state.index = open; renderCase(); return; }
    elements.rateView.hidden = true;
    elements.resultsView.hidden = false;
    // Which sample indices were ticked, per case (a merged duplicate counts for each sample).
    const tickedSamples = data.cases.map((testCase) => {
      const ticked = new Set(state.ratings[testCase.id]);
      return new Set(testCase.replies.filter((r) => ticked.has(r.key)).flatMap((r) => r.samples));
    });
    const groups = [
      ["Any of the 8 samples", [0, 1, 2, 3, 4, 5, 6, 7]],
      ["Any of 4 at temp 1.0", [0, 1, 2, 3]],
      ["Any of 4 at temp 0.7", [4, 5, 6, 7]],
      ["One sample at temp 1.0", [0]],
      ["One sample at temp 0.7", [4]],
    ];
    const table = elements.sourceTable;
    table.replaceChildren();
    const head = document.createElement("tr");
    ["Group", "Cases", "Share"].forEach((text) => cell(head, text, true));
    table.append(head);
    groups.forEach(([name, indices]) => {
      const hits = tickedSamples.filter((ticked) => indices.some((i) => ticked.has(i))).length;
      const row = document.createElement("tr");
      [name, String(hits), `${Math.round((hits / data.cases.length) * 100)}%`].forEach((text) => cell(row, text));
      table.append(row);
    });
    elements.resultsCount.textContent = `${data.cases.length} cases`;
  }

  function download() {
    const payload = { setId: data.setId, ratings: state.ratings, notes: state.notes };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `ticks-${data.setId}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  elements.notes.addEventListener("input", () => {
    state.notes[currentCase().id] = elements.notes.value;
    persist();
  });
  elements.backButton.addEventListener("click", back);
  elements.nextButton.addEventListener("click", commit);
  elements.reviewButton.addEventListener("click", () => {
    state.index = 0;
    elements.resultsView.hidden = true;
    elements.rateView.hidden = false;
    renderCase();
  });
  elements.downloadButton.addEventListener("click", download);

  window.addEventListener("keydown", (event) => {
    if (elements.rateView.hidden || event.target === elements.notes || event.metaKey || event.ctrlKey) return;
    const key = event.key.toLowerCase();
    if (/^[1-9]$/.test(key)) { toggle(Number(key) - 1); return; }
    if (key === "enter" || key === "arrowright") { event.preventDefault(); commit(); }
    if (key === "arrowleft") back();
  });

  restore().then(() => {
    elements.rateView.hidden = false;
    if (doneCount() === data.cases.length) showResults();
    else renderCase();
  });
})();
