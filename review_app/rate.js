(() => {
  const data = window.RATING_DATA;
  const RATINGS = [
    { value: "send", key: "s", label: "Would send", points: 2 },
    { value: "edit", key: "e", label: "With edits", points: 1 },
    { value: "no", key: "n", label: "Wouldn't send", points: 0 },
  ];
  const SOURCE_LABELS = {
    human: "Your real reply",
    batch8: "Gemma 12B, batch 8",
    batch1: "Gemma 12B, batch 1",
    luna: "Luna (chat only)",
    qwen38: "Qwen3.8 27B (few-shot, local)",
  };
  const storageKey = `rating:${data.setId}`;
  const $ = (id) => document.getElementById(id);
  const elements = {
    rateView: $("rateView"), resultsView: $("resultsView"), saveState: $("saveState"),
    progressLabel: $("progressLabel"), ratedLabel: $("ratedLabel"), progressBar: $("progressBar"),
    conversationLabel: $("conversationLabel"), momentLabel: $("momentLabel"), caseNumber: $("caseNumber"),
    conversation: $("conversation"), replies: $("replies"), notes: $("notes"),
    backButton: $("backButton"), nextButton: $("nextButton"), sourceTable: $("sourceTable"),
    chatTable: $("chatTable"), resultsCount: $("resultsCount"), reviewButton: $("reviewButton"),
    downloadButton: $("downloadButton"),
  };

  let state = { index: 0, ratings: {}, notes: {}, revealed: false };
  let active = 0;
  let saveTimer = null;

  const label = (conversation) =>
    conversation.replace(/_/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
  const currentCase = () => data.cases[state.index];
  const caseDone = (testCase) =>
    testCase.replies.every((reply) => state.ratings[testCase.id]?.[reply.source]);
  const doneCount = () => data.cases.filter(caseDone).length;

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
    state.index = Math.min(local?.index ?? firstUnfinished(), data.cases.length - 1);
    setSaveState(
      reachable
        ? `Saving to disk · ${doneCount()}/${data.cases.length}`
        : "Server unreachable — browser copy only",
    );
  }

  function firstUnfinished() {
    const index = data.cases.findIndex((testCase) => !caseDone(testCase));
    return index === -1 ? 0 : index;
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

  function rate(replyIndex, value) {
    const testCase = currentCase();
    const source = testCase.replies[replyIndex].source;
    state.ratings[testCase.id] = { ...(state.ratings[testCase.id] || {}), [source]: value };
    const nextUnrated = testCase.replies.findIndex(
      (reply, index) => index > replyIndex && !state.ratings[testCase.id]?.[reply.source],
    );
    if (nextUnrated !== -1) active = nextUnrated;
    persist();
    renderCase();
  }

  function renderCase() {
    const testCase = currentCase();
    const name = label(testCase.conversation);
    elements.progressLabel.textContent = `Case ${state.index + 1} of ${data.cases.length}`;
    elements.ratedLabel.textContent = `${doneCount()} cases done`;
    elements.progressBar.style.width = `${(doneCount() / data.cases.length) * 100}%`;
    elements.conversationLabel.textContent = `${name} conversation`;
    elements.momentLabel.textContent = (testCase.header.split("\n")[1] || "").trim();
    elements.caseNumber.textContent = String(state.index + 1).padStart(2, "0");

    elements.conversation.replaceChildren();
    testCase.context.forEach((message) => addBubble(message, name));
    elements.conversation.scrollTop = elements.conversation.scrollHeight;

    elements.replies.replaceChildren();
    testCase.replies.forEach((reply, index) => {
      const card = document.createElement("article");
      card.className = `reply-card${index === active ? " active" : ""}`;
      card.addEventListener("click", () => { active = index; renderCase(); });
      const number = document.createElement("span");
      number.className = "reply-number";
      number.textContent = String(index + 1);
      const body = document.createElement("div");
      const text = document.createElement("p");
      text.className = "reply-text";
      text.textContent = reply.text || "(empty reply)";
      body.append(text);
      if (state.revealed) {
        const source = document.createElement("p");
        source.className = "reply-source";
        source.textContent = SOURCE_LABELS[reply.source] || reply.source;
        body.append(source);
      }
      const buttons = document.createElement("div");
      buttons.className = "rating-buttons";
      RATINGS.forEach((rating) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "rating-button";
        button.dataset.rating = rating.value;
        button.textContent = rating.label;
        button.setAttribute("aria-pressed", String(state.ratings[testCase.id]?.[reply.source] === rating.value));
        button.addEventListener("click", (event) => { event.stopPropagation(); rate(index, rating.value); });
        buttons.append(button);
      });
      body.append(buttons);
      card.append(number, body);
      elements.replies.append(card);
    });

    elements.notes.value = state.notes[testCase.id] || "";
    elements.backButton.disabled = state.index === 0;
    elements.nextButton.disabled = !caseDone(testCase) && !state.revealed;
    elements.nextButton.textContent =
      state.index === data.cases.length - 1 ? "See results →" : "Next →";
  }

  function go(delta) {
    const target = state.index + delta;
    if (delta > 0 && elements.nextButton.disabled) return;
    if (target >= data.cases.length) { showResults(); return; }
    if (target < 0) return;
    state.index = target;
    active = 0;
    try { localStorage.setItem(storageKey, JSON.stringify(state)); } catch { /* best effort */ }
    renderCase();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function cell(row, value, header = false) {
    const element = document.createElement(header ? "th" : "td");
    element.textContent = value;
    row.append(element);
  }

  function showResults() {
    if (doneCount() < data.cases.length) {
      state.index = firstUnfinished();
      renderCase();
      return;
    }
    elements.rateView.hidden = true;
    elements.resultsView.hidden = false;
    const points = Object.fromEntries(RATINGS.map((rating) => [rating.value, rating.points]));
    const table = elements.sourceTable;
    table.replaceChildren();
    const head = document.createElement("tr");
    ["Source", "Would send", "With edits", "Wouldn't send", "Score"].forEach((text) => cell(head, text, true));
    table.append(head);
    data.sources.forEach((source) => {
      const values = data.cases.map((testCase) => state.ratings[testCase.id][source]);
      const share = (value) => `${Math.round((values.filter((item) => item === value).length / values.length) * 100)}%`;
      const score = values.reduce((sum, value) => sum + points[value], 0) / values.length;
      const row = document.createElement("tr");
      [SOURCE_LABELS[source] || source, share("send"), share("edit"), share("no"), score.toFixed(2)].forEach((text) => cell(row, text));
      table.append(row);
    });
    elements.resultsCount.textContent = `${data.cases.length} cases`;

    const chats = [...new Set(data.cases.map((testCase) => testCase.conversation))];
    const chatTable = elements.chatTable;
    chatTable.replaceChildren();
    const chatHead = document.createElement("tr");
    ["Chat", "Cases", ...data.sources.map((source) => SOURCE_LABELS[source] || source)].forEach((text) => cell(chatHead, text, true));
    chatTable.append(chatHead);
    chats.forEach((chat) => {
      const cases = data.cases.filter((testCase) => testCase.conversation === chat);
      const row = document.createElement("tr");
      cell(row, label(chat));
      cell(row, String(cases.length));
      data.sources.forEach((source) => {
        const total = cases.reduce((sum, testCase) => sum + points[state.ratings[testCase.id][source]], 0);
        cell(row, (total / cases.length).toFixed(2));
      });
      chatTable.append(row);
    });
  }

  function download() {
    const payload = { setId: data.setId, sources: data.sources, ratings: state.ratings, notes: state.notes };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `ratings-${data.setId}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  elements.notes.addEventListener("input", () => {
    state.notes[currentCase().id] = elements.notes.value;
    persist();
  });
  elements.backButton.addEventListener("click", () => go(-1));
  elements.nextButton.addEventListener("click", () => go(1));
  elements.reviewButton.addEventListener("click", () => {
    state.revealed = true;
    state.index = 0;
    elements.resultsView.hidden = true;
    elements.rateView.hidden = false;
    renderCase();
  });
  elements.downloadButton.addEventListener("click", download);

  window.addEventListener("keydown", (event) => {
    if (elements.rateView.hidden || event.target === elements.notes || event.metaKey || event.ctrlKey) return;
    const key = event.key.toLowerCase();
    const count = currentCase().replies.length;
    if (/^[1-9]$/.test(key) && Number(key) <= count) { active = Number(key) - 1; renderCase(); return; }
    const rating = RATINGS.find((item) => item.key === key);
    if (rating) { rate(active, rating.value); return; }
    if (key === "arrowdown") { active = Math.min(count - 1, active + 1); renderCase(); }
    if (key === "arrowup") { active = Math.max(0, active - 1); renderCase(); }
    if (key === "arrowright" || key === "enter") go(1);
    if (key === "arrowleft") go(-1);
  });

  restore().then(() => {
    elements.rateView.hidden = false;
    if (doneCount() === data.cases.length) showResults();
    else renderCase();
  });
})();
