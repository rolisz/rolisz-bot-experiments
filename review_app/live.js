(() => {
  const MODES = [
    ["off", "Off"],
    ["local", "Local"],
    ["luna", "Luna"],
    ["luna_shadow", "Luna + Shadow"],
  ];

  const state = {
    tab: "workspace",
    sidebarFilter: "active",
    sidebarSearch: "",
    contactSearch: "",
    includeGroups: false,
    showShadow: true,
    showAllDrafts: true,
    contacts: [],
    drafts: [],
    selectedJid: null,
    selectedDraftId: null,
    contextByJid: {},
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => {
      el.hidden = true;
    }, 2400);
  }

  function escapeHtml(text) {
    return String(text ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function formatTime(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function renderStats(stats) {
    if (!stats) return;
    $("statEnabled").textContent = stats.enabledContacts ?? 0;
    $("statPending").textContent = stats.pendingDrafts ?? 0;
    $("statAccepted").textContent = stats.accepted ?? 0;
    $("statEdited").textContent = stats.edited ?? 0;
    $("statDpo").textContent = stats.dpoReady ?? 0;
    $("navDpoCount").textContent = stats.dpoReady ?? 0;
  }

  function renderStatus(status) {
    const pill = $("statusPill");
    const alert = $("dbAlert");
    if (status.connected) {
      pill.innerHTML = `<span style="background: var(--green)"></span> Watching WhatsApp`;
      alert.hidden = true;
    } else {
      pill.innerHTML = `<span style="background: var(--orange)"></span> DB disconnected`;
      alert.hidden = false;
      alert.textContent = `Could not read WhatsApp DB: ${status.lastError || "check Full Disk Access"}`;
    }
    renderStats(status.stats);
  }

  function draftsForChat(jid) {
    return state.drafts.filter(
      (d) =>
        d.chatJid === jid &&
        d.status !== "dismissed" &&
        (state.showAllDrafts || d.status !== "superseded") &&
        (state.showShadow || !d.isShadow)
    );
  }

  function hasPendingDraft(jid) {
    return state.drafts.some((d) => d.chatJid === jid && d.status === "pending" && !d.isShadow);
  }

  async function loadContacts() {
    const data = await api(`/api/contacts?include_groups=${state.includeGroups ? 1 : 0}`);
    state.contacts = data.contacts || [];
    if (data.dbError) {
      $("dbAlert").hidden = false;
      $("dbAlert").textContent = `WhatsApp DB error: ${data.dbError}`;
    }
    // Auto-select the first chat with a pending draft, or first enabled chat, or first chat.
    if (!state.selectedJid && state.contacts.length) {
      const pending = state.contacts.find((c) => hasPendingDraft(c.jid));
      const enabled = state.contacts.find((c) => c.mode && c.mode !== "off");
      state.selectedJid = (pending || enabled || state.contacts[0]).jid;
      await loadContext(state.selectedJid);
    }
    renderSidebar();
    renderStage();
    renderContactsTab();
  }

  async function loadDrafts() {
    const data = await api(`/api/drafts?include_shadow=1&limit=120`);
    state.drafts = data.drafts || [];
    renderStats(data.stats);
    renderSidebar();
    renderStage();
    renderRlhf();
  }

  async function loadContext(jid) {
    if (!jid) return;
    try {
      const data = await api(`/api/contacts/context?jid=${encodeURIComponent(jid)}&limit=20`);
      state.contextByJid[jid] = data.context || [];
    } catch {
      // Fallback to latest draft context if DB isn't readable.
      const latest = state.drafts.find((d) => d.chatJid === jid && d.context?.length);
      if (latest) state.contextByJid[jid] = latest.context;
    }
    if (state.selectedJid === jid) {
      renderMessages();
    }
  }

  function renderSidebar() {
    const list = $("sidebarList");
    const q = state.sidebarSearch.trim().toLowerCase();
    let items = state.contacts.filter((c) => {
      if (q && !(c.name || "").toLowerCase().includes(q) && !(c.jid || "").toLowerCase().includes(q)) {
        return false;
      }
      if (state.sidebarFilter === "active") {
        return (c.mode && c.mode !== "off") || draftsForChat(c.jid).length > 0;
      }
      return true;
    });

    // Fallback to all contacts if none enabled yet.
    if (!items.length && state.sidebarFilter === "active" && !q) {
      items = state.contacts.slice(0, 25);
    }

    // Sort: pending drafts first, then enabled, then most recent.
    items.sort((a, b) => {
      const ap = hasPendingDraft(a.jid) ? 1 : 0;
      const bp = hasPendingDraft(b.jid) ? 1 : 0;
      if (ap !== bp) return bp - ap;
      const ae = a.mode && a.mode !== "off" ? 1 : 0;
      const be = b.mode && b.mode !== "off" ? 1 : 0;
      if (ae !== be) return be - ae;
      return (b.lastMessageAt || "").localeCompare(a.lastMessageAt || "");
    });

    if (!items.length) {
      list.innerHTML = `<div class="empty-state">No chats match.</div>`;
      return;
    }

    list.innerHTML = items
      .map((c) => {
        const pending = hasPendingDraft(c.jid);
        const latestDraft = draftsForChat(c.jid)[0];
        const modeBadge =
          c.mode && c.mode !== "off"
            ? `<span class="badge ${c.mode === "local" ? "local" : "luna"}">${escapeHtml(c.mode === "luna_shadow" ? "Luna+S" : c.mode)}</span>`
            : "";
        const preview = latestDraft && latestDraft.status === "pending"
          ? `Draft: ${latestDraft.draftText}`
          : (c.lastMessageText || c.jid);
        return `
          <button type="button" class="sidebar-item ${c.jid === state.selectedJid ? "selected" : ""}" data-select-jid="${escapeHtml(c.jid)}">
            <div class="sidebar-item-top">
              <span class="sidebar-item-name">
                ${pending ? `<span class="pending-dot" title="Pending draft"></span>` : ""}
                ${escapeHtml(c.name)}
              </span>
              ${modeBadge}
            </div>
            <div class="sidebar-item-preview">${escapeHtml(preview)}</div>
          </button>
        `;
      })
      .join("");
  }

  function formatDateHeader(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    const now = new Date();
    const sameDay = d.toDateString() === now.toDateString();
    const yesterday = new Date(now);
    yesterday.setDate(now.getDate() - 1);
    const timePart = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    if (sameDay) return `Today · ${timePart}`;
    if (d.toDateString() === yesterday.toDateString()) return `Yesterday · ${timePart}`;
    const datePart = d.toLocaleDateString([], { weekday: "short", day: "numeric", month: "short", year: d.getFullYear() === now.getFullYear() ? undefined : "numeric" });
    return `${datePart} · ${timePart}`;
  }

  function renderMessages() {
    const container = $("chatMessages");
    const contact = state.contacts.find((c) => c.jid === state.selectedJid);
    if (!contact) return;
    const messages = state.contextByJid[contact.jid] || [];
    if (!messages.length) {
      container.innerHTML = `<div class="empty-state">No messages loaded for ${escapeHtml(contact.name)}.</div>`;
      return;
    }

    const html = [];
    let prevDate = null;
    for (const msg of messages) {
      let content = String(msg.content || "");
      const msgDate = msg.timestamp ? new Date(msg.timestamp) : null;
      const validDate = msgDate && !Number.isNaN(msgDate.getTime()) ? msgDate : null;

      if (validDate) {
        const diffHours = prevDate ? (validDate - prevDate) / 3600000 : Infinity;
        if (!prevDate || validDate.toDateString() !== prevDate.toDateString() || diffHours >= 2) {
          html.push(`<div class="gap-pill">${escapeHtml(formatDateHeader(msg.timestamp))}</div>`);
        }
        prevDate = validDate;
      } else {
        const gapMatch = content.match(/^(\[[^\]]+later\])\n([\s\S]*)$/);
        if (gapMatch) {
          html.push(`<div class="gap-pill">${escapeHtml(gapMatch[1])}</div>`);
          content = gapMatch[2];
        }
      }

      const isMe = msg.role === "assistant";
      const timeSuffix = validDate ? ` · ${formatTime(msg.timestamp)}` : "";
      html.push(`
        <div class="bubble-row ${isMe ? "from-me" : "from-other"}">
          <span class="bubble-sender">${escapeHtml(isMe ? "Roland" : contact.name)}${escapeHtml(timeSuffix)}</span>
          <div class="bubble">${escapeHtml(content)}</div>
        </div>
      `);
    }
    container.innerHTML = html.join("");
    container.scrollTop = container.scrollHeight;
  }

  function renderProposals(contact) {
    const strip = $("proposalsStrip");
    const meta = $("proposalMeta");
    const composer = $("composerInput");
    const chatDrafts = draftsForChat(contact.jid);
    const pending = chatDrafts.filter((d) => d.status === "pending");
    const visible = state.showAllDrafts
      ? chatDrafts.slice(0, 20)
      : (pending.length ? pending : chatDrafts.slice(0, 2));

    if (!visible.length) {
      meta.textContent = contact.mode === "off"
        ? "Turn on Local or Luna above to auto-draft"
        : "Waiting for next message (or click Draft now)";
      strip.innerHTML = `<div class="empty-state" style="padding: 14px;">No proposed replies yet for ${escapeHtml(contact.name)}.</div>`;
      return;
    }

    // Auto-select the first visible draft if none selected for this chat.
    if (!visible.some((d) => d.id === state.selectedDraftId)) {
      state.selectedDraftId = visible[0].id;
      composer.value = visible[0].draftText || "";
    }

    meta.textContent = `${pending.length} pending · ${chatDrafts.length} generated · hover/click "What model saw" to inspect`;

    strip.innerHTML = visible
      .map((d) => {
        const selected = d.id === state.selectedDraftId;
        const statusBadge = d.outcome
          ? `<span class="badge ${escapeHtml(d.outcome)}">${escapeHtml(d.outcome)}</span>`
          : d.status === "superseded"
            ? `<span class="badge">earlier</span>`
            : `<span class="badge">pending</span>`;
        const shotCount = d.prompt?.retrievedCount;
        const inspectLabel = shotCount != null ? `Prompt (${shotCount} shots)` : "What model saw";
        return `
          <article class="proposal-card ${selected ? "selected" : ""} ${d.isShadow ? "is-shadow" : ""}" data-pick-draft="${d.id}">
            <div class="proposal-card-top">
              <div>
                <span class="badge ${d.source === "local" ? "local" : "luna"}">${escapeHtml(d.source)}${d.isShadow ? " · shadow" : ""}</span>
                ${statusBadge}
              </div>
              <span class="muted-note">${escapeHtml(formatTime(d.createdAt))}</span>
            </div>
            <div class="proposal-text">${escapeHtml(d.draftText)}</div>
            <div class="proposal-card-foot">
              <button type="button" class="inspect-pill" data-inspect-draft="${d.id}">${escapeHtml(inspectLabel)}</button>
              <div>
                <button type="button" class="tiny-link" data-action="feedback" data-id="${d.id}" data-feedback="off_screen">Off-screen</button>
                ${d.status === "pending" ? `<button type="button" class="tiny-link" data-action="feedback" data-id="${d.id}" data-feedback="dismissed">Dismiss</button>` : ""}
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderStage() {
    const contact = state.contacts.find((c) => c.jid === state.selectedJid);
    if (!contact) {
      $("stageEmpty").hidden = false;
      $("stageActive").hidden = true;
      return;
    }
    $("stageEmpty").hidden = true;
    $("stageActive").hidden = false;

    $("stageName").textContent = contact.name;
    $("stageSub").textContent = contact.isGroup ? "Group chat" : `${contact.messageCount || 0} messages`;
    $("stageNotify").checked = Boolean(contact.notify);
    $("stageNotify").disabled = contact.mode === "off";
    $("stageDraftNow").disabled = contact.mode === "off";
    $("regenerateBtn").disabled = contact.mode === "off";

    const noteInput = $("stageStyleNote");
    if (document.activeElement !== noteInput) {
      noteInput.value = contact.styleNote || "";
    }

    const profileBtn = $("toggleProfileBtn");
    const hasProfile = Boolean((contact.profileText || "").trim());
    profileBtn.classList.toggle("has-profile", hasProfile);
    profileBtn.textContent = hasProfile ? "Profile ✓" : "Profile";
    $("profileUpdatedMeta").textContent = contact.profileUpdatedAt
      ? `Updated ${formatDateHeader(contact.profileUpdatedAt)}`
      : "Not generated yet · auto-refreshes daily once enabled";
    const profileArea = $("profileTextarea");
    if (document.activeElement !== profileArea) {
      profileArea.value = contact.profileText || "";
    }
    const pSource = contact.profileSource || "local";
    document.querySelectorAll("[data-profile-source]").forEach((btn) => {
      const val = btn.dataset.profileSource;
      btn.classList.toggle("selected", val === pSource);
      btn.dataset.mode = val;
    });

    $("stageModeGroup").innerHTML = MODES.map(
      ([val, label]) =>
        `<button type="button" class="mode-btn ${contact.mode === val ? "selected" : ""}" data-action="set-mode" data-jid="${escapeHtml(contact.jid)}" data-mode="${val}">${label}</button>`
    ).join("");

    renderMessages();
    renderProposals(contact);
  }

  function renderContactsTab() {
    const container = $("contactsList");
    const q = state.contactSearch.trim().toLowerCase();
    const filtered = state.contacts.filter((c) => {
      if (!q) return true;
      return (c.name || "").toLowerCase().includes(q) || (c.jid || "").toLowerCase().includes(q);
    });
    if (!filtered.length) {
      container.innerHTML = `<div class="empty-state">No matching contacts found.</div>`;
      return;
    }
    container.innerHTML = filtered
      .map((c) => {
        const isActive = c.mode && c.mode !== "off";
        const modeButtons = MODES.map(
          ([val, label]) =>
            `<button type="button" class="mode-btn ${c.mode === val ? "selected" : ""}" data-action="set-mode" data-jid="${escapeHtml(c.jid)}" data-mode="${val}">${label}</button>`
        ).join("");
        return `
          <article class="contact-row ${isActive ? "active-mode" : ""}">
            <div class="contact-meta">
              <h3>${escapeHtml(c.name)} ${c.isGroup ? `<span class="badge">Group</span>` : ""}</h3>
              <div class="contact-preview">${escapeHtml(c.lastMessageText || c.jid)}</div>
            </div>
            <div class="contact-controls">
              <div class="mode-group">${modeButtons}</div>
              <label class="toggle-chip">
                <input type="checkbox" data-action="toggle-notify" data-jid="${escapeHtml(c.jid)}" ${c.notify ? "checked" : ""} ${!isActive ? "disabled" : ""} />
                <span>Notify</span>
              </label>
              <button type="button" class="pill-button" data-open-chat="${escapeHtml(c.jid)}">Open chat</button>
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderRlhf() {
    const container = $("rlhfList");
    const resolved = state.drafts.filter((d) => d.status === "sent");
    if (!resolved.length) {
      container.innerHTML = `<div class="empty-state">No resolved (draft → sent) pairs yet. Reply to any drafted chat in WhatsApp and it will appear here automatically.</div>`;
      return;
    }
    container.innerHTML = resolved
      .map((d) => {
        const pct = d.similarity != null ? ` (${Math.round(d.similarity * 100)}%)` : "";
        return `
          <article class="draft-card">
            <div class="draft-header">
              <div class="draft-title">
                <strong>${escapeHtml(d.chatName)}</strong>
                <span class="badge ${d.source === "local" ? "local" : "luna"}">${escapeHtml(d.source)}${d.isShadow ? " · shadow" : ""}</span>
                <span class="badge ${escapeHtml(d.outcome || "")}">${escapeHtml(d.outcome || "")}${pct}</span>
                ${d.userFeedback === "off_screen" ? `<span class="badge">off-screen (excluded)</span>` : ""}
              </div>
              <span class="muted-note">${escapeHtml(formatTime(d.sentAt || d.createdAt))}</span>
            </div>
            <div class="draft-reply-box">${escapeHtml(d.draftText)}</div>
            <div class="sent-compare"><small>What you actually sent</small>${escapeHtml(d.sentText || "")}</div>
            <div class="draft-actions">
              <button type="button" class="inspect-pill" data-inspect-draft="${d.id}">What model saw</button>
              <button type="button" class="pill-button" data-open-chat="${escapeHtml(d.chatJid)}">Open chat</button>
              <button type="button" class="pill-button" data-action="feedback" data-id="${d.id}" data-feedback="off_screen">Mark off-screen</button>
            </div>
          </article>
        `;
      })
      .join("");
  }

  function switchTab(tab) {
    state.tab = tab;
    document.querySelectorAll(".live-nav .workspace-button").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tab);
    });
    $("tabWorkspace").hidden = tab !== "workspace";
    $("tabContacts").hidden = tab !== "contacts";
    $("tabRlhf").hidden = tab !== "rlhf";
  }

  async function selectChat(jid) {
    state.selectedJid = jid;
    state.selectedDraftId = null;
    $("composerInput").value = "";
    renderSidebar();
    renderStage();
    await loadContext(jid);
  }

  async function savePolicy(contact, overrides = {}) {
    const payload = {
      jid: contact.jid,
      name: contact.name,
      isGroup: contact.isGroup,
      mode: overrides.mode ?? contact.mode,
      notify: overrides.notify ?? contact.notify,
      styleNote: overrides.styleNote ?? contact.styleNote ?? "",
    };
    const res = await api("/api/contacts/policy", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    Object.assign(contact, res.policy);
    renderStats(res.stats);
    renderSidebar();
    renderStage();
    renderContactsTab();
    showToast(`${contact.name}: ${contact.mode}`);
  }

  async function triggerDraftForSelected() {
    const contact = state.contacts.find((c) => c.jid === state.selectedJid);
    if (!contact || contact.mode === "off") return;
    const btn = $("stageDraftNow");
    btn.disabled = true;
    btn.textContent = "Drafting…";
    try {
      await api("/api/drafts/trigger", {
        method: "POST",
        body: JSON.stringify({ jid: contact.jid }),
      });
      await Promise.all([loadContext(contact.jid), loadDrafts()]);
      showToast(`Draft ready for ${contact.name}`);
    } catch (err) {
      showToast(`Error: ${err.message}`);
    } finally {
      btn.disabled = contact.mode === "off";
      btn.textContent = "Draft now";
    }
  }

  async function copyComposer(openWhatsApp) {
    const text = $("composerInput").value.trim();
    if (!text) {
      showToast("Nothing to copy yet");
      return;
    }
    await api("/api/drafts/copy", {
      method: "POST",
      body: JSON.stringify({ text, openWhatsApp }),
    });
    showToast(openWhatsApp ? "Copied & opened WhatsApp" : "Copied to clipboard");
  }

  document.addEventListener("click", async (event) => {
    const tabBtn = event.target.closest("[data-tab]");
    if (tabBtn) {
      switchTab(tabBtn.dataset.tab);
      return;
    }

    const filterBtn = event.target.closest("[data-filter]");
    if (filterBtn) {
      state.sidebarFilter = filterBtn.dataset.filter;
      document.querySelectorAll("[data-filter]").forEach((b) =>
        b.classList.toggle("active", b.dataset.filter === state.sidebarFilter)
      );
      renderSidebar();
      return;
    }

    const openChatBtn = event.target.closest("[data-open-chat]");
    if (openChatBtn) {
      switchTab("workspace");
      await selectChat(openChatBtn.dataset.openChat);
      return;
    }

    const selectBtn = event.target.closest("[data-select-jid]");
    if (selectBtn) {
      await selectChat(selectBtn.dataset.selectJid);
      return;
    }

    const actionEl = event.target.closest("[data-action]");
    if (actionEl) {
      event.stopPropagation();
      const action = actionEl.dataset.action;
      try {
        if (action === "set-mode") {
          const contact = state.contacts.find((c) => c.jid === actionEl.dataset.jid);
          if (contact) await savePolicy(contact, { mode: actionEl.dataset.mode });
        } else if (action === "feedback") {
          await api("/api/drafts/feedback", {
            method: "POST",
            body: JSON.stringify({ id: Number(actionEl.dataset.id), feedback: actionEl.dataset.feedback }),
          });
          await loadDrafts();
          showToast("Saved");
        }
      } catch (err) {
        showToast(`Error: ${err.message}`);
      }
      return;
    }

    const profileSrcBtn = event.target.closest("[data-profile-source]");
    if (profileSrcBtn) {
      const contact = state.contacts.find((c) => c.jid === state.selectedJid);
      if (contact) {
        try {
          const res = await api("/api/contacts/profile", {
            method: "POST",
            body: JSON.stringify({
              jid: contact.jid,
              name: contact.name,
              isGroup: contact.isGroup,
              profileSource: profileSrcBtn.dataset.profileSource,
            }),
          });
          Object.assign(contact, res.policy);
          renderStage();
          showToast(`Profile builder for ${contact.name}: ${contact.profileSource}`);
        } catch (err) {
          showToast(`Error: ${err.message}`);
        }
      }
      return;
    }

    const inspectBtn = event.target.closest("[data-inspect-draft]");
    if (inspectBtn) {
      event.stopPropagation();
      hideHoverPopover();
      openInspector(Number(inspectBtn.dataset.inspectDraft));
      return;
    }

    const pickCard = event.target.closest("[data-pick-draft]");
    if (pickCard) {
      const id = Number(pickCard.dataset.pickDraft);
      const draft = state.drafts.find((d) => d.id === id);
      if (draft) {
        state.selectedDraftId = id;
        $("composerInput").value = draft.draftText || "";
        $("composerInput").focus();
        renderStage();
      }
    }
  });

  document.addEventListener("change", async (event) => {
    const el = event.target;
    if (el.dataset.action === "toggle-notify") {
      const contact = state.contacts.find((c) => c.jid === el.dataset.jid);
      if (contact) await savePolicy(contact, { notify: el.checked });
    }
  });

  $("stageNotify").addEventListener("change", async (e) => {
    const contact = state.contacts.find((c) => c.jid === state.selectedJid);
    if (contact) await savePolicy(contact, { notify: e.target.checked });
  });
  $("stageSaveNote").addEventListener("click", async () => {
    const contact = state.contacts.find((c) => c.jid === state.selectedJid);
    if (contact) await savePolicy(contact, { styleNote: $("stageStyleNote").value });
  });
  $("toggleProfileBtn").addEventListener("click", () => {
    $("profileDrawer").hidden = !$("profileDrawer").hidden;
  });
  $("saveProfileBtn").addEventListener("click", async () => {
    const contact = state.contacts.find((c) => c.jid === state.selectedJid);
    if (!contact) return;
    try {
      const res = await api("/api/contacts/profile", {
        method: "POST",
        body: JSON.stringify({
          jid: contact.jid,
          name: contact.name,
          isGroup: contact.isGroup,
          profileText: $("profileTextarea").value,
        }),
      });
      Object.assign(contact, res.policy);
      renderStage();
      showToast(`Saved profile for ${contact.name}`);
    } catch (err) {
      showToast(`Error: ${err.message}`);
    }
  });
  $("refreshProfileBtn").addEventListener("click", async () => {
    const contact = state.contacts.find((c) => c.jid === state.selectedJid);
    if (!contact) return;
    const btn = $("refreshProfileBtn");
    btn.disabled = true;
    btn.textContent = "Building profile…";
    try {
      const res = await api("/api/contacts/profile/refresh", {
        method: "POST",
        body: JSON.stringify({
          jid: contact.jid,
          profileSource: contact.profileSource || "local",
        }),
      });
      Object.assign(contact, res.policy);
      $("profileTextarea").value = contact.profileText || "";
      renderStage();
      showToast(`Updated profile for ${contact.name}`);
    } catch (err) {
      showToast(`Error: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Build / Refresh with AI";
    }
  });
  $("stageDraftNow").addEventListener("click", triggerDraftForSelected);
  $("regenerateBtn").addEventListener("click", triggerDraftForSelected);
  $("copyOnlyBtn").addEventListener("click", () => copyComposer(false));
  $("copyOpenBtn").addEventListener("click", () => copyComposer(true));
  $("composerInput").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      copyComposer(true);
    }
  });

  $("sidebarSearch").addEventListener("input", (e) => {
    state.sidebarSearch = e.target.value;
    renderSidebar();
  });
  $("contactSearch").addEventListener("input", (e) => {
    state.contactSearch = e.target.value;
    renderContactsTab();
  });
  $("includeGroupsToggle").addEventListener("change", (e) => {
    state.includeGroups = e.target.checked;
    loadContacts();
  });
  function showHoverPopover(draftId, anchorEl) {
    const draft = state.drafts.find((d) => d.id === draftId);
    if (!draft) return;
    const pop = $("hoverPopover");
    const turns = (draft.context || []).slice(-6);
    const shotInfo = draft.prompt
      ? `${draft.prompt.retrievedCount ?? 0} retrieved few-shots · ${draft.context?.length ?? 0} live turns`
      : `${draft.context?.length ?? 0} live turns`;
    const turnsHtml = turns
      .map((t) => {
        const who = t.role === "assistant" ? "Roland" : draft.chatName;
        const snippet = String(t.content || "").slice(0, 140);
        return `<div class="hover-turn"><strong>${escapeHtml(who)}:</strong>${escapeHtml(snippet)}</div>`;
      })
      .join("");
    pop.innerHTML = `
      <div class="hover-popover-head">
        <span>What ${escapeHtml(draft.model)} saw</span>
        <span>${escapeHtml(shotInfo)}</span>
      </div>
      <div class="hover-popover-body">${turnsHtml || `<span class="muted-note">No context recorded.</span>`}</div>
      <div class="hover-popover-foot">Click to open full prompt (system instructions + few-shots)</div>
    `;
    pop.hidden = false;
    const rect = anchorEl.getBoundingClientRect();
    const popRect = pop.getBoundingClientRect();
    let top = rect.top - popRect.height - 10;
    if (top < 12) top = rect.bottom + 10;
    let left = rect.left;
    if (left + popRect.width > window.innerWidth - 16) {
      left = window.innerWidth - popRect.width - 16;
    }
    pop.style.top = `${Math.max(12, top)}px`;
    pop.style.left = `${Math.max(12, left)}px`;
  }

  function hideHoverPopover() {
    $("hoverPopover").hidden = true;
  }

  function openInspector(draftId) {
    const draft = state.drafts.find((d) => d.id === draftId);
    if (!draft) return;
    $("inspectorTitle").textContent = `Prompt for ${draft.chatName} (${draft.source} · ${draft.model})`;
    const shotCount = draft.prompt?.retrievedCount;
    $("inspectorSub").textContent = `${formatTime(draft.createdAt)} · ${draft.context?.length ?? 0} live turns${shotCount != null ? ` · ${shotCount} few-shot examples` : ""}`;

    const sections = [];
    if (draft.prompt?.instructions) {
      sections.push(`
        <details class="inspector-section" open>
          <summary>System prompt</summary>
          <pre class="inspector-pre">${escapeHtml(draft.prompt.instructions)}</pre>
        </details>
      `);
    }
    if (Array.isArray(draft.prompt?.messages) && draft.prompt.messages.length) {
      const msgs = draft.prompt.messages;
      msgs.forEach((m, idx) => {
        const isLast = idx === msgs.length - 1;
        const label = isLast ? "Live conversation sent to model" : `Few-shot example ${idx + 1}`;
        sections.push(`
          <details class="inspector-section" ${isLast ? "open" : ""}>
            <summary>${escapeHtml(label)}</summary>
            <pre class="inspector-pre">${escapeHtml(m.content || "")}</pre>
          </details>
        `);
      });
    } else {
      const fallback = (draft.context || [])
        .map((t) => {
          const ts = t.timestamp ? `[${formatDateHeader(t.timestamp)}] ` : "";
          return `${ts}${t.role === "assistant" ? "Roland" : draft.chatName}: ${t.content}`;
        })
        .join("\n\n");
      sections.push(`
        <section class="inspector-section">
          <h4>System prompt &amp; few-shots</h4>
          <p class="muted-note" style="margin: 0;">This draft was generated before full prompt logging was enabled (or before the server was restarted). Click <strong>Regenerate</strong> to capture the exact system prompt and retrieved few-shot examples.</p>
        </section>
        <section class="inspector-section">
          <h4>Live conversation context</h4>
          <pre class="inspector-pre">${escapeHtml(fallback || "(no context captured)")}</pre>
        </section>
      `);
    }
    sections.push(`
      <section class="inspector-section">
        <h4>Model reply</h4>
        <pre class="inspector-pre">${escapeHtml(draft.draftText || "")}</pre>
      </section>
    `);
    if (draft.sentText) {
      sections.push(`
        <section class="inspector-section">
          <h4>What you actually sent (${escapeHtml(draft.outcome || "sent")})</h4>
          <pre class="inspector-pre">${escapeHtml(draft.sentText)}</pre>
        </section>
      `);
    }
    $("inspectorBody").innerHTML = sections.join("");
    $("inspectorModal").hidden = false;
  }

  function closeInspector() {
    $("inspectorModal").hidden = true;
  }

  document.addEventListener("mouseover", (event) => {
    const btn = event.target.closest("[data-inspect-draft]");
    if (btn) showHoverPopover(Number(btn.dataset.inspectDraft), btn);
  });
  document.addEventListener("mouseout", (event) => {
    const btn = event.target.closest("[data-inspect-draft]");
    if (btn && !btn.contains(event.relatedTarget)) hideHoverPopover();
  });
  $("closeInspectorBtn").addEventListener("click", closeInspector);
  $("inspectorModal").addEventListener("click", (e) => {
    if (e.target === $("inspectorModal")) closeInspector();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("inspectorModal").hidden) closeInspector();
  });

  $("showAllDraftsToggle").addEventListener("change", (e) => {
    state.showAllDrafts = e.target.checked;
    renderStage();
  });
  $("showShadowToggle").addEventListener("change", (e) => {
    state.showShadow = e.target.checked;
    renderStage();
  });
  $("testNotifyBtn").addEventListener("click", async () => {
    try {
      await api("/api/notify/test", { method: "POST", body: "{}" });
      showToast("Sent test macOS notification");
    } catch (err) {
      showToast(`Error: ${err.message}`);
    }
  });

  function connectEvents() {
    const es = new EventSource("/api/events");
    es.addEventListener("status", (e) => renderStatus(JSON.parse(e.data)));
    es.addEventListener("draft_created", async (e) => {
      const draft = JSON.parse(e.data);
      await loadDrafts();
      if (draft.chatJid === state.selectedJid) {
        state.selectedDraftId = draft.id;
        $("composerInput").value = draft.draftText || "";
        await loadContext(draft.chatJid);
      }
      showToast(`New draft for ${draft.chatName}`);
    });
    es.addEventListener("draft_resolved", async (e) => {
      const draft = JSON.parse(e.data);
      await loadDrafts();
      if (draft.chatJid === state.selectedJid) {
        await loadContext(draft.chatJid);
      }
      showToast(`Logged ${draft.outcome} reply for ${draft.chatName}`);
    });
    es.addEventListener("shadow_draft_created", () => loadDrafts());
    es.addEventListener("policy_updated", (e) => {
      const policy = JSON.parse(e.data);
      const contact = state.contacts.find((c) => c.jid === policy.jid);
      if (contact) {
        Object.assign(contact, policy);
        renderSidebar();
        renderStage();
      }
    });
    es.addEventListener("draft_error", (e) => {
      const info = JSON.parse(e.data);
      showToast(`Draft error (${info.chatName}): ${info.error}`);
    });
  }

  async function init() {
    connectEvents();
    await loadDrafts();
    await loadContacts();
  }

  init();
})();
