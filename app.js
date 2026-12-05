(function () {
  const state = {
    currentRole: null,
    selectedArea: "all",
    selectedOrderStatus: "all",
    phoneVerification: {
      phone: "",
      allowed: false,
      valid_number: false,
      exists_whatsapp: false,
      checking: false,
      message: "Enter a valid WhatsApp-registered phone number to start."
    },
    data: {
      catalog: [],
      customers: {},
      orders: [],
      decisions_queue: [],
      flagged_messages: [],
      chat_history: {},
      trace_calls: [],
      full_run_tokens: 0,
      latest_update_tokens: 0
    }
  };

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function getActivePhone() {
    const el = document.getElementById("phone-input");
    return el ? el.value.trim() : "+92-300-5550192";
  }

  function appendLocalChatError(message) {
    const thread = document.getElementById("chat-thread");
    const box = document.getElementById("bot-reply-text");
    if (box) box.textContent = message;
    if (thread) {
      const bubble = document.createElement("div");
      bubble.className = "chat-bubble bot";
      bubble.innerHTML = `<span class="chat-meta">SYSTEM ERROR</span><span>${escapeHtml(message)}</span>`;
      thread.appendChild(bubble);
      thread.scrollTop = thread.scrollHeight;
    }
  }

  async function refreshState() {
    try {
      const res = await fetch("/api/state");
      if (res.ok) {
        state.data = await res.json();
        renderAll();
      } else {
        appendLocalChatError(`Backend returned HTTP ${res.status}.`);
      }
    } catch (err) {
      appendLocalChatError("Backend server is not reachable. Start FastAPI with: .venv/bin/uvicorn server:app --port 8000 and open http://127.0.0.1:8000");
    }
  }

  function showBotReply(payload) {
    const box = document.getElementById("bot-reply-text");
    if (!box || !payload) return;
    const r = payload.result || {};
    const parts = [];
    if (r.pipeline) {
      const lang = (r.pipeline.language_detection && r.pipeline.language_detection.primary) || "unknown";
      parts.push(`[${String(r.pipeline.modality || "text").toUpperCase()} · LANG: ${lang}]`);
      const items = (r.pipeline.structured_extraction && r.pipeline.structured_extraction.items) || [];
      if (items.length) {
        const extractedSummary = items
          .map((it) => `${it.quantity ?? "?"} ${it.unit || ""} ${it.item}${it.brand ? ` (${it.brand})` : ""} [${Math.round((it.confidence || 0) * 100)}%]`)
          .join(", ");
        parts.push(`Extracted: ${extractedSummary}`);
      }
    }
    if (payload.transcript) parts.push(`Transcript: "${payload.transcript}"`);
    if (payload.ocr_text) parts.push(`OCR: "${payload.ocr_text}"`);
    if (r.question) parts.push(`Bot: ${r.question}`);
    if (r.order && r.order.whatsapp_summary) parts.push(`WhatsApp: ${r.order.whatsapp_summary}`);
    if (r.flagged && r.flagged.reason) parts.push(`Flagged (${r.flagged.status}): ${r.flagged.reason}`);
    if (r.decision && r.decision.question) parts.push(`Owner Queue: ${r.decision.question}`);
    box.textContent = parts.length ? parts.join(" | ") : JSON.stringify(r);
  }

  function renderPhoneVerificationBar() {
    const bar = document.getElementById("phone-verify-status");
    const pv = state.phoneVerification;
    const textInput = document.getElementById("text-input");
    const sendBtn = document.getElementById("send-msg-btn");
    const voiceBtn = document.getElementById("send-voice-btn");
    const imageBtn = document.getElementById("send-image-btn");

    const locked = !pv.allowed;
    if (textInput) {
      textInput.disabled = locked;
      textInput.placeholder = locked
        ? "Verify a valid WhatsApp number above to chat..."
        : "Type message here...";
    }
    if (sendBtn) sendBtn.disabled = locked;
    if (voiceBtn) voiceBtn.disabled = locked;
    if (imageBtn) imageBtn.disabled = locked;

    if (!bar) return;
    if (pv.checking) {
      bar.className = "phone-verify-bar checking";
      bar.textContent = "Checking phone format & WhatsApp registration via Green-API...";
      return;
    }
    if (pv.allowed) {
      bar.className = "phone-verify-bar pass";
      const extra = pv.username ? ` (${pv.username})` : "";
      bar.textContent = `1. Valid format ✓ · 2. Registered on WhatsApp ✓${extra} — Ready to chat`;
      return;
    }
    bar.className = "phone-verify-bar fail";
    const s1 = pv.valid_number ? "1. Valid format ✓" : "1. Invalid number ✗";
    const s2 = pv.exists_whatsapp ? "2. On WhatsApp ✓" : "2. WhatsApp check ✗";
    const rawMessage = pv.message || "Blocked";
    const message = /green-api|GREEN_API_ID_INSTANCE/i.test(rawMessage)
      ? "WhatsApp verification is unavailable."
      : rawMessage;
    bar.textContent = `${s1} · ${s2} — ${message}`;
  }

  async function verifyActivePhone() {
    const rawPhone = getActivePhone();
    state.phoneVerification = {
      phone: rawPhone,
      allowed: false,
      valid_number: false,
      exists_whatsapp: false,
      checking: true,
      message: "Checking..."
    };
    renderPhoneVerificationBar();

    try {
      const res = await fetch("/api/phone/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ phone: rawPhone })
      });
      if (!res.ok) {
        state.phoneVerification = {
          phone: rawPhone,
          allowed: false,
          valid_number: false,
          exists_whatsapp: false,
          checking: false,
          message: `Verification endpoint error (${res.status})`
        };
      } else {
        const data = await res.json();
        state.phoneVerification = { ...data, phone: data.normalized || rawPhone, checking: false };
        if (data.allowed && data.normalized) {
          const phoneInput = document.getElementById("phone-input");
          if (phoneInput && phoneInput.value.trim() !== data.normalized) {
            phoneInput.value = data.normalized;
          }
        }
      }
    } catch (err) {
      state.phoneVerification = {
        phone: rawPhone,
        allowed: false,
        valid_number: false,
        exists_whatsapp: false,
        checking: false,
        message: "Cannot reach backend (/api/phone/verify)."
      };
    }
    renderPhoneVerificationBar();
    renderChat();
    renderUserView();
    renderCards();
    return state.phoneVerification.allowed;
  }

  async function sendTextMessage(text) {
    if (!text) return;
    if (!state.phoneVerification.allowed) {
      const ok = await verifyActivePhone();
      if (!ok) {
        appendLocalChatError(state.phoneVerification.message || "Phone must be valid and registered on WhatsApp.");
        return;
      }
    }
    const phone = getActivePhone();
    const is_update = Boolean(document.getElementById("is-update-check")?.checked);
    const box = document.getElementById("bot-reply-text");
    const thread = document.getElementById("chat-thread");

    if (thread) {
      const userBubble = document.createElement("div");
      userBubble.className = "chat-bubble user";
      userBubble.innerHTML = `<span class="chat-meta">CUSTOMER (TEXT) · SENDING...</span><span>${escapeHtml(text)}</span>`;
      thread.appendChild(userBubble);
      thread.scrollTop = thread.scrollHeight;
    }
    if (box) box.textContent = "Processing order message...";

    try {
      const res = await fetch("/api/message", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ phone, text, is_update })
      });
      if (res.ok) {
        const json = await res.json();
        state.data = json.state;
        showBotReply(json);
        renderAll();
      } else {
        let errMsg = `Error (${res.status})`;
        try {
          const errJson = await res.json();
          errMsg = errJson.detail || errMsg;
        } catch (_) {
          errMsg = await res.text();
        }
        appendLocalChatError(errMsg);
      }
    } catch (err) {
      appendLocalChatError("Cannot reach backend (/api/message). Start the server (.venv/bin/uvicorn server:app --port 8000) and open http://127.0.0.1:8000");
    }
  }

  async function setOrderStatus(orderId, status, decisionId = null, action = "approve", learnPreference = null) {
    const res = await fetch("/api/order/status", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        order_id: orderId || "",
        status: status || "new",
        decision_id: decisionId,
        action,
        learn_preference: learnPreference
      })
    });
    if (res.ok) {
      const json = await res.json();
      state.data = json.state;
      renderAll();
    }
  }

  async function teachBotPreference(decisionId, phone) {
    const aliasEl = document.getElementById(`teach-alias-${decisionId}`);
    const skuEl = document.getElementById(`teach-sku-${decisionId}`);
    const alias = aliasEl ? aliasEl.value.trim() : "";
    const sku = skuEl ? skuEl.value : "";
    if (!alias || !sku) return;
    await setOrderStatus("", "new", decisionId, "approve", { phone, alias, sku });
  }

  async function updateCatalogItem(sku) {
    const priceEl = document.getElementById(`price-${sku}`);
    const stockEl = document.getElementById(`stock-${sku}`);
    const price = priceEl ? Number(priceEl.value) : null;
    const stock = stockEl ? Number(stockEl.value) : null;
    const res = await fetch("/api/catalog/price", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sku, price, stock })
    });
    if (res.ok) {
      const json = await res.json();
      state.data = json.state;
      renderAll();
    }
  }

  async function settleCustomerCredit(phone, amount) {
    const res = await fetch("/api/customer/payment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ phone, amount })
    });
    if (res.ok) {
      const json = await res.json();
      state.data = json.state;
      renderAll();
    }
  }

  window.handleOrderStatus = setOrderStatus;
  window.teachBotPreference = teachBotPreference;
  window.updateCatalogItem = updateCatalogItem;
  window.settleCustomerCredit = settleCustomerCredit;

  function renderHeader() {
    document.getElementById("total-run-tokens").textContent = state.data.full_run_tokens || 0;
    document.getElementById("latest-update-tokens").textContent = state.data.latest_update_tokens || 0;
  }

  function renderChat() {
    const thread = document.getElementById("chat-thread");
    const quickBar = document.getElementById("quick-replies-bar");
    if (!thread || !quickBar) return;

    const phone = getActivePhone();
    const history = (state.data.chat_history || {})[phone] || [];
    thread.innerHTML = "";
    quickBar.innerHTML = "";

    if (!history.length) {
      thread.innerHTML = `
        <div class="chat-bubble bot">
          <span class="chat-meta">BOT · READY (${escapeHtml(phone)})</span>
          <span>Assalam-o-Alaikum! Send your kiryana order in Urdu, Roman Urdu, or English (text, voice note, or photo).</span>
        </div>
      `;
      return;
    }

    history.forEach((msg) => {
      const bubble = document.createElement("div");
      bubble.className = `chat-bubble ${msg.role === "user" ? "user" : "bot"}`;
      const label = msg.role === "user"
        ? `CUSTOMER (${escapeHtml((msg.modality || "text").toUpperCase())}) · ${escapeHtml(msg.timestamp || "")}`
        : `BOT (${escapeHtml(msg.status || "reply")}) · ${escapeHtml(msg.timestamp || "")}`;
      bubble.innerHTML = `
        <span class="chat-meta">${label}</span>
        <span>${escapeHtml(msg.text)}</span>
      `;
      thread.appendChild(bubble);
    });
    thread.scrollTop = thread.scrollHeight;

    const lastMsg = history[history.length - 1];
    if (lastMsg && lastMsg.role === "bot" && Array.isArray(lastMsg.quick_replies) && lastMsg.quick_replies.length) {
      lastMsg.quick_replies.forEach((replyText) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "tab-btn active";
        btn.textContent = replyText;
        btn.onclick = () => sendTextMessage(replyText);
        quickBar.appendChild(btn);
      });
    }
  }

  function renderTabs() {
    const tabs = [
      { id: "all", label: "All Views" },
      { id: "orders", label: "Orders" },
      { id: "stock", label: "Live Stock" },
      { id: "guardrails", label: "Guardrails" },
      { id: "trace", label: "Trace" }
    ];
    const el = document.getElementById("area-tabs");
    if (!el) return;
    el.innerHTML = "";
    tabs.forEach((t) => {
      const btn = document.createElement("button");
      btn.className = `tab-btn ${state.selectedArea === t.id ? "active" : ""}`;
      btn.textContent = t.label;
      btn.onclick = () => {
        state.selectedArea = t.id;
        renderAll();
      };
      el.appendChild(btn);
    });
  }

  function renderCards() {
    const grid = document.getElementById("area-cards");
    if (!grid) return;
    grid.innerHTML = "";
    const orders = state.data.orders || [];
    const totalSales = orders.reduce((acc, o) => acc + (Number(o.total) || 0), 0);
    const lowStockCount = (state.data.catalog || []).filter((p) => Number(p.stock) <= 5).length;
    const pendingDecisions = (state.data.decisions_queue || []).length;

    const activePhone = getActivePhone();
    const cust = (state.data.customers || {})[activePhone];
    const custMetric = cust
      ? `Rs ${Number(cust.credit_balance || 0).toLocaleString()} / ${Number(cust.credit_limit || 0).toLocaleString()}`
      : "New Customer";
    const lastOrderItems = (cust && cust.last_order && cust.last_order.items) || [];
    const lastSummary = lastOrderItems.length
      ? lastOrderItems.map((i) => `${i.qty} ${i.unit} ${i.name}`).join(", ")
      : "No past orders yet";
    const prefEntries = cust && cust.preferred_items
      ? Object.entries(cust.preferred_items).map(([k, v]) => `${k}→${v}`).join(", ")
      : "None";

    const cards = [
      { title: "Active Orders", tag: "orders", metric: `${orders.length} Orders`, desc: "Tracked across new, clarification, packed & delivered." },
      { title: "Daily Sales Total", tag: "revenue", metric: `Rs ${totalSales.toLocaleString()}`, desc: "Deterministic calculation with bulk & unit rules." },
      { title: "Low / Out Stock SKUs", tag: "stock", metric: `${lowStockCount} SKUs`, desc: "Live inventory after confirmed packing." },
      { title: "Owner Decisions", tag: "queue", metric: `${pendingDecisions} Pending`, desc: "One-tap approvals, complaints & packed edit alerts." },
      {
        title: cust ? `Memory · ${cust.name}` : "Customer Memory",
        tag: "credit",
        metric: custMetric,
        desc: `Usual: ${prefEntries} | Last: ${lastSummary}`,
        settlePhone: cust && Number(cust.credit_balance || 0) > 0 ? activePhone : null,
        settleAmount: cust ? Number(cust.credit_balance || 0) : 0
      }
    ];

    cards.forEach((c) => {
      const card = document.createElement("article");
      card.className = "area-card";
      card.innerHTML = `
        <div class="top-row"><span>${escapeHtml(c.title)}</span><code>${escapeHtml(c.tag)}</code></div>
        <div class="metric">${escapeHtml(c.metric)}</div>
        <p class="muted">${escapeHtml(c.desc)}</p>
        ${c.settlePhone ? `<button class="tab-btn" type="button" onclick="window.settleCustomerCredit('${escapeHtml(c.settlePhone)}', ${c.settleAmount})">Mark Credit Paid</button>` : ""}
      `;
      grid.appendChild(card);
    });
  }

  function renderOrderFilters() {
    const el = document.getElementById("order-status-filters");
    if (!el) return;
    const statuses = ["all", "new", "needs clarification", "packed", "delivered"];
    el.innerHTML = "";
    statuses.forEach((st) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `tab-btn ${state.selectedOrderStatus === st ? "active" : ""}`;
      btn.textContent = st === "all" ? "All Statuses" : st;
      btn.onclick = () => {
        state.selectedOrderStatus = st;
        renderOrdersAndDecisions();
      };
      el.appendChild(btn);
    });
  }

  function renderOrdersAndDecisions() {
    renderOrderFilters();
    const list = document.getElementById("decisions-list");
    if (!list) return;
    document.getElementById("active-area-badge").textContent = state.selectedArea;
    list.innerHTML = "";

    const catalogOpts = (state.data.catalog || [])
      .map((p) => `<option value="${escapeHtml(p.sku)}">${escapeHtml(p.name)} (${escapeHtml(p.sku)})</option>`)
      .join("");

    (state.data.decisions_queue || []).forEach((d) => {
      const box = document.createElement("div");
      box.className = "item-box flagged";
      box.innerHTML = `
        <div class="item-meta">NEEDS YOUR DECISION · ${escapeHtml(d.type)} (${escapeHtml(d.id)})</div>
        <strong>${escapeHtml(d.question)}</strong>
        <p class="muted">From: ${escapeHtml(d.sender)} ${d.message ? `— ${escapeHtml(d.message)}` : ""}</p>
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:6px;">
          <button class="tab-btn active" type="button" onclick="window.handleOrderStatus('${escapeHtml(d.order_id || "")}', 'packed', '${escapeHtml(d.id)}', 'approve')">One-Tap Approve</button>
          <button class="tab-btn" type="button" onclick="window.handleOrderStatus('${escapeHtml(d.order_id || "")}', 'new', '${escapeHtml(d.id)}', 'reject')">Hold / Reject</button>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:6px;">
          <input id="teach-alias-${escapeHtml(d.id)}" class="inline-input" type="text" placeholder="Keyword (e.g. chawal)" style="width:140px;" />
          <select id="teach-sku-${escapeHtml(d.id)}" class="inline-input">${catalogOpts}</select>
          <button class="tab-btn" type="button" onclick="window.teachBotPreference('${escapeHtml(d.id)}', '${escapeHtml(d.sender)}')">Correct & Teach Bot</button>
        </div>
      `;
      list.appendChild(box);
    });

    const orders = (state.data.orders || []).filter((o) =>
      state.selectedOrderStatus === "all" || String(o.status).toLowerCase() === state.selectedOrderStatus
    );

    if (!orders.length && !(state.data.decisions_queue || []).length) {
      list.innerHTML = `<div class="item-box"><span class="muted">No orders matching "${escapeHtml(state.selectedOrderStatus)}".</span></div>`;
      return;
    }

    orders.slice().reverse().forEach((o) => {
      const linesHtml = (o.lines || [])
        .map((l) => `<li>${l.qty} ${escapeHtml(l.unit)} <strong>${escapeHtml(l.name)}</strong> — Rs ${l.line_total} ${l.discount_applied ? "<code>BULK</code>" : ""} ${l.changed ? "<code>UPDATED</code>" : ""}</li>`)
        .join("");
      const removedHtml = (o.removed_items && o.removed_items.length)
        ? `<p class="reason-text">Removed in v${o.version}: ${escapeHtml(o.removed_items.join(", "))}</p>`
        : "";

      const box = document.createElement("div");
      box.className = "item-box";
      box.innerHTML = `
        <div class="item-meta">${escapeHtml(o.order_id)} · v${o.version || 1} · STATUS: ${escapeHtml(String(o.status).toUpperCase())} · DELIVERY: ${escapeHtml(o.delivery_schedule || "standard")} · TOTAL: Rs ${o.total}</div>
        <strong>${escapeHtml(o.customer_name)} (${escapeHtml(o.phone)})</strong>
        <ul style="padding-left:18px;font-size:0.86rem;color:var(--text-secondary);">${linesHtml}</ul>
        ${removedHtml}
        ${o.question ? `<p class="reason-text">Clarification: ${escapeHtml(o.question)}</p>` : ""}
        <p class="muted" style="font-size:0.8rem;">WhatsApp: ${escapeHtml(o.whatsapp_summary || "")}</p>
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:6px;">
          <button class="tab-btn" type="button" onclick="window.handleOrderStatus('${escapeHtml(o.order_id)}', 'packed')">Mark Packed</button>
          <button class="tab-btn" type="button" onclick="window.handleOrderStatus('${escapeHtml(o.order_id)}', 'delivered')">Mark Delivered</button>
          <a class="tab-btn active" href="/api/export/pdf/${escapeHtml(o.order_id)}?lang=en" target="_blank">PDF (EN)</a>
          <a class="tab-btn" href="/api/export/pdf/${escapeHtml(o.order_id)}?lang=ur" target="_blank">PDF (UR)</a>
        </div>
      `;
      list.appendChild(box);
    });
  }

  function renderFlaggedAndStock() {
    const banner = document.getElementById("low-stock-banner");
    const list = document.getElementById("flagged-list");
    if (!list) return;
    list.innerHTML = "";

    const lowItems = (state.data.catalog || []).filter((p) => Number(p.stock) <= 5);
    if (banner) {
      banner.innerHTML = lowItems.length
        ? `<div class="alert-banner"><strong>Low / Out-of-Stock Alerts (${lowItems.length}):</strong> ${lowItems.map((p) => `${escapeHtml(p.name)} (${p.stock} ${escapeHtml(p.unit)})`).join(" · ")}</div>`
        : "";
    }

    if (state.selectedArea !== "stock") {
      (state.data.flagged_messages || []).slice().reverse().forEach((msg) => {
        const box = document.createElement("div");
        box.className = "item-box flagged";
        box.innerHTML = `
          <div class="item-meta">${escapeHtml(msg.status)} · ${escapeHtml(msg.sender)} (${escapeHtml(msg.id)})</div>
          <p>${escapeHtml(msg.text)}</p>
          <p class="reason-text">Reason: ${escapeHtml(msg.reason)}</p>
        `;
        list.appendChild(box);
      });
    }

    if (state.selectedArea !== "guardrails") {
      (state.data.catalog || []).forEach((prod) => {
        const isLow = Number(prod.stock) <= 5;
        const box = document.createElement("div");
        box.className = `item-box ${isLow ? "flagged" : ""}`;
        box.innerHTML = `
          <div class="item-meta">${escapeHtml(prod.sku)} · CATEGORY: ${escapeHtml(prod.category || "general")} · STOCK: ${prod.stock} ${escapeHtml(prod.unit)}</div>
          <strong>${escapeHtml(prod.name)} — Rs ${prod.price} / ${escapeHtml(prod.unit)}</strong>
          <p class="muted">Aliases: ${escapeHtml((prod.aliases || []).join(", "))}</p>
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:4px;">
            <label class="chip-label">Price:</label>
            <input id="price-${escapeHtml(prod.sku)}" class="inline-input" type="number" step="1" value="${prod.price}" style="width:86px;" />
            <label class="chip-label">Stock:</label>
            <input id="stock-${escapeHtml(prod.sku)}" class="inline-input" type="number" step="0.5" value="${prod.stock}" style="width:80px;" />
            <button class="tab-btn" type="button" onclick="window.updateCatalogItem('${escapeHtml(prod.sku)}')">Save</button>
          </div>
        `;
        list.appendChild(box);
      });
    }
  }

  function renderTrace() {
    const tbody = document.getElementById("trace-body");
    if (!tbody) return;
    tbody.innerHTML = "";
    (state.data.trace_calls || []).slice().reverse().forEach((t) => {
      const stepsHtml = (t.pipelineSteps || [])
        .map((s) => `<code>${escapeHtml(s)}</code>`)
        .join(" ");
      const flagsHtml = (t.riskFlags || [])
        .map((f) => `<span class="badge warn">${escapeHtml(f)}</span>`)
        .join(" ");
      const jsonData = t.extractedJson ? JSON.stringify(t.extractedJson, null, 2) : (t.fullOutput || t.outputPreview || "");
      const detailsHtml = jsonData
        ? `<details style="margin-top:4px;"><summary class="muted" style="cursor:pointer;">Inspect Full JSON / Output</summary><pre style="white-space:pre-wrap;font-size:0.75rem;color:var(--text-secondary);margin-top:4px;">${escapeHtml(jsonData)}</pre></details>`
        : "";
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>#${t.callNumber}${t.timestamp ? `<div class="muted" style="font-size:0.7rem;">${escapeHtml(t.timestamp)}</div>` : ""}</td>
        <td><code>${escapeHtml(t.model)}</code></td>
        <td><code>${escapeHtml(t.area)}</code></td>
        <td>
          <div><strong>In:</strong> ${escapeHtml(t.inputPreview)}</div>
          <div class="muted"><strong>Out:</strong> <code>${escapeHtml(t.outputPreview)}</code></div>
          ${stepsHtml ? `<div style="margin-top:4px;display:flex;gap:4px;flex-wrap:wrap;">${stepsHtml}</div>` : ""}
          ${flagsHtml ? `<div style="margin-top:4px;display:flex;gap:4px;flex-wrap:wrap;">${flagsHtml}</div>` : ""}
          ${detailsHtml}
        </td>
        <td><strong>${t.totalTokens}</strong> <span class="muted">(${t.inputTokens} / ${t.outputTokens})</span></td>
      `;
      tbody.appendChild(tr);
    });
  }

  function applyRoleView() {
    const gate = document.getElementById("role-gate");
    const userView = document.getElementById("user-view");
    const adminView = document.getElementById("admin-view");
    if (gate) gate.classList.toggle("hidden", state.currentRole !== null);
    if (userView) userView.classList.toggle("hidden", state.currentRole !== "user");
    if (adminView) adminView.classList.toggle("hidden", state.currentRole !== "admin");
  }

  function selectRole(role) {
    state.currentRole = role === "user" || role === "admin" ? role : null;
    const targetHash = state.currentRole ? `#${state.currentRole}` : "";
    if (window.location.hash !== targetHash) {
      history.replaceState(null, "", targetHash || window.location.pathname);
    }
    applyRoleView();
    renderAll();
    if (state.currentRole) {
      refreshState();
      if (state.currentRole === "user") {
        verifyActivePhone();
      }
    }
  }

  function syncRoleFromHash() {
    const h = (window.location.hash || "").replace("#", "").toLowerCase();
    state.currentRole = h === "user" || h === "admin" ? h : null;
    applyRoleView();
  }

  function renderUserView() {
    const phone = getActivePhone();
    const cust = (state.data.customers || {})[phone];
    const banner = document.getElementById("user-memory-banner");
    if (banner) {
      if (cust) {
        const lastItems = (cust.last_order && cust.last_order.items) || [];
        const lastText = lastItems.length
          ? lastItems.map((i) => `${i.qty} ${i.unit} ${i.name}`).join(", ")
          : "None yet";
        const prefs = cust.preferred_items
          ? Object.entries(cust.preferred_items).map(([k, v]) => `${k} → ${v}`).join(", ")
          : "None";
        banner.classList.remove("hidden");
        banner.innerHTML = `<strong>Welcome back, ${escapeHtml(cust.name)}</strong> · Credit: Rs ${Number(cust.credit_balance || 0).toLocaleString()} / ${Number(cust.credit_limit || 0).toLocaleString()} · Usual Brands: ${escapeHtml(prefs)} · Last Order: ${escapeHtml(lastText)}`;
      } else {
        banner.classList.add("hidden");
        banner.innerHTML = "";
      }
    }

    const list = document.getElementById("user-orders-list");
    if (!list) return;
    list.innerHTML = "";
    const myOrders = (state.data.orders || []).filter((o) => o.phone === phone);
    if (!myOrders.length) {
      list.innerHTML = `<div class="item-box"><span class="muted">No orders yet for ${escapeHtml(phone)}. Send a message in the chatbot to place an order!</span></div>`;
      return;
    }

    myOrders.slice().reverse().forEach((o) => {
      const linesHtml = (o.lines || [])
        .map((l) => `<li>${l.qty} ${escapeHtml(l.unit)} <strong>${escapeHtml(l.name)}</strong> — Rs ${l.line_total} ${l.changed ? "<code>UPDATED</code>" : ""}</li>`)
        .join("");
      const box = document.createElement("div");
      box.className = "item-box";
      box.innerHTML = `
        <div class="item-meta">${escapeHtml(o.order_id)} · v${o.version || 1} · STATUS: ${escapeHtml(String(o.status).toUpperCase())} · DELIVERY: ${escapeHtml(o.delivery_schedule || "standard")} · TOTAL: Rs ${o.total}</div>
        <ul style="padding-left:18px;font-size:0.86rem;color:var(--text-secondary);">${linesHtml}</ul>
        ${o.question ? `<p class="reason-text">Clarification: ${escapeHtml(o.question)}</p>` : ""}
        <p class="muted" style="font-size:0.8rem;">WhatsApp: ${escapeHtml(o.whatsapp_summary || "")}</p>
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:4px;">
          <a class="tab-btn active" href="/api/export/pdf/${escapeHtml(o.order_id)}?lang=en" target="_blank">Download PDF (EN)</a>
          <a class="tab-btn" href="/api/export/pdf/${escapeHtml(o.order_id)}?lang=ur" target="_blank">Download PDF (UR)</a>
        </div>
      `;
      list.appendChild(box);
    });
  }

  function applyViewFilter() {
    const ordersPanel = document.getElementById("orders-panel");
    const stockPanel = document.getElementById("stock-panel");
    const tracePanel = document.getElementById("trace-panel");
    const area = state.selectedArea;
    if (ordersPanel) ordersPanel.classList.toggle("hidden", area !== "all" && area !== "orders");
    if (stockPanel) stockPanel.classList.toggle("hidden", area !== "all" && area !== "stock" && area !== "guardrails");
    if (tracePanel) tracePanel.classList.toggle("hidden", area !== "all" && area !== "trace");
  }

  function renderAll() {
    applyRoleView();
    renderPhoneVerificationBar();
    renderHeader();
    renderChat();
    renderUserView();
    renderTabs();
    renderCards();
    renderOrdersAndDecisions();
    renderFlaggedAndStock();
    renderTrace();
    applyViewFilter();
  }

  const formEl = document.getElementById("msg-form");
  if (formEl) {
    formEl.addEventListener("submit", async (e) => {
      e.preventDefault();
      const inputEl = document.getElementById("text-input");
      const text = inputEl ? inputEl.value.trim() : "";
      if (!text) return;
      inputEl.value = "";
      await sendTextMessage(text);
    });
  }

  async function sendMediaUpload(endpoint, fileInputId, pendingLabel) {
    if (!state.phoneVerification.allowed) {
      const ok = await verifyActivePhone();
      if (!ok) {
        appendLocalChatError(state.phoneVerification.message || "Phone must be valid and registered on WhatsApp.");
        return;
      }
    }
    const fileInput = document.getElementById(fileInputId);
    const box = document.getElementById("bot-reply-text");
    if (!fileInput || !fileInput.files.length) {
      if (box) box.textContent = "Please choose a file first.";
      return;
    }
    if (box) box.textContent = pendingLabel;
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    fd.append("phone", getActivePhone());
    fd.append("is_update", String(Boolean(document.getElementById("is-update-check")?.checked)));
    try {
      const res = await fetch(endpoint, { method: "POST", body: fd });
      if (res.ok) {
        const json = await res.json();
        state.data = json.state;
        showBotReply(json);
        renderAll();
      } else {
        const errText = await res.text();
        appendLocalChatError(`Upload error (${res.status}): ${errText}`);
      }
    } catch (err) {
      appendLocalChatError("Cannot reach backend for upload. Make sure FastAPI is running on http://127.0.0.1:8000");
    }
  }

  const voiceBtn = document.getElementById("send-voice-btn");
  if (voiceBtn) {
    voiceBtn.addEventListener("click", () => sendMediaUpload("/api/voice", "voice-file", "Transcribing voice note..."));
  }

  const imageBtn = document.getElementById("send-image-btn");
  if (imageBtn) {
    imageBtn.addEventListener("click", () => sendMediaUpload("/api/image", "image-file", "Scanning handwritten list..."));
  }

  const resetBtn = document.getElementById("reset-btn");
  if (resetBtn) {
    resetBtn.addEventListener("click", async () => {
      const res = await fetch("/api/reset", { method: "POST" });
      if (res.ok) {
        const json = await res.json();
        state.data = json.state;
        renderAll();
      }
    });
  }

  let phoneDebounceTimer = null;
  const phoneEl = document.getElementById("phone-input");
  if (phoneEl) {
    phoneEl.addEventListener("input", () => {
      state.phoneVerification = {
        phone: getActivePhone(),
        allowed: false,
        valid_number: false,
        exists_whatsapp: false,
        checking: true,
        message: "Verifying..."
      };
      renderPhoneVerificationBar();
      renderCards();
      renderChat();
      renderUserView();
      clearTimeout(phoneDebounceTimer);
      phoneDebounceTimer = setTimeout(() => verifyActivePhone(), 500);
    });
  }

  document.getElementById("verify-phone-btn")?.addEventListener("click", () => verifyActivePhone());

  document.getElementById("choose-user-btn")?.addEventListener("click", () => selectRole("user"));
  document.getElementById("choose-admin-btn")?.addEventListener("click", () => selectRole("admin"));
  document.querySelectorAll(".switch-role-btn").forEach((btn) => {
    btn.addEventListener("click", () => selectRole(null));
  });
  document.querySelectorAll(".goto-admin-btn").forEach((btn) => {
    btn.addEventListener("click", () => selectRole("admin"));
  });
  document.querySelectorAll(".goto-user-btn").forEach((btn) => {
    btn.addEventListener("click", () => selectRole("user"));
  });
  window.addEventListener("hashchange", () => {
    syncRoleFromHash();
    renderAll();
  });

  document.querySelectorAll(".sample-chip[data-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const inputEl = document.getElementById("text-input");
      if (!inputEl) return;
      inputEl.value = btn.getAttribute("data-sample") || "";
      inputEl.focus();
    });
  });

  syncRoleFromHash();
  renderAll();
  refreshState();
  if (state.currentRole === "user") {
    verifyActivePhone();
  }
})();
