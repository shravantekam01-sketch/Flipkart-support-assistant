const messages = document.querySelector("#messages");

function addMessage(role, content, meta = null) {
  const item = document.createElement("div");
  item.className = `message ${role}`;
  const body = document.createElement("div");
  body.className = "message-body";
  body.textContent = content;
  item.appendChild(body);
  if (meta) {
    const footer = document.createElement("div");
    footer.className = "message-meta";
    footer.innerHTML = `<span>${meta.source}</span><span>${meta.confidence}</span>`;
    item.appendChild(footer);
  }
  messages.appendChild(item);
  messages.scrollTop = messages.scrollHeight;
  return item;
}

function addTypingIndicator() {
  const item = document.createElement("div");
  item.className = "message assistant typing-message";
  item.innerHTML = '<div class="typing-dots"><span></span><span></span><span></span></div>';
  messages.appendChild(item);
  messages.scrollTop = messages.scrollHeight;
  return item;
}

function showJson(selector, payload) {
  document.querySelector(selector).textContent = JSON.stringify(payload, null, 2);
}

function renderToolResult(selector, payload, type) {
  const target = document.querySelector(selector);
  if (payload.error) {
    target.className = "result-card error-card";
    target.innerHTML = `<strong>Could not complete this request</strong><p>${payload.error}</p>`;
    return;
  }

  if (type === "risk") {
    target.className = "result-card";
    target.innerHTML = `
      <strong>${payload.risk_bucket} return risk</strong>
      <p>Predicted return probability: ${(payload.probability * 100).toFixed(2)}%</p>
      <div class="message-meta"><span>Part 1 Random Forest</span><span>t*_rf ${payload.t_rf.toFixed(2)}</span></div>
    `;
    return;
  }

  target.className = "result-card";
  target.innerHTML = `
    <strong>${payload.label}</strong>
    <p>Model confidence: ${(payload.confidence * 100).toFixed(2)}%</p>
    <div class="message-meta"><span>Part 2 image classifier</span><span>${payload.source || "image"}</span></div>
  `;
}

async function postJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "Request failed");
  }
  return data;
}

document.querySelector("#chatForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = document.querySelector("#chatInput");
  const query = input.value.trim();
  if (!query) return;

  addMessage("user", query);
  input.value = "";
  const typing = addTypingIndicator();
  try {
    const data = await postJson("/api/chat", { query });
    typing.remove();
    addMessage("assistant", data.answer.answer, {
      source: `Part 3 source: ${data.answer.source}`,
      confidence: `confidence ${Number(data.answer.confidence).toFixed(2)}`,
    });
  } catch (error) {
    typing.remove();
    addMessage("assistant", error.message);
  }
});

document.querySelector("#resetChat").addEventListener("click", async () => {
  await postJson("/api/reset", {});
  messages.innerHTML = "";
  addMessage("assistant", "Conversation state has been reset.");
});

document.querySelector("#riskForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const payload = Object.fromEntries(form.entries());
  try {
    const data = await postJson("/api/return-risk", payload);
    renderToolResult("#riskOutput", data, "risk");
  } catch (error) {
    renderToolResult("#riskOutput", { error: error.message }, "risk");
  }
});

document.querySelector("#imageForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const file = document.querySelector("#imageUpload").files[0];
  try {
    let data;
    if (file) {
      data = await fetch("/api/classify-image", {
        method: "POST",
        body: form,
      }).then(async (response) => {
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.error || "Request failed");
        return payload;
      });
    } else {
      const payload = Object.fromEntries(form.entries());
      data = await postJson("/api/classify-image", payload);
    }
    renderToolResult("#imageOutput", data, "image");
  } catch (error) {
    renderToolResult("#imageOutput", { error: error.message }, "image");
  }
});

document.querySelector("#imageUpload").addEventListener("change", (event) => {
  const file = event.target.files[0];
  const preview = document.querySelector("#imagePreview");
  if (!file) {
    preview.innerHTML = "";
    return;
  }
  const url = URL.createObjectURL(file);
  preview.innerHTML = `<img src="${url}" alt="Selected product image preview">`;
});
