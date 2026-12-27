const messages = document.querySelector("#messages");
const intro = document.querySelector("#intro");
const form = document.querySelector("#ask");
const question = document.querySelector("#question");
const askButton = form.querySelector("button");
const clearButton = document.querySelector("#clear");

// The papers' names. Any other document is shown by its file name.
const PAPERS = {
  "FlashAttention2.pdf": "FlashAttention-2",
  "LORA.pdf": "LoRA",
  "Llama3.pdf": "Llama 3",
  "NIPS-2017-attention-is-all-you-need-Paper.pdf": "Attention Is All You Need",
  "pytorch2-2.pdf": "PyTorch 2",
};

// "LORA.pdf (Page 2)" becomes a link that opens the paper at that page.
function sourceLink(citation) {
  const [, file, page] = citation.match(/^(.+) \(Page (\d+)\)$/) ?? [];
  if (!file) return citation;
  const link = document.createElement("a");
  link.href = `/papers/${encodeURIComponent(file)}#page=${page}`;
  link.target = "_blank";
  link.textContent = `${PAPERS[file] ?? file}, page ${page}`;
  return link;
}

// textContent, never innerHTML: an answer must not be able to add HTML to the page.
function addMessage(kind, text, citations = []) {
  intro.hidden = true;
  const box = document.createElement("div");
  box.className = `message ${kind}`;
  box.textContent = text;
  if (citations.length) {
    const list = document.createElement("ul");
    list.className = "sources";
    for (const citation of citations) {
      const item = document.createElement("li");
      item.append(sourceLink(citation));
      list.append(item);
    }
    box.append(list);
  }
  messages.append(box);
  box.scrollIntoView({ block: "nearest" });
  return box;
}

function setBusy(busy) {
  askButton.disabled = busy;
  clearButton.disabled = busy;
}

// One question or delete at a time across this browser's tabs, because they share one cookie.
// Otherwise two first questions would start two chats, and one could no longer be deleted.
function inTurn(send) {
  return navigator.locks ? navigator.locks.request("chat", send) : send();  // only on https and localhost
}

async function ask(text) {
  if (!text || askButton.disabled) return;
  setBusy(true);
  addMessage("question", text);
  const waiting = addMessage("answer waiting", "Searching the papers…");
  try {
    const response = await inTurn(() => fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: text }),
    }));
    const body = await response.json();
    if (response.ok) {
      if (question.value.trim() === text) question.value = "";  // keep a next question typed meanwhile
      addMessage("answer", body.answer, body.citations);
    } else {
      addMessage("answer error", body.detail);
    }
  } catch {
    addMessage("answer error", "Could not reach the server. Check your connection and try again.");
  }
  waiting.remove();
  setBusy(false);
  question.focus();
}

async function loadHistory() {
  const response = await fetch("/history");
  if (!response.ok) throw new Error();
  for (const message of await response.json()) {
    addMessage(message.role === "human" ? "question" : "answer", message.content, message.citations);
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(question.value.trim());
});

question.addEventListener("keydown", (event) => {
  // isComposing: Enter also confirms a word in Hindi and other input methods.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

for (const example of document.querySelectorAll(".example")) {
  example.addEventListener("click", () => ask(example.textContent));
}

clearButton.addEventListener("click", async () => {
  setBusy(true);
  try {
    const response = await inTurn(() => fetch("/session", { method: "DELETE" }));
    if (!response.ok) throw new Error();
    messages.querySelectorAll(".message").forEach((message) => message.remove());
    intro.hidden = false;
  } catch {
    addMessage("answer error", "The chat could not be deleted. Please try again.");
  }
  setBusy(false);
});

// Buttons stay off until this ends, so old messages cannot appear below a new question.
setBusy(true);
loadHistory()
  .catch(() => addMessage("answer error", "Your earlier messages could not be loaded."))
  .finally(() => setBusy(false));
