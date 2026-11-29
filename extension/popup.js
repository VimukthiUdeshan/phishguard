const API = "http://localhost:8000"; // change to your deployed URL later
const box = document.getElementById("r");

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

chrome.tabs.query({ active: true, currentWindow: true }, async ([tab]) => {
  const url = (tab && tab.url) || "";
  if (!/^https?:\/\//i.test(url)) {
    box.textContent = "Open a normal website (http or https) to check it.";
    return;
  }
  document.getElementById("host").textContent = new URL(url).hostname;

  try {
    const res = await fetch(`${API}/predict/url`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const d = await res.json();

    const bad = d.label === "phishing";
    const conf = bad ? d.probability : 1 - d.probability;
    box.replaceChildren();
    box.className = "";
    box.append(
      el("div", "verdict " + (bad ? "bad" : "good"), d.label.toUpperCase()),
      el("div", "sub", `${(conf * 100).toFixed(1)}% confident (phishing probability ${(d.probability * 100).toFixed(1)}%)`),
      el("div", "sub", "Why? Red pushes towards phishing, green towards legitimate.")
    );

    const items = (d.explanation || []).slice(0, 4);
    const max = Math.max(...items.map((e) => Math.abs(e.impact ?? 0)), 1e-9);
    for (const e of items) {
      const v = e.impact ?? 0;
      const row = el("div", "row");
      const bar = el("span", "bar");
      bar.style.width = Math.max(4, (Math.abs(v) / max) * 120) + "px";
      bar.style.background = v >= 0 ? "#f04438" : "#12b76a";
      row.append(el("span", "name", e.token ?? e.feature ?? "?"), bar, el("span", "", v.toFixed(2)));
      box.append(row);
    }
  } catch (err) {
    box.textContent = "API not reachable. Is the server running on port 8000?";
  }
});