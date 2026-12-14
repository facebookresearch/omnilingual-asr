const tabs = Array.from(document.querySelectorAll(".tab-list a"));
const panels = tabs.map(tab => document.querySelector(tab.hash));

function showPanel(index, focus = false) {
  tabs.forEach((tab, position) => {
    const selected = position === index;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    panels[position].hidden = !selected;
  });
  if (focus) tabs[index].focus();
}

document.querySelector(".tab-list").setAttribute("role", "tablist");
tabs.forEach((tab, index) => {
  tab.id = `tab-${panels[index].id}`;
  tab.setAttribute("role", "tab");
  tab.setAttribute("aria-controls", panels[index].id);
  panels[index].setAttribute("role", "tabpanel");
  panels[index].setAttribute("aria-labelledby", tab.id);
  tab.addEventListener("keydown", event => {
    const offsets = { ArrowRight: 1, ArrowLeft: -1, Home: -index, End: tabs.length - 1 - index };
    if (!(event.key in offsets)) return;
    event.preventDefault();
    const selected = (index + offsets[event.key] + tabs.length) % tabs.length;
    history.replaceState(null, "", tabs[selected].hash);
    showPanel(selected, true);
  });
});
function showHash() {
  showPanel(Math.max(0, tabs.findIndex(tab => tab.hash === location.hash)));
}
window.addEventListener("hashchange", showHash);
showHash();

document.querySelectorAll("[data-copy]").forEach(button => {
  button.addEventListener("click", async () => {
    const code = button.parentElement.querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(code);
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = "Selected";
    }
  });
});

document.querySelector("#manifest-form").addEventListener("submit", event => {
  event.preventDefault();
  const status = document.querySelector("#manifest-status");
  const files = Array.from(document.querySelector("#clips").files);
  const supported = files.length && files.every(file => /\.(wav|flac)$/i.test(file.name));
  const distinct = new Set(files.map(file => file.name)).size === files.length;
  // Spreadsheet programs may interpret fields beginning with these characters as formulas.
  const safe = files.every(file => !/^[=+\-@\s]/u.test(file.name));
  if (!supported || !distinct || !safe) {
    status.textContent = "Choose WAV or FLAC files with distinct names that start with a letter or number.";
    return;
  }
  const rows = files.map(file => `"${file.name.replaceAll('"', '""')}",,,,pending`);
  const csv = ["audio,reference,speaker_id,split,review_status", ...rows].join("\r\n") + "\r\n";
  const url = URL.createObjectURL(new Blob([csv], {type: "text/csv;charset=utf-8"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "zomi-review.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  status.textContent = `Prepared ${files.length} recording${files.length === 1 ? "" : "s"} for review.`;
});
