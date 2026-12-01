// Soi URL – mã giao diện. JavaScript thuần (ES module), không thư viện ngoài.
// Nguyên tắc an toàn: mọi dữ liệu từ máy chủ/người dùng (URL, thông báo lỗi) được gắn vào trang
// bằng textContent, KHÔNG dùng innerHTML; URL không bao giờ được biến thành liên kết bấm được.
"use strict";

const API_TIMEOUT_MS = 20000;
const HISTORY_PAGE_SIZE = 20;
const RECENT_COUNT = 5;

// Một số dịch vụ cho phép bất kỳ ai tạo trang con miễn phí (danh sách tham khảo, không đầy đủ).
// Với các tên miền này, chủ của trang là người tạo tên miền phụ, không phải công ty dịch vụ.
const SHARED_HOSTING = new Set([
  "000webhostapp.com", "blogspot.com", "github.io", "gitlab.io", "weebly.com", "wixsite.com",
  "firebaseapp.com", "web.app", "pages.dev", "workers.dev", "netlify.app", "vercel.app",
  "herokuapp.com", "glitch.me", "webflow.io", "azurewebsites.net", "appspot.com",
  "sharepoint.com", "godaddysites.com", "ngrok.io", "ngrok-free.app", "trycloudflare.com",
  "r2.dev", "duckdns.org", "square.site", "carrd.co", "wordpress.com", "tumblr.com",
]);

// ---------------- Tiện ích ----------------
const $ = (sel, root = document) => root.querySelector(sel);

function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const SVG_NS = "http://www.w3.org/2000/svg";
function icon(pathD, viewBox = "0 0 24 24") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", viewBox);
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  const p = document.createElementNS(SVG_NS, "path");
  p.setAttribute("d", pathD);
  svg.append(p);
  return svg;
}
const ICONS = {
  alert: "M12 8v5M12 16.5v.5M10.3 3.9L2.6 17.5A2 2 0 0 0 4.3 20.5h15.4a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z",
  check: "M5 12.5l4.5 4.5L19 7.5",
  info: "M12 11v6M12 7.5v.5M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z",
  copy: "M9 9h10v11H9zM5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1",
  chevron: "M9 6l6 6-6 6",
  question: "M9.2 9a2.9 2.9 0 0 1 5.6 1c0 2-2.8 2.5-2.8 4M12 17.5v.5",
};

// Ba mức kết luận (backend trả label = benign | suspicious | phishing)
const STATE = {
  benign: { title: "An toàn", badge: "An toàn", icon: "check" },
  suspicious: { title: "Nghi ngờ", badge: "Nghi ngờ", icon: "question" },
  phishing: { title: "Rất có thể là lừa đảo", badge: "Lừa đảo", icon: "alert" },
};

const nf1 = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const nf2 = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const nfInt = new Intl.NumberFormat("vi-VN");
const pct = (p) => `${nf1.format(p * 100)}%`;
const pct2 = (p) => `${nf2.format(p * 100)}%`;
// Ngưỡng: bỏ số 0 thừa (0,35 -> "35%", 0,1736 -> "17,36%")
const nfT = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 0, maximumFractionDigits: 2 });
const pctT = (p) => `${nfT.format(p * 100)}%`;
const dtf = new Intl.DateTimeFormat("vi-VN", { day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
const rtf = new Intl.RelativeTimeFormat("vi", { numeric: "auto" });

function relativeTime(iso) {
  const sec = Math.round((new Date(iso).getTime() - Date.now()) / 1000);
  const abs = Math.abs(sec);
  if (abs < 45) return "vừa xong";
  if (abs < 3600) return rtf.format(Math.round(sec / 60), "minute");
  if (abs < 86400) return rtf.format(Math.round(sec / 3600), "hour");
  if (abs < 7 * 86400) return rtf.format(Math.round(sec / 86400), "day");
  return dtf.format(new Date(iso));
}

let toastTimer;
function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 2400);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = h("textarea", { class: "visually-hidden", readonly: true });
    ta.value = text;
    document.body.append(ta);
    ta.select();
    try { document.execCommand("copy"); } finally { ta.remove(); }
  }
  toast("Đã sao chép URL");
}

// ---------------- Gọi API ----------------
class ApiError extends Error {
  constructor(message, { status = 0, code = "network" } = {}) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function api(path, { method = "GET", body } = {}) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), API_TIMEOUT_MS);
  let res;
  try {
    res = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: ctrl.signal,
      cache: "no-store",
    });
  } catch (e) {
    throw new ApiError(
      e.name === "AbortError"
        ? "Máy chủ không phản hồi sau 20 giây. Hãy thử lại."
        : "Không kết nối được máy chủ. Kiểm tra backend đang chạy rồi thử lại.");
  } finally {
    clearTimeout(timer);
  }
  let data = null;
  try { data = await res.json(); } catch { /* phản hồi không phải JSON */ }
  if (!res.ok) {
    const d = data && typeof data.detail === "object" ? data.detail : null;
    throw new ApiError(d?.message || `Máy chủ trả lỗi ${res.status}.`, { status: res.status, code: d?.code || "http" });
  }
  return data;
}

// ---------------- Trạng thái máy chủ ----------------
let lastHealth = null;
async function refreshHealth() {
  const el = $("#status");
  const text = $(".status-text", el);
  let state = "down";
  let label = "Không kết nối được máy chủ";
  try {
    const res = await fetch("/health", { cache: "no-store" });
    const d = await res.json();
    lastHealth = d;
    if (!d.model_loaded) { state = "down"; label = "Mô hình chưa sẵn sàng"; }
    else if (d.database !== "ok") { state = "degraded"; label = "Đang chạy, chưa lưu được lịch sử"; }
    else { state = "ok"; label = "Hệ thống sẵn sàng"; }
  } catch { lastHealth = null; }
  el.dataset.state = state;
  text.textContent = label;
  el.title = label;
}

// ---------------- Phân tích các phần của URL ----------------
// host và registeredDomain do máy chủ trả về (cùng quy tắc dùng khi chia dữ liệu huấn luyện).
function splitUrl(url, host, registeredDomain) {
  const m = url.match(/^([a-zA-Z][a-zA-Z0-9+.\-]*:\/\/)?([^/?#\\]*)([\s\S]*)$/);
  const scheme = m?.[1] || "";
  const authority = m?.[2] || "";
  const rest = m?.[3] || "";
  const at = authority.lastIndexOf("@");
  const userinfo = at >= 0 ? authority.slice(0, at + 1) : "";
  const hostPort = at >= 0 ? authority.slice(at + 1) : authority;

  let hostText = hostPort;
  let port = "";
  if (hostPort.startsWith("[")) {
    const end = hostPort.indexOf("]");
    hostText = end >= 0 ? hostPort.slice(0, end + 1) : hostPort;
    port = end >= 0 ? hostPort.slice(end + 1) : "";
  } else {
    const pm = hostPort.match(/^(.*?)(:\d*)$/);
    if (pm) { hostText = pm[1]; port = pm[2]; }
  }

  let sub = "";
  let main = hostText;
  const trimmed = hostText.replace(/\.+$/, "");
  const rd = (registeredDomain || "").toLowerCase();
  if (rd && trimmed.toLowerCase().endsWith(rd) && trimmed.length >= rd.length) {
    const cut = trimmed.length - rd.length;
    if (cut === 0 || trimmed[cut - 1] === ".") {
      sub = hostText.slice(0, cut);
      main = hostText.slice(cut);
    }
  }
  return { scheme, userinfo, sub, main, port, rest, host: host || trimmed.toLowerCase() };
}

function isIp(host) {
  return /^\d{1,3}(\.\d{1,3}){3}$/.test(host) || host.includes(":") || /^(\d+|0x[0-9a-f]+)$/i.test(host);
}

function punycodeOf(host) {
  if (!/[^\x00-\x7F]/.test(host)) return null;
  try { return new URL(`http://${host}`).hostname; } catch { return null; }
}

// Tên miền có ký tự ngoài ASCII: hiện kèm dạng punycode (dạng trình duyệt thực sự dùng),
// vì chữ Kirin "а" trông giống hệt chữ Latin "a".
function domainText(domain) {
  const puny = punycodeOf(domain || "");
  return puny && puny !== domain ? `${puny} (hiển thị thành ${domain})` : domain;
}

function buildHints(parts, registeredDomain) {
  const hints = [];
  if (parts.userinfo) {
    hints.push({ warn: true, nodes: ["URL có phần ", h("code", { text: parts.userinfo }), " đứng trước dấu @. Trình duyệt bỏ qua phần này và mở trang ở phía sau, nên kẻ gian hay đặt tên một trang quen thuộc vào đó để đánh lừa."] });
  }
  const puny = punycodeOf(parts.host);
  if (puny) {
    hints.push({ warn: true, nodes: ["Tên miền có ký tự ngoài bảng chữ Latin cơ bản. Trình duyệt sẽ hiểu nó là ", h("code", { text: puny }), ". Đây có thể là kiểu giả mạo bằng các chữ cái trông giống nhau."] });
  }
  if (isIp(parts.host)) {
    hints.push({ warn: true, nodes: ["Link dùng địa chỉ IP thay cho tên miền. Trang web của tổ chức hợp pháp hiếm khi gửi link dạng này cho người dùng."] });
  } else if (SHARED_HOSTING.has(registeredDomain) && parts.sub) {
    hints.push({ warn: true, nodes: [h("code", { text: registeredDomain }), " là dịch vụ cho phép bất kỳ ai tạo trang con. Trang này thuộc về người đã tạo ", h("code", { text: parts.host }), ", không phải công ty sở hữu dịch vụ."] });
  }
  hints.push({ warn: false, nodes: ["So phần được tô vàng với địa chỉ chính thức của tổ chức mà link tự nhận là của họ. Những gì đứng trước nó có thể được đặt tùy ý."] });
  return hints;
}

// ---------------- Màn hình kiểm tra ----------------
const checkForm = $("#check-form");
const urlInput = $("#url-input");
const urlClear = $("#url-clear");
const checkBtn = $("#check-btn");
const checkError = $("#check-error");
const resultEl = $("#result");

function setBusy(busy) {
  checkBtn.disabled = busy;
  checkBtn.setAttribute("aria-busy", busy ? "true" : "false");
  $(".btn-label", checkBtn).textContent = busy ? "Đang kiểm tra" : "Kiểm tra";
}

function showCheckError(err) {
  checkError.replaceChildren(
    h("strong", { text: err.status === 422 ? "URL không hợp lệ" : "Chưa kiểm tra được" }),
    document.createTextNode(err.message));
  checkError.hidden = false;
  urlInput.setAttribute("aria-invalid", err.status === 422 ? "true" : "false");
}

function verdictText(d) {
  const lo = pctT(d.thresholds.low);
  const hi = pctT(d.thresholds.high);
  if (d.label === "phishing") {
    return `Điểm phishing từ ${hi} trở lên: link này rất giống các URL lừa đảo mà mô hình đã học. Đừng đăng nhập, nhập mật khẩu hay thông tin thẻ trên trang này.`;
  }
  if (d.label === "suspicious") {
    return `Điểm nằm giữa hai ngưỡng ${lo} và ${hi}: mô hình chưa đủ chắc chắn để kết luận. Đừng nhập mật khẩu hay thông tin thẻ cho tới khi tự xác minh tên miền bên dưới đúng là của tổ chức thật.`;
  }
  return `Điểm phishing dưới ${lo}: mô hình không thấy mẫu ký tự giống link lừa đảo. Kết quả này không bảo đảm tuyệt đối, vì vậy vẫn nên so tên miền bên dưới với địa chỉ chính thức.`;
}

function buildMeter(d) {
  const lo = d.thresholds.low;
  const hi = d.thresholds.high;
  const zone = (cls, from, to) => {
    const z = h("div", { class: `meter-zone meter-zone--${cls}` });
    z.style.left = `${from * 100}%`;
    z.style.width = `${(to - from) * 100}%`;
    return z;
  };
  const marker = h("div", { class: "meter-marker" });
  const tick = (cls, v, text) => {
    const t = h("span", { class: cls, text });
    t.style.left = `${v * 100}%`;
    return t;
  };
  const sameThr = Math.abs(hi - lo) < 1e-9;
  const zones = sameThr
    ? [zone("benign", 0, lo), zone("phishing", hi, 1)]
    : [zone("benign", 0, lo), zone("suspicious", lo, hi), zone("phishing", hi, 1)];
  const ticks = sameThr
    ? [tick("tick-thr", lo, pctT(lo))]
    : [tick("tick-thr", lo, pctT(lo)), tick("tick-thr", hi, pctT(hi))];
  const meter = h("div", { class: "meter" },
    h("div", { class: "meter-head" },
      h("span", { class: "meter-label", id: "meter-label", text: "Điểm phishing" }),
      h("span", { class: "meter-value", text: pct(d.probability) })),
    h("div", { class: "meter-track", role: "meter", "aria-labelledby": "meter-label",
      "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": (d.probability * 100).toFixed(1),
      "aria-valuetext": `${pct(d.probability)}, mức ${STATE[d.label].title.toLowerCase()}` }, zones, marker),
    h("div", { class: "meter-scale", "aria-hidden": "true" },
      h("span", { class: "tick-0", text: "0" }), ticks, h("span", { class: "tick-100", text: "100" })),
    h("p", { class: "meter-legend" },
      h("span", { class: "lg lg--benign", text: `An toàn: dưới ${pctT(lo)}` }),
      !sameThr && h("span", { class: "lg lg--suspicious", text: `Nghi ngờ: ${pctT(lo)} đến dưới ${pctT(hi)}` }),
      h("span", { class: "lg lg--phishing", text: `Lừa đảo: từ ${pctT(hi)}` })));
  return { meter, marker };
}

function renderResult(d) {
  const st = STATE[d.label] || STATE.suspicious;
  resultEl.className = `result result--${d.label}`;

  const verdict = h("header", { class: "verdict" },
    h("div", { class: "verdict-icon" }, icon(ICONS[st.icon])),
    h("div", {},
      h("h2", { class: "verdict-title", id: "verdict-title", tabindex: "-1", text: st.title }),
      h("p", { class: "verdict-text", text: verdictText(d) })));

  const { meter, marker } = buildMeter(d);

  const p = splitUrl(d.url, d.host, d.registered_domain);
  const display = h("p", { class: "url-display", "aria-label": `URL: ${d.url}` },
    p.scheme && h("span", { class: "seg-scheme", text: p.scheme }),
    p.userinfo && h("span", { class: "seg-userinfo", text: p.userinfo }),
    p.sub && h("span", { class: "seg-sub", text: p.sub }),
    h("mark", { text: p.main }),
    p.port && h("span", { class: "seg-port", text: p.port }),
    p.rest && h("span", { class: "seg-path", text: p.rest }));

  const rows = [
    ["Tên miền chính", h("mark", { text: p.main.replace(/\.+$/, "") }), "is-main"],
    punycodeOf(p.main) && ["Dạng trình duyệt thực sự dùng", punycodeOf(p.main.replace(/\.+$/, ""))],
    p.sub && ["Tên miền phụ", p.sub.replace(/\.$/, "")],
    p.userinfo && ["Phần trước @", p.userinfo],
    p.port && ["Cổng", p.port.slice(1)],
    p.rest && ["Đường dẫn và tham số", p.rest],
  ].filter(Boolean);
  const parts = h("dl", { class: "parts" },
    rows.map(([k, v, cls]) => [h("dt", { text: k }), h("dd", { class: cls }, v)]));

  const hints = h("div", { class: "hints" },
    h("p", { class: "hints-title", text: "Gợi ý tự kiểm tra (quy tắc cố định, không phải kết quả của mô hình)" }),
    buildHints(p, d.registered_domain).map((x) =>
      h("p", { class: x.warn ? "hint hint--warn" : "hint" }, icon(x.warn ? ICONS.alert : ICONS.info), h("span", {}, x.nodes))));

  const anatomy = h("section", { class: "anatomy", "aria-labelledby": "anatomy-title" },
    h("h3", { id: "anatomy-title", text: "Link này thực chất dẫn tới đâu" }), display, parts, hints);

  const bar = (v) => { const s = h("span"); s.style.width = `${v * 100}%`; return h("div", { class: "component-bar", "aria-hidden": "true" }, s); };
  const detailRows = [];
  if (d.components) {
    detailRows.push(["CNN mức ký tự", [pct(d.components.cnn), bar(d.components.cnn)]]);
    detailRows.push(["TF-IDF + hồi quy logistic", [pct(d.components.tfidf), bar(d.components.tfidf)]]);
  }
  detailRows.push(
    ["Hai ngưỡng", `${pctT(d.thresholds.low)} và ${pctT(d.thresholds.high)}`],
    ["Thời gian xử lý", `${nf1.format(d.latency_ms)} ms`],
    ["Thời điểm kiểm tra", dtf.format(new Date(d.checked_at))],
    ["Mã bản ghi", d.id == null ? "Chưa lưu được vào lịch sử" : `#${d.id}`],
    ["Mô hình", d.model_version]);
  const details = h("details", { class: "details" },
    h("summary", {}, icon(ICONS.chevron), "Chi tiết kỹ thuật"),
    h("dl", { class: "details-grid" }, detailRows.map(([k, v]) => h("div", {}, h("dt", { text: k }), h("dd", {}, v)))));

  const actions = h("footer", { class: "result-actions" },
    h("button", { type: "button", class: "btn btn-quiet", onclick: () => copyText(d.url) }, icon(ICONS.copy), "Sao chép URL"),
    h("button", { type: "button", class: "btn btn-quiet", onclick: () => { urlInput.value = ""; syncClear(); urlInput.focus(); } }, "Kiểm tra URL khác"));

  resultEl.replaceChildren(verdict, meter, anatomy, details, actions);
  resultEl.hidden = false;
  requestAnimationFrame(() => requestAnimationFrame(() => { marker.style.left = `${d.probability * 100}%`; }));
  $("#verdict-title").focus({ preventScroll: true });
  resultEl.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
}

async function runCheck(raw) {
  const url = raw.trim();
  checkError.hidden = true;
  urlInput.removeAttribute("aria-invalid");
  if (!url) {
    showCheckError(new ApiError("Hãy dán một URL vào ô trên.", { status: 422, code: "empty" }));
    urlInput.focus();
    return;
  }
  setBusy(true);
  try {
    const d = await api("/predict", { method: "POST", body: { url } });
    renderResult(d);
    loadRecent();
  } catch (err) {
    resultEl.hidden = true;
    showCheckError(err);
    if (err.status === 503 || err.code === "network") refreshHealth();
  } finally {
    setBusy(false);
  }
}

function syncClear() { urlClear.hidden = urlInput.value.length === 0; }

checkForm.addEventListener("submit", (e) => { e.preventDefault(); runCheck(urlInput.value); });
urlInput.addEventListener("input", () => { syncClear(); urlInput.removeAttribute("aria-invalid"); });
urlClear.addEventListener("click", () => { urlInput.value = ""; syncClear(); urlInput.focus(); });

async function loadRecent() {
  const box = $("#recent");
  const list = $("#recent-list");
  try {
    const d = await api(`/history?limit=${RECENT_COUNT}`);
    if (!d.items.length) { box.hidden = true; return; }
    list.replaceChildren(...d.items.map((it) => h("li", {},
      h("span", { class: "recent-url", title: it.url, text: it.url }),
      h("span", { class: "recent-meta" },
        h("span", { text: relativeTime(it.checked_at) }), labelBadge(it.label)))));
    box.hidden = false;
  } catch { box.hidden = true; }
}

function labelBadge(label) {
  return h("span", { class: `badge badge--${label}`, text: (STATE[label] || { badge: label }).badge });
}

// ---------------- Màn hình lịch sử ----------------
const hist = { filter: "", page: 0, total: 0 };

async function loadHistorySummary() {
  const el = $("#history-summary");
  try {
    const [all, ph, su, bn] = await Promise.all(["", "&label=phishing", "&label=suspicious", "&label=benign"]
      .map((q) => api(`/history?limit=1${q}`)));
    el.textContent = all.total === 0
      ? "Chưa có lần kiểm tra nào được lưu."
      : `Đã lưu ${nfInt.format(all.total)} lần kiểm tra: ${nfInt.format(ph.total)} rất có thể là lừa đảo, ${nfInt.format(su.total)} nghi ngờ, ${nfInt.format(bn.total)} an toàn.`;
  } catch {
    el.textContent = "Danh sách các URL đã kiểm tra, mới nhất ở trên.";
  }
}

async function loadHistory() {
  const body = $("#history-body");
  const err = $("#history-error");
  const empty = $("#history-empty");
  const wrap = $("#history-table-wrap");
  const pager = $("#history-pager");
  err.hidden = true;
  const qs = new URLSearchParams({ limit: HISTORY_PAGE_SIZE, offset: hist.page * HISTORY_PAGE_SIZE });
  if (hist.filter) qs.set("label", hist.filter);
  let d;
  try {
    d = await api(`/history?${qs}`);
  } catch (e) {
    err.replaceChildren(h("strong", { text: "Không tải được lịch sử" }), document.createTextNode(e.message));
    err.hidden = false;
    wrap.hidden = true; pager.hidden = true; empty.hidden = true;
    return;
  }
  hist.total = d.total;
  const pages = Math.max(1, Math.ceil(d.total / HISTORY_PAGE_SIZE));
  if (hist.page >= pages && d.total > 0) { hist.page = pages - 1; return loadHistory(); }

  if (!d.items.length) {
    wrap.hidden = true; pager.hidden = true;
    empty.replaceChildren(
      h("strong", { text: hist.filter ? "Không có lần kiểm tra nào ở mức này." : "Chưa có lần kiểm tra nào." }),
      h("span", { text: "Các URL bạn kiểm tra sẽ được lưu và hiện ở đây." }),
      h("a", { href: "#/", class: "btn btn-quiet", text: "Kiểm tra một URL" }));
    empty.hidden = false;
    return;
  }
  empty.hidden = true;
  body.replaceChildren(...d.items.map((it) => h("tr", {},
    h("td", { class: "cell-time" }, h("time", { datetime: it.checked_at, title: dtf.format(new Date(it.checked_at)), text: relativeTime(it.checked_at) })),
    h("td", { class: "cell-url" },
      h("span", { class: "u", title: it.url, text: it.url }),
      it.registered_domain && h("span", { class: "d", text: `Tên miền chính: ${domainText(it.registered_domain)}` })),
    h("td", { class: "cell-label" }, labelBadge(it.label)),
    h("td", { class: "num", text: pct(it.probability) }),
    h("td", { class: "cell-act" },
      h("button", { type: "button", class: "icon-btn", "aria-label": `Sao chép URL ${it.url}`, title: "Sao chép URL", onclick: () => copyText(it.url) }, icon(ICONS.copy))))));
  wrap.hidden = false;
  pager.hidden = d.total <= HISTORY_PAGE_SIZE;
  $("#page-info").textContent = `Trang ${hist.page + 1} / ${pages}`;
  $("#page-prev").disabled = hist.page === 0;
  $("#page-next").disabled = hist.page + 1 >= pages;
}

$("#history-filter").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-filter]");
  if (!btn) return;
  for (const b of $("#history-filter").querySelectorAll("button")) b.setAttribute("aria-checked", String(b === btn));
  hist.filter = btn.dataset.filter;
  hist.page = 0;
  loadHistory();
});
$("#history-filter").addEventListener("keydown", (e) => {
  if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  const btns = [...$("#history-filter").querySelectorAll("button")];
  const i = btns.indexOf(document.activeElement);
  if (i < 0) return;
  const next = btns[(i + (e.key === "ArrowRight" ? 1 : btns.length - 1)) % btns.length];
  next.focus();
  next.click();
});
$("#history-refresh").addEventListener("click", () => { loadHistorySummary(); loadHistory(); });
$("#page-prev").addEventListener("click", () => { if (hist.page > 0) { hist.page -= 1; loadHistory(); } });
$("#page-next").addEventListener("click", () => { hist.page += 1; loadHistory(); });

// ---------------- Màn hình cách hoạt động ----------------
let modelInfo = null;
async function loadModelInfo() {
  if (modelInfo) return modelInfo;
  modelInfo = await api("/model-info");
  return modelInfo;
}

function stackedRow(name, n, c) {
  // c: {benign, suspicious, phishing} = số URL ở mỗi mức
  const order = [["phishing", "Lừa đảo"], ["suspicious", "Nghi ngờ"], ["benign", "An toàn"]];
  const total = n || order.reduce((s, [k]) => s + (c[k] || 0), 0);
  const bar = h("div", { class: "stack-bar", "aria-hidden": "true" }, order.map(([k]) => {
    const seg = h("span", { class: `seg seg--${k}` });
    seg.style.flexGrow = String(c[k] || 0);
    return seg;
  }));
  const legend = h("p", { class: "stack-legend" }, order.map(([k, label]) =>
    h("span", { class: `lg lg--${k}` }, `${label} `, h("strong", { text: pct(total ? (c[k] || 0) / total : 0) }))));
  return h("div", { class: "stack-row" },
    h("p", { class: "stack-name" }, h("strong", { text: name }), h("span", { class: "muted", text: ` ${nfInt.format(total)} URL` })),
    bar, legend);
}

async function renderAbout() {
  const intro = $("#metrics-intro");
  const box = $("#metrics-content");
  let info;
  try { info = await loadModelInfo(); } catch (e) {
    intro.textContent = `Chưa lấy được thông tin mô hình: ${e.message}`;
    return;
  }
  const lo = info.thresholds.low;
  const hi = info.thresholds.high;
  if (info.w != null) {
    $("#about-formula").textContent =
      `Điểm phishing = ${nf1.format(info.w)} × điểm CNN + ${nf1.format(1 - info.w)} × điểm TF-IDF, ` +
      "nằm trong khoảng từ 0 đến 100%.";
  }
  const c = info.card;
  const th = info.threshold_rule;
  let levels = `Dưới ${pctT(lo)}: an toàn. Từ ${pctT(lo)} đến dưới ${pctT(hi)}: nghi ngờ. Từ ${pctT(hi)} trở lên: rất có thể là lừa đảo. `;
  if (th?.max_fpr_red != null && th?.max_fnr_green != null) {
    levels += `Hai ngưỡng được chọn trên tập kiểm định (validation) theo hai điều kiện: mức đỏ báo nhầm không quá ${pctT(th.max_fpr_red)} URL bình thường, mức xanh bỏ sót không quá ${pctT(th.max_fnr_green)} URL lừa đảo; trong các cặp ngưỡng thỏa cả hai, chọn cặp có vùng nghi ngờ hẹp nhất.`;
    if (th.optimal_low != null && (th.optimal_low !== lo || th.optimal_high !== hi)) {
      levels += ` Cặp tìm được là ${pctT(th.optimal_low)} và ${pctT(th.optimal_high)}, sau đó làm tròn thành ${pctT(lo)} và ${pctT(hi)} cho dễ nhớ.`;
      const v = c?.format_version === 2 ? c.val : null;
      if (v) {
        levels += ` Với ngưỡng đã làm tròn, trên tập kiểm định mức đỏ báo nhầm ${pct2(v.fpr_red)} và mức xanh bỏ sót ${pct2(v.fnr_green)}.`;
      }
    }
  } else {
    levels += "Hai ngưỡng được chọn trên tập kiểm định (validation).";
  }
  $("#about-levels").textContent = levels;

  if (!c || c.format_version !== 2 || !c.test) {
    intro.textContent = "Chưa có số liệu đo cho cơ chế ba mức. Chạy scripts/eval_backend_path.py, rồi scripts/make_model_card.py và khởi động lại backend.";
    box.replaceChildren();
    return;
  }
  const t = c.test;
  const cb = t.counts.benign;
  const cp = t.counts.phishing;
  const nB = cb.benign + cb.suspicious + cb.phishing;
  const nP = cp.benign + cp.suspicious + cp.phishing;
  intro.textContent = `Đo trên ${nfInt.format(t.n)} URL của tập kiểm tra (test), đúng theo cách hệ thống đang chạy. Tên miền của các URL này không xuất hiện khi huấn luyện, nên số liệu phản ánh khả năng xử lý link mới.`;

  const chart = h("div", { class: "stack" }, stackedRow("URL lừa đảo", nP, cp), stackedRow("URL bình thường", nB, cb));
  const s1 = c.single_threshold_test;
  const line = (v, text, small) => h("li", {}, h("span", { class: "v", text: v }), h("span", { class: "t" }, text, small && h("small", { text: small })));
  const lines = h("ul", { class: "metric-lines" },
    line(pct2(t.fpr_red), "URL bình thường bị báo lừa đảo",
      `Mức đỏ: ${nfInt.format(cb.phishing)} trên ${nfInt.format(nB)} URL bình thường.` + (s1 ? ` Nếu dùng một ngưỡng ${pctT(s1.threshold)} như trước, tỉ lệ này là ${pct(s1.fpr)}.` : "")),
    line(pct2(t.fnr_green), "URL lừa đảo bị cho là an toàn",
      `Mức xanh: ${nfInt.format(cp.benign)} trên ${nfInt.format(nP)} URL lừa đảo.` + (s1 ? ` Với một ngưỡng: ${pct(s1.fnr)}.` : "")),
    line(pct(t.precision_red), "Số lần báo đỏ là đúng", "Precision của mức “rất có thể là lừa đảo”."),
    line(pct(t.benign_gray), "URL bình thường rơi vào vùng nghi ngờ",
      `Đây là cái giá của hai ngưỡng: những link này cần người dùng tự xem lại. Tính chung, ${pct(t.gray_share)} số URL kiểm tra nằm ở vùng nghi ngờ.`),
    line(nf2.format(t.roc_auc), "ROC-AUC", "Khả năng xếp URL lừa đảo cao hơn URL bình thường, không phụ thuộc ngưỡng (1 là hoàn hảo)."));

  const blocks = [chart, lines];
  if (c.data) {
    blocks.push(h("p", { class: "muted", text: `Dữ liệu: ${c.data.name}, ${nfInt.format(c.data.clean_urls)} URL sau làm sạch, chia ${nfInt.format(c.data.train)} để huấn luyện, ${nfInt.format(c.data.val)} để kiểm định và ${nfInt.format(c.data.test)} để kiểm tra; ${c.data.split}.` }));
  }
  if (c.latency) {
    blocks.push(h("p", { class: "muted", text: `Thời gian phản hồi trung vị ${nf1.format(c.latency.roundtrip_median_ms)} ms mỗi URL (${c.latency.hardware}).` }));
  }
  box.replaceChildren(...blocks);

  const hp = c.benign_homepage;
  if (hp?.domain && hp["https://www.domain/"]) {
    const a = hp.domain;
    const b2 = hp["https://www.domain/"];
    $("#limits-content").append(h("p", { text: `Trang chủ hợp lệ viết dạng tên miền trần (ví dụ tenmien.vn): ${pct(a.phishing)} bị báo lừa đảo, ${pct(a.suspicious)} bị xếp vào vùng nghi ngờ. Viết đầy đủ dạng https://www.tenmien.vn/: ${pct(b2.phishing)} và ${pct(b2.suspicious)}. Nguyên nhân là trong dữ liệu huấn luyện, nhiều URL lừa đảo chỉ gồm tên miền.` }));
  }
}

// ---------------- Điều hướng ----------------
const ROUTES = {
  "": { view: "check", title: "Soi URL – Kiểm tra link lừa đảo" },
  "lich-su": { view: "history", title: "Lịch sử kiểm tra – Soi URL" },
  "cach-hoat-dong": { view: "about", title: "Cách hoạt động – Soi URL" },
};
let aboutRendered = false;
let firstRoute = true;

function route() {
  const key = location.hash.replace(/^#\/?/, "");
  const r = ROUTES[key] || ROUTES[""];
  for (const v of document.querySelectorAll(".view")) v.hidden = v.dataset.view !== r.view;
  for (const a of document.querySelectorAll(".site-nav a")) {
    if (a.dataset.route === r.view) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  document.title = r.title;
  if (r.view === "check") loadRecent();
  if (r.view === "history") { loadHistorySummary(); loadHistory(); }
  if (r.view === "about" && !aboutRendered) { aboutRendered = true; renderAbout(); }
  if (!firstRoute) {
    window.scrollTo(0, 0);
    $(`#view-${r.view} h1`)?.focus({ preventScroll: true });
  }
  firstRoute = false;
}

window.addEventListener("hashchange", route);
document.addEventListener("visibilitychange", () => { if (!document.hidden) refreshHealth(); });
setInterval(() => { if (!document.hidden) refreshHealth(); }, 30000);

refreshHealth().then(async () => {
  if (lastHealth?.model_version) {
    try {
      const info = await loadModelInfo();
      $("#footer-model").textContent = `Mô hình ${info.model_version}, hai ngưỡng ${pctT(info.thresholds.low)} và ${pctT(info.thresholds.high)}`;
    } catch { /* bỏ qua */ }
  }
});
route();
