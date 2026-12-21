import { VIZ_KINDS, hydrateVisuals } from "./visuals.mjs";

// Stage 37.2 browser host for Salivo wasm32 modules (docs/STAGE_37_2_BROWSER.md).
// Implements the `browser.*` imports declared in crates/salivo_backend/src/salivo_browser_abi.def
// on top of the Stage 37.1 `salivo.*` imports. Runs in a browser page (ES module):
//
//   import { startSalivo } from "./salivo_browser.mjs";
//   const app = await startSalivo(await (await fetch("app.wasm")).arrayBuffer());
//
// The browser event loop owns all scheduling: listeners, timers and fetch completions call back
// into the module through its `salivo_br_invoke` export, one at a time. No eval, no Function.

const OK = 0, E_ARG = -7, E_HANDLE = -10, E_FULL = -11, E_JS = -20, E_TYPE = -21;
const INDEX_BITS = 20, MAX_INDEX = (1 << INDEX_BITS) - 1, MAX_GEN = 2047;
const MAX_SAFE = BigInt(Number.MAX_SAFE_INTEGER);

export async function startSalivo(bytes, opts = {}) {
  const out = opts.stdout || ((line) => console.log(line));
  const enc = new TextEncoder();
  const dec = new TextDecoder("utf-8", { fatal: true });
  let memory, exports, lastError = "", pending = null, lineBuf = "";
  const app = { status: null, dead: false, error: null, stdout: [], dispatched: 0 };

  // ---- handle table: index + generation, so a stale handle never names a newer object --------
  // slot = { gen, value, kind } ; kind: "value" | "listener" | "timer" | "fetch"; permanent slots
  // (window, document) cannot be released. A slot whose generation reaches MAX_GEN is retired.
  const slots = [null];
  const free = [];
  const counts = { value: 0, listener: 0, timer: 0, fetch: 0 };
  function alloc(value, kind = "value", permanent = false) {
    let i = free.pop();
    if (i === undefined) {
      if (slots.length > MAX_INDEX) return E_FULL;
      i = slots.length;
      slots.push({ gen: 0 });
    }
    const s = slots[i];
    s.gen += 1; s.value = value; s.kind = kind; s.live = true; s.permanent = permanent;
    counts[kind] += 1;
    return (s.gen << INDEX_BITS) | i;
  }
  function slot(h, kind) {
    const s = slots[h & MAX_INDEX];
    if (!s || !s.live || s.gen !== h >>> INDEX_BITS || (kind && s.kind !== kind)) return null;
    return s;
  }
  function get(h) { const s = slot(h, "value"); return s ? s.value : undefined; }
  function drop(h) {
    const i = h & MAX_INDEX, s = slots[i];
    s.live = false; s.value = null;
    counts[s.kind] -= 1;
    if (s.gen < MAX_GEN) free.push(i);
  }
  function release(h) {
    const s = slot(h);
    if (!s) return E_HANDLE;
    if (s.permanent) return E_ARG;
    if (s.kind === "listener") s.value.target.removeEventListener(s.value.type, s.value.fn);
    else if (s.kind === "timer") (s.value.repeat ? clearInterval : clearTimeout)(s.value.id);
    else if (s.kind === "fetch") s.value.abort.abort();
    drop(h);
    return OK;
  }
  const WINDOW = alloc(globalThis, "value", true);
  const DOCUMENT = alloc(globalThis.document, "value", true);

  // ---- strings: UTF-8 in linear memory, staged for the module on the way back ----------------
  function str(p, n) {
    const uP = p >>> 0, uN = n >>> 0;
    if (uP + uN > memory.buffer.byteLength) {
      const needed = Math.ceil((uP + uN - memory.buffer.byteLength) / 65536) + 1;
      memory.grow(needed);
    }
    return dec.decode(new Uint8Array(memory.buffer, uP, uN));
  }
  function give(s) {
    if (typeof s !== "string") return E_TYPE;
    if (s.includes("\0")) { lastError = "string contains NUL"; return E_TYPE; } // Salivo strings are NUL-terminated
    pending = enc.encode(s);
    return pending.length;
  }
  // Every import runs inside guard: a JS exception becomes E_JS with its message kept, invalid
  // UTF-8 from the module becomes E_TYPE. Nothing is swallowed into a fake success.
  function guard(f) {
    return (...a) => {
      if (app.dead) return E_HANDLE;
      try { return f(...a); } catch (e) {
        if (e instanceof Exit) throw e;
        lastError = `${e && e.name}: ${e && e.message}`;
        return e instanceof TypeError && /encoded data was not valid/.test(e.message) ? E_TYPE : E_JS;
      }
    };
  }
  const node = (h) => { const v = get(h); return v instanceof Node ? v : undefined; };
  const obj = (h) => { const v = get(h); return v !== undefined && v !== null && (typeof v === "object" || typeof v === "function") ? v : undefined; };
  const ref = (v) => (v === null || v === undefined ? 0 : alloc(v));

  // ---- callbacks: the registration is checked live before every call ------------------------
  class Exit { constructor(code) { this.code = code; } }
  function invoke(h, ev) {
    const s = slot(h);
    if (!s || app.dead) return;
    const { cb, ctx } = s.value;
    app.dispatched += 1;
    try { exports.salivo_br_invoke(cb, ctx, ev); }
    catch (e) { stop(e instanceof Exit ? e.code : 134, e instanceof Exit ? null : `wasm trap: ${e.message}`); }
  }
  // Ends the program: every listener, timer and pending fetch is detached so nothing calls a
  // module that is no longer running.
  function stop(code, err) {
    if (app.dead) return;
    flush();
    app.status = code; app.error = err;
    for (let i = 1; i < slots.length; i++) {
      const s = slots[i];
      if (s && s.live && s.kind !== "value") release((s.gen << INDEX_BITS) | i);
    }
    app.dead = true;
    if (err) console.error(err);
    if (opts.onexit) opts.onexit(app);
  }
  function flush() { if (lineBuf) { app.stdout.push(lineBuf); out(lineBuf); lineBuf = ""; } }

  const salivo = {
    write(fd, p, n) {
      const uP = p >>> 0, uN = n >>> 0;
      if (uP + uN > memory.buffer.byteLength) {
        const needed = Math.ceil((uP + uN - memory.buffer.byteLength) / 65536) + 1;
        memory.grow(needed);
      }
      const text = new TextDecoder().decode(new Uint8Array(memory.buffer, uP, uN));
      const parts = (lineBuf + text).split("\n");
      lineBuf = parts.pop();
      for (const line of parts) { app.stdout.push(line); out(line); }
    },
    exit(code) { throw new Exit(code); },
  };

  const browser = {
    window: () => WINDOW,
    document: () => DOCUMENT,
    release: guard((h) => release(h)),
    stat: guard((k) => [counts.value, counts.listener, counts.timer, counts.fetch, app.dispatched, memory.buffer.byteLength][k]),
    same: guard((a, b) => { const x = slot(a), y = slot(b); return !x || !y ? E_HANDLE : x.value === y.value ? 1 : 0; }),
    error: () => give(lastError),
    take(p) {
      if (!pending) return;
      const uP = p >>> 0;
      if (uP + pending.length > memory.buffer.byteLength) {
        const needed = Math.ceil((uP + pending.length - memory.buffer.byteLength) / 65536) + 1;
        memory.grow(needed);
      }
      new Uint8Array(memory.buffer, uP, pending.length).set(pending);
      pending = null;
    },
    query: guard((h, p, n) => {
      const r = node(h);
      return r && r.querySelector ? ref(r.querySelector(str(p, n))) : E_HANDLE;
    }),
    byid: guard((p, n) => ref(document.getElementById(str(p, n)))),
    create: guard((p, n) => {
      const tag = str(p, n);
      const svgTags = new Set(["svg", "lineargradient", "defs", "stop", "g", "line", "polyline", "polygon", "path", "circle", "rect", "text"]);
      const el = svgTags.has(tag.toLowerCase())
        ? document.createElementNS("http://www.w3.org/2000/svg", tag)
        : document.createElement(tag);
      return alloc(el);
    }),
    createtext: guard((p, n) => alloc(document.createTextNode(str(p, n)))),
    insert: guard((ph, ch, bh) => {
      const p = node(ph), c = node(ch), b = bh ? node(bh) : null;
      if (!p || !c || b === undefined) return E_HANDLE;
      p.insertBefore(c, b);
      return OK;
    }),
    remove: guard((h) => { const n = node(h); if (!n) return E_HANDLE; n.remove ? n.remove() : n.parentNode && n.parentNode.removeChild(n); return OK; }),
    parent: guard((h) => { const n = node(h); return n ? ref(n.parentNode) : E_HANDLE; }),
    childcount: guard((h) => { const n = node(h); return n ? n.childNodes.length : E_HANDLE; }),
    child: guard((h, i) => { const n = node(h); return n ? ref(n.childNodes[i]) : E_HANDLE; }),
    settext: guard((h, p, n) => { const e = node(h); if (!e) return E_HANDLE; e.textContent = str(p, n); return OK; }),
    text: guard((h) => { const e = node(h); return e ? give(e.textContent ?? "") : E_HANDLE; }),
    setattr: guard((h, kp, kn, vp, vn) => { const e = node(h); if (!e || !e.setAttribute) return E_HANDLE; e.setAttribute(str(kp, kn), str(vp, vn)); return OK; }),
    attr: guard((h, kp, kn) => { const e = node(h); return e && e.getAttribute ? give(e.getAttribute(str(kp, kn)) ?? "") : E_HANDLE; }),
    hasattr: guard((h, kp, kn) => { const e = node(h); return e && e.hasAttribute ? (e.hasAttribute(str(kp, kn)) ? 1 : 0) : E_HANDLE; }),
    removeattr: guard((h, kp, kn) => { const e = node(h); if (!e || !e.removeAttribute) return E_HANDLE; e.removeAttribute(str(kp, kn)); return OK; }),
    tag: guard((h) => { const e = node(h); return e ? give(e.nodeType === 1 ? e.tagName.toLowerCase() : e.nodeName) : E_HANDLE; }),
    typeof: guard((h, kp, kn) => { const o = obj(h); if (!o) return E_HANDLE; const v = o[str(kp, kn)]; return give(v === null ? "null" : typeof v); }),
    getstr: guard((h, kp, kn) => {
      const o = obj(h); if (!o) return E_HANDLE;
      const v = o[str(kp, kn)];
      if (typeof v !== "string") { lastError = `property is ${v === null ? "null" : typeof v}, not string`; return E_TYPE; }
      return give(v);
    }),
    setstr: guard((h, kp, kn, vp, vn) => { const o = obj(h); if (!o) return E_HANDLE; o[str(kp, kn)] = str(vp, vn); return OK; }),
    getint: guard((h, kp, kn, outp) => {
      const o = obj(h); if (!o) return E_HANDLE;
      let v = o[str(kp, kn)];
      if (typeof v === "boolean") v = v ? 1 : 0;
      if (typeof v !== "number" || !Number.isSafeInteger(v)) {
        lastError = typeof v === "number" ? `number ${v} is not an exact integer` : `property is ${v === null ? "null" : typeof v}, not number`;
        return E_TYPE;
      }
      new BigInt64Array(memory.buffer, outp, 1)[0] = BigInt(v);
      return OK;
    }),
    setint: guard((h, kp, kn, v) => {
      const o = obj(h); if (!o) return E_HANDLE;
      if (v > MAX_SAFE || v < -MAX_SAFE) { lastError = `${v} does not fit a JavaScript number exactly`; return E_TYPE; }
      o[str(kp, kn)] = Number(v);
      return OK;
    }),
    getbool: guard((h, kp, kn) => {
      const o = obj(h); if (!o) return E_HANDLE;
      const v = o[str(kp, kn)];
      if (typeof v !== "boolean") { lastError = `property is ${v === null ? "null" : typeof v}, not boolean`; return E_TYPE; }
      return v ? 1 : 0;
    }),
    setbool: guard((h, kp, kn, v) => { const o = obj(h); if (!o) return E_HANDLE; o[str(kp, kn)] = !!v; return OK; }),
    getobj: guard((h, kp, kn) => {
      const o = obj(h); if (!o) return E_HANDLE;
      const v = o[str(kp, kn)];
      if (v === null || v === undefined) return 0;
      if (typeof v !== "object" && typeof v !== "function") { lastError = `property is ${typeof v}, not object`; return E_TYPE; }
      return alloc(v);
    }),
    call: guard((h, kp, kn) => callMethod(h, str(kp, kn), [])),
    callstr: guard((h, kp, kn, vp, vn) => callMethod(h, str(kp, kn), [str(vp, vn)])),
    listen: guard((h, tp, tn, fn, ctx) => {
      const target = obj(h);
      if (!target || !target.addEventListener) return E_HANDLE;
      const type = str(tp, tn);
      const reg = { target, type, cb: fn, ctx, fn: null };
      const id = alloc(reg, "listener");
      if (id < 0) return id;
      // The event handle is borrowed: it ends when the callback returns
      reg.fn = (e) => { const ev = alloc(e); invoke(id, ev); if (ev > 0 && slot(ev)) drop(ev); };
      target.addEventListener(type, reg.fn);
      return id;
    }),
    timer: guard((ms, repeat, fn, ctx) => {
      const reg = { repeat: !!repeat, id: 0, cb: fn, ctx };
      const h = alloc(reg, "timer");
      if (h < 0) return h;
      const tick = () => {
        invoke(h, 0);
        if (!reg.repeat && slot(h, "timer")) drop(h); // a one-shot handle ends after its callback
      };
      reg.id = reg.repeat ? setInterval(tick, ms) : setTimeout(tick, ms);
      return h;
    }),
    fetch: guard((mp, mn, up, un, hp, hn, bp, bn, fn, ctx) => {
      const method = str(mp, mn) || "GET", url = str(up, un), body = str(bp, bn);
      const headers = new Headers();
      for (const line of str(hp, hn).split("\n")) {
        if (!line.trim()) continue;
        const i = line.indexOf(":");
        if (i <= 0) { lastError = `malformed header line: ${line}`; return E_ARG; }
        headers.append(line.slice(0, i).trim(), line.slice(i + 1).trim());
      }
      const reg = { abort: new AbortController(), cb: fn, ctx };
      const h = alloc(reg, "fetch");
      if (h < 0) return h;
      const done = (res) => {
        if (!slot(h, "fetch")) return; // released (aborted) or program ended: never call back
        const ev = alloc(res);
        invoke(h, ev);
        if (slot(ev)) drop(ev);
        if (slot(h, "fetch")) drop(h);
      };
      const init = { method, headers, signal: reg.abort.signal };
      if (body && method !== "GET" && method !== "HEAD") init.body = body;
      fetch(url, init).then(async (r) => {
        const hdrs = {};
        r.headers.forEach((v, k) => { hdrs[k] = v; });
        let text;
        try { text = await r.text(); } catch (e) { return done({ status: r.status, ok: false, error: "invalid", message: String(e), body: "", headers: hdrs }); }
        done({ status: r.status, ok: r.ok, error: r.ok ? "" : "http", message: r.statusText, body: text, headers: hdrs });
      }, (e) => {
        if (e && e.name === "AbortError") return;
        done({ status: 0, ok: false, error: "network", message: String(e && e.message), body: "", headers: {} });
      });
      return h;
    }),
  };
  function callMethod(h, name, args) {
    const o = obj(h); if (!o) return E_HANDLE;
    if (typeof o[name] !== "function") { lastError = `${name} is not a function`; return E_TYPE; }
    o[name](...args);
    return OK;
  }

  const { instance } = await WebAssembly.instantiate(bytes, { salivo, browser });
  exports = instance.exports;
  memory = exports.memory;
  try { exports._start(); }
  catch (e) {
    // main returned: status 0 keeps the module alive for its callbacks; anything else ends it
    if (e instanceof Exit) { if (e.code !== 0) stop(e.code, null); else { flush(); app.status = 0; } }
    else stop(134, `wasm trap: ${e.message}`);
  }
  app.stats = () => ({ ...counts, dispatched: app.dispatched, memoryBytes: memory.buffer.byteLength });
  app.exit = (code = 0) => stop(code, null);
  return app;
}

// =============================================================================
// CIERI CHATGPT-STYLE UI CONTROLLER (Zero Emojis, Pure Monochrome, Real Chats)
// =============================================================================

const svg = (body, size = 14) =>
  `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;
const ICON = {
  x: svg('<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>', 12),
  copy: svg('<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>'),
  check: svg('<polyline points="20 6 9 17 4 12"/>'),
  regen: svg('<polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/>'),
  chevron: svg('<polyline points="6 9 12 15 18 9"/>', 12),
  calc: svg('<rect x="4" y="2" width="16" height="20" rx="2"/><line x1="8" y1="6" x2="16" y2="6"/><line x1="8" y1="11" x2="8" y2="11"/><line x1="12" y1="11" x2="12" y2="11"/><line x1="16" y1="11" x2="16" y2="11"/><line x1="8" y1="15" x2="8" y2="15"/><line x1="12" y1="15" x2="12" y2="15"/><line x1="16" y1="15" x2="16" y2="18"/>'),
  clock: svg('<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>'),
  globe: svg('<circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>'),
  brain: svg('<path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/>'),
  code: svg('<polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/>'),
  image: svg('<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/>'),
  edit: svg('<path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/>'),
  branch: svg('<line x1="6" y1="3" x2="6" y2="15"/><circle cx="18" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M18 9a9 9 0 0 1-9 9"/>'),
  chat: svg('<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>'),
  download: svg('<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>'),
  left: svg('<polyline points="15 18 9 12 15 6"/>', 12),
  right: svg('<polyline points="9 18 15 12 9 6"/>', 12),
  pin: svg('<line x1="12" y1="17" x2="12" y2="22"/><path d="M5 17h14v-1.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V6h1a2 2 0 0 0 0-4H8a2 2 0 0 0 0 4h1v4.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24Z"/>', 12),
};

// Small syntax highlighter for code cards: comments, strings, numbers, keywords, types, Salivo's >< imports
const KEYWORDS = new Set(("module pub func let mut const global return if else while for in match struct enum trait impl self " +
  "true false break continue import from as fn def class async await new null None True False var function").split(" "));
const escapeHtml = (t) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
function highlight(code) {
  const tok = (cls, t) => `<span class="${cls}">${escapeHtml(t)}</span>`;
  return code.replace(/(\/\/.*|#.*)|("(?:\\.|[^"\\\n])*"?)|(><)|(\b\d[\d_.]*\b)|(\b[A-Za-z_]\w*\b)|([\s\S])/g,
    (m, com, str, imp, num, word, other) => {
      if (com) return tok("tok-com", com);
      if (str) return tok("tok-str", str);
      if (imp) return tok("tok-kw", imp);
      if (num) return tok("tok-num", num);
      if (word) return KEYWORDS.has(word) ? tok("tok-kw", word) : /^[A-Z]/.test(word) ? tok("tok-type", word) : word;
      return escapeHtml(other);
    });
}

function renderMarkdown(md) {
  if (!md) return "";
  // Close an unfinished code fence so half-streamed code still renders as code
  if ((md.match(/```/g) || []).length % 2) md += "\n```";

  // 1. Extract and preserve code blocks
  const codeBlocks = [];
  let text = md.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (match, lang, code) => {
    const id = `__CODE_BLOCK_${codeBlocks.length}__`;
    codeBlocks.push({ lang: lang || "salivo", code: code.trim() });
    return id;
  });

  // 2. Escape raw HTML (preserve our tokens)
  text = text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

  // 3. Inline formatting
  text = text.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
  text = text.replace(/(^|[^*\w])\*(\S(?:[^*\n]*?\S)?)\*(?!\*)/g, "$1<em>$2</em>");
  text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a class="md-link" href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  text = text.replace(/(^|[\s])(https?:\/\/[^\s<]+[^\s<.,;:!?)\]])/g, '$1<a class="md-link" href="$2" target="_blank" rel="noopener noreferrer">$2</a>');

  // 4. Headings
  text = text.replace(/^### (.*$)/gim, '<h3 class="md-h3">$1</h3>');
  text = text.replace(/^## (.*$)/gim, '<h2 class="md-h2">$1</h2>');
  text = text.replace(/^# (.*$)/gim, '<h1 class="md-h1">$1</h1>');

  // 5. Unordered Lists
  text = text.replace(/^\s*[-*]\s+(.*)$/gim, '<li class="md-li">$1</li>');
  text = text.replace(/(<li class="md-li">[\s\S]*?<\/li>)/gim, '<ul class="md-ul">$1</ul>');
  text = text.replace(/<\/ul>\s*<ul class="md-ul">/gim, "");

  // 6. Numbered Lists
  text = text.replace(/^\s*(\d+)\.\s+(.*)$/gim, '<li class="md-oli">$2</li>');
  text = text.replace(/(<li class="md-oli">[\s\S]*?<\/li>)/gim, '<ol class="md-ol">$1</ol>');
  text = text.replace(/<\/ol>\s*<ol class="md-ol">/gim, "");

  // 7. Paragraphs
  const paras = text.split(/\n{2,}/);
  text = paras.map(p => {
    p = p.trim();
    if (!p) return "";
    if (p.startsWith("<h") || p.startsWith("<ul") || p.startsWith("<ol") || p.startsWith("__CODE_BLOCK_")) {
      return p;
    }
    // Pipe tables: header row, separator row, body rows
    const rows = p.split("\n");
    if (rows.length >= 2 && rows.every((r) => r.trim().startsWith("|")) && /^\|?[\s:|-]+$/.test(rows[1].trim())) {
      const cells = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const head = cells(rows[0]).map((c) => `<th>${c}</th>`).join("");
      const body = rows.slice(2).map((r) => `<tr>${cells(r).map((c) => `<td>${c}</td>`).join("")}</tr>`).join("");
      return `<div class="md-table-wrap"><table class="md-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
    }
    return `<p class="md-p">${p.replace(/\n/g, "<br>")}</p>`;
  }).join("\n");

  // 8. Restore code blocks with high-craft cards & copy buttons
  codeBlocks.forEach((item, idx) => {
    const id = `__CODE_BLOCK_${idx}__`;
    const lang = item.lang.toLowerCase();
    const viz = VIZ_KINDS[lang];
    const escapedCode = viz ? escapeHtml(item.code) : highlight(item.code);
    const langLabel = item.lang.toUpperCase() || "CODE";
    const tabs = viz ? `<span class="viz-tabs"><button class="viz-tab" data-tab="preview">${viz}</button><button class="viz-tab" data-tab="code">Code</button></span>
          <button class="code-copy-btn viz-download">Download</button>` : "";
    const blockHtml = `
      <div class="code-card${viz ? " viz-card" : ""}"${viz ? ` data-viz="${lang}"` : ""}>
        <div class="code-card-header">
          <span class="code-card-lang">${langLabel}</span>
          ${tabs}
          <button class="code-copy-btn" onclick="navigator.clipboard.writeText(this.closest('.code-card').querySelector('code').innerText); this.textContent='Copied'; setTimeout(()=>this.textContent='Copy', 1500)">Copy</button>
        </div>
        ${viz ? '<div class="viz-preview"></div>' : ""}
        <pre><code class="language-${item.lang}">${escapedCode}</code></pre>
      </div>`;
    text = text.replace(id, blockHtml);
  });

  return text;
}

function initCieriUI() {
  const sidebar = document.getElementById("sidebar");
  const btnSidebarClose = document.getElementById("btn-sidebar-close");
  const btnSidebarOpen = document.getElementById("btn-sidebar-open");
  const btnNewChat = document.getElementById("btn-new-chat");
  const chatList = document.getElementById("chat-list");
  const btnTogglePinned = document.getElementById("btn-toggle-pinned");
  const sectionPinned = document.getElementById("section-pinned");
  const btnSidebarSearch = document.getElementById("btn-sidebar-search");
  const sidebarSearchContainer = document.getElementById("sidebar-search-container");
  const sidebarSearchInput = document.getElementById("sidebar-search-input");
  const pinnedChatList = document.getElementById("pinned-chat-list");

  // Feature Navigation Links
  const navLibrary = document.getElementById("nav-library");
  const navMore = document.getElementById("nav-more");
  const navTerms = document.getElementById("nav-terms");
  const navPrivacy = document.getElementById("nav-privacy");
  const linkTerms = document.getElementById("link-terms");
  const linkPrivacy = document.getElementById("link-privacy");

  // Feature Modal Elements
  const featureModalBackdrop = document.getElementById("feature-modal-backdrop");
  const modalTitle = document.getElementById("modal-title");
  const modalIcon = document.getElementById("modal-icon");
  const modalBody = document.getElementById("modal-body");
  const btnModalClose = document.getElementById("btn-modal-close");

  // Mandatory Terms Gate Elements
  const termsGateBackdrop = document.getElementById("terms-gate-backdrop");
  const checkTermsAgree = document.getElementById("check-terms-agree");
  const btnAcceptTermsGate = document.getElementById("btn-accept-terms-gate");

  btnTogglePinned?.addEventListener("click", () => {
    sectionPinned?.classList.toggle("collapsed");
  });
  const chatViewport = document.getElementById("chat-viewport");
  const chatFeed = document.getElementById("chat-feed");
  const promptInput = document.getElementById("prompt-input");
  const btnSend = document.getElementById("btn-send");
  const btnThink = document.getElementById("btn-think");
  const btnDebate = document.getElementById("btn-debate");
  const btnTeacher = document.getElementById("btn-teacher");
  const selPermission = document.getElementById("sel-permission");
  const selTtc = document.getElementById("sel-ttc");
  const btnAttach = document.getElementById("btn-attach");
  const fileInput = document.getElementById("file-input");
  const attachmentTray = document.getElementById("attachment-tray");
  const attachPopup = document.getElementById("attach-popup");
  const popAddFiles = document.getElementById("pop-add-files");
  const popWebSearch = document.getElementById("pop-web-search");
  const popDeepResearch = document.getElementById("pop-deep-research");
  const popupSearchInput = document.getElementById("popup-search-input");
  const btnMic = document.getElementById("btn-mic");

  let sessions = [];
  try {
    sessions = JSON.parse(localStorage.getItem("cieri_chat_sessions") || "[]");
  } catch (e) {
    sessions = [];
  }

  let activeSessionId = null;
  let isGenerating = false;
  let abortCtrl = null;
  let thinkMode = true;
  try { thinkMode = localStorage.getItem("cieri_think") !== "0"; } catch (e) {}
  btnThink?.classList.toggle("active", thinkMode);
  let teacherMode = true;
  try { teacherMode = localStorage.getItem("cieri_teacher") !== "0"; } catch (e) {}
  btnTeacher?.classList.toggle("active", teacherMode);
  let debateMode = false;
  try { debateMode = localStorage.getItem("cieri_debate") === "1"; } catch (e) {}
  btnDebate?.classList.toggle("active", debateMode);
  let permissionLevel = "safe";
  try { permissionLevel = localStorage.getItem("cieri_permission") || "safe"; } catch (e) {}
  if (selPermission) selPermission.value = permissionLevel;
  let ttcN = 1;
  try { ttcN = parseInt(localStorage.getItem("cieri_ttc") || "1", 10) || 1; } catch (e) {}
  if (selTtc) selTtc.value = String(ttcN);
  const SEND_ICON = btnSend.innerHTML;
  const STOP_ICON = `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><rect x="5" y="5" width="14" height="14" rx="2"/></svg>`;
  let currentAttachments = [];
  let activeModes = {
    web: false,
    research: false,
  };

  function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return "0 B";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  function renderAttachmentChips() {
    if (!attachmentTray) return;
    const hasAttachments = currentAttachments && currentAttachments.length > 0;
    const hasModes = activeModes.web || activeModes.research;

    if (!hasAttachments && !hasModes) {
      attachmentTray.style.display = "none";
      attachmentTray.innerHTML = "";
      return;
    }

    attachmentTray.style.display = "flex";
    attachmentTray.innerHTML = "";

    // Active mode badges (Web Search / Deep Research)
    if (activeModes.web) {
      const badge = document.createElement("div");
      badge.className = "mode-badge web";
      badge.innerHTML = `
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>
        <span>Web search</span>
        <button class="mode-badge-remove" title="Remove web search" aria-label="Remove web search">${ICON.x}</button>
      `;
      badge.querySelector(".mode-badge-remove").addEventListener("click", () => {
        activeModes.web = false;
        renderAttachmentChips();
      });
      attachmentTray.appendChild(badge);
    }

    if (activeModes.research) {
      const badge = document.createElement("div");
      badge.className = "mode-badge research";
      badge.innerHTML = `
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>
        <span>Deep research</span>
        <button class="mode-badge-remove" title="Remove deep research" aria-label="Remove deep research">${ICON.x}</button>
      `;
      badge.querySelector(".mode-badge-remove").addEventListener("click", () => {
        activeModes.research = false;
        renderAttachmentChips();
      });
      attachmentTray.appendChild(badge);
    }

    // Attached files
    currentAttachments.forEach((att, idx) => {
      const chip = document.createElement("div");
      chip.className = "attachment-chip";
      chip.innerHTML = `
        <span class="attachment-chip-icon">${att.kind === "image" ? "" : '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>'}</span>
        <span class="attachment-chip-name"></span>
        <span class="attachment-chip-size">${formatBytes(att.size)}</span>
      `;
      if (att.kind === "image") {
        const thumb = document.createElement("img");
        thumb.className = "attachment-thumb";
        thumb.src = att.thumb;
        thumb.alt = "";
        chip.querySelector(".attachment-chip-icon").appendChild(thumb);
      }
      chip.querySelector(".attachment-chip-name").textContent = att.name;
      chip.querySelector(".attachment-chip-name").title = att.name;
      const removeBtn = document.createElement("button");
      removeBtn.className = "attachment-chip-remove";
      removeBtn.title = "Remove file";
      removeBtn.innerHTML = ICON.x;
      removeBtn.setAttribute("aria-label", "Remove file");
      removeBtn.addEventListener("click", () => {
        currentAttachments.splice(idx, 1);
        renderAttachmentChips();
        adjustInput();
      });
      chip.appendChild(removeBtn);
      attachmentTray.appendChild(chip);
    });
  }

  function closePopup() {
    if (attachPopup) {
      attachPopup.style.display = "none";
      btnAttach?.classList.remove("active");
    }
  }

  // Capabilities Popup Toggle
  btnAttach?.addEventListener("click", (e) => {
    e.stopPropagation();
    if (!attachPopup) return;
    const isHidden = attachPopup.style.display === "none" || !attachPopup.style.display;
    attachPopup.style.display = isHidden ? "flex" : "none";
    btnAttach.classList.toggle("active", isHidden);
    if (isHidden && popupSearchInput) {
      popupSearchInput.value = "";
      popupSearchInput.focus();
      filterPopupItems("");
    }
  });

  document.addEventListener("click", (e) => {
    if (attachPopup && attachPopup.style.display !== "none" && !attachPopup.contains(e.target) && e.target !== btnAttach) {
      closePopup();
    }
  });

  // Popup Action: Add photos & files
  popAddFiles?.addEventListener("click", () => {
    closePopup();
    fileInput?.click();
  });

  // Popup Action: Web search
  popWebSearch?.addEventListener("click", () => {
    closePopup();
    activeModes.web = !activeModes.web;
    renderAttachmentChips();
    promptInput.focus();
  });

  // Popup Action: Deep research
  popDeepResearch?.addEventListener("click", () => {
    closePopup();
    activeModes.research = !activeModes.research;
    renderAttachmentChips();
    promptInput.focus();
  });

  // Search in popup
  function filterPopupItems(query) {
    const q = query.toLowerCase().trim();
    const items = attachPopup?.querySelectorAll(".popup-item");
    items?.forEach(item => {
      const text = item.textContent.toLowerCase();
      item.style.display = text.includes(q) ? "flex" : "none";
    });
  }
  popupSearchInput?.addEventListener("input", (e) => {
    filterPopupItems(e.target.value);
  });

  // Images are sent as pictures (the engine reads their text with Windows OCR); text and code files as text.
  const TEXT_FILE = /\.(txt|md|markdown|sal|py|js|mjs|cjs|ts|tsx|jsx|json|csv|tsv|html?|css|scss|xml|ya?ml|toml|ini|cfg|conf|log|c|h|cc|cpp|hpp|cs|java|kt|go|rs|rb|php|sh|bat|ps1|sql|r|swift|lua|dart|vue|svelte|tex|env|gitignore|dockerfile)$/i;

  function showToast(message) {
    const toast = document.createElement("div");
    toast.className = "toast";
    toast.textContent = message;
    document.body.appendChild(toast);
    setTimeout(() => toast.remove(), 4000);
  }

  async function imageAttachment(file) {
    const bmp = await createImageBitmap(file);
    const render = (maxSide, quality) => {
      const scale = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(bmp.width * scale));
      canvas.height = Math.max(1, Math.round(bmp.height * scale));
      const g = canvas.getContext("2d");
      g.fillStyle = "#ffffff"; // transparent PNGs read better on white
      g.fillRect(0, 0, canvas.width, canvas.height);
      g.drawImage(bmp, 0, 0, canvas.width, canvas.height);
      return canvas.toDataURL("image/jpeg", quality);
    };
    return { name: file.name, size: file.size, kind: "image", data: render(2000, 0.92), thumb: render(240, 0.8) };
  }

  async function addFiles(files) {
    for (const file of files) {
      try {
        if (file.type.startsWith("image/")) {
          currentAttachments.push(await imageAttachment(file));
        } else if (file.type.startsWith("text/") || /json|xml|javascript/.test(file.type) || TEXT_FILE.test(file.name)) {
          currentAttachments.push({ name: file.name, size: file.size, content: await file.text() });
        } else {
          showToast(`${file.name}: Cieri reads text, code and images, not this file type.`);
        }
      } catch (err) {
        showToast(`Could not read ${file.name}.`);
      }
    }
    renderAttachmentChips();
    adjustInput();
    promptInput.focus();
  }

  fileInput?.addEventListener("change", async (e) => {
    await addFiles(Array.from(e.target.files || []));
    fileInput.value = "";
  });

  // Drag and drop support
  const inputPill = document.querySelector(".input-pill");
  ["dragenter", "dragover"].forEach(evt => {
    window.addEventListener(evt, (e) => {
      e.preventDefault();
      inputPill?.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach(evt => {
    window.addEventListener(evt, (e) => {
      e.preventDefault();
      inputPill?.classList.remove("drag-over");
    });
  });

  window.addEventListener("drop", (e) => {
    e.preventDefault();
    inputPill?.classList.remove("drag-over");
    const files = Array.from(e.dataTransfer?.files || []);
    if (files.length) addFiles(files);
  });

  // Auto-resize textarea & enable/disable send button
  function adjustInput() {
    promptInput.style.height = "auto";
    promptInput.style.height = Math.min(promptInput.scrollHeight, 160) + "px";
    btnSend.classList.toggle("is-stop", isGenerating);
    btnSend.innerHTML = isGenerating ? STOP_ICON : SEND_ICON;
    btnSend.title = isGenerating ? "Stop generating (Esc)" : "Send message";
    btnSend.setAttribute("aria-label", btnSend.title);
    btnSend.disabled = !isGenerating && promptInput.value.trim().length === 0 && currentAttachments.length === 0;
  }
  promptInput.addEventListener("input", adjustInput);

  // Voice dictation via the browser's Web Speech API
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    if (btnMic) btnMic.style.display = "none";
  } else {
    let rec = null;
    btnMic?.addEventListener("click", () => {
      if (rec) { rec.stop(); return; }
      rec = new SpeechRec();
      rec.lang = navigator.language || "en-US";
      rec.interimResults = false;
      rec.onresult = (e) => {
        const said = Array.from(e.results).map((r) => r[0].transcript).join(" ").trim();
        promptInput.value += (promptInput.value ? " " : "") + said;
        adjustInput();
        promptInput.focus();
      };
      rec.onend = () => { rec = null; btnMic.classList.remove("active"); };
      btnMic.classList.add("active");
      rec.start();
    });
  }

  // Think button toggle
  btnThink?.addEventListener("click", () => {
    thinkMode = !thinkMode;
    btnThink.classList.toggle("active", thinkMode);
    try { localStorage.setItem("cieri_think", thinkMode ? "1" : "0"); } catch (e) {}
  });

  // Teacher button toggle
  btnTeacher?.addEventListener("click", () => {
    teacherMode = !teacherMode;
    btnTeacher.classList.toggle("active", teacherMode);
    try { localStorage.setItem("cieri_teacher", teacherMode ? "1" : "0"); } catch (e) {}
  });

  // Deep Debate button toggle (Proposer -> Critic -> Judge)
  btnDebate?.addEventListener("click", () => {
    debateMode = !debateMode;
    btnDebate.classList.toggle("active", debateMode);
    try { localStorage.setItem("cieri_debate", debateMode ? "1" : "0"); } catch (e) {}
  });

  selPermission?.addEventListener("change", () => {
    permissionLevel = selPermission.value || "safe";
    try { localStorage.setItem("cieri_permission", permissionLevel); } catch (e) {}
  });

  selTtc?.addEventListener("change", () => {
    ttcN = parseInt(selTtc.value || "1", 10) || 1;
    try { localStorage.setItem("cieri_ttc", String(ttcN)); } catch (e) {}
  });

  // Sidebar toggles
  const isPhone = () => window.matchMedia("(max-width: 768px)").matches;
  const closeSidebarOnPhone = () => isPhone() && sidebar.classList.add("collapsed");
  closeSidebarOnPhone();
  btnSidebarClose?.addEventListener("click", () => sidebar.classList.add("collapsed"));
  btnSidebarOpen?.addEventListener("click", () => sidebar.classList.remove("collapsed"));
  document.getElementById("sidebar-backdrop")?.addEventListener("click", () => sidebar.classList.add("collapsed"));

  // In-Sidebar Chat Search Toggle & Real-Time Filtering
  btnSidebarSearch?.addEventListener("click", () => {
    if (!sidebarSearchContainer) return;
    const isHidden = sidebarSearchContainer.style.display === "none" || !sidebarSearchContainer.style.display;
    sidebarSearchContainer.style.display = isHidden ? "flex" : "none";
    if (isHidden && sidebarSearchInput) {
      sidebarSearchInput.value = "";
      sidebarSearchInput.focus();
      renderSidebar();
    }
  });

  sidebarSearchInput?.addEventListener("input", (e) => {
    renderSidebar(e.target.value);
  });

  // Feature Modals System
  function openModal(title, iconSvg, contentHtml) {
    if (!featureModalBackdrop || !modalTitle || !modalBody) return;
    modalTitle.textContent = title;
    if (modalIcon) modalIcon.innerHTML = iconSvg || "";
    modalBody.innerHTML = contentHtml;
    featureModalBackdrop.style.display = "flex";
  }

  function closeModal() {
    if (featureModalBackdrop) featureModalBackdrop.style.display = "none";
  }

  btnModalClose?.addEventListener("click", closeModal);
  featureModalBackdrop?.addEventListener("click", (e) => {
    if (e.target === featureModalBackdrop) closeModal();
  });

  // 1. Library Modal Action
  navLibrary?.addEventListener("click", () => {
    const iconSvg = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="4" height="16" rx="1"/><rect x="10" y="4" width="4" height="16" rx="1"/><rect x="16" y="4" width="4" height="16" rx="1"/></svg>`;
    let filesHtml = "";
    if (currentAttachments.length === 0) {
      filesHtml = `<div style="color:#8e8e8e; font-style:italic; font-size:12px;">No files currently loaded in active session.</div>`;
    } else {
      currentAttachments.forEach((att) => {
        filesHtml += `
          <div class="modal-item-row">
            <div><strong class="att-name"></strong> <span style="color:#8e8e8e; font-size:11px;">(${formatBytes(att.size)})</span></div>
            <button class="modal-btn-secondary insert-name">Insert Name</button>
          </div>
        `;
      });
    }

    const html = `
      <div class="modal-card">
        <div class="modal-card-title">
          <span>Active Session Files</span>
          <button class="modal-btn-primary" id="btn-modal-upload">+ Upload File</button>
        </div>
        ${filesHtml}
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>Reusable Systems Snippets</span></div>
        <div class="modal-item-row">
          <div><strong>Multithreaded TCP Server (RAII Drop)</strong><br><span style="color:#8e8e8e; font-size:11px;">Deterministic cleanup with zero leaks</span></div>
          <button class="modal-btn-secondary" id="snippet-tcp">Insert</button>
        </div>
        <div class="modal-item-row">
          <div><strong>Deterministic Arena Allocator</strong><br><span style="color:#8e8e8e; font-size:11px;">Raw memory allocation via Drop trait</span></div>
          <button class="modal-btn-secondary" id="snippet-alloc">Insert</button>
        </div>
        <div class="modal-item-row">
          <div><strong>The 5 Foundational Laws of Salivo</strong><br><span style="color:#8e8e8e; font-size:11px;">Stream imports and Zero-Underscore Type Law</span></div>
          <button class="modal-btn-secondary" id="snippet-laws">Insert</button>
        </div>
      </div>
    `;
    openModal("Library & Saved Assets", iconSvg, html);

    modalBody.querySelectorAll(".insert-name").forEach((btn, i) => {
      const name = currentAttachments[i].name;
      btn.previousElementSibling.querySelector(".att-name").textContent = name;
      btn.addEventListener("click", () => {
        promptInput.value += (promptInput.value ? " " : "") + name;
        closeModal();
        adjustInput();
        promptInput.focus();
      });
    });

    document.getElementById("btn-modal-upload")?.addEventListener("click", () => {
      closeModal();
      fileInput?.click();
    });
    document.getElementById("snippet-tcp")?.addEventListener("click", () => {
      closeModal();
      promptInput.value = "Explain multithreaded TCP networking and the Drop trait in pure Salivo.";
      adjustInput();
      promptInput.focus();
    });
    document.getElementById("snippet-alloc")?.addEventListener("click", () => {
      closeModal();
      promptInput.value = "Show how to build a high-performance memory allocator in Salivo.";
      adjustInput();
      promptInput.focus();
    });
    document.getElementById("snippet-laws")?.addEventListener("click", () => {
      closeModal();
      promptInput.value = "What are the 5 Foundational Laws of Salivo architecture?";
      adjustInput();
      promptInput.focus();
    });
  });

  // 4. More (Settings) Modal Action
  navMore?.addEventListener("click", async () => {
    const iconSvg = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/><circle cx="5" cy="12" r="1"/></svg>`;
    const html = `
      <div class="modal-card">
        <div class="modal-card-title"><span>Engine Status</span></div>
        <div id="engine-status-rows" style="color:#8e8e8e; font-size:12px;">Checking engine...</div>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>Memory</span></div>
        <div id="memory-rows" style="color:#8e8e8e; font-size:12px;">Loading...</div>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>Session Management</span></div>
        <div class="modal-item-row">
          <span>Clear All Saved Chat History</span>
          <button class="modal-btn-secondary" style="color:#ff5555; border-color:rgba(255,85,85,0.4);" id="btn-clear-all-sessions">Clear All Chats</button>
        </div>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>Legal &amp; Data Sovereignty</span></div>
        <div class="modal-item-row">
          <span>Terms of Use &amp; Uncensored Model Disclaimer</span>
          <button class="modal-btn-secondary" id="btn-settings-terms">View Terms</button>
        </div>
        <div class="modal-item-row">
          <span>Privacy Policy &amp; Local Processing Guarantee</span>
          <button class="modal-btn-secondary" id="btn-settings-privacy">View Policy</button>
        </div>
      </div>
    `;
    openModal("Settings & Engine Status", iconSvg, html);

    document.getElementById("btn-settings-terms")?.addEventListener("click", () => {
      openTermsModal();
    });
    document.getElementById("btn-settings-privacy")?.addEventListener("click", () => {
      openPrivacyModal();
    });

    document.getElementById("btn-clear-all-sessions")?.addEventListener("click", () => {
      if (confirm("Are you sure you want to clear all saved conversations?")) {
        sessions = [];
        saveSessions();
        startNewChat();
        closeModal();
      }
    });

    const memoryRows = document.getElementById("memory-rows");
    const renderMemory = (items) => {
      if (!Array.isArray(items) || !items.length) {
        memoryRows.textContent = "Nothing saved yet. Ask Cieri to remember something in any chat.";
        return;
      }
      memoryRows.replaceChildren(...items.map((fact, i) => {
        const row = document.createElement("div");
        row.className = "modal-item-row";
        row.innerHTML = `<span></span><button class="chat-item-btn delete" title="Forget" aria-label="Forget">${ICON.x}</button>`;
        row.firstChild.textContent = fact;
        row.querySelector("button").addEventListener("click", async () => {
          try { renderMemory(await (await fetch("/api/memory/forget", { method: "POST", body: String(i) })).json()); } catch (e) {}
        });
        return row;
      }));
    };
    fetch("/api/memory").then((r) => r.json()).then(renderMemory, () => (memoryRows.textContent = "Engine offline."));

    const rows = document.getElementById("engine-status-rows");
    let st = { status: "offline" };
    try { st = await (await fetch("/api/status")).json(); } catch (e) {}
    if (!rows) return;
    if (st.status !== "online") {
      rows.textContent = "Engine offline (port 4242). Run start_engine.bat.";
      return;
    }
    rows.innerHTML = "";
    [["Model", st.model], ["Parameters", st.parameters], ["Runtime", st.engine && st.quant && `${st.engine} (${st.quant})`],
     ["LoRA Adapter", st.lora], ["Compiler Backend", st.backend], ["Shell/Git Level", st.permission_level],
     ["Memory window", st.context && `${st.context.toLocaleString()} tokens`], ["Device", st.device],
     ["GPU memory (all apps)", st.gpu_memory]].filter(([, v]) => v).forEach(([k, v]) => {
      const row = document.createElement("div");
      row.className = "modal-item-row";
      row.innerHTML = "<span></span><strong></strong>";
      row.children[0].textContent = k;
      row.children[1].textContent = v ?? "-";
      rows.appendChild(row);
    });
  });

  // Legal & Privacy System (Strict Sovereign Monochrome / Zero Emojis)
  const TERMS_ICON = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>`;
  const PRIVACY_ICON = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>`;

  function getTermsHtml() {
    return `
      <div class="legal-notice-banner">
        <div class="legal-notice-heading">CRITICAL NOTICE: UNCENSORED LOCAL INTELLIGENCE</div>
        <div class="legal-notice-sub">The model operates without corporate guardrails, safety filters, or automated censorship. Review the terms of use and disclaimer below.</div>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>1. Uncensored Model Architecture</span></div>
        <p class="legal-text">Cieri executes inference locally on your hardware. The model operates without safety filters, corporate guardrails, or administrative refusal mechanisms. Responses are generated solely through statistical pattern prediction based on user prompts.</p>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>2. Total Disclaimer of Responsibility &amp; Zero Liability</span></div>
        <p class="legal-text">The creators, developers, contributors, and distributors of Cieri are <strong>not responsible for any response, output, representation, or information</strong> produced by this model. We explicitly disclaim all liability for any direct, indirect, incidental, punitive, or consequential damages resulting from the use or inability to use this software.</p>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>3. Harm, Injury &amp; Dangerous Information Disclaimer</span></div>
        <p class="legal-text">The creators and maintainers are <strong>not responsible if this language model harms or does anything bad</strong>. This includes, without limitation, the generation of harmful, dangerous, offensive, unlawful, sexually explicit, incorrect, or deceptive information. The authors bear zero accountability for any digital, physical, financial, emotional, or legal harm caused by model outputs.</p>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>4. Sole User Assumption of Risk &amp; Accountability</span></div>
        <p class="legal-text">You acknowledge and agree that you use this software entirely at your own risk. You assume <strong>100% sole accountability and full responsibility</strong> for all prompts submitted, all generated outputs, and any actions taken, instructions executed, or decisions made based on model responses. You are solely responsible for compliance with all applicable local, national, and international laws.</p>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>5. Software Provided &quot;AS IS&quot;</span></div>
        <p class="legal-text">This software, its model weights, and its accompanying utilities are provided strictly &quot;AS IS&quot;, without warranties of any kind, either express or implied, including warranties of merchantability, fitness for a particular purpose, and non-infringement.</p>
      </div>
    `;
  }

  function getPrivacyHtml() {
    return `
      <div class="legal-notice-banner">
        <div class="legal-notice-heading">PRIVACY GUARANTEE: 100% SOVEREIGN LOCAL PROCESSING</div>
        <div class="legal-notice-sub">Cieri is designed for zero data leakage, zero telemetry, and complete user sovereignty.</div>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>1. 100% Local Inference &amp; Offline Execution</span></div>
        <p class="legal-text">All neural computations, weights processing, tokenization, context memory, and response generations execute strictly on your local machine and GPU. Your prompts, inputs, and generations are never transmitted to any external servers or cloud infrastructure.</p>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>2. Zero Telemetry, Tracking, or Analytics</span></div>
        <p class="legal-text">Cieri contains zero telemetry beacons, zero analytics trackers, zero session recording tools, and zero third-party monitoring code. No logs or usage metrics leave your device.</p>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>3. Local Data Storage &amp; Sovereignty</span></div>
        <p class="legal-text">Conversation histories, branching states, system settings, and long-term memory facts (stored locally in memory.json) reside exclusively on your local storage. You maintain complete sovereignty and ownership over your data at all times.</p>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>4. Optional Web Search &amp; Direct Network Requests</span></div>
        <p class="legal-text">When you explicitly select Web Search or Deep Research, network requests are made directly from your system to DuckDuckGo and the retrieved websites over HTTPS. No intermediary logging servers or data-broker proxies are utilized.</p>
      </div>
      <div class="modal-card">
        <div class="modal-card-title"><span>5. Complete Data Deletion &amp; Portability</span></div>
        <p class="legal-text">You have the absolute right to export conversations as Markdown files, inspect and forget individual memories, or wipe all conversation sessions permanently from the Settings menu.</p>
      </div>
    `;
  }

  function openTermsModal() {
    openModal("Terms of Use & Disclaimer", TERMS_ICON, getTermsHtml());
  }

  function openPrivacyModal() {
    openModal("Privacy Policy & Local Processing Guarantee", PRIVACY_ICON, getPrivacyHtml());
  }

  navTerms?.addEventListener("click", () => {
    openTermsModal();
    closeSidebarOnPhone();
  });
  navPrivacy?.addEventListener("click", () => {
    openPrivacyModal();
    closeSidebarOnPhone();
  });
  linkTerms?.addEventListener("click", openTermsModal);
  linkPrivacy?.addEventListener("click", openPrivacyModal);

  // Mandatory Terms Agreement Gate logic
  checkTermsAgree?.addEventListener("change", () => {
    if (btnAcceptTermsGate) {
      btnAcceptTermsGate.disabled = !checkTermsAgree.checked;
    }
  });

  btnAcceptTermsGate?.addEventListener("click", () => {
    if (checkTermsAgree && checkTermsAgree.checked) {
      localStorage.setItem("cieri_terms_accepted", new Date().toISOString());
      if (termsGateBackdrop) termsGateBackdrop.style.display = "none";
    }
  });

  if (!localStorage.getItem("cieri_terms_accepted") && termsGateBackdrop) {
    termsGateBackdrop.style.display = "flex";
  }

  // Handle URL deep linking (e.g. /terms, /privacy, #terms, #privacy)
  if (window.location.pathname === "/terms" || window.location.hash === "#terms") {
    openTermsModal();
  } else if (window.location.pathname === "/privacy" || window.location.hash === "#privacy") {
    openPrivacyModal();
  }

  // Sidebar: pinned chats, then chats grouped by date with a preview line; search also matches message text
  const sessionTime = (s) => s.updated || Number(String(s.id).split("_")[1]) || 0;
  const plain = (t) => (t || "").replace(/```[\s\S]*?(```|$)/g, " [code] ").replace(/[#*_`>|-]+/g, " ").replace(/\s+/g, " ").trim();

  function dayGroup(t) {
    const today = new Date();
    today.setHours(0, 0, 0, 0);
    const day = 864e5;
    if (t >= +today) return "Today";
    if (t >= today - day) return "Yesterday";
    if (t >= today - 7 * day) return "Previous 7 days";
    if (t >= today - 30 * day) return "Previous 30 days";
    return "Older";
  }

  function relTime(t) {
    const m = Math.round((Date.now() - t) / 6e4);
    if (m < 1) return "now";
    if (m < 60) return `${m}m`;
    if (m < 1440) return `${Math.round(m / 60)}h`;
    if (m < 10080) return `${Math.round(m / 1440)}d`;
    return new Date(t).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  }

  function exportChat(s) {
    const lines = [`# ${s.title || "Conversation"}`, ""];
    for (const m of s.messages) lines.push(`**${m.role === "user" ? "You" : "Cieri"}:**`, "", m.text || "", "");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/markdown" }));
    link.download = `${(s.title || "chat").replace(/[^\w\- ]+/g, "").trim() || "chat"}.md`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  function renameChat(s, item) {
    const title = item.querySelector(".chat-item-title");
    const input = document.createElement("input");
    input.className = "chat-rename";
    input.value = s.title || "";
    title.replaceWith(input);
    input.focus();
    input.select();
    let done = false;
    const finish = (save) => {
      if (done) return;
      done = true;
      if (save && input.value.trim()) s.title = input.value.trim();
      saveSessions();
      renderSidebar(sidebarSearchInput?.value || "");
    };
    input.addEventListener("click", (e) => e.stopPropagation());
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") finish(true);
      if (e.key === "Escape") { e.stopPropagation(); finish(false); }
    });
    input.addEventListener("blur", () => finish(true));
  }

  function chatItem(s) {
    const item = document.createElement("div");
    item.className = "chat-item" + (s.id === activeSessionId ? " active" : "");
    const last = [...s.messages].reverse().find((m) => m.text);
    item.innerHTML = `
      <span class="chat-item-icon">${s.branchOf ? ICON.branch : ICON.chat}</span>
      <div class="chat-item-text"><span class="chat-item-title"></span><span class="chat-item-sub"></span></div>
      <div class="chat-item-actions"></div>`;
    item.querySelector(".chat-item-title").textContent = s.title || "Conversation";
    item.querySelector(".chat-item-sub").textContent = [plain(last?.text).slice(0, 60), relTime(sessionTime(s))].filter(Boolean).join(" \u00b7 ");
    if (s.branchOf) item.title = "Branched from another chat";
    const actions = item.querySelector(".chat-item-actions");
    const action = (cls, icon, label, fn) => {
      const b = document.createElement("button");
      b.className = `chat-item-btn ${cls}`;
      b.title = label;
      b.setAttribute("aria-label", label);
      b.innerHTML = icon;
      b.addEventListener("click", (e) => { e.stopPropagation(); fn(); });
      actions.appendChild(b);
      return b;
    };
    action("pin", ICON.pin, s.pinned ? "Unpin" : "Pin", () => {
      s.pinned = !s.pinned;
      saveSessions();
      renderSidebar(sidebarSearchInput?.value || "");
    }).classList.toggle("is-pinned", !!s.pinned);
    action("rename", ICON.edit, "Rename", () => renameChat(s, item));
    action("export", ICON.download, "Export as Markdown", () => exportChat(s));
    action("delete", ICON.x, "Delete", () => deleteSession(s.id));
    item.addEventListener("click", () => {
      if (s.id !== activeSessionId) switchSession(s.id); // the open chat is not redrawn, so double-click can rename it
      closeSidebarOnPhone();
    });
    item.addEventListener("dblclick", (e) => { e.preventDefault(); renameChat(s, item); });
    return item;
  }

  function renderSidebar(query = "") {
    chatList.innerHTML = "";
    if (pinnedChatList) pinnedChatList.innerHTML = "";
    const q = (query || "").toLowerCase().trim();
    let list = [...(sessions || [])].sort((a, b) => sessionTime(b) - sessionTime(a));
    if (q) list = list.filter((s) => [s.title, ...s.messages.map((m) => m.text)].join(" ").toLowerCase().includes(q));

    if (sectionPinned) sectionPinned.style.display = list.some((s) => s.pinned) ? "" : "none";
    if (list.length === 0) {
      const notice = document.createElement("div");
      notice.className = "no-chats-notice";
      notice.textContent = q ? "No matching chats found." : "Your chats will appear here.";
      chatList.appendChild(notice);
      return;
    }
    let group = "";
    for (const s of list) {
      if (s.pinned && pinnedChatList) { pinnedChatList.appendChild(chatItem(s)); continue; }
      const g = dayGroup(sessionTime(s));
      if (g !== group) {
        group = g;
        const title = document.createElement("div");
        title.className = "chat-group-title";
        title.textContent = g;
        chatList.appendChild(title);
      }
      chatList.appendChild(chatItem(s));
    }
  }

  function saveSessions() {
    try {
      localStorage.setItem("cieri_chat_sessions", JSON.stringify(sessions, (k, v) =>
        (k === "pendingImages" || ((k === "payload" || k === "context") && v.length > 200000) ? undefined : v)));
    } catch (e) {}
  }

  function deleteSession(id) {
    sessions = sessions.filter((s) => s.id !== id);
    saveSessions();
    if (activeSessionId === id) {
      startNewChat();
    } else {
      renderSidebar();
    }
  }

  function startNewChat() {
    abortCtrl?.abort();
    activeSessionId = null;
    currentAttachments = [];
    renderAttachmentChips();
    chatFeed.innerHTML = "";
    chatViewport.className = "chat-viewport state-empty";
    promptInput.value = "";
    adjustInput();
    renderSidebar();
    promptInput.focus();
  }
  btnNewChat?.addEventListener("click", () => {
    startNewChat();
    closeSidebarOnPhone();
  });

  function switchSession(id) {
    const s = sessions.find((x) => x.id === id);
    if (!s) return;
    abortCtrl?.abort();
    activeSessionId = id;
    currentAttachments = [];
    renderAttachmentChips();
    chatFeed.innerHTML = "";
    chatViewport.className = "chat-viewport state-chat";

    s.messages.forEach((m, i) => {
      if (m.role === "user") {
        renderUserMessage(m, i);
      } else {
        const view = createAssistantView("");
        paintAssistant(view, { thought: m.thought || "", answer: m.text || "", thinking: false, tools: m.tools || [], notes: m.notes || [] },
                       false, m.elapsed, m.stopped);
        setCollapsed(view, true);
        addActions(view, m, i === s.messages.length - 1, i);
      }
    });

    renderSidebar();
    chatFeed.scrollTop = chatFeed.scrollHeight;
    promptInput.focus();
  }

  const activeSession = () => sessions.find((x) => x.id === activeSessionId);

  function renderUserMessage(msg, index) {
    const row = document.createElement("div");
    row.className = "msg-row msg-row-user";
    const bubble = document.createElement("div");
    bubble.className = "user-bubble";
    for (const att of msg.attachments || []) {
      if (att.kind === "image" && att.thumb) {
        const img = document.createElement("img");
        img.className = "user-attached-image";
        img.src = att.thumb;
        img.alt = att.name;
        img.title = att.name;
        bubble.appendChild(img);
        continue;
      }
      const fileChip = document.createElement("div");
      fileChip.className = "user-attached-file";
      fileChip.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg><span></span><span class="user-attached-size"></span>`;
      fileChip.children[1].textContent = att.name;
      fileChip.children[2].textContent = `(${formatBytes(att.size)})`;
      bubble.appendChild(fileChip);
    }
    const textSpan = document.createElement("div");
    textSpan.textContent = msg.text;
    bubble.appendChild(textSpan);
    row.appendChild(bubble);

    // Hover actions: version switcher (after edits/regenerations), edit, copy
    const bar = document.createElement("div");
    bar.className = "user-actions";
    const session = activeSession();
    const fork = msg.fork && session?.forks?.[msg.fork];
    if (fork && fork.tails.length > 1) {
      const nav = document.createElement("div");
      nav.className = "version-nav";
      nav.innerHTML = `<button class="msg-action" title="Previous version" aria-label="Previous version">${ICON.left}</button><span></span><button class="msg-action" title="Next version" aria-label="Next version">${ICON.right}</button>`;
      nav.querySelector("span").textContent = `${fork.cur + 1} / ${fork.tails.length}`;
      nav.children[0].disabled = fork.cur === 0;
      nav.children[2].disabled = fork.cur === fork.tails.length - 1;
      nav.children[0].addEventListener("click", () => switchVersion(index, -1));
      nav.children[2].addEventListener("click", () => switchVersion(index, 1));
      bar.appendChild(nav);
      row.classList.add("has-versions");
    }
    const button = (icon, label, fn) => {
      const b = document.createElement("button");
      b.className = "msg-action";
      b.title = label;
      b.setAttribute("aria-label", label);
      b.innerHTML = icon;
      b.addEventListener("click", fn);
      bar.appendChild(b);
      return b;
    };
    button(ICON.edit, "Edit message", () => editMessage(index, row));
    const copy = button(ICON.copy, "Copy message", async () => {
      try { await navigator.clipboard.writeText(msg.text); copy.innerHTML = ICON.check; } catch (e) {}
      setTimeout(() => (copy.innerHTML = ICON.copy), 1500);
    });
    row.appendChild(bar);
    chatFeed.appendChild(row);
    chatFeed.scrollTop = chatFeed.scrollHeight;
  }

  // ---- Branching. Editing or regenerating turn i keeps the old continuation as a version:
  // session.forks[id] = { tails: [messages from turn i on, ...], cur }, and the user message at i carries fork: id.
  function forkAt(session, index, next) {
    const msgs = session.messages;
    const old = msgs[index];
    session.forks ||= {};
    if (!old.fork) {
      old.fork = "f" + Date.now().toString(36);
      session.forks[old.fork] = { tails: [], cur: 0 };
    }
    const g = session.forks[old.fork];
    g.tails[g.cur] = msgs.slice(index);
    next.fork = old.fork;
    g.tails.push([next]);
    g.cur = g.tails.length - 1;
    session.messages = msgs.slice(0, index).concat([next]);
  }

  function switchVersion(index, dir) {
    const session = activeSession();
    if (!session || isGenerating) return;
    const g = session.forks[session.messages[index].fork];
    const k = g.cur + dir;
    if (k < 0 || k >= g.tails.length) return;
    g.tails[g.cur] = session.messages.slice(index);
    g.cur = k;
    session.messages = session.messages.slice(0, index).concat(g.tails[k]);
    saveSessions();
    switchSession(session.id);
  }

  const userTurn = (m, text) => ({ role: "user", text, attachments: m.attachments, context: m.context,
                                   payload: m.context ? undefined : m.payload, pendingImages: m.pendingImages });

  function editMessage(index, row) {
    const session = activeSession();
    if (!session || isGenerating) return;
    const msg = session.messages[index];
    const box = document.createElement("div");
    box.className = "edit-box";
    box.innerHTML = `<textarea class="edit-input" rows="3"></textarea>
      <div class="edit-buttons"><button class="modal-btn-secondary">Cancel</button><button class="modal-btn-primary">Send</button></div>`;
    const input = box.querySelector("textarea");
    input.value = msg.text;
    row.replaceChildren(box);
    input.focus();
    input.setSelectionRange(input.value.length, input.value.length);
    const [cancel, save] = box.querySelectorAll("button");
    cancel.addEventListener("click", () => switchSession(session.id));
    const submit = () => {
      const text = input.value.trim();
      if (!text || isGenerating) return;
      // a message with attached files keeps their content; a plain payload had the text at its end
      const next = userTurn(msg, text);
      if (next.payload && next.payload.endsWith(msg.text)) next.payload = next.payload.slice(0, -msg.text.length) + text;
      else delete next.payload;
      forkAt(session, index, next);
      session.updated = Date.now();
      saveSessions();
      switchSession(session.id);
      generateReply(session);
    };
    save.addEventListener("click", submit);
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); }
      if (e.key === "Escape") { e.stopPropagation(); switchSession(session.id); }
    });
  }

  function branchChat(index) {
    const src = activeSession();
    if (!src || isGenerating) return;
    const messages = JSON.parse(JSON.stringify(src.messages.slice(0, index + 1),
      (k, v) => (k === "fork" || k === "pendingImages" ? undefined : v)));
    const branch = { id: "chat_" + Date.now(), title: `Branch: ${src.title || "Conversation"}`, messages, branchOf: src.id, updated: Date.now() };
    sessions.unshift(branch);
    saveSessions();
    switchSession(branch.id);
    showToast("Branched into a new chat. The original chat is unchanged.");
  }

  // Split a raw reply into reasoning, tool steps, notes and the final answer.
  // thinking = still inside <think>; the answer is the text after the last tool step.
  function parseReply(raw) {
    const out = { thought: "", thinking: false, tools: [], notes: [], answer: "" };
    let rest = raw;
    const open = rest.indexOf("<think>");
    const close = rest.indexOf("</think>", open);
    if (open === -1) rest = rest.replace(/<\/think>/g, ""); // the engine always sends <think> first when reasoning
    else {
      const start = open + 7;
      const before = rest.slice(0, open);
      if (close === -1) {
        out.thought = rest.slice(start).trim();
        out.thinking = true;
        rest = before;
      } else {
        out.thought = rest.slice(start, close).trim();
        rest = before + rest.slice(close + 8);
      }
    }
    rest = rest.replace(/<note>([\s\S]*?)<\/note>/g, (m, n) => (out.notes.push(n.trim()), ""));
    const step = /<tool_call>([\s\S]*?)<\/tool_call>(?:<tool_result>([\s\S]*?)(?:<\/tool_result>|$))?/g;
    let last = 0, m;
    while ((m = step.exec(rest))) {
      let call = {};
      try { call = JSON.parse(m[1]); } catch (e) {}
      out.tools.push({ name: call.name || "tool", args: call.arguments || {}, result: m[2] === undefined ? null : m[2].trim() });
      last = step.lastIndex;
    }
    let answer = rest.slice(last);
    const pending = answer.indexOf("<tool_call>");
    if (pending !== -1) answer = answer.slice(0, pending);
    out.answer = answer.replace(/<\/?[a-z_]*$/, "").trim(); // a marker split across network chunks
    return out;
  }

  const TOOL_INFO = {
    calculator: { icon: "calc", label: (a) => `Calculated ${a.expression || ""}` },
    current_time: { icon: "clock", label: () => "Checked the date and time" },
    web_search: { icon: "globe", label: (a) => (/^https?:\/\//.test(a.query || "") ? `Read ${new URL(a.query).hostname}` : `Searched the web: ${a.query || ""}`) },
    read_image: { icon: "image", label: (a) => `Read the image ${a.name || ""}` },
    remember: { icon: "brain", label: () => "Saved to memory" },
    check_salivo: { icon: "code", label: () => "Compiler found errors, revising the code" },
  };

  function renderToolSteps(view, steps) {
    view.tools.replaceChildren(...steps.map((t, i) => {
      const info = TOOL_INFO[t.name] || { icon: "code", label: () => `Used ${t.name}` };
      const el = document.createElement("div");
      el.className = "tool-step" + (t.result === null ? " running" : "") + (t.name === "check_salivo" ? " failed" : "")
        + (view.openTools.has(i) ? "" : " collapsed");
      el.innerHTML = `<button class="tool-head"><span class="tool-icon">${ICON[info.icon]}</span><span class="tool-label"></span><span class="thought-chevron">${ICON.chevron}</span></button><pre class="tool-body"></pre>`;
      el.querySelector(".tool-label").textContent = info.label(t.args) + (t.result === null ? "..." : "");
      el.querySelector(".tool-body").textContent = t.result || "";
      el.querySelector(".tool-head").addEventListener("click", () => {
        el.classList.toggle("collapsed");
        view.openTools[el.classList.contains("collapsed") ? "delete" : "add"](i);
      });
      return el;
    }));
  }

  const nearBottom = () => chatFeed.scrollHeight - chatFeed.scrollTop - chatFeed.clientHeight < 120;

  function createAssistantView(waitLabel) {
    const row = document.createElement("div");
    row.className = "msg-row msg-row-assistant";
    row.innerHTML = `
      <div class="assistant-avatar"><svg class="assistant-logo-icon" viewBox="0 0 512 512" aria-hidden="true"><use href="#cieri-logo"/></svg></div>
      <div class="assistant-content">
        <div class="thinking-indicator"><div class="thinking-dots"><div class="thinking-dot"></div><div class="thinking-dot"></div><div class="thinking-dot"></div></div><span class="wait-label"></span></div>
        <div class="thought-box" style="display:none">
          <button class="thought-header"><span class="thought-chevron">${ICON.chevron}</span><span class="thought-label">Thinking</span></button>
          <div class="thought-body"></div>
        </div>
        <div class="tool-steps"></div>
        <div class="response-text"></div>
        <div class="msg-notes"></div>
        <div class="msg-actions" style="display:none"></div>
      </div>`;
    const q = (sel) => row.querySelector(sel);
    const view = {
      row, indicator: q(".thinking-indicator"), box: q(".thought-box"), label: q(".thought-label"),
      chevron: q(".thought-chevron"), body: q(".thought-body"), response: q(".response-text"), actions: q(".msg-actions"),
      tools: q(".tool-steps"), notes: q(".msg-notes"), openTools: new Set(),
    };
    q(".wait-label").textContent = waitLabel;
    if (!waitLabel) view.indicator.style.display = "none";
    q(".thought-header").addEventListener("click", () => setCollapsed(view, !view.box.classList.contains("collapsed")));
    chatFeed.appendChild(row);
    return view;
  }

  function setCollapsed(view, collapsed) {
    view.box.classList.toggle("collapsed", collapsed);
  }

  // Draw one message state. live = tokens still arriving.
  function paintAssistant(view, { thought, answer, thinking, tools = [], notes = [] }, live, thoughtSecs, stopped) {
    const stick = nearBottom();
    if (tools.length) {
      view.indicator.style.display = "none";
      renderToolSteps(view, tools);
    }
    view.notes.replaceChildren(...notes.map((n) => {
      const badge = document.createElement("div");
      badge.className = "msg-badge" + (/fail/i.test(n) ? " warn" : "");
      badge.innerHTML = /fail/i.test(n) ? ICON.x : ICON.check;
      badge.append(n);
      return badge;
    }));
    if (thought || thinking) {
      view.indicator.style.display = "none";
      view.box.style.display = "";
      view.body.textContent = thought;
      const reasoning = thinking && live;
      view.box.classList.toggle("thinking", reasoning);
      view.label.textContent = reasoning ? "Thinking" : thoughtSecs ? `Thought for ${thoughtSecs}s` : "Thought process";
      if (reasoning) view.body.scrollTop = view.body.scrollHeight;
    }
    if (answer || !live) {
      view.indicator.style.display = "none";
      let html = renderMarkdown(answer);
      if (live) html += '<span class="typing-cursor"></span>';
      else if (stopped) html += '<div class="msg-note">Stopped</div>';
      else if (!answer) html += '<div class="msg-note">No final answer this time. Try Regenerate.</div>';
      view.response.innerHTML = html;
      if (!live) hydrateVisuals(view.response);
    }
    if (stick) chatFeed.scrollTop = chatFeed.scrollHeight;
  }

  function addActions(view, msg, isLast, index) {
    view.actions.style.display = "";
    view.actions.innerHTML = "";
    const copyBtn = document.createElement("button");
    copyBtn.className = "msg-action";
    copyBtn.title = "Copy";
    copyBtn.setAttribute("aria-label", "Copy reply");
    copyBtn.innerHTML = ICON.copy;
    copyBtn.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(msg.text); copyBtn.innerHTML = ICON.check; } catch (e) { copyBtn.title = "Copy failed"; }
      setTimeout(() => (copyBtn.innerHTML = ICON.copy), 1500);
    });
    view.actions.appendChild(copyBtn);
    if (index !== undefined) {
      const branchBtn = document.createElement("button");
      branchBtn.className = "msg-action";
      branchBtn.title = "Branch in new chat";
      branchBtn.setAttribute("aria-label", "Branch in new chat");
      branchBtn.innerHTML = ICON.branch;
      branchBtn.addEventListener("click", () => branchChat(index));
      view.actions.appendChild(branchBtn);
    }
    if (isLast) {
      chatFeed.querySelectorAll(".msg-regen").forEach((b) => b.remove());
      const regenBtn = document.createElement("button");
      regenBtn.className = "msg-action msg-regen";
      regenBtn.title = "Regenerate";
      regenBtn.setAttribute("aria-label", "Regenerate reply");
      regenBtn.innerHTML = ICON.regen;
      regenBtn.addEventListener("click", regenerate);
      view.actions.appendChild(regenBtn);
    }
  }

  function setGenerating(on) {
    isGenerating = on;
    adjustInput();
    if (!on) btnScrollDown.hidden = nearBottom();
  }

  // Stream a reply for the session's conversation so far
  async function generateReply(session) {
    // Stopped or compacted exchanges stay visible on screen but leave the model's context
    const msgs = session.messages;
    const recent = msgs
      .filter((m, i) => !m.stopped && !m.compacted && !(m.role === "user" && msgs[i + 1]?.stopped))
      .map((m) => ({ role: m.role, content: m.context ? `${m.context}\n\n${m.text}` : m.payload || m.text }));
    const history = session.summary
      ? [
          { role: "user", content: `[Compacted summary of earlier conversation]\n${session.summary}` },
          { role: "assistant", content: "Understood — I have our earlier context in mind." },
          ...recent,
        ]
      : recent;
    const turn = msgs[msgs.length - 1];
    const images = turn?.role === "user" ? turn.pendingImages || [] : [];
    const searching = activeModes.web || activeModes.research;
    const view = createAssistantView(searching ? "Searching the web..." : thinkMode ? "Thinking..." : "Writing...");
    chatFeed.scrollTop = chatFeed.scrollHeight;
    const ctrl = (abortCtrl = new AbortController());
    setGenerating(true);

    const t0 = performance.now();
    let raw = "", thoughtSecs = "", stopped = false, error = "", frame = 0;
    const repaint = () => {
      frame = 0;
      const parts = parseReply(raw);
      if (parts.thought && !parts.thinking && !thoughtSecs) {
        thoughtSecs = ((performance.now() - t0) / 1000).toFixed(1);
        setCollapsed(view, true); // reasoning done: fold it away, show the answer
      }
      paintAssistant(view, parts, true, thoughtSecs);
    };

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: history,
          think: thinkMode,
          teacher: teacherMode,
          deep_debate: debateMode,
          consistency: ttcN,
          best_of_n: ttcN,
          permission_level: permissionLevel,
          web: activeModes.web,
          research: activeModes.research,
          images,
        }),
        signal: ctrl.signal,
      });
      if (!resp.ok) throw new Error((await resp.text()).trim() || `Server returned HTTP ${resp.status}.`);
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        raw += decoder.decode(value, { stream: true });
        if (!frame) frame = requestAnimationFrame(repaint);
      }
      raw += decoder.decode();
    } catch (err) {
      if (err.name === "AbortError") stopped = true;
      else error = err instanceof TypeError ? "Lost connection to the Cieri web server." : err.message;
    }
    if (frame) cancelAnimationFrame(frame);
    if (abortCtrl === ctrl) abortCtrl = null;

    const parts = parseReply(raw);
    if (parts.thought && !thoughtSecs) thoughtSecs = ((performance.now() - t0) / 1000).toFixed(1);
    if (!raw.trim() && !stopped && !error) error = "The engine returned an empty reply.";
    if (parts.thought) setCollapsed(view, true);
    paintAssistant(view, parts, false, thoughtSecs, stopped || !!error);
    if (error) {
      const note = document.createElement("div");
      note.className = "msg-note msg-error";
      note.textContent = error;
      view.response.appendChild(note);
    }
    if (error) refreshStatus();
    if (raw.trim()) {
      const msg = { role: "assistant", text: parts.answer, thought: parts.thought, tools: parts.tools, notes: parts.notes,
                    elapsed: thoughtSecs, stopped: stopped || !!error };
      // What the engine read from attached images stays with the message, so follow-ups and edits keep it
      const seen = parts.tools.filter((t) => t.name === "read_image" && t.result).map((t) => `[Attached image]\n${t.result}`);
      if (seen.length && turn?.role === "user") {
        turn.context = [turn.context, ...seen].filter(Boolean).join("\n\n");
        delete turn.pendingImages;
      }
      session.messages.push(msg);
      session.updated = Date.now();
      saveSessions();
      renderSidebar(sidebarSearchInput?.value || "");
      addActions(view, msg, session.id === activeSessionId, session.messages.length - 1);
    }
    setGenerating(false);
    if (session.id === activeSessionId) promptInput.focus();
  }

  async function compactSession(session, focus = "") {
    if (!session || isGenerating) return;
    const eligible = session.messages.filter((m) => !m.stopped && !m.compacted);
    const keepTail = eligible.length > 4 ? 2 : 0;
    const toCompact = eligible.slice(0, eligible.length - keepTail);
    if (toCompact.length < 2) {
      const noteMsg = {
        role: "assistant",
        text: "Not enough earlier messages to compact yet. Have a couple more turns first, then run `/compact`.",
        compacted: true,
      };
      session.messages.push(noteMsg);
      saveSessions();
      switchSession(session.id);
      return;
    }
    const payloadMsgs = [];
    if (session.summary) {
      payloadMsgs.push({ role: "user", content: `[Previous summary]\n${session.summary}` });
      payloadMsgs.push({ role: "assistant", content: "Got it." });
    }
    for (const m of toCompact) {
      payloadMsgs.push({ role: m.role, content: m.context ? `${m.context}\n\n${m.text}` : m.payload || m.text });
    }
    const view = createAssistantView("Compacting conversation context...");
    chatFeed.scrollTop = chatFeed.scrollHeight;
    setGenerating(true);
    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: payloadMsgs, compact: true, focus, think: false, teacher: false }),
      });
      if (!resp.ok) throw new Error((await resp.text()).trim() || `HTTP ${resp.status}`);
      const raw = await resp.text();
      const parts = parseReply(raw);
      const summary = parts.answer.trim();
      if (summary) {
        toCompact.forEach((m) => { m.compacted = true; });
        session.summary = summary;
        const msg = {
          role: "assistant",
          text: summary,
          notes: parts.notes,
          compacted: true,
        };
        session.messages.push(msg);
        session.updated = Date.now();
        saveSessions();
        paintAssistant(view, { thought: "", answer: summary, thinking: false, tools: [], notes: parts.notes }, false, "", false);
        addActions(view, msg, session.id === activeSessionId, session.messages.length - 1);
      } else {
        throw new Error("Compaction returned an empty summary.");
      }
    } catch (err) {
      paintAssistant(view, { thought: "", answer: `Could not compact context: ${err.message}`, thinking: false, tools: [], notes: [] }, false, "", true);
    } finally {
      setGenerating(false);
      if (session.id === activeSessionId) promptInput.focus();
    }
  }

  function sendMessage() {
    let text = promptInput.value.trim();
    if ((!text && currentAttachments.length === 0) || isGenerating) return;

    // Built-in /compact command: summarize older turns to save context window tokens
    const compactMatch = text.match(/^\/compact(?:\s+([\s\S]*))?$/i);
    if (compactMatch && currentAttachments.length === 0) {
      promptInput.value = "";
      const session = activeSession();
      chatViewport.className = "chat-viewport state-chat";
      if (!session) {
        const view = createAssistantView("");
        paintAssistant(view, { thought: "", answer: "No active conversation to compact yet.", thinking: false, tools: [], notes: [] }, false, "", false);
        return;
      }
      compactSession(session, compactMatch[1] || "");
      return;
    }

    const attachmentsToSend = currentAttachments;
    currentAttachments = [];
    renderAttachmentChips();
    promptInput.value = "";

    const imageFiles = attachmentsToSend.filter((a) => a.kind === "image");
    const textFiles = attachmentsToSend.filter((a) => a.kind !== "image");
    if (!text) text = imageFiles.length && !textFiles.length ? "What is in this image?" : `Analyze the attached file: ${attachmentsToSend.map((a) => a.name).join(", ")}`;
    chatViewport.className = "chat-viewport state-chat";

    let session = sessions.find((s) => s.id === activeSessionId);
    if (!session) {
      session = { id: "chat_" + Date.now(), title: text.length > 28 ? text.slice(0, 28) + "..." : text, messages: [] };
      sessions.unshift(session);
      activeSessionId = session.id;
    }

    const userMsg = { role: "user", text, attachments: attachmentsToSend.map((a) => ({ name: a.name, size: a.size, kind: a.kind, thumb: a.thumb })) };
    if (textFiles.length) {
      // Full file content goes to the model now and on follow-up turns
      userMsg.context = textFiles.map((a) => `[Attached File: ${a.name}]\n\`\`\`\n${a.content}\n\`\`\``).join("\n\n");
    }
    if (imageFiles.length) userMsg.pendingImages = imageFiles.map((a) => ({ name: a.name, data: a.data }));
    session.messages.push(userMsg);
    session.updated = Date.now();
    saveSessions();
    renderSidebar(sidebarSearchInput?.value || "");
    renderUserMessage(userMsg, session.messages.length - 1);
    generateReply(session);
  }

  function regenerate() {
    // the previous reply stays available as a version (arrows on the user message)
    const session = activeSession();
    if (!session || isGenerating) return;
    const index = session.messages.map((m) => m.role).lastIndexOf("user");
    if (index === -1) return;
    const turn = session.messages[index];
    forkAt(session, index, userTurn(turn, turn.text));
    saveSessions();
    switchSession(session.id);
    generateReply(session);
  }

  btnSend.addEventListener("click", () => (isGenerating ? abortCtrl?.abort() : sendMessage()));

  promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendMessage();
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (isGenerating) abortCtrl?.abort();
    closeModal();
    closePopup();
  });

  // Engine status in the top bar and sidebar footer (skipped mid-reply: the server is busy streaming)
  const statusText = document.getElementById("engine-status-text");
  const profileSub = document.getElementById("profile-sub");
  const modelTag = document.getElementById("model-tag");
  async function refreshStatus() {
    if (isGenerating) return;
    let st = { status: "offline" };
    try { st = await (await fetch("/api/status")).json(); } catch (e) {}
    const online = st.status === "online";
    document.querySelectorAll("[data-engine-dot]").forEach((d) => d.classList.toggle("online", online));
    statusText.textContent = online ? "Engine online" : "Engine offline";
    const gpu = st.device && st.device.replace(/^NVIDIA (GeForce )?/, "").replace(/ (Laptop )?GPU$/, "");
    profileSub.textContent = online ? ["Online", gpu, st.quant].filter(Boolean).join(" \u00b7 ") : "Offline \u00b7 run start_engine.bat";
    profileSub.classList.toggle("offline", !online);
    modelTag.hidden = !(online && st.quant);
    modelTag.textContent = st.quant || "";
  }
  refreshStatus();
  setInterval(refreshStatus, 20000);

  chatFeed.addEventListener("click", (e) => {
    const card = e.target.closest(".viz-card");
    if (!card) return;
    const tab = e.target.closest(".viz-tab");
    if (tab) card.classList.toggle("show-preview", tab.dataset.tab === "preview");
    if (e.target.closest(".viz-download")) {
      const svgEl = card.querySelector(".viz-preview svg");
      const isSvg = card.dataset.viz !== "html" && (svgEl || card.dataset.viz === "svg");
      const data = svgEl ? new XMLSerializer().serializeToString(svgEl) : card.querySelector("code").textContent;
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob([data], { type: isSvg ? "image/svg+xml" : "text/html" }));
      link.download = `cieri-${card.dataset.viz}-${Date.now()}.${isSvg ? "svg" : "html"}`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }
  });

  document.getElementById("engine-card")?.addEventListener("click", () => navMore?.click());
  document.getElementById("nav-memory")?.addEventListener("click", async () => {
    navMore?.click();
    setTimeout(() => document.getElementById("memory-rows")?.closest(".modal-card")?.scrollIntoView({ behavior: "smooth" }), 150);
  });

  const btnScrollDown = document.getElementById("btn-scroll-down");
  chatFeed.addEventListener("scroll", () => (btnScrollDown.hidden = nearBottom()));
  btnScrollDown?.addEventListener("click", () => chatFeed.scrollTo({ top: chatFeed.scrollHeight, behavior: "smooth" }));

  document.querySelectorAll(".suggestion").forEach((b) => b.addEventListener("click", () => {
    promptInput.value = b.textContent;
    adjustInput();
    if (b.textContent.startsWith("Review my code")) {
      fileInput?.click(); // needs the file first
      promptInput.focus();
    } else {
      sendMessage();
    }
  }));

  // Desktop Window Controls (Minimize, Maximize/Restore, Close)
  const btnMinimize = document.getElementById("titlebar-minimize");
  const btnMaximize = document.getElementById("titlebar-maximize");
  const btnClose = document.getElementById("titlebar-close");
  const iconMax = btnMaximize?.querySelector(".titlebar-icon-max");
  const iconRestore = btnMaximize?.querySelector(".titlebar-icon-restore");

  function setMaximizedVisual(isMax) {
    if (iconMax && iconRestore && btnMaximize) {
      iconMax.style.display = isMax ? "none" : "block";
      iconRestore.style.display = isMax ? "block" : "none";
      btnMaximize.setAttribute("title", isMax ? "Restore" : "Maximize");
      btnMaximize.setAttribute("aria-label", isMax ? "Restore Window" : "Maximize Window");
    }
  }

  // Check initial window state from host
  async function checkWindowState() {
    try {
      const res = await fetch("/api/window/state");
      if (res.ok) {
        const data = await res.json();
        if (data.ok) {
          setMaximizedVisual(Boolean(data.maximized));
        }
      }
    } catch (_) {}
  }
  checkWindowState();

  btnMinimize?.addEventListener("click", async () => {
    try {
      await fetch("/api/window/minimize", { method: "POST" });
    } catch (e) {
      console.log("Minimize error:", e);
    }
  });

  btnMaximize?.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/window/maximize", { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        if (data.ok && typeof data.maximized === "boolean") {
          setMaximizedVisual(data.maximized);
          return;
        }
      }
    } catch (_) {}

    // Fallback if running outside native host (e.g. browser tab): toggle fullscreen
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen().then(() => setMaximizedVisual(true)).catch(() => {});
    } else {
      document.exitFullscreen().then(() => setMaximizedVisual(false)).catch(() => {});
    }
  });

  document.addEventListener("fullscreenchange", () => {
    setMaximizedVisual(Boolean(document.fullscreenElement));
  });

  btnClose?.addEventListener("click", async () => {
    try {
      await fetch("/api/window/close", { method: "POST" });
    } catch (_) {
      window.close();
    }
  });

  // Render initial sidebar
  renderSidebar();

  // Sync live model name / LoRA badge from /api/status
  fetch("/api/status").then((r) => r.json()).then((st) => {
    if (st && st.model) {
      document.querySelectorAll(".model-name, .engine-card-name").forEach((el) => { el.textContent = st.model; });
    }
  }).catch(() => {});
}

// Auto-run UI controller when DOM is ready
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initCieriUI);
} else {
  initCieriUI();
}

// Auto-start Salivo WebAssembly Host
(async function() {
  try {
    const res = await fetch("client.wasm");
    if (res.ok) {
      const bytes = await res.arrayBuffer();
      await startSalivo(bytes);
    }
  } catch (e) {
    console.log("[Salivo Host] WebAssembly notice:", e);
  }
})();

