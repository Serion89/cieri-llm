// Live visuals for chat replies: diagram, chart and mermaid code blocks become SVG graphics (via Mermaid),
// html and svg blocks become sandboxed live previews.
//
// The 1.5B model writes Mermaid syntax unreliably, so it is taught two tiny formats that are converted here:
//   ```diagram   "A -> B: label" lines (first line "sequence" or "mindmap" switches the diagram kind)
//   ```chart     first line bar/line/pie, a title, then "Label: number" lines

export const VIZ_KINDS = {
  diagram: "Diagram", flowchart: "Diagram", flow: "Diagram", dataflow: "Diagram", graph: "Diagram", mermaid: "Diagram",
  sequence: "Diagram", mindmap: "Diagram", state: "Diagram", statediagram: "Diagram", er: "Diagram", erdiagram: "Diagram",
  chart: "Chart", bar: "Chart", line: "Chart", pie: "Chart",
  html: "Preview", svg: "Preview",
};
// Block names that imply the first line of the simple formats
const IMPLIED_HEADER = { sequence: "sequence", mindmap: "mindmap", bar: "bar", line: "line", pie: "pie" };

let mermaidReady = null;
let vizCount = 0;

function loadMermaid() {
  return (mermaidReady ||= new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "/vendor/mermaid.min.js";
    script.onload = () => {
      window.mermaid.initialize({
        startOnLoad: false, theme: "dark", securityLevel: "strict", fontFamily: "Geist, sans-serif",
        themeVariables: {
          background: "#1c1c1c", primaryColor: "#262626", primaryTextColor: "#ececec", primaryBorderColor: "#555555",
          secondaryColor: "#2f2f2f", tertiaryColor: "#1c1c1c", lineColor: "#8e8e8e", textColor: "#ececec",
          mainBkg: "#262626", nodeBorder: "#555555", clusterBkg: "#1f1f1f", titleColor: "#ececec", edgeLabelBackground: "#212121",
          actorBkg: "#262626", actorBorder: "#555555", actorTextColor: "#ececec", signalColor: "#b4b4b4", signalTextColor: "#ececec",
          pie1: "#7aa7ff", pie2: "#7fd1b9", pie3: "#e5b07a", pie4: "#c4a7e7", pie5: "#8e8e8e", pie6: "#f28b82",
          pieStrokeColor: "#1c1c1c", pieSectionTextColor: "#111111", pieTitleTextColor: "#ececec", pieLegendTextColor: "#d4d4d4",
          xyChart: { backgroundColor: "#1c1c1c", plotColorPalette: "#7aa7ff, #7fd1b9, #e5b07a, #c4a7e7",
                     titleColor: "#ececec", xAxisLabelColor: "#b4b4b4", yAxisLabelColor: "#b4b4b4",
                     xAxisLineColor: "#555555", yAxisLineColor: "#555555", xAxisTickColor: "#555555", yAxisTickColor: "#555555",
                     xAxisTitleColor: "#b4b4b4", yAxisTitleColor: "#b4b4b4" },
        },
      });
      resolve(window.mermaid);
    };
    script.onerror = () => { mermaidReady = null; reject(new Error("the diagram renderer did not load")); };
    document.head.appendChild(script);
  }));
}

// ------------------------------------------------------------------ converters (pure: also used by the test script)
const MERMAID_START = /^\s*((flowchart|graph)\s+(TD|TB|LR|RL|BT)\b|(sequenceDiagram|erDiagram|stateDiagram(-v2)?|classDiagram|gantt|journey|timeline|xychart-beta|quadrantChart)\b|pie\b|mindmap\s*$)/;
const ARROW = /\s*(?:-{1,2}>|={1,2}>|→|⟶)\s*/;
const safeText = (t) => t.replace(/["#;`]/g, "").replace(/[[\]{}()<>|]/g, " ").replace(/\s+/g, " ").trim() || "-";

// Drop wrapper noise small models add: a leading "mermaid" line, closing tags like </mermaid>
export const cleanMermaid = (src) => src.split("\n")
  .filter((l, i) => !/^\s*<\/?[\w-]+>\s*$/.test(l) && !(i === 0 && /^\s*mermaid\s*$/i.test(l)))
  .join("\n").trim();

function nodeShape(id, text) {
  if (/\?$/.test(text)) return `${id}{"${text}"}`;                                  // decision
  if (/\b(database|db|storage|store|cache|table)\b/i.test(text)) return `${id}[("${text}")]`;  // data store
  return `${id}["${text}"]`;
}

export function diagramToMermaid(src) {
  const lines = cleanMermaid(src).split("\n").filter((l) => l.trim() && !/^\s*(%%|\/\/)/.test(l));
  const head = (lines[0] || "").trim().toLowerCase().replace(/:$/, "");

  if (head === "mindmap") {
    const body = lines.slice(1);
    if (!body.length) throw new Error("empty mind map");
    const indent = (l) => l.match(/^\s*/)[0].length;
    const base = indent(body[0]);
    return "mindmap\n" + body.map((l, i) => {
      const text = safeText(l.trim().replace(/^[-*+]\s*/, ""));
      return i === 0 ? `  root((${text}))` : " ".repeat(4 + Math.max(0, indent(l) - base)) + text;
    }).join("\n");
  }

  const sequence = /^sequence( ?diagram)?$/.test(head);
  const body = sequence || /^(flowchart|diagram|data ?flow|graph|state ?(diagram|chart|machine)?|er ?diagram|uml)$/.test(head) ? lines.slice(1) : lines;
  const ids = new Map();
  const id = (name) => {
    const text = safeText(name);
    if (!ids.has(text)) ids.set(text, `n${ids.size}`);
    return ids.get(text);
  };
  const edges = [];
  const loose = [];
  for (const raw of body) {
    const line = raw.trim().replace(/^[-*+]\s+/, "");
    const parts = line.split(ARROW);
    if (parts.length < 2) { loose.push(line.replace(/:.*$/, "")); continue; }
    const lastColon = parts[parts.length - 1].indexOf(":");
    const label = lastColon === -1 ? "" : safeText(parts[parts.length - 1].slice(lastColon + 1));
    if (lastColon !== -1) parts[parts.length - 1] = parts[parts.length - 1].slice(0, lastColon);
    for (let i = 0; i < parts.length - 1; i++) {
      edges.push([id(parts[i]), id(parts[i + 1]), i === parts.length - 2 ? label : ""]);
    }
  }
  if (!edges.length) {  // lines without arrows are titles when there are arrows, nodes otherwise
    if (loose.length < 2) throw new Error("no arrows found");
    loose.forEach(id);
  }
  if (sequence) {
    return "sequenceDiagram\n" + [...ids].map(([text, n]) => `  participant ${n} as ${text}`).join("\n") + "\n"
      + edges.map(([a, b, l]) => `  ${a}->>${b}: ${l === "-" || !l ? " " : l}`).join("\n");
  }
  return "flowchart TD\n" + [...ids].map(([text, n]) => "  " + nodeShape(n, text)).join("\n") + "\n"
    + edges.map(([a, b, l]) => (l && l !== "-" ? `  ${a} -->|"${l}"| ${b}` : `  ${a} --> ${b}`)).join("\n");
}

export function chartToMermaid(src) {
  let type = "", title = "";
  const rows = [];
  for (const line of cleanMermaid(src).split("\n").map((l) => l.trim().replace(/^[-*+]\s+/, "")).filter(Boolean)) {
    const kv = line.match(/^["']?(.+?)["']?\s*(?:[:=\t,]|\s-\s|\s)\s*[$€£]?\s*(-?\d[\d,]*(?:\.\d+)?)\s*(%|[a-zA-Z°]{0,4})?$/);
    if (kv && !/^(x-axis|y-axis|title)\b/i.test(kv[1])) rows.push([safeText(kv[1]), parseFloat(kv[2].replace(/,/g, ""))]);
    else if (!type && /\b(bar|line|pie)\b/i.test(line) && line.split(/\s+/).length <= 4) type = line.match(/bar|line|pie/i)[0].toLowerCase();
    else if (!title) title = line.replace(/^title\s*[:=]?\s*/i, "");
  }
  if (!rows.length) throw new Error("no 'Label: number' rows found");
  title = safeText(title || "Chart");
  if ((type || "bar") === "pie") return `pie title ${title}\n` + rows.map(([k, v]) => `  "${k}" : ${v}`).join("\n");
  const max = Math.max(...rows.map((r) => r[1]), 0);
  const top = max <= 0 ? 1 : Math.ceil((max * 1.15) / 10 ** Math.floor(Math.log10(max))) * 10 ** Math.floor(Math.log10(max));
  return `xychart-beta\n  title "${title}"\n  x-axis [${rows.map(([k]) => `"${k}"`).join(", ")}]\n`
    + `  y-axis "Value" 0 --> ${top}\n  ${type || "bar"} [${rows.map((r) => r[1]).join(", ")}]`;
}

// Mermaid sources to try for a block, best first
export function candidates(kind, src) {
  if (IMPLIED_HEADER[kind] && !new RegExp(`^\\s*${IMPLIED_HEADER[kind]}\\b`, "i").test(src)) src = `${IMPLIED_HEADER[kind]}\n${src}`;
  if (["bar", "line", "pie"].includes(kind)) kind = "chart";
  const tries = [];
  const add = (f) => { try { tries.push(f()); } catch (e) { /* not this format */ } };
  const looksMermaid = MERMAID_START.test(cleanMermaid(src).split("\n")[0] || "");
  if (kind === "chart") { add(() => chartToMermaid(src)); if (looksMermaid) add(() => cleanMermaid(src)); add(() => diagramToMermaid(src.replace(/^\s*(bar|line|pie)\s*\n/i, ""))); }
  else if (looksMermaid) { add(() => cleanMermaid(src)); add(() => diagramToMermaid(src.replace(MERMAID_START, ""))); add(() => chartToMermaid(src)); }
  else { add(() => diagramToMermaid(src)); add(() => chartToMermaid(src)); }
  return tries;
}

// ------------------------------------------------------------------ rendering
// Sandboxed frames (no same-origin) report their height so previews fit their content
const FRAME_RESIZE = '<script>new ResizeObserver(()=>parent.postMessage({cieriFrameHeight:Math.ceil(document.body.getBoundingClientRect().bottom)+16},"*")).observe(document.body)<\/script>';
window.addEventListener("message", (e) => {
  const h = e.data && e.data.cieriFrameHeight;
  if (!h) return;
  for (const frame of document.querySelectorAll(".viz-frame")) {
    if (frame.contentWindow === e.source) frame.style.height = Math.min(Math.max(h, 60), 900) + "px";
  }
});

async function renderMermaid(kind, src) {
  const mermaid = await loadMermaid();
  let lastError = new Error("nothing to draw");
  for (const text of candidates(kind, src)) {
    const id = `viz-${++vizCount}`;
    try {
      return (await mermaid.render(id, text)).svg;
    } catch (err) {
      lastError = err;
    } finally {
      document.getElementById("d" + id)?.remove(); // mermaid leaves an error node in <body> on bad syntax
    }
  }
  throw lastError;
}

export async function hydrateVisuals(root) {
  for (const card of root.querySelectorAll(".viz-card:not(.hydrated)")) {
    card.classList.add("hydrated");
    const src = card.querySelector("code").textContent;
    const box = card.querySelector(".viz-preview");
    const kind = card.dataset.viz;
    try {
      if (kind === "html" || kind === "svg") {
        const frame = document.createElement("iframe");
        frame.className = "viz-frame";
        frame.setAttribute("sandbox", "allow-scripts");
        frame.title = "Live preview";
        frame.srcdoc = (kind === "svg" ? `<body style="margin:0;display:flex;justify-content:center;background:#fff">${src}</body>` : src) + FRAME_RESIZE;
        box.appendChild(frame);
      } else {
        box.innerHTML = await renderMermaid(kind, src);
      }
      card.classList.add("show-preview");
    } catch (err) {
      const note = document.createElement("div");
      note.className = "viz-error";
      note.textContent = `Could not draw this: ${String((err && err.message) || err).split("\n")[0]}`;
      box.replaceChildren(note);
      card.classList.add("show-preview", "viz-failed");
    }
  }
}
