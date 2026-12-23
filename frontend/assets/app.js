"use strict";

// One page, two sources: recorded debates (replays/, static host) or the FastAPI
// backend over WebSocket. Both fill the same `debate` object, drawn by show().

const $ = (id) => document.getElementById(id);
const LIVE = document.documentElement.dataset.mode === "live" &&
  !new URLSearchParams(location.search).has("replay");
const CALM = matchMedia("(prefers-reduced-motion: reduce)").matches;
const TURN_MS = [2200, 3200]; // the first round has no route to follow

// Prompts and recordings are written without accents; the page restores them.
// Any other text (new persona, new topic) is shown as it comes.
const NAMES = {
  "Le Realiste Pro-US": ["Le Réaliste", "pro-US"],
  "Le Resistant Pro-Iran": ["Le Résistant", "pro-Iran"],
  "Le Securitaire Pro-Israel": ["Le Sécuritaire", "pro-Israël"],
  "Le Pacifiste Humanitaire": ["Le Pacifiste", "humanitaire"],
  "Le Non-Aligne (Sud Global)": ["Le Non-Aligné", "(Sud global)"],
  "Le Stratege Nucleaire": ["Le Stratège", "nucléaire"],
  "L'Economiste Mondial": ["L'Économiste", "mondial"],
  "L'Historien Comparatiste": ["L'Historien", "comparatiste"],
  "Le Sceptique Mediatique": ["Le Sceptique", "médiatique"],
  "Le Militaire Pragmatique": ["Le Militaire", "pragmatique"],
  "Le Diplomate Chinois": ["Le Diplomate", "chinois"],
  "Le Citoyen Lambda": ["Le Citoyen", "lambda"],
};
const TEXTS = {
  "Une troisieme guerre mondiale est-elle probable dans les 5 prochaines annees ?":
    "Une troisième guerre mondiale est-elle probable dans les 5 prochaines années ?",
  "Un conflit direct entre l'Iran et Israel s'etendra-t-il au-dela du Moyen-Orient ?":
    "Un conflit direct entre l'Iran et Israël s'étendra-t-il au-delà du Moyen-Orient ?",
  "oui, une troisieme guerre mondiale est probable d'ici 5 ans":
    "oui, une troisième guerre mondiale est probable d'ici 5 ans",
  "non, une troisieme guerre mondiale est improbable d'ici 5 ans":
    "non, une troisième guerre mondiale est improbable d'ici 5 ans",
  "oui, il s'etendra : des combats auront lieu hors du Moyen-Orient, ou une puissance exterieure a la region (Etats-Unis, Russie, Chine, pays europeen) entrera en guerre":
    "oui, il s'étendra : des combats auront lieu hors du Moyen-Orient, ou une puissance extérieure à la région (États-Unis, Russie, Chine, pays européen) entrera en guerre",
  "non, les combats et les pays en guerre resteront limites au Moyen-Orient, meme si l'economie mondiale en subit les effets":
    "non, les combats et les pays en guerre resteront limités au Moyen-Orient, même si l'économie mondiale en subit les effets",
};
const SHORT = { S1: "Guerre mondiale", S2: "Iran et Israël", S3: "BRICS" };
const CAMPS = ["improbable", "probable", "abstention"];
const CONFIGS = {
  A: "le même modèle pour tous les agents, sans recherche documentaire",
  B: "un modèle par agent, sans recherche documentaire",
  C: "un modèle par agent, avec recherche documentaire",
  D: "un modèle par agent, dont certains affinés, avec recherche documentaire",
};

let agents = {}; // agent_id -> archetype
let debate = null; // { config, rounds, metrics, converged, done, models }
let turn = 0; // index of the round on screen
let picked = null; // agent_id of the selected seat
let timer = null;
let socket = null;
let loading = 0;

const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const nbsp = (s) => String(s).replace(/ ([?!:;»])/g, "\u00a0$1").replace(/« /g, "«\u00a0");
const text = (s) => esc(nbsp(TEXTS[s] || s));
const nameLines = (id) => NAMES[agents[id]] || [agents[id] || `Agent ${id}`];
const name = (id) => nameLines(id).join(" ");
const inner = (id) => name(id).replace(/^L(e|a) /, (_, v) => `l${v} `).replace(/^L'/, "l'");
const num = (v, digits = 2) => v == null ? "n. d."
  : v.toFixed(digits).replace("-", "\u2212").replace(".", ",");
const plural = (n, word) => `${n} ${word}${n > 1 ? "s" : ""}`;
const list = (items) => items.length < 2 ? items.join("")
  : `${items.slice(0, -1).join(", ")} et ${items.at(-1)}`;

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} : ${r.status}`);
  return r.json();
}

function fail(title, detail) {
  $("question").textContent = title;
  $("status").textContent = detail;
}

/* ---------- Recorded debates ---------- */

async function initReplay() {
  let index;
  try {
    index = await getJSON("replays/index.json");
  } catch {
    fail("Aucun débat enregistré",
      "Le fichier replays/index.json est introuvable. Il se génère avec scripts/export_replays.py.");
    return;
  }
  for (const a of Object.values(index.agents || {})) agents[a.agent_id] = a.archetype;
  const repeated = new Set(index.debates.map((d) => d.topic_id)).size < index.debates.length;
  for (const d of index.debates) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.file = d.file;
    b.textContent = (SHORT[d.topic_id] || d.topic_id) + (repeated ? ` (${d.debate_id})` : "");
    b.onclick = () => {
      history.replaceState(null, "", `#${d.debate_id}`);
      openRecording(d);
    };
    $("picker").append(b);
  }
  const first = index.debates.find((d) => d.debate_id === location.hash.slice(1)) || index.debates[0];
  if (first) openRecording(first);
}

async function openRecording(entry) {
  clearTimeout(timer);
  const request = ++loading;
  for (const b of $("picker").children) b.setAttribute("aria-pressed", b.dataset.file === entry.file);
  let rec;
  try {
    rec = await getJSON("replays/" + encodeURIComponent(entry.file));
  } catch {
    if (request === loading) {
      $("status").textContent = "Ce débat n'a pas pu être chargé. Vérifiez la connexion, puis choisissez-le à nouveau.";
    }
    return;
  }
  if (request !== loading) return; // another debate was chosen meanwhile
  debate = { config: rec.state.config, rounds: rec.state.rounds, metrics: rec.metrics,
             converged: rec.state.converged, done: true, models: entry.models || [] };
  picked = null;
  CALM ? show(debate.rounds.length - 1) : play();
}

function play() {
  clearTimeout(timer);
  picked = null;
  const step = (k) => {
    show(k);
    if (k < debate.rounds.length - 1) {
      timer = setTimeout(() => step(k + 1), TURN_MS[Math.min(k, 1)]);
    }
  };
  step(0);
}
$("replay").onclick = () => play();

/* ---------- Live debates ---------- */

async function initLive() {
  let topics, seats;
  try {
    [topics, seats] = await Promise.all([getJSON("/topics"), getJSON("/agents")]);
  } catch {
    fail("Le serveur ne répond pas", "Relancez scripts/serve.py, puis rechargez la page.");
    return;
  }
  $("launch").hidden = false;
  for (const [id, q] of Object.entries(topics)) $("topic").add(new Option(nbsp(TEXTS[q] || q), id));
  for (const a of seats) {
    agents[a.agent_id] = a.archetype;
    const label = document.createElement("label");
    label.innerHTML = `<input type="checkbox" value="${a.agent_id}" checked> ${a.agent_id}. ${esc(name(a.agent_id))}`;
    $("agents").append(label);
  }
  const chosen = () => [...$("agents").querySelectorAll(":checked")].map((i) => +i.value);
  const count = () => { $("n-agents").textContent = chosen().length; };
  $("agents").onchange = count;
  count();
  $("question").textContent = "Choisissez un sujet";
  $("status").textContent = "Chaque tour s'affiche dès que tous les agents ont répondu.";

  $("launch").onsubmit = async (event) => {
    event.preventDefault();
    const agent_ids = chosen();
    if (!agent_ids.length) { $("status").textContent = "Invitez au moins un agent."; return; }
    const go = $("launch").querySelector("button");
    go.disabled = true;
    $("status").textContent = "Les agents préparent leur première réponse.";
    try {
      const topic_id = $("topic").value;
      const r = await fetch("/debates", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic_id, max_rounds: +$("rounds").value, agent_ids }),
      });
      if (!r.ok) throw new Error(await r.text());
      debate = { config: { topic_id, question: topics[topic_id], max_rounds: +$("rounds").value },
                 rounds: [], metrics: null, converged: false, done: false, models: [] };
      picked = null;
      follow((await r.json()).debate_id, () => { go.disabled = false; });
    } catch (e) {
      go.disabled = false;
      $("status").textContent = `Le débat n'a pas démarré : ${e.message}`;
    }
  };
}

function follow(id, onclose) {
  if (socket) socket.close();
  socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/debates/${id}`);
  socket.onclose = onclose;
  socket.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "round") {
      debate.rounds[msg.round_num] = msg.round;
      debate.metrics = msg.metrics;
      debate.converged = msg.converged;
      show(msg.round_num);
    } else if (msg.type === "complete") {
      debate.done = true;
      if (debate.rounds.length) show(turn, false);
    } else if (msg.type === "error") {
      $("status").textContent = `Le débat s'est arrêté : ${msg.error}`;
    }
  };
}

/* ---------- One round on screen ---------- */

function show(k, animate = true) {
  turn = k;
  const { responses, failures = [] } = debate.rounds[k];
  for (const section of document.querySelectorAll(".speeches, .measures")) section.hidden = false;
  // Hyphenated words ("au-delà") stay on one line.
  $("question").innerHTML = text(debate.config.question).replace(/\S+-\S+/g, "<span>$&</span>");
  renderVotes(responses, failures);
  renderStatus();
  renderPlayer();
  renderMap(animate && !CALM);
  renderSeat();
  renderSpeeches(responses, failures);
  renderMeasures();
  renderProvenance();
}

function renderVotes(responses, failures) {
  const { config } = debate;
  const claims = { probable: config.vote_probable, improbable: config.vote_improbable };
  const rows = CAMPS.map((vote) => {
    const n = responses.filter((r) => r.vote === vote).length;
    const claim = claims[vote] ? `<small>${text(claims[vote])}</small>` : "";
    return `<div class="${claim ? "claim" : ""}"><b>${n}</b><span class="mark ${vote}"></span>` +
      `<span>${vote}${claim}</span></div>`;
  });
  if (failures.length) rows.push(`<div><b>${failures.length}</b><span>sans réponse</span></div>`);
  $("votes").innerHTML = rows.join("");
}

function renderStatus() {
  const last = turn === debate.rounds.length - 1;
  const { responses, failures = [] } = debate.rounds[turn];
  let line;
  if (last && debate.done) {
    const votes = CAMPS.map((v) => responses.filter((r) => r.vote === v).length);
    const best = Math.max(votes[0], votes[1]);
    const needed = Math.min(debate.config.convergence_threshold || Infinity, responses.length);
    line = debate.converged
      ? `Débat terminé en ${plural(debate.rounds.length, "tour")} : accord trouvé, ${best} voix dans le même camp.`
      : `Débat terminé en ${plural(debate.rounds.length, "tour")}, sans accord : il fallait ` +
        `${needed} voix dans le même camp, le plus grand en réunit ${best}.`;
  } else if (turn === 0) {
    line = "Premier tour : chacun prend position sans avoir lu les autres.";
  } else {
    const cited = responses.reduce((n, r) => n + r.target_agents.length, 0);
    line = `Tour ${turn + 1} : les agents ont lu le tour précédent et se répondent (${plural(cited, "citation")}).`;
  }
  if (failures.length) line += ` ${plural(failures.length, "agent")} sans réponse à ce tour.`;
  $("status").textContent = line;
}

function renderPlayer() {
  $("player").hidden = false;
  $("replay").hidden = LIVE && !debate.done;
  const box = $("turns");
  if (box.children.length !== debate.rounds.length) {
    box.innerHTML = debate.rounds.map((_, i) => `<button type="button">Tour ${i + 1}</button>`).join("");
    [...box.children].forEach((b, i) => { b.onclick = () => { clearTimeout(timer); show(i); }; });
  }
  [...box.children].forEach((b, i) => b.setAttribute("aria-pressed", i === turn));
}

/* ---------- Polar map ---------- */

// Same projection as scripts/build_map.mjs: 4 units per degree from the pole, longitude 0 downwards.
const UNITS = 4;
const SEAT_LAT = 12;
const RAD = Math.PI / 180;
const project = (lat, lon) => {
  const r = (90 - lat) * UNITS;
  return [r * Math.sin(lon * RAD), r * Math.cos(lon * RAD)];
};
const vector = (lat, lon) => [Math.cos(lat * RAD) * Math.cos(lon * RAD),
                              Math.cos(lat * RAD) * Math.sin(lon * RAD), Math.sin(lat * RAD)];

// Great circle between two seats, in screen pixels. The return route (b to a) is pushed
// to the other side, so that two agents who cite each other get two visible lines.
function route(lonA, lonB, scale, startGap, endGap) {
  const a = vector(SEAT_LAT, lonA), b = vector(SEAT_LAT, lonB);
  const angle = Math.acos(Math.min(1, Math.max(-1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])));
  const N = 48, points = [];
  for (let i = 0; i <= N; i++) {
    const t = i / N;
    const p = Math.sin((1 - t) * angle) / Math.sin(angle), q = Math.sin(t * angle) / Math.sin(angle);
    const v = a.map((x, j) => p * x + q * b[j]);
    const [x, y] = project(Math.asin(v[2]) / RAD, Math.atan2(v[1], v[0]) / RAD);
    points.push([x * scale, y * scale]);
  }
  const [dx, dy] = [points[N][0] - points[0][0], points[N][1] - points[0][1]];
  const length = Math.hypot(dx, dy);
  const bent = points.map(([x, y], i) => {
    const push = 5 * Math.sin((i / N) * Math.PI);
    return [x - (dy / length) * push, y + (dx / length) * push];
  });
  const from = bent[0], to = bent[N];
  const kept = bent.filter(([x, y]) => Math.hypot(x - from[0], y - from[1]) > startGap &&
                                       Math.hypot(x - to[0], y - to[1]) > endGap);
  return kept.length > 1 ? kept : [from, to];
}

function renderMap(animate) {
  const svg = $("map");
  const { width: W, height: H } = svg.getBoundingClientRect();
  if (!W) return;
  const named = W >= 620; // on a phone the numbers refer to the list below the map
  const ring = Math.min(W / 2 - (named ? 150 : 34), H / 2 - (named ? 84 : 34));
  const scale = ring / ((90 - SEAT_LAT) * UNITS);
  $("coast").setAttribute("transform", `translate(${W / 2} ${H / 2}) scale(${scale.toFixed(4)})`);
  if (!debate?.rounds.length) { $("debate").replaceChildren(); return; }
  const { responses, failures = [] } = debate.rounds[turn];
  const byId = Object.fromEntries(responses.map((r) => [r.agent_id, r]));
  // A silent agent keeps its seat (dashed, empty) instead of shifting everyone around.
  const ids = [...responses, ...failures].map((r) => r.agent_id).sort((a, b) => a - b);
  const seats = {};
  ids.forEach((id, i) => {
    const lon = 180 - (360 / ids.length) * i;
    const [x, y] = project(SEAT_LAT, lon);
    const conviction = byId[id]?.conviction_score ?? 5;
    seats[id] = { lon, x: x * scale, y: y * scale, r: (named ? 10 : 8) + conviction * (named ? 0.9 : 0.6) };
  });

  const routes = responses.flatMap((r) => (r.target_agents || [])
    .filter((t) => seats[t] && t !== r.agent_id)
    .map((t) => {
      const pts = route(seats[r.agent_id].lon, seats[t].lon, scale, seats[r.agent_id].r + 3, seats[t].r + 9);
      const [x, y] = pts.at(-1), [u, v] = pts.at(-2);
      return { from: r.agent_id, to: t, vote: r.vote, x, y, angle: Math.atan2(y - v, x - u) / RAD,
               d: "M" + pts.map((p) => p.map((n) => n.toFixed(1)).join(" ")).join("L") };
    }));
  const on = (r) => picked === r.from || picked === r.to ? " on" : "";

  const lines = routes.map((r) => `<path class="route ${r.vote}${on(r)}" d="${r.d}" pathLength="1"/>`).join("");
  const tips = routes.map((r) => `<path class="tip ${r.vote}${on(r)}" d="M-3 -4.5L6 0L-3 4.5Z" ` +
    `transform="translate(${r.x.toFixed(1)} ${r.y.toFixed(1)}) rotate(${r.angle.toFixed(1)})"/>`).join("");
  const top = debate.metrics?.most_influential_agent;

  const nodes = ids.map((id) => {
    const s = seats[id], r = byId[id];
    const side = Math.abs(s.x) < 8 ? 0 : Math.sign(s.x);
    const gap = s.r + 10;
    const anchor = ["end", "middle", "start"][side + 1];
    const rows = [...nameLines(id), r ? `${r.conviction_score}/10` : "sans réponse"];
    const above = side === 0 && s.y < 0;
    // Seats near the top and the bottom push their label outwards, away from the routes.
    const y0 = side ? s.y - 12 + (Math.abs(s.y) > ring * 0.7 ? Math.sign(s.y) * 20 : 0) : above ? s.y - gap - 34 : s.y + gap + 12;
    const label = named
      ? `<text class="name" text-anchor="${anchor}">` + rows.map((t, i) =>
          `<tspan x="${(s.x + side * gap).toFixed(1)}" y="${(y0 + i * 17).toFixed(1)}"` +
          `${i === rows.length - 1 ? ' class="score"' : ""}>${esc(t)}</tspan>`).join("") + "</text>"
      : "";
    const said = r ? `${r.vote}, conviction ${r.conviction_score} sur 10` : "sans réponse";
    const extra = id === top ? ", le plus influent" : "";
    return `<g class="node" role="button" tabindex="0" data-id="${id}" aria-pressed="${picked === id}" ` +
      `aria-label="${id}. ${esc(name(id))}, ${said}${extra}">` +
      `<circle class="hit" cx="${s.x}" cy="${s.y}" r="${Math.max(22, s.r + 6)}"/>` +
      `<circle class="halo" cx="${s.x}" cy="${s.y}" r="${s.r + 8}"/>` +
      (id === top || id === picked ? `<circle class="ring" cx="${s.x}" cy="${s.y}" r="${s.r + 4}"/>` : "") +
      `<circle class="disc ${r ? r.vote : "missing"}" cx="${s.x}" cy="${s.y}" r="${s.r}"/>` +
      `<text class="num${r && r.vote !== "abstention" ? "" : " dark"}" x="${s.x}" y="${s.y + 5}">${id}</text>` +
      label + "</g>";
  }).join("");

  $("debate").innerHTML = `<defs><pattern id="hatch" width="5" height="5" patternUnits="userSpaceOnUse" ` +
    `patternTransform="rotate(45)"><rect width="5" height="5" fill="#fff"/>` +
    `<rect width="1.4" height="5" fill="#15191c"/></pattern></defs>` +
    `<g transform="translate(${W / 2} ${H / 2})" class="${picked ? "focused" : ""}">` +
    `${lines}${tips}${nodes}</g>`;

  if (animate) {
    const tipEls = svg.querySelectorAll(".tip");
    svg.querySelectorAll(".route").forEach((el, i) => {
      const delay = 150 + i * 45;
      el.style.strokeDasharray = "1 1";
      el.animate([{ strokeDashoffset: 1 }, { strokeDashoffset: 0 }],
        { duration: 800, delay, easing: "cubic-bezier(.4,0,.2,1)", fill: "backwards" });
      tipEls[i].animate([{ opacity: 0 }, { opacity: 0, offset: 0.9 }, {}],
        { duration: 800, delay, fill: "backwards" });
    });
  }
}

function pick(id, refocus) {
  clearTimeout(timer);
  picked = picked === id ? null : id;
  renderMap(false);
  renderSeat();
  if (refocus) $("map").querySelector(`[data-id="${id}"]`)?.focus();
}
$("map").addEventListener("click", (e) => {
  const node = e.target.closest(".node");
  if (node) pick(+node.dataset.id);
});
$("map").addEventListener("keydown", (e) => {
  const node = e.target.closest(".node");
  if (node && (e.key === "Enter" || e.key === " ")) {
    e.preventDefault();
    pick(+node.dataset.id, true);
  }
});

function renderSeat() {
  const box = $("seat");
  if (!picked) {
    box.innerHTML = `<p class="hint">Chaque trait relie un agent à celui qu'il cite, dans la couleur de ` +
      `son vote. Plus le disque est grand, plus l'agent est convaincu ; le disque cerclé est le plus ` +
      `influent du débat. Choisissez un siège pour lire sa réponse et isoler ses échanges.</p>`;
    return;
  }
  const { responses } = debate.rounds[turn];
  const r = responses.find((x) => x.agent_id === picked);
  const citedBy = responses.filter((x) => x.target_agents.includes(picked)).map((x) => inner(x.agent_id));
  const links = [];
  if (r?.target_agents.length) links.push(`Répond à : ${list(r.target_agents.map(inner))}.`);
  if (citedBy.length) links.push(`Cité par : ${list(citedBy)}.`);
  box.innerHTML = `<h3>${picked}. ${esc(name(picked))}</h3>` +
    (r ? `<p class="vote">${r.vote}, conviction ${r.conviction_score}/10</p><p>${esc(nbsp(r.position))}</p>`
       : "<p>Pas de réponse à ce tour.</p>") +
    (links.length ? `<p class="links">${esc(nbsp(links.join(" ")))}</p>` : "") +
    `<button type="button">Revoir tous les échanges</button>`;
  box.querySelector("button").onclick = () => pick(picked);
}

/* ---------- Below the map ---------- */

function renderSpeeches(responses, failures) {
  $("speeches-title").textContent = `Ce que chacun répond au tour ${turn + 1}`;
  const groups = CAMPS.map((vote) => {
    const camp = responses.filter((r) => r.vote === vote).sort((a, b) => a.agent_id - b.agent_id);
    if (!camp.length) return "";
    return `<div class="camp"><h3><span class="mark ${vote}"></span>${vote[0].toUpperCase() + vote.slice(1)} (${camp.length})</h3><div>` +
      camp.map((r) => `<article class="speech"><h4>${r.agent_id}. ${esc(name(r.agent_id))} ` +
        `<span>${r.conviction_score}/10</span></h4><p>${esc(nbsp(r.position))}</p>` +
        (r.target_agents.length
          ? `<p class="to">Répond ${esc(list(r.target_agents.map((t) => `à ${inner(t)}`)).replace(/à le /g, "au "))}</p>`
          : "") + "</article>").join("") + "</div></div>";
  });
  if (failures.length) {
    groups.push(`<div class="camp"><h3>Sans réponse (${failures.length})</h3><div><p>` +
      `${esc(list(failures.map((f) => name(f.agent_id))))} : panne ou réponse illisible.</p></div></div>`);
  }
  $("speeches").innerHTML = groups.join("");
}

const MEASURES = [
  { title: "Convergence", get: (m) => m.convergence_index, domain: [-1, 1], base: 0, digits: 2,
    note: "1 : tous du même avis. 0 : aussi dispersés qu'au premier tour. En dessous, les avis s'écartent." },
  { title: "Polarisation", get: (m) => m.polarization, domain: [0, 1], base: 0, digits: 2,
    note: "0 : un seul camp. 1 : deux camps de même poids, en comptant les convictions." },
  { title: "Conviction moyenne", get: (m) => m.mean_conviction, domain: [1, 10], base: 1, digits: 1,
    note: "De 1 à 10, quel que soit le vote." },
  { title: "Diversité des convictions", get: (m) => m.shannon_entropy, domain: [0, Math.log2(10)], base: 0, digits: 2,
    note: "Entropie, en bits. 0 : tous aussi convaincus. 3,32 au plus." },
];

function renderMeasures() {
  const rounds = debate.metrics.rounds;
  $("measures").innerHTML = MEASURES.map((m) => {
    const W = 260, H = 112, left = 18, right = W - 24;
    const x = (i) => rounds.length < 2 ? left : left + (i * (right - left)) / (rounds.length - 1);
    const y = (v) => H - 12 - ((v - m.domain[0]) / (m.domain[1] - m.domain[0])) * (H - 40);
    const seen = rounds.map((r, i) => ({ i, v: m.get(r) })).filter((p) => p.v != null);
    const marks = seen.map((p) => {
      const now = p.i === turn;
      const labelled = now || rounds.length <= 5;
      return `<circle class="${now ? "at" : ""}" cx="${x(p.i)}" cy="${y(p.v)}" r="${now ? 5 : 3}"/>` +
        (labelled ? `<text class="${now ? "now" : ""}" x="${x(p.i)}" y="${y(p.v) + (p.v < 0 ? 24 : -12)}" text-anchor="middle">${num(p.v, m.digits)}</text>` : "");
    }).join("");
    const said = seen.map((p) => `tour ${p.i + 1} : ${num(p.v, m.digits)}`).join(", ");
    return `<div class="measure"><h3>${m.title}</h3>` +
      `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMinYMid meet" role="img" aria-label="${m.title}, ${said}">` +
      `<line class="base" x1="0" x2="${W}" y1="${y(m.base)}" y2="${y(m.base)}"/>` +
      `<path class="line" d="M${seen.map((p) => `${x(p.i)} ${y(p.v)}`).join("L")}"/>${marks}</svg>` +
      `<p>${m.note}</p></div>`;
  }).join("");

  const { most_influential_agent: top, communities = [] } = debate.metrics;
  const parts = [];
  if (top) parts.push(`Sur tout le débat, l'agent le plus influent est <b>${esc(inner(top))}</b> (PageRank des citations).`);
  if (communities.length > 1) {
    parts.push(`Ceux qui se répondent le plus forment ${communities.length} groupes : ` +
      list(communities.map((c) => c.join(", "))
        .map((c) => `(${c})`)) + ". Un groupe réunit des agents qui échangent, pas des agents d'accord.");
  }
  $("network").innerHTML = nbsp(parts.join(" "));
}

function renderProvenance() {
  const models = debate.models.map((m) => m.startsWith("vertex/") ? `${m.slice(7)} sur Vertex AI` : m);
  const setup = CONFIGS[debate.config.configuration];
  $("provenance").textContent = LIVE ? "" :
    nbsp(`Débat enregistré avec ${setup}` +
      (models.length ? ` (${models.join(", ")})` : "") + ". Le rejouer n'appelle aucun modèle.");
}

let resizing = 0;
addEventListener("resize", () => {
  cancelAnimationFrame(resizing);
  resizing = requestAnimationFrame(() => renderMap(false));
});
renderMap(false); // the empty map, until a debate opens

// The coastlines are decoration: without them the debate still plays.
fetch("assets/polar-map.svg")
  .then((r) => (r.ok ? r.text() : Promise.reject(r.status)))
  .then((svg) => {
    const map = new DOMParser().parseFromString(svg, "image/svg+xml").querySelector("#map");
    $("coast").replaceChildren(...map.childNodes);
  })
  .catch(() => {});

LIVE ? initLive() : initReplay();
