const $ = (selector) => document.querySelector(selector);
const rainCanvas = $("#matrix-rain");
const rain = rainCanvas.getContext("2d");
const glyphs = "";
let drops = [];
let lastRainAt = 0;

function sizeRain() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  rainCanvas.width = innerWidth * dpr;
  rainCanvas.height = innerHeight * dpr;
  rainCanvas.style.width = `${innerWidth}px`;
  rainCanvas.style.height = `${innerHeight}px`;
  rain.setTransform(dpr, 0, 0, dpr, 0, 0);
  drops = Array.from({ length: Math.ceil(innerWidth / 18) }, () => Math.random() * -60);
}
function drawRain(now = 0) {
  if (now - lastRainAt >= 50) {
    lastRainAt = now;
    rain.fillStyle = "rgba(1, 3, 2, .085)";
    rain.fillRect(0, 0, innerWidth, innerHeight);
    rain.font = "14px monospace";
    drops.forEach((drop, i) => {
      rain.fillStyle = Math.random() > .985 ? "#ecfeff" : "#22d3ee";
      rain.fillText(glyphs[Math.floor(Math.random() * glyphs.length)], i * 18, drop * 18);
      drops[i] = drop * 18 > innerHeight && Math.random() > .972 ? 0 : drop + .55;
    });
  }
  requestAnimationFrame(drawRain);
}

const graphCanvas = $("#canvas-graph");
const graph = graphCanvas.getContext("webgl2", {
  alpha: true,
  antialias: true,
  powerPreference: "high-performance",
});
const kvCanvas = $("#canvas-kv");
const kv = kvCanvas.getContext("2d");
let layerNames = Array.from({ length: 28 }, (_, i) => `model.layers.${i}`);
let activations = Array.from({ length: 28 }, (_, i) => .12 + Math.abs(Math.sin(i * .72)) * .38);
const activationTrails = [];
const PATH_FADE_MS = 300;
let weightTopology = null;
let layoutCache = null;
let gpuGeometry = null;
let kvTelemetry = { tokens: 0, capacityTokens: 8192, bytes: 0, bytesPerToken: 0 };
const kvView = { zoom: 1, panX: 0, panY: 0 };
let kvGrid = null;
let frame = 0;
let renderDirty = true;
const graphView = { zoom: 1, panX: 0, panY: 0 };

if (!graph) throw new Error("This visualization requires WebGL2.");

const vertexShaderSource = `#version 300 es
  in vec2 a_position;
  uniform vec2 u_resolution;
  uniform vec2 u_pan;
  uniform float u_zoom;
  uniform float u_point_size;
  void main() {
    vec2 center = u_resolution * 0.5;
    vec2 pixel = (a_position - center) * u_zoom + center + u_pan;
    vec2 clip = pixel / u_resolution * 2.0 - 1.0;
    gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
    gl_PointSize = u_point_size;
  }`;
const fragmentShaderSource = `#version 300 es
  precision mediump float;
  uniform vec4 u_color;
  out vec4 outColor;
  void main() { outColor = u_color; }`;

function compileShader(type, source) {
  const shader = graph.createShader(type);
  graph.shaderSource(shader, source);
  graph.compileShader(shader);
  if (!graph.getShaderParameter(shader, graph.COMPILE_STATUS)) {
    throw new Error(graph.getShaderInfoLog(shader));
  }
  return shader;
}

const graphProgram = graph.createProgram();
graph.attachShader(graphProgram, compileShader(graph.VERTEX_SHADER, vertexShaderSource));
graph.attachShader(graphProgram, compileShader(graph.FRAGMENT_SHADER, fragmentShaderSource));
graph.linkProgram(graphProgram);
if (!graph.getProgramParameter(graphProgram, graph.LINK_STATUS)) {
  throw new Error(graph.getProgramInfoLog(graphProgram));
}
const graphUniforms = {
  resolution: graph.getUniformLocation(graphProgram, "u_resolution"),
  pan: graph.getUniformLocation(graphProgram, "u_pan"),
  zoom: graph.getUniformLocation(graphProgram, "u_zoom"),
  pointSize: graph.getUniformLocation(graphProgram, "u_point_size"),
  color: graph.getUniformLocation(graphProgram, "u_color"),
};
const graphPosition = graph.getAttribLocation(graphProgram, "a_position");
const graphStreamBuffer = graph.createBuffer();

function fit(canvas, context) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  return rect;
}

const fract = (value) => value - Math.floor(value);
const seeded = (seed) => fract(Math.sin(seed * 91.3458 + 17.123) * 47453.5453);

function activationPoints(values, width, height) {
  const marginX = 30;
  return values.map((activation, index) => {
    const progress = index / Math.max(1, values.length - 1);
    const envelope = Math.sin(progress * Math.PI);
    const organicOffset = Math.sin(index * 1.73) * height * .07 * envelope;
    return {
      x: marginX + progress * (width - marginX * 2),
      y: height * .5 + (.5 - activation) * height * .58 * envelope + organicOffset,
      activation,
    };
  });
}

function topologyLayout(width, height) {
  if (!weightTopology) return null;
  const cacheKey = `${Math.round(width)}:${Math.round(height)}:${weightTopology.nodes.length}`;
  if (layoutCache?.key === cacheKey) return layoutCache;

  const layerCount = Math.max(...weightTopology.nodes.map((node) => node.layer)) + 1;
  const channelsPerRow = Math.ceil(Math.sqrt(weightTopology.sampled_channels_per_layer * 1.35));
  const channelRows = Math.ceil(weightTopology.sampled_channels_per_layer / channelsPerRow);
  // Use most of the explorer canvas so each layer's sampled channels remain
  // readable without requiring an initial zoom.
  const planeWidth = Math.min(width * .58, 640);
  const planeHeight = Math.min(height * .48, 250);
  const positions = new Map();
  const planes = [];

  for (let layer = 0; layer < layerCount; layer++) {
    const depth = layer / Math.max(1, layerCount - 1);
    const scale = .58 + depth * .42;
    planes.push({
      layer,
      depth,
      scale,
      x: width * (.18 + depth * .64),
      y: height * (.16 + depth * .68),
      width: planeWidth * scale,
      height: planeHeight * scale,
    });
  }

  weightTopology.nodes.forEach((node) => {
    const plane = planes[node.layer];
    const column = node.channel % channelsPerRow;
    const row = Math.floor(node.channel / channelsPerRow);
    const normalizedX = channelsPerRow > 1 ? column / (channelsPerRow - 1) - .5 : 0;
    const normalizedY = channelRows > 1 ? row / (channelRows - 1) - .5 : 0;
    const jitterX = (seeded(node.channel * 7 + node.layer * 31) - .5) * 4;
    const jitterY = (seeded(node.channel * 11 + node.layer * 43) - .5) * 3;
    positions.set(node.id, {
      ...node,
      x: plane.x + normalizedX * plane.width * .86 + jitterX,
      y: plane.y + normalizedY * plane.height * .8 + jitterY,
      depth: plane.depth,
    });
  });
  layoutCache = { key: cacheKey, positions, planes, layerCount };
  return layoutCache;
}

function buildActiveEdges(channelLayers) {
  if (!weightTopology || !channelLayers?.length) return [];
  return weightTopology.edges.map((edge) => {
    const source = layoutCache?.positions.get(edge.source);
    const target = layoutCache?.positions.get(edge.target);
    if (!source || !target) return null;
    const sourceActivity = channelLayers[source.layer]?.[source.channel] || 0;
    const targetActivity = channelLayers[target.layer]?.[target.channel] || 0;
    return {
      ...edge,
      sourceLayer: source.layer,
      targetLayer: target.layer,
      score: edge.strength * sourceActivity * targetActivity,
    };
  }).filter((edge) => edge && edge.score > .08)
    .sort((a, b) => b.score - a.score)
    .slice(0, 160);
}

function createGpuBuffer(values, usage = graph.STATIC_DRAW) {
  const buffer = graph.createBuffer();
  graph.bindBuffer(graph.ARRAY_BUFFER, buffer);
  graph.bufferData(graph.ARRAY_BUFFER, new Float32Array(values), usage);
  return { buffer, count: values.length / 2 };
}

function ensureGpuGeometry(layout) {
  if (gpuGeometry?.key === layout.key) return gpuGeometry;
  if (gpuGeometry) {
    graph.deleteBuffer(gpuGeometry.edges.buffer);
    graph.deleteBuffer(gpuGeometry.nodes.buffer);
    graph.deleteBuffer(gpuGeometry.planes.buffer);
  }
  const edges = [];
  const nodes = [];
  const planes = [];
  weightTopology.edges.forEach((edge) => {
    const source = layout.positions.get(edge.source);
    const target = layout.positions.get(edge.target);
    if (source && target) edges.push(source.x, source.y, target.x, target.y);
  });
  layout.positions.forEach((node) => nodes.push(node.x, node.y));
  layout.planes.forEach((plane) => {
    const skew = plane.width * .1;
    const corners = [
      [plane.x - plane.width / 2 + skew, plane.y - plane.height / 2],
      [plane.x + plane.width / 2 + skew, plane.y - plane.height / 2],
      [plane.x + plane.width / 2 - skew, plane.y + plane.height / 2],
      [plane.x - plane.width / 2 - skew, plane.y + plane.height / 2],
    ];
    for (let i = 0; i < 4; i++) {
      planes.push(...corners[i], ...corners[(i + 1) % 4]);
    }
  });
  gpuGeometry = {
    key: layout.key,
    edges: createGpuBuffer(edges),
    nodes: createGpuBuffer(nodes),
    planes: createGpuBuffer(planes),
  };
  return gpuGeometry;
}

function hslToRgb(hue) {
  const k = (n) => (n + hue / 30) % 12;
  const channel = (n) => .5 - .5 * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1));
  return [channel(0), channel(8), channel(4)];
}

function drawGpuBuffer(item, mode, color, pointSize = 1) {
  if (!item?.count) return;
  graph.bindBuffer(graph.ARRAY_BUFFER, item.buffer);
  graph.enableVertexAttribArray(graphPosition);
  graph.vertexAttribPointer(graphPosition, 2, graph.FLOAT, false, 0, 0);
  graph.uniform4fv(graphUniforms.color, color);
  graph.uniform1f(graphUniforms.pointSize, pointSize);
  graph.drawArrays(mode, 0, item.count);
}

function drawTransient(values, mode, color, pointSize = 1) {
  if (!values.length) return;
  graph.bindBuffer(graph.ARRAY_BUFFER, graphStreamBuffer);
  graph.bufferData(graph.ARRAY_BUFFER, new Float32Array(values), graph.STREAM_DRAW);
  graph.enableVertexAttribArray(graphPosition);
  graph.vertexAttribPointer(graphPosition, 2, graph.FLOAT, false, 0, 0);
  graph.uniform4fv(graphUniforms.color, color);
  graph.uniform1f(graphUniforms.pointSize, pointSize);
  graph.drawArrays(mode, 0, values.length / 2);
}

function fitGraph() {
  const rect = graphCanvas.getBoundingClientRect();
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const width = Math.round(rect.width * dpr);
  const height = Math.round(rect.height * dpr);
  if (graphCanvas.width !== width || graphCanvas.height !== height) {
    graphCanvas.width = width;
    graphCanvas.height = height;
    graph.viewport(0, 0, width, height);
  }
  return rect;
}

function drawGraph() {
  const { width, height } = fitGraph();
  graph.clearColor(0, 0, 0, 0);
  graph.clear(graph.COLOR_BUFFER_BIT);
  graph.enable(graph.BLEND);
  graph.blendFunc(graph.SRC_ALPHA, graph.ONE_MINUS_SRC_ALPHA);
  graph.useProgram(graphProgram);
  graph.uniform2f(graphUniforms.resolution, width, height);
  graph.uniform2f(graphUniforms.pan, graphView.panX, graphView.panY);
  graph.uniform1f(graphUniforms.zoom, graphView.zoom);

  const layout = topologyLayout(width, height);
  if (!layout) {
    const points = activationPoints(activations, width, height);
    const line = [];
    for (let i = 1; i < points.length; i++) {
      line.push(points[i - 1].x, points[i - 1].y, points[i].x, points[i].y);
    }
    drawTransient(line, graph.LINES, [.25, 1, .44, .22]);
    return;
  }

  const geometry = ensureGpuGeometry(layout);
  drawGpuBuffer(geometry.planes, graph.LINES, [.45, .78, .86, .22]);
  drawGpuBuffer(geometry.edges, graph.LINES, [.59, .62, .68, .065]);
  drawGpuBuffer(geometry.nodes, graph.POINTS, [.72, .88, .92, .46], Math.max(1.75, graphView.zoom * 1.75));

  graph.blendFunc(graph.SRC_ALPHA, graph.ONE);
  const now = performance.now();
  for (let i = activationTrails.length - 1; i >= 0; i--) {
    const trail = activationTrails[i];
    const age = now - trail.createdAt;
    const life = 1 - age / PATH_FADE_MS;
    if (life <= 0) {
      activationTrails.splice(i, 1);
      continue;
    }
    if (!trail.activeEdges?.length) trail.activeEdges = buildActiveEdges(trail.channels);
    const reveal = Math.min(1, age / 120);
    const lines = [];
    const particles = [];
    trail.activeEdges.forEach((edge, edgeIndex) => {
      if (edge.targetLayer / Math.max(1, layout.layerCount - 1) > reveal) return;
      const source = layout.positions.get(edge.source);
      const target = layout.positions.get(edge.target);
      if (!source || !target) return;
      lines.push(source.x, source.y, target.x, target.y);
      if (edgeIndex < 50) {
        const progress = (age / 520 + edgeIndex * .071) % 1;
        particles.push(
          source.x + (target.x - source.x) * progress,
          source.y + (target.y - source.y) * progress,
        );
      }
    });
    const [red, green, blue] = hslToRgb(trail.hue);
    drawTransient(
      lines,
      graph.LINES,
      [red, green, blue, life * life],
    );
    drawTransient(
      particles,
      graph.POINTS,
      [red, green, blue, life],
      (1.5 + life * 2) * Math.sqrt(graphView.zoom),
    );
  }
}
function drawKV() {
  const { width, height } = fit(kvCanvas, kv);
  kv.clearRect(0, 0, width, height);
  const cell = width < 700 ? 13 : 16;
  const gap = 3;
  const cols = Math.max(1, Math.floor((width - 28) / (cell + gap)));
  const rows = Math.max(1, Math.floor((height - 20) / (cell + gap)));
  const utilization = Math.min(1, kvTelemetry.tokens / Math.max(1, kvTelemetry.capacityTokens));
  const active = Math.ceil(utilization * cols * rows);
  kvGrid = { cell, gap, cols, rows, active, width, height };
  kv.save();
  kv.translate(kvView.panX, kvView.panY);
  kv.scale(kvView.zoom, kvView.zoom);
  for (let i = 0; i < cols * rows; i++) {
    const x = 14 + (i % cols) * (cell + gap), y = 10 + Math.floor(i / cols) * (cell + gap);
    const on = i < active, flicker = seeded(i + kvTelemetry.tokens * .013);
    kv.fillStyle = on ? `rgba(34, ${155 + flicker * 56}, ${180 + flicker * 55}, ${.22 + flicker * .38})` : "rgba(51, 65, 85, .16)";
    kv.fillRect(x, y, cell, cell);
    if (on && flicker > .86) { kv.fillStyle = "rgba(207,250,254,.8)"; kv.fillRect(x + 3, y + 3, cell - 6, 1); }
  }
  kv.restore();
}
let lastFrameAt = 0;
function animate(now = 0) {
  if ((renderDirty || activationTrails.length) && now - lastFrameAt >= 1000 / 30) {
    lastFrameAt = now;
    frame += 1;
    drawGraph();
    drawKV();
    renderDirty = false;
  }
  requestAnimationFrame(animate);
}

const demoTopK = [
  { token: "None Yet", prob: .84},
  { token: "None Yet", prob: .61},
  { token: "None Yet", prob: .13},
  { token: "None Yet", prob: .43}, 
  { token: "None Yet", prob: .43}, 
];
current_repetition_penalty = 0.9;
current_temperature = 0.65;
document.getElementById("temperature").addEventListener("change", function() {
  let temperature = document.getElementById("temperature").value;
  document.getElementById("temperature_val").textContent = `${temperature}`;
  current_temperature = temperature;

});

document.getElementById("repetition").addEventListener("change", function() {
  let repetition = document.getElementById("repetition").value;
  document.getElementById("repetitionVAL").textContent = `${repetition}`;
  current_repetition_penalty = repetition;

});
function escapeHTML(value) { const node = document.createElement("span"); node.textContent = String(value); return node.innerHTML; }
function renderTopK(items) {
  $("#topk-bars").innerHTML = items.slice(0, 5).map((item, index) => `
    <div class="grid grid-cols-[28px_minmax(60px,.4fr)_1fr_48px] items-center gap-2.5">
      <span class="font-mono text-[9px] text-slate-600">0${index + 1}</span>
      <span class="overflow-hidden text-ellipsis whitespace-nowrap font-mono text-[11px] text-slate-200">${escapeHTML(item.token)}</span>
      <div class="h-1 overflow-hidden rounded-full bg-white/[.05]">
        <div class="h-full rounded-full bg-linear-to-r from-cyan-400 to-violet-400 shadow-[0_0_12px_rgba(34,211,238,.18)] transition-[width] duration-300 ease-out" style="width:${Math.max(2, item.prob * 100)}%"></div>
      </div>
      <span class="text-right font-mono text-[9px] text-slate-500">${(item.prob * 100).toFixed(1)}%</span>
    </div>
  `).join("");
}
function updateHUD(data) {
  renderDirty = true;
  if (data.token) { const terminal = $("#chat-output"); terminal.textContent += data.token; terminal.scrollTop = terminal.scrollHeight; }
  const path = data.ActivationPathWayAllLayers || (data.type === "ActivationPathWayAllLayers" ? data : null);
  if (path?.layers?.length) {
    layerNames = path.layers.map((layer) => layer.name);
    activations = path.layers.map((layer) => layer.normalized_activation);
    const channels = path.layers.map((layer) =>
      (layer.channels || []).map((channel) => Number(channel.activation))
    );
    // Only generation events pulse and fade; the initial fetch establishes the baseline.
    if (path.token !== null && path.token !== undefined && channels.some((layer) => layer.length)) {
      activationTrails.push({
        token: path.token,
        activations: [...activations],
        channels,
        activeEdges: null,
        hue: [112, 154, 184, 276, 318, 48][
          [...String(path.token)].reduce((sum, char) => sum + char.codePointAt(0), 0) % 6
        ],
        createdAt: performance.now()
      });
      if (activationTrails.length > 7) activationTrails.shift();
    }
  } else if (data.activations) {
    activations = data.activations.map(Number);
  }
  if (data.top_k) renderTopK(data.top_k);
  if (data.kv_cache) {
    kvTelemetry = {
      tokens: Number(data.kv_cache.tokens) || 0,
      capacityTokens: Number(data.kv_cache.capacity_tokens) || 1,
      bytes: Number(data.kv_cache.bytes) || 0,
      bytesPerToken: Number(data.kv_cache.bytes_per_token) || 0,
    };
    $("#stat-vram").textContent = `${(kvTelemetry.bytes / 1048576).toFixed(1)} MB`;
    $("#stat-tokens").textContent = `${kvTelemetry.tokens.toLocaleString()} / ${kvTelemetry.capacityTokens.toLocaleString()} TK`;
  }
  if (data.latency_ms !== null && data.latency_ms !== undefined) {
    $("#stat-latency").textContent = `${Number(data.latency_ms).toFixed(1)} MS`;
  }
  if (data.entropy !== null && data.entropy !== undefined) {
    $("#stat-entropy").textContent = Number(data.entropy).toFixed(3);
  }
}

let socket;
function connect() {
  try {
    const wsProtocol = location.protocol === "https:" ? "wss:" : "ws:";
    socket = new WebSocket(`${wsProtocol}//${location.host}/ws`);
    socket.onopen = () => $("#connection-state").textContent = "CARRIER SIGNAL LOCKED";
    socket.onmessage = (event) => updateHUD(JSON.parse(event.data));
    socket.onclose = () => $("#connection-state").textContent = "LOCAL CONSTRUCT";
    socket.onerror = () => $("#connection-state").textContent = "LOCAL CONSTRUCT";
  } catch { $("#connection-state").textContent = "LOCAL CONSTRUCT"; }
}

async function fetchAllLayerActivations() {
  try {
    const response = await fetch("/ActivationPathWayAllLayers");
    if (!response.ok) throw new Error(`activation endpoint returned ${response.status}`);
    updateHUD(await response.json());
  } catch (error) {
    console.info("Using local activation construct:", error.message);
  }
}

async function fetchWeightTopology() {
  try {
    const response = await fetch("/WeightPathwayTopology");
    if (!response.ok) throw new Error(`weight endpoint returned ${response.status}`);
    weightTopology = await response.json();
    layoutCache = null;
    gpuGeometry = null;
    renderDirty = true;
    const nodeCount = weightTopology.nodes.length.toLocaleString();
    const edgeCount = weightTopology.edges.length.toLocaleString();
    $("#topology-stat").textContent = `${nodeCount} NODES // ${edgeCount} WEIGHT PATHS`;
  } catch (error) {
    $("#topology-stat").textContent = "ACTIVATION PATH // LOCAL";
    console.info("Weight topology unavailable:", error.message);
  }
}
function submitPrompt() {
  const input = $("#prompt-input"), prompt = input.value.trim();
  if (!prompt) return;
  const terminal = $("#chat-output");
  terminal.textContent += `\n\n> ${prompt}\n\n`;
  terminal.scrollTop = terminal.scrollHeight;
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ "prompt": prompt , "detailed_controls":{"temperature":current_temperature, "repetition_penalty":current_repetition_penalty}}));
  else {
    const response = "The server is disconnected.";
    let index = 0;
    const typing = setInterval(() => {
      terminal.textContent += response[index++]; terminal.scrollTop = terminal.scrollHeight;
      if (index >= response.length) clearInterval(typing);
    }, 28);
  }
  input.value = "";
}
$("#send-btn").addEventListener("click", submitPrompt);
$("#prompt-input").addEventListener("keydown", (event) => { if (event.key === "Enter") submitPrompt(); });

const kvTooltip = $("#kv-tooltip");
let kvDrag = null;
kvCanvas.title = "Drag to pan · scroll to zoom · double-click to reset";

function inspectKvCell(event) {
  if (!kvGrid || kvDrag) {
    kvTooltip.classList.add("hidden");
    return;
  }
  const rect = kvCanvas.getBoundingClientRect();
  const worldX = (event.clientX - rect.left - kvView.panX) / kvView.zoom;
  const worldY = (event.clientY - rect.top - kvView.panY) / kvView.zoom;
  const column = Math.floor((worldX - 14) / (kvGrid.cell + kvGrid.gap));
  const row = Math.floor((worldY - 10) / (kvGrid.cell + kvGrid.gap));
  const withinX = (worldX - 14) % (kvGrid.cell + kvGrid.gap);
  const withinY = (worldY - 10) % (kvGrid.cell + kvGrid.gap);
  if (
    column < 0 || column >= kvGrid.cols || row < 0 || row >= kvGrid.rows ||
    withinX < 0 || withinX > kvGrid.cell || withinY < 0 || withinY > kvGrid.cell
  ) {
    kvTooltip.classList.add("hidden");
    return;
  }

  const index = row * kvGrid.cols + column;
  const totalCells = kvGrid.cols * kvGrid.rows;
  const startToken = Math.floor(index * kvTelemetry.capacityTokens / totalCells);
  const endToken = Math.max(startToken, Math.floor((index + 1) * kvTelemetry.capacityTokens / totalCells) - 1);
  const allocatedTokens = Math.max(0, Math.min(kvTelemetry.tokens, endToken + 1) - startToken);
  const regionBytes = allocatedTokens * kvTelemetry.bytesPerToken;
  kvTooltip.innerHTML = `
    <div class="mb-1 text-slate-500">CACHE REGION ${String(index + 1).padStart(3, "0")}</div>
    <div class="${allocatedTokens ? "text-cyan-300" : "text-slate-500"}">${allocatedTokens ? "ALLOCATED" : "AVAILABLE"}</div>
    <div class="mt-1 text-slate-400">Tokens ${startToken.toLocaleString()}–${endToken.toLocaleString()}</div>
    <div class="text-slate-400">${(regionBytes / 1048576).toFixed(2)} MB resident</div>`;
  const panelRect = $("#panel-kv").getBoundingClientRect();
  kvTooltip.style.left = `${Math.max(10, Math.min(panelRect.width - 220, event.clientX - panelRect.left + 14))}px`;
  kvTooltip.style.top = `${Math.max(70, Math.min(panelRect.height - 92, event.clientY - panelRect.top + 12))}px`;
  kvTooltip.classList.remove("hidden");
}

kvCanvas.addEventListener("pointerdown", (event) => {
  kvDrag = { id: event.pointerId, x: event.clientX, y: event.clientY };
  kvCanvas.setPointerCapture(event.pointerId);
  kvCanvas.style.cursor = "grabbing";
  kvTooltip.classList.add("hidden");
});
kvCanvas.addEventListener("pointermove", (event) => {
  if (kvDrag && kvDrag.id === event.pointerId) {
    kvView.panX += event.clientX - kvDrag.x;
    kvView.panY += event.clientY - kvDrag.y;
    kvDrag.x = event.clientX;
    kvDrag.y = event.clientY;
    renderDirty = true;
    return;
  }
  inspectKvCell(event);
});
function stopKvDrag(event) {
  if (!kvDrag || kvDrag.id !== event.pointerId) return;
  kvDrag = null;
  kvCanvas.style.cursor = "";
  inspectKvCell(event);
}
kvCanvas.addEventListener("pointerup", stopKvDrag);
kvCanvas.addEventListener("pointercancel", stopKvDrag);
kvCanvas.addEventListener("pointerleave", () => kvTooltip.classList.add("hidden"));
kvCanvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  const rect = kvCanvas.getBoundingClientRect();
  const cursorX = event.clientX - rect.left;
  const cursorY = event.clientY - rect.top;
  const oldZoom = kvView.zoom;
  const nextZoom = Math.min(6, Math.max(.5, oldZoom * Math.exp(-event.deltaY * .0015)));
  const worldX = (cursorX - kvView.panX) / oldZoom;
  const worldY = (cursorY - kvView.panY) / oldZoom;
  kvView.zoom = nextZoom;
  kvView.panX = cursorX - worldX * nextZoom;
  kvView.panY = cursorY - worldY * nextZoom;
  kvTooltip.classList.add("hidden");
  renderDirty = true;
}, { passive: false });
kvCanvas.addEventListener("dblclick", () => {
  kvView.zoom = 1;
  kvView.panX = 0;
  kvView.panY = 0;
  kvTooltip.classList.add("hidden");
  renderDirty = true;
});

let graphDrag = null;
graphCanvas.title = "Drag to pan · scroll to zoom · double-click to reset";
graphCanvas.addEventListener("pointerdown", (event) => {
  graphDrag = { id: event.pointerId, x: event.clientX, y: event.clientY };
  graphCanvas.setPointerCapture(event.pointerId);
  graphCanvas.style.cursor = "grabbing";
});
graphCanvas.addEventListener("pointermove", (event) => {
  if (!graphDrag || graphDrag.id !== event.pointerId) return;
  graphView.panX += event.clientX - graphDrag.x;
  graphView.panY += event.clientY - graphDrag.y;
  graphDrag.x = event.clientX;
  graphDrag.y = event.clientY;
  renderDirty = true;
});
function stopGraphDrag(event) {
  if (!graphDrag || graphDrag.id !== event.pointerId) return;
  graphDrag = null;
  graphCanvas.style.cursor = "";
}
graphCanvas.addEventListener("pointerup", stopGraphDrag);
graphCanvas.addEventListener("pointercancel", stopGraphDrag);
graphCanvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  const rect = graphCanvas.getBoundingClientRect();
  const cursorX = event.clientX - rect.left;
  const cursorY = event.clientY - rect.top;
  const oldZoom = graphView.zoom;
  const nextZoom = Math.min(8, Math.max(.35, oldZoom * Math.exp(-event.deltaY * .0015)));
  const centerX = rect.width / 2;
  const centerY = rect.height / 2;
  const worldX = (cursorX - centerX - graphView.panX) / oldZoom + centerX;
  const worldY = (cursorY - centerY - graphView.panY) / oldZoom + centerY;
  graphView.zoom = nextZoom;
  graphView.panX = cursorX - centerX - (worldX - centerX) * nextZoom;
  graphView.panY = cursorY - centerY - (worldY - centerY) * nextZoom;
  renderDirty = true;
}, { passive: false });
graphCanvas.addEventListener("dblclick", () => {
  graphView.zoom = 1;
  graphView.panX = 0;
  graphView.panY = 0;
  renderDirty = true;
});

window.addEventListener("resize", () => {
  sizeRain();
  layoutCache = null;
  renderDirty = true;
});
window.addEventListener("DOMContentLoaded", function () {

sizeRain();
drawRain();
renderTopK(demoTopK);
fetchWeightTopology();
fetchAllLayerActivations();
connect();
animate();

})
