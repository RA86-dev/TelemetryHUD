const $ = (selector) => document.querySelector(selector);
let drops = [];
let lastRainAt = 0;
const graphCanvas = $("#canvas-graph");
const graphLayerLabels = $("#graph-layer-labels");
const graph = graphCanvas.getContext("webgl2", {
  alpha: true,
  antialias: true,
  powerPreference: "high-performance",
});
const kvCanvas = $("#canvas-kv");
const kv = kvCanvas.getContext("2d");
let layerNames = Array.from({ length: 28 }, (_, i) => `model.layers.${i}`);
let activations = Array.from({ length: 28 }, (_, i) => .12 + Math.abs(Math.sin(i * .72)) * .38);
const tokenSnapshots = [];
const MAX_TOKEN_SNAPSHOTS = 256;
let selectedTokenIndex = -1;
let followLatestToken = true;
let weightTopology = null;
let nodeWeightIndex = new Map();
let layoutCache = null;
let gpuGeometry = null;
let kvTelemetry = { tokens: 0, capacityTokens: 8192, bytes: 0, bytesPerToken: 0 };
const kvView = { zoom: 1, panX: 0, panY: 0 };
let kvGrid = null;
let frame = 0;
let renderDirty = true;
const graphView = { zoom: 1, panX: 0, panY: 0, yaw: -.62, pitch: -.28 };
const GRAPH_EDGE_WIDTH = .7;
const ACTIVE_EDGE_WIDTH = 3;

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
  const layerSpacing = 55;
  const layerCount = Math.max(...weightTopology.nodes.map((node) => node.layer)) + 1;
  const channelsPerRow = Math.ceil(Math.sqrt(weightTopology.sampled_channels_per_layer * 1.35));
  const channelRows = Math.ceil(weightTopology.sampled_channels_per_layer / channelsPerRow);
  const planeWidth = Math.min(width * .72, 860);
  const planeHeight = Math.min(height * .68, 500);
  const layerDepth = Math.min(width * .92, 1050);
  const positions = new Map();
  const planes = [];

  for (let layer = 0; layer < layerCount; layer++) {
    const depth = layer / Math.max(1, layerCount - 1);
    planes.push({
      layer,
      depth,
      x: 0,
      y: 0,
      z: (layer - (layerCount - 1) / 2 ) * layerSpacing,
      width: planeWidth,
      height: planeHeight,
    });
  }

  weightTopology.nodes.forEach((node) => {
    const plane = planes[node.layer];
    if (node.kind === "output") {
      positions.set(node.id, {
        ...node,
        x: 0,
        y: 0,
        z: plane.z,
        depth: plane.depth,
      });
      return;
    }
    const column = node.channel % channelsPerRow;
    const row = Math.floor(node.channel / channelsPerRow);
    const normalizedX = channelsPerRow > 1 ? column / (channelsPerRow - 1) - .5 : 0;
    const normalizedY = channelRows > 1 ? row / (channelRows - 1) - .5 : 0;
    const jitterX = (seeded(node.channel * 7 + node.layer * 31) - .5) * 4;
    const jitterY = (seeded(node.channel * 11 + node.layer * 43) - .5) * 3;
    positions.set(node.id, {
      ...node,
      x: normalizedX * plane.width * .86 + jitterX,
      y: normalizedY * plane.height * .8 + jitterY,
      z: plane.z,
      depth: plane.depth,
    });
  });
  layoutCache = { key: cacheKey, width, height, positions, planes, layerCount };
  return layoutCache;
}

function buildActiveEdges(channelLayers) {
  if (!weightTopology || !channelLayers?.length) return [];
  const scoredEdges = weightTopology.edges.map((edge) => {
    const source = layoutCache?.positions.get(edge.source);
    const target = layoutCache?.positions.get(edge.target);
    if (!source || !target) return null;
    const sourceActivity = channelLayers[source.layer]?.[source.channel] || 0;
    const targetActivity = target.kind === "output"
      ? 1
      : channelLayers[target.layer]?.[target.channel] || 0;
    return {
      ...edge,
      sourceLayer: source.layer,
      targetLayer: target.layer,
      score: edge.strength * sourceActivity * targetActivity,
    };
  }).filter(Boolean);
  const incomingByTarget = new Map();
  scoredEdges.forEach((edge) => {
    if (!incomingByTarget.has(edge.target)) incomingByTarget.set(edge.target, []);
    incomingByTarget.get(edge.target).push(edge);
  });
  incomingByTarget.forEach((edges) => edges.sort((a, b) => b.score - a.score));
  const roots = (incomingByTarget.get("OUTPUT") || []).slice(0, 6);
  const paths = new Map();
  roots.forEach((root) => {
    let edge = root;
    while (edge) {
      paths.set(`${edge.source}>${edge.target}`, edge);
      if (edge.sourceLayer === 0) break;
      edge = incomingByTarget.get(edge.source)?.[0] || null;
    }
  });
  return [...paths.values()];
}

function buildActiveNodeIds(activeEdges) {
  const active = new Set();
  activeEdges.forEach((edge) => {
    active.add(edge.source);
    active.add(edge.target);
  });
  return active;
}

function createGpuBuffer(values, usage = graph.STATIC_DRAW) {
  const buffer = graph.createBuffer();
  graph.bindBuffer(graph.ARRAY_BUFFER, buffer);
  graph.bufferData(graph.ARRAY_BUFFER, new Float32Array(values), usage);
  return { buffer, count: values.length / 2 };
}

function projectGraphPoint(point, width, height) {
  const cosYaw = Math.cos(graphView.yaw), sinYaw = Math.sin(graphView.yaw);
  const cosPitch = Math.cos(graphView.pitch), sinPitch = Math.sin(graphView.pitch);
  const rotatedX = point.x * cosYaw + point.z * sinYaw;
  const yawZ = -point.x * sinYaw + point.z * cosYaw;
  const rotatedY = point.y * cosPitch - yawZ * sinPitch;
  const rotatedZ = point.y * sinPitch + yawZ * cosPitch;
  const cameraDistance = Math.max(width, height) * 1.45;
  const perspective = cameraDistance / Math.max(cameraDistance * .3, cameraDistance - rotatedZ);
  return {
    x: width * .5 + rotatedX * perspective,
    y: height * .5 + rotatedY * perspective,
    depth: rotatedZ,
  };
}

function graphScreenPoint(point, width, height) {
  const projected = projectGraphPoint(point, width, height);
  return {
    x: (projected.x - width * .5) * graphView.zoom + width * .5 + graphView.panX,
    y: (projected.y - height * .5) * graphView.zoom + height * .5 + graphView.panY,
    depth: projected.depth,
  };
}

function renderLayerLabels(layout, width, height) {
  const occupied = [];
  const labels = layout.planes.map((plane) => {
    const anchor = graphScreenPoint({
      x: -plane.width / 2,
      y: plane.height / 2,
      z: plane.z,
    }, width, height);
    let layer_val = plane.layer + 1;
    const label = document.createElement("span");
    if (plane.layer === weightTopology.output_layer_index) {label.textContent = "OUTPUT LAYER"}
    else if (layer_val == 1) {label.textContent = `L${layer_val} (First Layer)`}
    else if (layer_val === layout.layerCount - 1) {label.textContent = `L${layer_val} (Last Layer)`}
    else {label.textContent = `L${layer_val}`;}
    label.className = "absolute font-mono text-[9px] tracking-wider text-[#73c7db]/70";
    label.style.transform = `translate(${anchor.x + 5}px, ${anchor.y - 12}px)`;
    const offscreen = anchor.x < -80 || anchor.x > width + 20 || anchor.y < -20 || anchor.y > height + 40;
    const collides = occupied.some((point) => Math.hypot(point.x - anchor.x, point.y - anchor.y) < 24);
    const endpoint = plane.layer === 0 || plane.layer === layout.layerCount - 1;
    label.style.display = offscreen || (collides && !endpoint) ? "none" : "block";
    if (!offscreen && (!collides || endpoint)) occupied.push(anchor);
    return label;
  });
  graphLayerLabels.replaceChildren(...labels);
}

function appendThickLine(vertices, source, target, width) {
  const dx = target.x - source.x, dy = target.y - source.y;
  const length = Math.hypot(dx, dy);
  if (length < .001) return;
  const offsetX = -dy / length * width * .5;
  const offsetY = dx / length * width * .5;
  vertices.push(
    source.x + offsetX, source.y + offsetY,
    source.x - offsetX, source.y - offsetY,
    target.x + offsetX, target.y + offsetY,
    target.x + offsetX, target.y + offsetY,
    source.x - offsetX, source.y - offsetY,
    target.x - offsetX, target.y - offsetY,
  );
}

function ensureGpuGeometry(layout) {
  const viewKey = `${layout.key}:${graphView.yaw.toFixed(4)}:${graphView.pitch.toFixed(4)}`;
  if (gpuGeometry?.key === viewKey) return gpuGeometry;
  if (gpuGeometry) {
    graph.deleteBuffer(gpuGeometry.edges.buffer);
    graph.deleteBuffer(gpuGeometry.nodes.buffer);
    graph.deleteBuffer(gpuGeometry.firstPlane.buffer);
    graph.deleteBuffer(gpuGeometry.middlePlanes.buffer);
    graph.deleteBuffer(gpuGeometry.lastPlane.buffer);
  }
  const edges = [];
  const nodes = [];
  const firstPlane = [];
  const middlePlanes = [];
  const lastPlane = [];
  weightTopology.edges.forEach((edge) => {
    const source = layout.positions.get(edge.source);
    const target = layout.positions.get(edge.target);
    if (source && target) appendThickLine(
      edges,
      projectGraphPoint(source, layout.width, layout.height),
      projectGraphPoint(target, layout.width, layout.height),
      GRAPH_EDGE_WIDTH,
    );
  });
  layout.positions.forEach((node) => {
    const projected = projectGraphPoint(node, layout.width, layout.height);
    nodes.push(projected.x, projected.y);
  });
  layout.planes.forEach((plane) => {
    const planeVertices = plane.layer === 0
      ? firstPlane
      : plane.layer === layout.layerCount - 1
        ? lastPlane
        : middlePlanes;
    const corners = [
      { x: -plane.width / 2, y: -plane.height / 2, z: plane.z },
      { x: plane.width / 2, y: -plane.height / 2, z: plane.z },
      { x: plane.width / 2, y: plane.height / 2, z: plane.z },
      { x: -plane.width / 2, y: plane.height / 2, z: plane.z },
    ].map((point) => projectGraphPoint(point, layout.width, layout.height));
    for (let i = 0; i < 4; i++) {
      planeVertices.push(corners[i].x, corners[i].y, corners[(i + 1) % 4].x, corners[(i + 1) % 4].y);
    }
  });
  gpuGeometry = {
    key: viewKey,
    edges: createGpuBuffer(edges),
    nodes: createGpuBuffer(nodes),
    firstPlane: createGpuBuffer(firstPlane),
    middlePlanes: createGpuBuffer(middlePlanes),
    lastPlane: createGpuBuffer(lastPlane),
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
  console.log(layout);
  if (!layout) {
    graphLayerLabels.replaceChildren();
    const points = activationPoints(activations, width, height);
    const line = [];
    for (let i = 1; i < points.length; i++) {
      line.push(points[i - 1].x, points[i - 1].y, points[i].x, points[i].y);
    }
    drawTransient(line, graph.LINES, [.25, 1, .44, .22]);
    return;
  }

  renderLayerLabels(layout, width, height);

  const geometry = ensureGpuGeometry(layout);
  drawGpuBuffer(geometry.firstPlane, graph.LINES, [.2, 1, .45, .35]);
  drawGpuBuffer(geometry.middlePlanes, graph.LINES, [.45, .78, .86, .22]);
  drawGpuBuffer(geometry.lastPlane, graph.LINES, [1, .25, .25, .35]);
  // graph.lineWidth(0.5);
  drawGpuBuffer(geometry.edges, graph.TRIANGLES, [.48, .54, .63, .025]);
  drawGpuBuffer(geometry.nodes, graph.POINTS, [.72, .88, .92, .34], Math.max(1.75, graphView.zoom * 1.75));
  if (graphHoverNodeId) {
    const hovered = layout.positions.get(graphHoverNodeId);
    if (hovered) {
      const point = projectGraphPoint(hovered, width, height);
      drawTransient([point.x, point.y], graph.POINTS, [.4, .95, 1, .95], Math.max(7, graphView.zoom * 2.5));
    }
  }

  const selectedToken = tokenSnapshots[selectedTokenIndex];
  if (selectedToken) {
    if (!selectedToken.activeEdges) selectedToken.activeEdges = buildActiveEdges(selectedToken.channels);
    if (!selectedToken.activeNodeIds) selectedToken.activeNodeIds = buildActiveNodeIds(selectedToken.activeEdges);
    const lines = [];
    selectedToken.activeEdges.forEach((edge) => {
      const source = layout.positions.get(edge.source);
      const target = layout.positions.get(edge.target);
      if (!source || !target) return;
      const projectedSource = projectGraphPoint(source, width, height);
      const projectedTarget = projectGraphPoint(target, width, height);
      appendThickLine(lines, projectedSource, projectedTarget, ACTIVE_EDGE_WIDTH);
    });
    const activeNodes = [];
    selectedToken.activeNodeIds.forEach((nodeId) => {
      const node = layout.positions.get(nodeId);
      if (!node) return;
      const projected = projectGraphPoint(node, width, height);
      activeNodes.push(projected.x, projected.y);
    });
    const [red, green, blue] = hslToRgb(selectedToken.hue);
    graph.blendFunc(graph.SRC_ALPHA, graph.ONE_MINUS_SRC_ALPHA);
    drawTransient(lines, graph.TRIANGLES, [red, green, blue, .58]);
    drawTransient(activeNodes, graph.POINTS, [red, green, blue, .98], Math.max(6, graphView.zoom * 2.5));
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
  if (renderDirty && now - lastFrameAt >= 1000 / 30) {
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
current_repetition_penalty = document.getElementById("repetition").value;
current_temperature = document.getElementById("temperature").value;
console.log(`Current Repitition: ${current_repetition_penalty}`);
console.log(`Current Temperature: ${current_temperature}`);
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
    console.log(channels);
    // Only generation events pulse and fade; the initial fetch establishes the baseline.
    if (path.token !== null && path.token !== undefined && channels.some((layer) => layer.length)) {
      const snapshot = {
        token: path.token,
        tokenId: path.token_id,
        sequenceLength: path.sequence_length,
        activations: [...activations],
        channels,
        activeEdges: null,
        activeNodeIds: null,
        hue: [112, 154, 184, 276, 318, 48][
          [...String(path.token)].reduce((sum, char) => sum + char.codePointAt(0), 0) % 6
        ],
        createdAt: performance.now()
      };
      tokenSnapshots.push(snapshot);
      if (tokenSnapshots.length > MAX_TOKEN_SNAPSHOTS) tokenSnapshots.shift();
      if (followLatestToken || selectedTokenIndex < 0) selectedTokenIndex = tokenSnapshots.length - 1;
      updateTokenNavigator();
    }
  } else if (data.activations) {
    activations = data.activations.map(Number);
  }
  if (!path && data.backend === "gguf" && data.token !== undefined) {
    tokenSnapshots.push({
      token: data.token,
      tokenId: data.token_id,
      sequenceLength: data.sequence_length,
      activations: [],
      channels: [],
      activeEdges: [],
      activeNodeIds: new Set(),
      hue: 184,
      createdAt: performance.now(),
    });
    if (tokenSnapshots.length > MAX_TOKEN_SNAPSHOTS) tokenSnapshots.shift();
    if (followLatestToken || selectedTokenIndex < 0) selectedTokenIndex = tokenSnapshots.length - 1;
    updateTokenNavigator();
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
    nodeWeightIndex = new Map(weightTopology.nodes.map((node) => [node.id, []]));
    weightTopology.edges.forEach((edge) => {
      nodeWeightIndex.get(edge.source)?.push({
        direction: "out", peer: edge.target, strength: Number(edge.strength),
      });
      nodeWeightIndex.get(edge.target)?.push({
        direction: "in", peer: edge.source, strength: Number(edge.strength),
      });
    });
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
let graphHoverNodeId = null;
const graphTooltip = $("#graph-tooltip");
const tokenPrevButton = $("#token-prev");
const tokenNextButton = $("#token-next");
const tokenCurrentButton = $("#token-current");
graphCanvas.title = "Drag to orbit · Shift/right-drag to pan · scroll to zoom · hover nodes to inspect";

function displayToken(token) {
  const visible = String(token).replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "⇥");
  return visible || "∅";
}

function updateTokenNavigator() {
  const snapshot = tokenSnapshots[selectedTokenIndex];
  const hasPrevious = selectedTokenIndex > 0;
  const hasNext = selectedTokenIndex >= 0 && selectedTokenIndex < tokenSnapshots.length - 1;
  tokenPrevButton.disabled = !hasPrevious;
  tokenNextButton.disabled = !hasNext;
  tokenPrevButton.classList.toggle("opacity-30", !hasPrevious);
  tokenNextButton.classList.toggle("opacity-30", !hasNext);
  if (!snapshot) {
    tokenCurrentButton.textContent = "NO TOKENS";
    tokenCurrentButton.title = "Generate text to capture token activation snapshots";
    return;
  }
  const live = selectedTokenIndex === tokenSnapshots.length - 1 && followLatestToken;
  tokenCurrentButton.textContent = `${live ? "LIVE · " : ""}${selectedTokenIndex + 1}/${tokenSnapshots.length} · ${displayToken(snapshot.token)}`;
  tokenCurrentButton.title = `Token ID ${snapshot.tokenId} · sequence position ${snapshot.sequenceLength}`;
}

function selectToken(index, followLatest = false) {
  if (!tokenSnapshots.length) return;
  selectedTokenIndex = Math.max(0, Math.min(tokenSnapshots.length - 1, index));
  followLatestToken = followLatest;
  updateTokenNavigator();
  graphTooltip.classList.add("hidden");
  graphHoverNodeId = null;
  renderDirty = true;
}

tokenPrevButton.addEventListener("click", () => selectToken(selectedTokenIndex - 1));
tokenNextButton.addEventListener("click", () => selectToken(selectedTokenIndex + 1));
tokenCurrentButton.addEventListener("click", () => selectToken(tokenSnapshots.length - 1, true));

function drawNodeWeightChart(connections) {
  const canvas = graphTooltip.querySelector("canvas");
  if (!canvas) return;
  const width = 264, height = 112;
  const dpr = Math.min(devicePixelRatio || 1, 2);
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const context = canvas.getContext("2d");
  context.scale(dpr, dpr);
  context.clearRect(0, 0, width, height);
  const shown = connections.slice(0, 10);
  const gap = 3;
  const rowHeight = (height - gap * Math.max(0, shown.length - 1)) / Math.max(1, shown.length);
  shown.forEach((connection, index) => {
    const y = index * (rowHeight + gap);
    context.fillStyle = "rgba(51, 65, 85, .28)";
    context.fillRect(0, y, width, rowHeight);
    const gradient = context.createLinearGradient(0, 0, width, 0);
    if (connection.direction === "in") {
      gradient.addColorStop(0, "rgba(34, 211, 238, .35)");
      gradient.addColorStop(1, "rgba(103, 232, 249, .9)");
    } else {
      gradient.addColorStop(0, "rgba(139, 92, 246, .35)");
      gradient.addColorStop(1, "rgba(196, 181, 253, .9)");
    }
    context.fillStyle = gradient;
    context.fillRect(0, y, Math.max(2, width * connection.strength), rowHeight);
    context.font = "7px ui-monospace, SFMono-Regular, Menlo, monospace";
    context.textBaseline = "middle";
    context.fillStyle = "rgba(241, 245, 249, .92)";
    const direction = connection.direction === "in" ? "←" : "→";
    context.fillText(`${direction} ${connection.peer}`, 4, y + rowHeight / 2);
    context.textAlign = "right";
    context.fillText(connection.strength.toFixed(4), width - 4, y + rowHeight / 2);
    context.textAlign = "left";
  });
}

function inspectGraphNode(event) {
  if (!layoutCache || graphDrag || !weightTopology) {
    graphTooltip.classList.add("hidden");
    return;
  }
  const rect = graphCanvas.getBoundingClientRect();
  const pointerX = event.clientX - rect.left;
  const pointerY = event.clientY - rect.top;
  const hitRadius = Math.max(9, graphView.zoom * 2.2);
  let nearest = null;
  layoutCache.positions.forEach((node) => {
    const point = graphScreenPoint(node, rect.width, rect.height);
    const distance = Math.hypot(point.x - pointerX, point.y - pointerY);
    if (distance <= hitRadius && (!nearest || distance < nearest.distance ||
      (Math.abs(distance - nearest.distance) < 1 && point.depth > nearest.point.depth))) {
      nearest = { node, point, distance };
    }
  });
  const nextNodeId = nearest?.node.id || null;
  if (graphHoverNodeId !== nextNodeId) {
    graphHoverNodeId = nextNodeId;
    renderDirty = true;
  }
  if (!nearest) {
    graphTooltip.classList.add("hidden");
    return;
  }
  const connections = [...(nodeWeightIndex.get(nearest.node.id) || [])]
    .sort((a, b) => b.strength - a.strength);
  const incoming = connections.filter((connection) => connection.direction === "in").length;
  const outgoing = connections.length - incoming;
  const nodeDescriptor = nearest.node.kind === "output"
    ? "LM HEAD PROJECTION"
    : `Feature ${Number(nearest.node.feature_index).toLocaleString()}`;
  const nodeLocation = nearest.node.kind === "output"
    ? "OUTPUT LAYER"
    : `LAYER ${nearest.node.layer}<br>CHANNEL ${nearest.node.channel}`;
  graphTooltip.innerHTML = `
    <div class="flex items-start justify-between gap-4">
      <div><div class="text-cyan-300">${escapeHTML(nearest.node.id)}</div>
      <div class="text-slate-500">${nodeDescriptor}</div></div>
      <div class="text-right text-slate-500">${nodeLocation}</div>
    </div>
    <div class="mt-2 flex gap-3 text-[9px] uppercase tracking-wider">
      <span class="text-cyan-300">${incoming} incoming</span>
      <span class="text-violet-300">${outgoing} outgoing</span>
    </div>
    <canvas class="mt-2 block h-28 w-full" aria-label="Strongest normalized weight magnitudes"></canvas>
    <div class="mt-1 flex justify-between text-[8px] uppercase tracking-wider text-slate-600">
      <span>0 magnitude</span><span>Strongest sampled · 1</span>
    </div>`;
  drawNodeWeightChart(connections);
  const panelRect = $("#panel-weights").getBoundingClientRect();
  const tooltipWidth = 288;
  graphTooltip.style.left = `${Math.max(10, Math.min(panelRect.width - tooltipWidth - 10,
    event.clientX - panelRect.left + 14))}px`;
  graphTooltip.style.top = `${Math.max(72, Math.min(panelRect.height - 194,
    event.clientY - panelRect.top + 14))}px`;
  graphTooltip.classList.remove("hidden");
}

graphCanvas.addEventListener("pointerdown", (event) => {
  if (event.button !== 0 && event.button !== 2) return;
  event.preventDefault();
  graphTooltip.classList.add("hidden");
  graphHoverNodeId = null;
  graphDrag = {
    id: event.pointerId,
    x: event.clientX,
    y: event.clientY,
    mode: event.shiftKey || event.button === 2 ? "pan" : "orbit",
  };
  graphCanvas.setPointerCapture(event.pointerId);
  graphCanvas.style.cursor = "grabbing";
});
graphCanvas.addEventListener("pointermove", (event) => {
  if (!graphDrag || graphDrag.id !== event.pointerId) {
    inspectGraphNode(event);
    return;
  }
  if (graphDrag.mode === "pan") {
    graphView.panX += event.clientX - graphDrag.x;
    graphView.panY += event.clientY - graphDrag.y;
  } else {
    graphView.yaw += (event.clientX - graphDrag.x) * .008;
    graphView.pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2,
      graphView.pitch + (event.clientY - graphDrag.y) * .008));
  }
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
graphCanvas.addEventListener("contextmenu", (event) => event.preventDefault());
graphCanvas.addEventListener("pointerleave", () => {
  graphHoverNodeId = null;
  graphTooltip.classList.add("hidden");
  renderDirty = true;
});
graphCanvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  graphTooltip.classList.add("hidden");
  graphHoverNodeId = null;
  const rect = graphCanvas.getBoundingClientRect();
  const cursorX = event.clientX - rect.left;
  const cursorY = event.clientY - rect.top;
  const oldZoom = graphView.zoom;
  const nextZoom = Math.min(20, Math.max(.2, oldZoom * Math.exp(-event.deltaY * .0015)));
  const centerX = rect.width / 2;
  const centerY = rect.height / 2;
  const worldX = (cursorX - centerX - graphView.panX) / oldZoom + centerX;
  const worldY = (cursorY - centerY - graphView.panY) / oldZoom + centerY;
  graphView.zoom = nextZoom;
  graphView.panX = cursorX - centerX - (worldX - centerX) * nextZoom;
  graphView.panY = cursorY - centerY - (worldY - centerY) * nextZoom;
  renderDirty = true;
}, { passive: false });
function resetGraphView() {
  graphView.zoom = 1;
  graphView.panX = 0;
  graphView.panY = 0;
  graphView.yaw = -.62;
  graphView.pitch = -.28;
  renderDirty = true;
}
graphCanvas.addEventListener("dblclick", resetGraphView);
$("#graph-reset").addEventListener("click", resetGraphView);

window.addEventListener("resize", () => {
  layoutCache = null;
  renderDirty = true;
});
window.addEventListener("DOMContentLoaded", function () {


renderTopK(demoTopK);
fetchWeightTopology();
fetchAllLayerActivations();
connect();
animate();

})
