// Keep first, last and extrema in each step interval. As a run grows, merge
// neighbouring intervals so old spikes survive and chart size stays bounded.
const maxIntervals = 160;
const metricFields = ["loss", "lr", "grad_norm", "accuracy", "accept_rate"];
const colors = ["#526a50", "#aa653e", "#496d87", "#96566d", "#83833c", "#736392", "#32776e", "#664835"];

function addPoint(bins, index, point) {
  const bin = bins.get(index);
  if (!bin) {
    bins.set(index, { first: point, low: point, high: point, last: point });
    return;
  }
  if (point.value < bin.low.value) bin.low = point;
  if (point.value > bin.high.value) bin.high = point;
  bin.last = point;
}

function orderedPoints(bin) {
  return [...new Set([bin.first, bin.low, bin.high, bin.last])].sort((a, b) => a.step - b.step);
}

export class TrainingHistory {
  cursor = 0;
  interval = 1;
  firstStep = null;
  lastStep = null;
  rows = [];
  series = new Map();
  rankCount = 0;

  append(records) {
    for (const row of records) {
      if (!Number.isFinite(row.step) || (this.lastStep !== null && row.step <= this.lastStep)) continue;
      this.firstStep ??= row.step;
      while ((row.step - this.firstStep) / this.interval >= maxIntervals) {
        this.interval *= 2;
        for (const line of this.series.values()) {
          const merged = new Map();
          for (const [index, bin] of line.bins)
            for (const point of orderedPoints(bin)) addPoint(merged, Math.floor(index / 2), point);
          line.bins = merged;
        }
      }
      const index = Math.floor((row.step - this.firstStep) / this.interval);
      const record = (key, value) => {
        if (!Number.isFinite(value)) return;
        if (!this.series.has(key)) this.series.set(key, { bins: new Map(), segment: 0 });
        const line = this.series.get(key);
        // Leave a gap when an intermediate metric record omitted this series.
        if (line.lastStep !== this.lastStep) line.segment++;
        addPoint(line.bins, index, { step: row.step, value, segment: line.segment });
        line.lastStep = row.step;
      };
      for (const field of metricFields) record(field, row[field]);
      if (Array.isArray(row.memory_mb)) {
        row.memory_mb.forEach((mb, rank) => record("rank" + rank, mb));
        this.rankCount = Math.max(this.rankCount, row.memory_mb.length);
      }
      this.lastStep = row.step;
      this.rows.push(row);
    }
    if (this.rows.length > 500) this.rows.splice(0, this.rows.length - 500);
  }

  points(key) {
    const line = this.series.get(key);
    return line ? Array.from(line.bins.values()).flatMap(orderedPoints) : [];
  }
}

function tick(value, percent) {
  if (percent) return Number((100 * value).toPrecision(3)) + "%";
  if (value !== 0 && Math.abs(value) < 0.001) return value.toExponential(1);
  return String(Number(value.toPrecision(4)));
}

function plot(history, series, isPercent, title) {
  const points = series.flatMap((line) => line.points);
  if (!points.length) return '<p class="chart-empty">暂无采样</p>';
  let low = Infinity, high = -Infinity;
  for (const point of points) {
    low = Math.min(low, point.value);
    high = Math.max(high, point.value);
  }
  if (low === high) {
    const pad = low === 0 ? (isPercent ? 0.01 : 1) : Math.abs(low) * 0.05;
    low = Math.max(0, low - pad);
    high = isPercent ? Math.min(1, high + pad) : high + pad;
  }
  const left = 52, right = 347, top = 10, bottom = 85;
  const first = history.firstStep, last = history.lastStep;
  const x = (step) => first === last ? (left + right) / 2 : left + (step - first) / (last - first) * (right - left);
  const y = (value) => bottom - (value - low) / (high - low) * (bottom - top);
  const grid = [high, (high + low) / 2, low].map((value) =>
    `<line x1="${left}" x2="${right}" y1="${y(value)}" y2="${y(value)}"/><text x="${left - 5}" y="${y(value) + 3}" text-anchor="end">${tick(value, isPercent)}</text>`
  ).join("");
  const labels = first === last
    ? `<text x="${x(first)}" y="104" text-anchor="middle">${first}</text>`
    : `<text x="${left}" y="104">${first}</text><text x="${right}" y="104" text-anchor="end">${last}</text>`;
  const strokes = series.map((line) => {
    let path = "", markers = "";
    line.points.forEach((point, i) => {
      const start = i === 0 || line.points[i - 1].segment !== point.segment;
      const end = i === line.points.length - 1 || line.points[i + 1].segment !== point.segment;
      const px = x(point.step).toFixed(2), py = y(point.value).toFixed(2);
      path += `${start ? "M" : "L"}${px} ${py} `;
      if (end) markers += `<circle cx="${px}" cy="${py}" r="2.5" fill="${line.color}"/>`;
    });
    return `<path d="${path}" stroke="${line.color}"/>${markers}`;
  }).join("");
  return `<svg class="metric-plot" viewBox="0 0 360 112" role="img" aria-label="${title}，步数 ${first} 至 ${last}"><g class="chart-grid">${grid}${labels}</g>${strokes}</svg>`;
}

export function trainingCharts(history, gpus, fields) {
  const cards = metricFields.map((key) => {
    const isPercent = key === "accuracy" || key === "accept_rate";
    const line = { points: history.points(key), color: colors[0] };
    const title = fields[key];
    return `<figure class="metric-chart"><figcaption>${title}<span>${key}</span></figcaption>${plot(history, [line], isPercent, title)}</figure>`;
  });
  const ranks = Array.from({ length: Math.max(history.rankCount, gpus.length) }, (_, rank) => ({
    points: history.points("rank" + rank),
    color: colors[rank % colors.length],
    label: `Rank ${rank}${Number.isInteger(gpus[rank]) ? " · GPU " + gpus[rank] : ""}`,
  }));
  const legend = ranks.map((r, rank) => {
    const current = history.rows.at(-1)?.memory_mb?.[rank];
    const usage = Number.isFinite(current) ? ` · ${current.toFixed(1)} MiB` : "";
    return `<span><i style="background:${r.color}"></i>${r.label}${usage}</span>`;
  }).join("");
  cards.push(`<figure class="metric-chart"><figcaption>各 rank 显存<span>MiB</span></figcaption>${plot(history, ranks, false, "各 rank 显存 MiB")}<div class="chart-legend">${legend}</div></figure>`);
  return `<div class="chart-axis-label">训练步数</div><div class="chart-grid-layout">${cards.join("")}</div>`;
}
