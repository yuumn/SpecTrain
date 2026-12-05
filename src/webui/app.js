"use strict";
import { TrainingHistory, trainingCharts } from "./charts.js";
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const pages = {
  train: ["训练工作台", "使用目标模型的隐藏状态，训练并保存草稿模型。", "实验工作区", "⌁"],
  eval: ["模型评测", "在指定数据集上验证草稿模型的接收长度与逐位置接收率。", "实验工作区", "≋"],
  "data-train": ["训练数据集", "从 ModelScope 下载训练数据集，查看本地可用文件。", "数据管理", "▤"],
  "data-eval": ["评测数据集", "从 ModelScope 下载评测数据集，管理基准评测输入。", "数据管理", "▥"],
  "history-train": ["训练记录", "查看历次训练的参数、优化指标与显存记录。", "历史记录", "◷"],
  "history-eval": ["评测记录", "比较各数据集的接收指标，查看逐位置统计。", "历史记录", "◴"],
};
const statusNames = {
  queued: "排队中",
  running: "执行中",
  completed: "已完成",
  failed: "失败",
  interrupted: "已中断",
};
const fields = {
  layer_ids: "隐藏状态层号",
  target: "目标模型",
  draft: "草稿架构",
  dataset: "训练数据集",
  datasets: "评测数据集",
  gpus: "计算设备",
  checkpoint: "草稿模型检查点",
  loss_weights: "损失权重",
  lr: "学习率",
  epochs: "训练轮数",
  logging_steps: "日志间隔（步）",
  checkpointing_steps: "保存间隔（步）",
  checkpoint_dir: "检查点保存目录",
  resume: "恢复训练检查点",
  max_length: "最大序列长度",
  batch_size: "每卡批量",
  draft_length: "起草长度",
  seed: "随机种子",
  temperature: "采样温度",
  top_p: "Top-p",
  max_new_tokens: "最大生成长度",
  repo_id: "ModelScope 数据集 ID",
  dataset_kind: "数据集用途",
  loss: "损失",
  grad_norm: "梯度范数",
  accuracy: "准确率",
  accept_rate: "接收率",
  average_accept_length: "平均接收长度",
  memory_mb: "各卡显存（MiB）",
  step: "步数",
  total: "总步数",
  rounds: "起草轮数",
  validation_accept_length: "验证接收长度",
  validation_accept_rate: "验证接收率",
  time: "记录时间",
};
let state,
  page,
  detailId,
  detailSignature,
  detailSession,
  noticeTimer,
  initialised = false,
  catalogueSignature;
const formCache = {};
function table(headers, rows) {
  return `<div class="table-wrap"><table class="data-table"><thead><tr>${headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((cell) => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function panel(title, body, extra = "") {
  return `<section class="panel"><div class="panel-head"><h2>${title}</h2>${extra}</div>${body}</section>`;
}
function subsection(title, body) {
  return `<section class="form-section"><h3>${title}</h3>${body}</section>`;
}
function notify(message, error = false) {
  clearTimeout(noticeTimer);
  const n = $("#notice");
  n.textContent = message;
  n.className = error ? "error" : "";
  n.hidden = false;
  if (!error) noticeTimer = setTimeout(() => (n.hidden = true), 6500);
}
async function api(path, payload) {
  const response = await fetch(
    `/api/${path}`,
    payload
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      : { cache: "no-store" },
  );
  const obj = await response.json();
  if (!response.ok) throw Error(obj.error || `请求失败 (${response.status})`);
  return obj;
}
function nav() {
  $("nav").innerHTML = [...new Set(Object.values(pages).map((p) => p[2]))]
    .map(
      (group) =>
        `<div class="nav-group"><div class="nav-label">${group}</div>${Object.entries(pages)
          .filter(([, p]) => p[2] === group)
          .map(
            ([k, p]) =>
              `<a href="#${k}" class="nav-link ${k === page ? "active" : ""}" ${k === page ? 'aria-current="page"' : ""}><span class="nav-icon" aria-hidden="true">${p[3]}</span>${p[0]}</a>`,
          )
          .join("")}</div>`,
    )
    .join("");
}
function input(
  key,
  value,
  { min, step, type = "number", wide = false, required = true, max, placeholder = "" } = {},
) {
  return `<label class="field ${wide ? "wide" : ""}">${fields[key]}<input name="${key}" type="${type}" value="${esc(value)}" ${required ? "required" : ""} ${min == null ? "" : `min="${min}"`} ${max == null ? "" : `max="${max}"`} step="${step || 1}" placeholder="${esc(placeholder)}"></label>`;
}
function options(items, current, placeholder) {
  return `${placeholder !== undefined ? `<option value="">${esc(placeholder)}</option>` : ""}${items.map((v) => `<option value="${esc(v)}" ${v === current ? "selected" : ""}>${esc(v)}</option>`).join("")}`;
}
function select(key, items, value, { placeholder, required = true, wide = false } = {}) {
  return `<label class="field ${wide ? "wide" : ""}">${fields[key]}<select name="${key}" ${required ? "required" : ""}>${options(items, value, placeholder)}</select></label>`;
}
function deviceChecks(config) {
  if (!state.gpus.length) return `<p class="hint">当前未检测到 CUDA 设备。</p>`;
  return `<div class="devices">${state.gpus.map((g) => `<label class="device" title="${esc(g.name)}"><input type="checkbox" name="gpus" value="${esc(g.id)}" ${(config.gpus ?? [state.gpus[0].id]).includes(g.id) ? "checked" : ""}>GPU ${esc(g.id)}</label>`).join("")}</div>`;
}
function lossChoices(config) {
  return `<div class="loss-grid">${state.losses
    .map((key) => {
      const w = config.loss_weights?.[key] || 0;
      return `<div class="loss-item" data-loss="${esc(key)}"><label class="loss-pill"><input type="checkbox" class="use-loss" ${w > 0 ? "checked" : ""}>${esc({ ce: "CE", d_pace: "D-PACE", l1: "L1", confidence_loss: "Confidence" }[key] || key)}</label><input type="number" class="weight" aria-label="${esc(key)} 权重" value="${esc(w || 1)}" min="0.000000001" step="any" required></div>`;
    })
    .join("")}</div>`;
}
function evalDatasetOptions(selected) {
  if (!state.datasets.eval.length) return `<a href="#data-eval" class="help-link">添加评测数据集</a>`;
  return state.datasets.eval
    .map(
      (v) =>
        `<label class="dataset-option"><input name="datasets" type="checkbox" value="${esc(v)}" ${selected.includes(v) ? "checked" : ""}>${esc(v)}</label>`,
    )
    .join("");
}
function trainForm(c) {
  return panel(
    "训练配置",
    `<form id="job-form">
    ${subsection("模型与数据", `<div class="grid">${select("target", state.targets, c.target)}${select("draft", state.drafts, c.draft)}${select("dataset", state.datasets.train, c.dataset, { wide: true, placeholder: state.datasets.train.length ? undefined : "请先添加训练数据集" })}</div>`)}
    ${subsection("训练参数", `<div class="grid">${input("epochs", c.epochs, { min: 1 })}${input("lr", c.lr, { min: 0.0000000001, step: "any" })}${input("logging_steps", c.logging_steps, { min: 1 })}${input("checkpointing_steps", c.checkpointing_steps, { min: 1 })}</div>`)}
    ${subsection("损失函数与权重", lossChoices(c))}
    ${subsection("训练设备", deviceChecks(c) + `<p class="hint">支持选择 1、2、4 或 8 张 GPU。</p>`)}
    <details class="advanced"><summary>序列、批量与检查点</summary><div class="grid">${input("max_length", c.max_length, { min: 3 })}${input("batch_size", c.batch_size, { min: 1 })}${input("draft_length", c.draft_length, { min: 1 })}${input("seed", c.seed, { min: 0 })}${input("layer_ids", c.layer_ids, { type: "text", wide: true, required: false, placeholder: "自动选择，或输入用逗号分隔的层号" })}${input("checkpoint_dir", c.checkpoint_dir, { type: "text", wide: true })}${select("resume", state.checkpoints, c.resume, { placeholder: "从头开始训练", required: false, wide: true })}</div></details>
    <div class="submit-row"><button class="primary">提交训练任务</button></div></form>`,
  );
}
function evalForm(c) {
  return panel(
    "评测配置",
    `<form id="job-form">
    ${subsection("草稿模型", select("checkpoint", state.checkpoints, c.checkpoint, { placeholder: state.checkpoints.length ? "选择检查点" : "暂无训练检查点" }))}
    ${subsection("评测数据集", `<div class="dataset-options">${evalDatasetOptions(c.datasets || [])}</div>`)}
    ${subsection("采样参数", `<div class="grid">${input("temperature", c.temperature, { min: 0, step: "any" })}${input("top_p", c.top_p, { min: 0.000001, max: 1, step: "any" })}${input("max_new_tokens", c.max_new_tokens, { min: 1 })}${input("max_length", c.max_length, { min: 2 })}${input("seed", c.seed, { min: 0 })}</div>`)}
    ${subsection("评测设备", deviceChecks(c))}
    <div class="submit-row"><button class="primary">提交评测任务</button></div></form>`,
  );
}
function setWeights() {
  const dspark = $("[name=draft]")?.value?.toLowerCase() === "dspark";
  $$("[data-loss]").forEach((el) => {
    const check = el.querySelector(".use-loss"),
      disabled = /conf/i.test(el.dataset.loss) && !dspark;
    check.disabled = disabled;
    el.querySelector(".weight").disabled = disabled || !check.checked;
    el.title = disabled ? "仅 DSpark 支持置信度损失" : "";
  });
}
function collect(kind) {
  const form = $("#job-form"),
    data = new FormData(form),
    config = {};
  for (const el of form.elements) {
    if (!el.name || el.type === "checkbox" || el.disabled) continue;
    config[el.name] = el.type === "number" ? Number(el.value) : el.value;
  }
  if (kind === "download") {
    config.dataset_kind = page.endsWith("train") ? "train" : "eval";
    return config;
  }
  config.gpus = data.getAll("gpus").map(Number);
  if (kind === "train") {
    config.loss_weights = {};
    $$("[data-loss]").forEach((el) => {
      const weight = el.querySelector(".weight");
      if (!weight.disabled) config.loss_weights[el.dataset.loss] = Number(weight.value);
    });
  } else config.datasets = data.getAll("datasets");
  return config;
}
function fmt(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "object")
    return Array.isArray(value) ? value.map(fmt).join(", ") : JSON.stringify(value);
  if (typeof value === "number" && !Number.isInteger(value))
    return Math.abs(value) < 0.001 && value !== 0
      ? value.toExponential(2)
      : Number(value.toFixed(5)).toString();
  return String(value);
}
function percent(value) {
  return typeof value === "number" ? Number((100 * value).toPrecision(4)) + "%" : "—";
}
function date(value) {
  if (!value) return "—";
  const t = new Date(typeof value === "number" && value < 1e11 ? value * 1000 : value);
  return isNaN(t) ? String(value) : t.toLocaleString("zh-CN", { hour12: false });
}
function label(job) {
  const c = job.config || {};
  if (job.kind === "download") return c.repo_id || "数据集下载";
  if (job.kind === "eval" && job.result?.target) return `${job.result.target} → ${job.result.draft}`;
  return job.kind === "train"
    ? `${c.target || "目标模型"} → ${c.draft || "草稿模型"}`
    : (c.checkpoint || "模型评测").split("/").filter(Boolean).slice(-2).join("/");
}
function badge(status) {
  return `<span class="tag ${esc(status)}">${esc(statusNames[status] || status)}</span>`;
}
function progress(job) {
  const p = job.progress || {},
    step = p.step ?? p.downloaded,
    total = p.total ?? p.total_bytes;
  const bytes = p.downloaded !== undefined && p.step === undefined;
  const value = bytes ? `${(Number(step) / 1048576).toFixed(1)} MiB` : step;
  const target = bytes ? `${(Number(total) / 1048576).toFixed(1)} MiB` : total;
  return `${total > 0 ? `<div class="progress"><span style="width:${Math.max(0, Math.min(100, (step / total) * 100 || 0))}%"></span></div>` : ""}<div class="progress-info">${esc(p.message)} ${step != null ? `${esc(value)}${total > 0 ? " / " + esc(target) : ""}` : ""}</div>`;
}
function queue(jobs) {
  const pending = jobs
    .filter((j) => ["queued", "running"].includes(j.status))
    .sort(
      (a, b) =>
        (b.status === "running") - (a.status === "running") ||
        String(a.created_at).localeCompare(String(b.created_at)),
    );
  return panel(
    "任务队列",
    pending.length
      ? pending.map((j) => jobRow(j, true)).join("")
      : `<div class="queue-empty"><i class="queue-symbol" aria-hidden="true"></i>当前队列为空</div>`,
    `<span class="count">${pending.length}</span>`,
  );
}
function jobRow(j, withProgress = false) {
  return `<button class="job-row" data-job="${esc(j.id)}"><span class="status-row"><span class="job-title">${esc(label(j))}</span>${badge(j.status)}</span><span class="job-meta">${esc(date(j.created_at))}</span>${withProgress ? progress(j) : ""}</button>`;
}
function devicePanel() {
  const devices = state.gpus
    .map((g) => {
      const used = g.total_mb - g.free_mb;
      return `<div class="device-line" title="${esc(g.name)}"><div class="between"><b>GPU ${esc(g.id)}</b><span class="num">${(used / 1024).toFixed(1)} / ${(g.total_mb / 1024).toFixed(1)} GiB</span></div><div class="progress"><span style="width:${Math.min(100, Math.max(0, g.total_mb ? (100 * used) / g.total_mb : 0))}%"></span></div></div>`;
    })
    .join("");
  const names = [...new Set(state.gpus.map((g) => g.name))];
  return panel(
    "设备显存",
    `${devices || '<p class="muted">未检测到 CUDA 设备</p>'}<p class="legend">${esc(names.join(" / "))}</p>`,
    `<span class="count">GiB</span>`,
  );
}
function activeKind() {
  return page.startsWith("data-") ? "download" : page.replace("history-", "");
}
function relevantJobs() {
  return state.jobs.filter(
    (j) =>
      j.kind === activeKind() && (j.kind !== "download" || `data-${j.config?.dataset_kind}` === page),
  );
}
function catalog() {
  const kind = page.slice(5),
    list = state.datasets[kind];
  return panel(
    "本地数据集",
    `<div class="muted path">.cache/${kind}_datasets/</div>${list.length ? `<ul class="catalog-list">${list.map((item) => `<li><span class="file-icon">${esc(item.split(".").at(-1).toUpperCase().slice(0, 8))}</span>${esc(item)}</li>`).join("")}</ul>` : '<p class="history-empty">暂无可用数据集</p>'}`,
    `<span class="count">${list.length}</span>`,
  );
}
function history(jobs) {
  if (!jobs.length)
    return `<p class="history-empty">暂无${page.endsWith("train") ? "训练" : "评测"}记录</p>`;
  return table(
    ["任务", "状态", "提交时间", ""],
    jobs.map((j) => [
      esc(label(j)),
      badge(j.status),
      `<span class="time">${esc(date(j.created_at))}</span>`,
      `<button class="action" data-job="${esc(j.id)}">查看详情</button>`,
    ]),
  );
}
function renderPage() {
  const requested = location.hash.slice(1);
  if (page && $("#job-form")) formCache[page] = collect(activeKind());
  page = Object.hasOwn(pages, requested) ? requested : "train";
  nav();
  document.title = `${pages[page][0]} · SpecTrain`;
  $("h1").textContent = pages[page][0];
  $("#intro").textContent = pages[page][1];
  if (!state) return;
  const c = { ...state.defaults[page], ...formCache[page] };
  let content;
  if (page === "train" || page === "eval") {
    content = `<div class="columns"><div class="column">${page === "train" ? trainForm(c) : evalForm(c)}</div><div class="column" id="side"></div></div>`;
  } else if (page.startsWith("data")) {
    content = `<div class="columns"><div class="column">${panel("下载数据集", `<form id="job-form">${input("repo_id", c.repo_id || "", { type: "text", placeholder: "组织名/数据集名" })}<div class="submit-row"><button class="primary">下载到本地</button></div></form>`)}<div id="catalog"></div></div><div class="column" id="side"></div></div>`;
  } else {
    content = panel("运行记录", `<div id="history"></div>`);
  }
  $("#workspace").innerHTML = content;
  $("#workspace").setAttribute("aria-busy", "false");
  catalogueSignature = null;
  setWeights();
  updateLive();
}
function updateLive() {
  const jobs = relevantJobs();
  $("#device-summary").innerHTML =
    `<span class="eyelabel">计算节点</span><div class="device-bars">${state.gpus.map(() => "<i></i>").join("")}</div><strong>${state.gpus.length}</strong> 张可见 GPU`;
  if ($("#side")) {
    $("#side").innerHTML =
      queue(jobs) +
      (activeKind() === "download"
        ? panel(
            "下载记录",
            jobs
              .filter((j) => !["queued", "running"].includes(j.status))
              .slice(0, 10)
              .map((j) => jobRow(j))
              .join("") || '<p class="muted">暂无已结束的下载</p>',
          )
        : devicePanel());
  }
  const signature = JSON.stringify([state.datasets, state.checkpoints]);
  if (catalogueSignature !== signature) {
    if ($("#catalog")) $("#catalog").innerHTML = catalog();
    for (const [key, items] of [
      ["dataset", state.datasets.train],
      ["resume", state.checkpoints],
      ["checkpoint", state.checkpoints],
    ]) {
      const el = $(`[name="${key}"]`);
      if (el)
        el.innerHTML = options(
          items,
          el.value,
          key === "resume"
            ? "从头开始训练"
            : !items.length
              ? "暂无可用选项"
              : key === "checkpoint"
                ? "选择检查点"
                : undefined,
        );
    }
    if ($(".dataset-options"))
      $(".dataset-options").innerHTML = evalDatasetOptions(
        $$('[name="datasets"]:checked').map((el) => el.value),
      );
    catalogueSignature = signature;
  }
  if ($("#history")) $("#history").innerHTML = history(jobs);
}
function keyValues(obj) {
  return `<dl class="key-values">${Object.entries(obj)
    .filter(([k]) => k !== "type")
    .map(([k, v]) => `<dt>${esc(fields[k] || k)}</dt><dd>${esc(fmt(v))}</dd>`)
    .join("")}</dl>`;
}
function evalResults(result) {
  const list = result?.datasets;
  if (!Array.isArray(list) || !list.length) return "";
  return `<section class="detail-section"><h3>数据集评测结果</h3>${result.target ? keyValues({ target: result.target, draft: result.draft }) : ""}${table(
    ["数据集", "起草轮数", "平均接收长度", "平均接收率"],
    list.map((r) => [
      esc(r.dataset),
      esc(fmt(r.rounds)),
      esc(fmt(r.average_accept_length)),
      percent(r.accept_rate),
    ]),
  )}
  <h3 style="margin-top:18px">逐位置接收率</h3>${table(
    ["数据集", "起草位置", "接收率"],
    list.flatMap((r) =>
      (r.position_accept_rates || []).map((v, i) => [esc(r.dataset), String(i + 1), percent(v)]),
    ),
  )}</section>`;
}
function trainingMetrics(job, history) {
  const measures = history.rows, m = measures.at(-1) || job.metric || {};
  const keys = ["loss", "lr", "grad_norm", "accuracy", "accept_rate"];
  const value = (k, v) => (["accuracy", "accept_rate"].includes(k) ? percent(v) : esc(fmt(v)));
  return `<section class="detail-section"><h3>训练指标</h3>${
    measures.length || Object.keys(m).length
      ? `<div class="metrics">${keys.map((k) => `<div class="metric-box"><span>${fields[k]}</span><strong>${value(k, m[k])}</strong></div>`).join("")}</div>${trainingCharts(history, m.gpu_ids || job.config?.gpus || [], fields)}<h3>指标明细 · 最近 ${measures.length} 条</h3><div class="scroll-table">${table(
          ["步数", ...keys.map((k) => fields[k]), "各卡显存（MiB）"],
          measures
            .slice()
            .reverse()
            .map((e) => [esc(fmt(e.step)), ...keys.map((k) => value(k, e[k])), esc(fmt(e.memory_mb))]),
        )}</div>`
      : '<div class="muted">等待首组指标</div>'
  }</section>`;
}
async function loadDetail() {
  const id = detailId, session = detailSession;
  if (!id || !session || session.busy) return;
  session.busy = true;
  let hasMore = false;
  try {
    const j = await api(`jobs/${encodeURIComponent(id)}`);
    if (session !== detailSession) return;
    if (j.kind === "train") {
      const history = session.history;
      const page = await api(`jobs/${encodeURIComponent(id)}/metrics?cursor=${history.cursor}`);
      if (session !== detailSession) return;
      history.append(page.metrics);
      hasMore = page.has_more && page.cursor > history.cursor;
      history.cursor = page.cursor;
    }
    const signature = JSON.stringify([j, session.history.cursor]);
    if (signature === detailSignature) return;
    detailSignature = signature;
    const logs = (j.events || []).filter((e) => e.message).slice(-20);
    $("#detail-content").innerHTML =
      `<section class="detail-section"><div class="row-title"><h3>${esc(label(j))}</h3>${badge(j.status)}</div>${progress(j)}
      ${keyValues({ "任务 ID": j.id, 提交时间: date(j.created_at), 开始时间: date(j.started_at), 结束时间: date(j.finished_at) })}
      ${j.error ? `<div class="error-msg">${esc(j.error)}</div>` : ""}</section>
      ${j.kind === "train" ? trainingMetrics(j, session.history) : ""}${j.kind === "eval" ? evalResults(j.result) : ""}
      <section class="detail-section"><h3>任务配置</h3>${keyValues(j.config || {})}</section>
      ${j.result && j.kind !== "eval" ? `<section class="detail-section"><h3>任务结果</h3>${keyValues(j.result)}</section>` : ""}
      ${logs.length ? `<section class="detail-section"><h3>运行日志</h3><ol class="msg-log">${logs.map((l) => `<li>${esc(l.message)}</li>`).join("")}</ol></section>` : ""}`;
  } catch (e) {
    if (session === detailSession) {
      detailSignature = null;
      $("#detail-content").textContent = e.message;
    }
  } finally {
    session.busy = false;
    if (hasMore && session === detailSession) setTimeout(loadDetail, 0);
  }
}
document.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-job]");
  if (btn) {
    detailId = btn.dataset.job;
    detailSession = { history: new TrainingHistory(), busy: false };
    detailSignature = null;
    $("#detail-content").textContent = "正在读取任务…";
    $("#detail").showModal();
    loadDetail();
  }
});
$("#close-dialog").onclick = () => $("#detail").close();
$("#detail").onclose = () => {
  detailId = null;
  detailSession = null;
};
document.addEventListener("change", (e) => {
  if (e.target.name === "target") {
    const preset = state.presets?.[e.target.value] || {};
    Object.entries(preset).forEach(([k, v]) => {
      const el = $("#job-form").elements.namedItem(k);
      if (el && el.type !== "checkbox" && !Array.isArray(v) && typeof v !== "object") el.value = v;
    });
  }
  if (e.target.matches('[name="draft"],[name="target"],.use-loss')) setWeights();
});
document.addEventListener("submit", async (e) => {
  e.preventDefault();
  const kind = activeKind(),
    c = collect(kind),
    btn = e.target.querySelector("button");
  try {
    if (kind === "train") {
      const layers = c.layer_ids.trim();
      if (layers && !/^\d+(?:\s*[,，]\s*\d+)*$/.test(layers))
        throw Error("隐藏状态层号需要填写以逗号分隔的非负整数。");
      c.layer_ids = layers ? layers.split(/[,，]/).map(Number) : null;
    }
    if (kind !== "download" && !c.gpus.length) throw Error("请选择至少一张 GPU。");
    if (kind === "train" && !Object.keys(c.loss_weights).length)
      throw Error("请选择至少一种损失函数，并设置权重。");
    if (kind === "train" && state.gpus.length && ![1, 2, 4, 8].includes(c.gpus.length))
      throw Error("请选择 1、2、4 或 8 张训练卡。");
    if (kind === "eval" && !c.datasets.length) throw Error("请选择至少一个评测数据集。");
    btn.disabled = true;
    await api(`jobs/${kind}`, c);
    notify("任务已提交，可在任务队列或记录中查看。");
    await refresh();
  } catch (err) {
    notify(err.message, true);
    $("#notice").scrollIntoView({ block: "nearest" });
  } finally {
    btn.disabled = false;
  }
});
let refreshing = false;
async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    state = await api("state");
    $(".connection").className = "connection online";
    $(".connection span").textContent = "服务在线";
    if (!initialised) {
      renderPage();
      initialised = true;
    } else updateLive();
    if (detailId) await loadDetail();
  } catch (e) {
    $(".connection").className = "connection offline";
    $(".connection span").textContent = "连接中断";
    if (!initialised) $("#workspace").textContent = `无法读取工作台配置，正在重试。${e.message}`;
  } finally {
    refreshing = false;
  }
}
window.addEventListener("hashchange", () => {
  $("#notice").hidden = true;
  renderPage();
  window.scrollTo(0, 0);
});
renderPage();
refresh();
setInterval(refresh, 2500);
