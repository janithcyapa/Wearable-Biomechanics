"""Lightweight Master HTML Viewer generator for `dataset/rss/` (loads any lift's CSVs on demand)."""

from __future__ import annotations

import json
from pathlib import Path

from wearlab.visualize.rss_plots import (
    JOINT_PAIRS,
    JOINT_TO_SENSOR,
    PHASE_BAND_COLORS,
    SEGMENT_PAIRS,
    SEGMENT_TO_SENSOR,
)


def build_master_viewer(rss_root: str | Path = "dataset/rss") -> Path:
    """Write lightweight `viewer.html` into `rss_root` with Tier -> Set -> Lift & Segment/Joint controls."""
    root = Path(rss_root)
    root.mkdir(parents=True, exist_ok=True)
    out_html = root / "viewer.html"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>WearLab RSS Master Viewer</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #FCFCFD; color: #2E2E38; margin: 0; padding: 14px 18px; }}
    .topbar {{ display: flex; flex-direction: column; gap: 10px; background: #FFFFFF; border: 1px solid #EAEAF0; border-radius: 10px; padding: 12px 16px; margin-bottom: 12px; box-shadow: 0 1px 4px rgba(0,0,0,0.03); }}
    .row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }}
    .topbar h2 {{ margin: 0; font-size: 15.5px; font-weight: 600; margin-right: 6px; }}
    label {{ font-size: 12.5px; font-weight: 600; color: #555; }}
    select {{ font-size: 13px; padding: 5px 10px; border-radius: 7px; border: 1px solid #CFD4E2; background: #F8F9FC; color: #222; cursor: pointer; }}
    .badge {{ font-size: 12px; color: #666; margin-left: auto; }}
    .card {{ background: #FFFFFF; border: 1px solid #EAEAF0; border-radius: 10px; padding: 10px; }}
    #plot {{ width: 100%; }}
    #status {{ font-size: 12.5px; color: #555; padding: 4px 2px 8px; }}
    .warn {{ background: #FFF7ED; border: 1px solid #FDBA74; color: #9A3412; padding: 8px 12px; border-radius: 8px; font-size: 13px; display: none; margin-bottom: 10px; }}
  </style>
</head>
<body>
  <div id="fileWarn" class="warn">
    Opened via <code>file://</code> — browsers block reading CSV files from disk directly. Launch via: <code>python3 scripts/view_rss.py</code>
  </div>
  <div class="topbar">
    <div class="row">
      <h2>WearLab RSS Master Viewer</h2>
      <label>Tier:</label>
      <select id="tierSelect">
        <option value="all">All Tiers</option>
        <option value="1">Tier 1</option>
        <option value="2">Tier 2</option>
        <option value="3">Tier 3</option>
      </select>
      <label>Set:</label>
      <select id="setSelect" style="min-width:240px;"></select>
      <label>Lift:</label>
      <select id="liftSelect" style="min-width:110px;"></select>
      <span class="badge" id="metaBadge">Loading index.csv…</span>
    </div>
    <div class="row">
      <label>Type:</label>
      <select id="kindSelect">
        <option value="segment">Segment</option>
        <option value="joint">Joint</option>
      </select>
      <label>Select:</label>
      <select id="pairSelect" style="min-width:250px;"></select>
      <label><input type="checkbox" id="showRaw" /> Raw Accel &amp; Gyro (6 plots)</label>
      <label><input type="checkbox" id="hideRest" /> Hide Start/End Rest</label>
      <label><input type="checkbox" id="showSD" checked /> ±1 SD</label>
      <label><input type="checkbox" id="syncY" checked /> Sync L/R Y</label>
    </div>
  </div>
  <div class="card">
    <div id="status"></div>
    <div id="plot"></div>
  </div>
  <script>
    if (window.location.protocol === "file:") {{
      document.getElementById("fileWarn").style.display = "block";
    }}

    const SEGMENT_PAIRS = {json.dumps(SEGMENT_PAIRS)};
    const JOINT_PAIRS = {json.dumps(JOINT_PAIRS)};
    const SEGMENT_TO_SENSOR = {json.dumps(SEGMENT_TO_SENSOR)};
    const JOINT_TO_SENSOR = {json.dumps(JOINT_TO_SENSOR)};
    const BAND_COLORS = {json.dumps(PHASE_BAND_COLORS)};

    function parseCSV(text) {{
      const lines = text.trim().split(/\\r?\\n/);
      if (!lines.length) return [];
      const headers = lines[0].split(",").map(h => h.trim());
      return lines.slice(1).filter(Boolean).map(line => {{
        const vals = line.split(",");
        const row = {{}};
        headers.forEach((h, i) => {{ row[h] = vals[i] !== undefined ? vals[i].trim() : ""; }});
        return row;
      }});
    }}

    const tierSel = document.getElementById("tierSelect");
    const setSel = document.getElementById("setSelect");
    const liftSel = document.getElementById("liftSelect");
    const kindSel = document.getElementById("kindSelect");
    const pairSel = document.getElementById("pairSelect");
    const statusEl = document.getElementById("status");
    const metaBadge = document.getElementById("metaBadge");

    let INDEX_ROWS = [];
    const CACHE = {{}};

    function populatePairs() {{
      const list = kindSel.value === "joint" ? JOINT_PAIRS : SEGMENT_PAIRS;
      pairSel.innerHTML = "";
      list.forEach(([key, label]) => {{
        const o = document.createElement("option");
        o.value = key;
        o.textContent = label;
        pairSel.appendChild(o);
      }});
    }}

    function filteredRows() {{
      const tFilter = tierSel.value;
      return tFilter === "all" ? INDEX_ROWS : INDEX_ROWS.filter(r => String(r.tier) === tFilter);
    }}

    function populateSets() {{
      const rows = filteredRows();
      const bySet = new Map();
      rows.forEach(r => {{
        if (!bySet.has(r.set_id)) bySet.set(r.set_id, r);
      }});
      setSel.innerHTML = "";
      bySet.forEach((r, sid) => {{
        const o = document.createElement("option");
        o.value = sid;
        o.textContent = `${{sid}} — ${{r.name || r.participant_id}} (T${{r.tier}}, ${{r.load_kg}}kg)`;
        setSel.appendChild(o);
      }});
      metaBadge.textContent = `${{bySet.size}} set(s) · ${{rows.length}} lift(s)`;
      populateLifts();
    }}

    function populateLifts() {{
      const sid = setSel.value;
      const rows = filteredRows().filter(r => r.set_id === sid).sort((a, b) => Number(a.lift_id) - Number(b.lift_id));
      liftSel.innerHTML = "";
      rows.forEach(r => {{
        const o = document.createElement("option");
        o.value = r.folder;
        o.textContent = `Lift ${{String(r.lift_id).padStart(2, "0")}} (${{r.duration_s}}s)`;
        liftSel.appendChild(o);
      }});
      if (rows.length) loadAndRender();
      else {{ statusEl.textContent = "No lifts in this tier yet."; Plotly.purge("plot"); }}
    }}

    async function loadLift(folder) {{
      if (CACHE[folder]) return CACHE[folder];
      statusEl.textContent = `Loading ${{folder}} CSVs…`;
      const [jrTxt, smTxt, rawTxt, pmTxt] = await Promise.all([
        fetch(`./${{folder}}/joint_rotations.csv`).then(r => r.text()),
        fetch(`./${{folder}}/segment_modes.csv`).then(r => r.text()),
        fetch(`./${{folder}}/raw_imu.csv`).then(r => r.text()),
        fetch(`./${{folder}}/phase_markers.csv`).then(r => r.text()),
      ]);
      const data = {{ jr: parseCSV(jrTxt), sm: parseCSV(smTxt), raw: parseCSV(rawTxt), pm: parseCSV(pmTxt) }};
      CACHE[folder] = data;
      return data;
    }}

    function colNums(rows, col, scale = 1.0) {{
      if (!rows.length || !(col in rows[0])) return null;
      return rows.map(r => Number(r[col]) * scale);
    }}

    function getRawTraces(rawRows, sensor) {{
      if (!sensor || !rawRows.length || !(`${{sensor}}_AX` in rawRows[0])) return {{ acc: null, gyr: null }};
      return {{
        acc: [
          {{ name: `${{sensor}} AX`, y: colNums(rawRows, `${{sensor}}_AX`), color: "#D95F76", dash: "solid" }},
          {{ name: `${{sensor}} AY`, y: colNums(rawRows, `${{sensor}}_AY`), color: "#4A90D9", dash: "solid" }},
          {{ name: `${{sensor}} AZ`, y: colNums(rawRows, `${{sensor}}_AZ`), color: "#3AA68E", dash: "solid" }},
        ],
        gyr: [
          {{ name: `${{sensor}} GX`, y: colNums(rawRows, `${{sensor}}_GX`), color: "#D98A3C", dash: "solid" }},
          {{ name: `${{sensor}} GY`, y: colNums(rawRows, `${{sensor}}_GY`), color: "#7D63B8", dash: "solid" }},
          {{ name: `${{sensor}} GZ`, y: colNums(rawRows, `${{sensor}}_GZ`), color: "#3D8EB9", dash: "solid" }},
        ],
      }};
    }}

    function buildSide(data, isJoint, name) {{
      if (!name) return null;
      const sensor = isJoint ? JOINT_TO_SENSOR[name] : SEGMENT_TO_SENSOR[name];
      const {{ acc, gyr }} = getRawTraces(data.raw, sensor);
      if (isJoint) {{
        const fe = colNums(data.jr, `${{name}}_flexion_extension_deg`);
        if (!fe) return null;
        return {{
          subtitle: name.replaceAll("_", " ").replace(/\\b\\w/g, c => c.toUpperCase()),
          sensor, acc, gyr,
          traces: [
            {{ name: "Flexion / Extension", y: fe, color: "#D95F76", dash: "solid" }},
            {{ name: "Abduction / Adduction", y: colNums(data.jr, `${{name}}_abduction_adduction_deg`), color: "#4A90D9", dash: "solid" }},
            {{ name: "Axial Rotation", y: colNums(data.jr, `${{name}}_axial_rotation_deg`), color: "#3AA68E", dash: "solid" }},
            {{ name: "Total Magnitude", y: colNums(data.jr, `${{name}}_magnitude_deg`), color: "#9B89D9", dash: "dot" }},
          ],
        }};
      }} else {{
        const R2D = 180 / Math.PI;
        const m1 = colNums(data.sm, `${{name}}_mode_1`, R2D);
        if (!m1) return null;
        return {{
          subtitle: name.replaceAll("_", " ").replace(/\\b\\w/g, c => c.toUpperCase()),
          sensor, acc, gyr,
          traces: [
            {{ name: "Mode 1", y: m1, color: "#D95F76", dash: "solid" }},
            {{ name: "Mode 2", y: colNums(data.sm, `${{name}}_mode_2`, R2D), color: "#4A90D9", dash: "solid" }},
            {{ name: "Mode 3", y: colNums(data.sm, `${{name}}_mode_3`, R2D), color: "#3AA68E", dash: "solid" }},
            {{ name: "Reconstructed", y: colNums(data.sm, `${{name}}_reconstructed_angle`, R2D), color: "#9B89D9", dash: "dot" }},
          ],
        }};
      }}
    }}

    function yBounds(listOfTraceArrays) {{
      const vals = listOfTraceArrays.filter(Boolean).flatMap(arr => arr.flatMap(t => t.y || [])).filter(Number.isFinite);
      if (!vals.length) return undefined;
      const mn = Math.min(...vals), mx = Math.max(...vals), pad = Math.max(1.5, (mx - mn) * 0.08);
      return [mn - pad, mx + pad];
    }}

    function addMarkers(shapes, annotations, markers, T, xAxisName, yDomainRef, showLabels, showSD) {{
      for (let i = 0; i < markers.length - 1; i++) {{
        shapes.push({{ type: "rect", xref: xAxisName, yref: yDomainRef, x0: markers[i].t_s, x1: markers[i + 1].t_s, y0: 0, y1: 1, fillcolor: BAND_COLORS[i % BAND_COLORS.length], line: {{ width: 0 }}, layer: "below" }});
      }}
      markers.forEach((m, idx) => {{
        if (showSD && m.sd_s > 0) {{
          shapes.push({{ type: "rect", xref: xAxisName, yref: yDomainRef, x0: Math.max(0, m.t_s - m.sd_s), x1: Math.min(T[T.length - 1], m.t_s + m.sd_s), y0: 0, y1: 1, fillcolor: "rgba(217, 95, 118, 0.16)", line: {{ width: 0 }}, layer: "below" }});
        }}
        shapes.push({{ type: "line", xref: xAxisName, yref: yDomainRef, x0: m.t_s, x1: m.t_s, y0: 0, y1: 1, line: {{ color: "#5C5C70", width: 1.3, dash: "dash" }} }});
        if (showLabels) {{
          annotations.push({{ x: m.t_s, y: 1.03 + (idx % 2) * 0.045, xref: xAxisName, yref: yDomainRef, text: "<b>" + m.marker + "</b>", showarrow: false, font: {{ size: 9.5, color: "#333344" }}, bgcolor: "rgba(255,255,255,0.88)", bordercolor: "#DCDCE6", borderwidth: 1, borderpad: 2 }});
        }}
      }});
    }}

    async function loadAndRender() {{
      const folder = liftSel.value;
      if (!folder) return;
      const data = await loadLift(folder);
      const Tfull = colNums(data.jr, "time_seconds");
      const allMarkers = data.pm.map(r => ({{ marker: r.marker_name, t_s: Number(r.local_time_s), sd_s: Number(r.sd_ms || 0) / 1000 }}));

      const hideRest = document.getElementById("hideRest").checked;
      let i0 = 0, i1 = Tfull.length;
      if (hideRest && allMarkers.length) {{
        const mStart = allMarkers.find(m => m.marker === "setup") || allMarkers.find(m => m.marker === "first_pull");
        const mEnd = allMarkers.find(m => m.marker === "post_rest") || allMarkers.find(m => m.marker === "descend");
        const t0 = mStart ? Math.max(0, mStart.t_s - 0.15) : Tfull[0];
        const t1 = mEnd ? Math.min(Tfull[Tfull.length - 1], mEnd.t_s + 0.15) : Tfull[Tfull.length - 1];
        const sIdx = Tfull.findIndex(v => v >= t0);
        const eIdx = Tfull.findIndex(v => v > t1);
        i0 = sIdx >= 0 ? sIdx : 0;
        i1 = eIdx > i0 ? eIdx : Tfull.length;
      }}
      const T = Tfull.slice(i0, i1);
      const tMin = T[0], tMax = T[T.length - 1];
      const markers = allMarkers.filter(m => m.t_s >= tMin - 0.01 && m.t_s <= tMax + 0.01);

      const sliceSide = (side) => {{
        if (!side) return null;
        const sl = (arr) => arr ? arr.map(tr => ({{ ...tr, y: tr.y ? tr.y.slice(i0, i1) : null }})) : null;
        return {{ ...side, traces: sl(side.traces), acc: sl(side.acc), gyr: sl(side.gyr) }};
      }};

      const isJoint = kindSel.value === "joint";
      const spec = (isJoint ? JOINT_PAIRS : SEGMENT_PAIRS).find(x => x[0] === pairSel.value);
      const left = sliceSide(buildSide(data, isJoint, spec[2]));
      const right = sliceSide(buildSide(data, isJoint, spec[3]));

      const showRaw = document.getElementById("showRaw").checked;
      const showSD = document.getElementById("showSD").checked;
      const syncY = document.getElementById("syncY").checked;
      const unit = isJoint ? "deg" : "deg (from rad)";

      const panels = [];
      if (left) {{
        panels.push({{ title: left.subtitle + " — RSS", unit, traces: left.traces, group: "rss", legendKey: "rss" }});
        if (showRaw && left.acc) {{
          panels.push({{ title: `${{left.subtitle}} (${{left.sensor}}) — Raw Accel`, unit: "m/s²", traces: left.acc, group: "acc", legendKey: "acc" }});
          panels.push({{ title: `${{left.subtitle}} (${{left.sensor}}) — Raw Gyro`, unit: "deg/s", traces: left.gyr, group: "gyr", legendKey: "gyr" }});
        }}
      }}
      if (right) {{
        panels.push({{ title: right.subtitle + " — RSS", unit, traces: right.traces, group: "rss", legendKey: "rss" }});
        if (showRaw && right.acc) {{
          panels.push({{ title: `${{right.subtitle}} (${{right.sensor}}) — Raw Accel`, unit: "m/s²", traces: right.acc, group: "acc", legendKey: "acc" }});
          panels.push({{ title: `${{right.subtitle}} (${{right.sensor}}) — Raw Gyro`, unit: "deg/s", traces: right.gyr, group: "gyr", legendKey: "gyr" }});
        }}
      }}

      const nP = panels.length;
      if (!nP) {{ statusEl.textContent = `Segment/joint unavailable in ${{folder}} (missing sensor).`; Plotly.purge("plot"); return; }}
      statusEl.textContent = `${{folder}} · ${{T.length}} frames (${{T[T.length - 1].toFixed(2)}} s) · ${{markers.length}} phase markers`;
      document.getElementById("plot").style.height = (nP <= 2 ? 780 : nP * 245) + "px";

      const syncedRanges = {{}};
      if (left && right && syncY) {{
        syncedRanges.rss = yBounds([left.traces, right.traces]);
        if (showRaw) {{ syncedRanges.acc = yBounds([left.acc, right.acc]); syncedRanges.gyr = yBounds([left.gyr, right.gyr]); }}
      }}

      const traces = [], shapes = [], annotations = [];
      const seen = new Set();
      const gap = nP <= 2 ? 0.08 : 0.032;
      const h = (1.0 - gap * (nP - 1)) / nP;
      const lastX = nP === 1 ? "x" : "x" + nP;
      const layout = {{ paper_bgcolor: "#FFFFFF", plot_bgcolor: "#FFFFFF", margin: {{ t: 90, b: 48, l: 68, r: 25 }}, hovermode: "x unified", legend: {{ orientation: "h", yanchor: "bottom", y: 1.045, xanchor: "right", x: 1.0, font: {{ size: 11 }} }}, shapes, annotations }};

      panels.forEach((p, idx) => {{
        const k = idx + 1;
        const xRef = k === 1 ? "x" : "x" + k, yRef = k === 1 ? "y" : "y" + k;
        const xKey = k === 1 ? "xaxis" : "xaxis" + k, yKey = k === 1 ? "yaxis" : "yaxis" + k;
        const yTop = 1.0 - idx * (h + gap), yBot = Math.max(0.0, yTop - h);
        const showLeg = !seen.has(p.legendKey); seen.add(p.legendKey);

        p.traces.forEach(tr => {{
          const cleanName = p.group === "rss" ? tr.name : tr.name.split(" ").slice(-1)[0];
          traces.push({{ x: T, y: tr.y, mode: "lines", name: cleanName, legendgroup: cleanName, showlegend: showLeg, line: {{ color: tr.color, width: tr.dash === "dot" ? 1.7 : 2.2, dash: tr.dash }}, hovertemplate: tr.name + ": %{{y:.2f}} " + p.unit + " @ %{{x:.2f}}s<extra></extra>", xaxis: xRef, yaxis: yRef }});
        }});
        addMarkers(shapes, annotations, markers, T, xRef, yRef + " domain", idx === 0, showSD);
        annotations.push({{ text: "<b>" + p.title + "</b>", xref: xRef + " domain", yref: yRef + " domain", x: 0.005, y: 0.97, xanchor: "left", yanchor: "top", showarrow: false, font: {{ size: 11.5, color: "#333344" }}, bgcolor: "rgba(255,255,255,0.88)", borderpad: 2.5 }});
        const isLast = idx === nP - 1;
        layout[xKey] = {{ anchor: yRef, showticklabels: isLast, title: isLast ? "Time (s)" : undefined, gridcolor: "rgba(0,0,0,0.06)", matches: isLast ? undefined : lastX }};
        layout[yKey] = {{ domain: [yBot, yTop], title: p.unit, range: syncedRanges[p.group], gridcolor: "rgba(0,0,0,0.06)", zerolinecolor: "rgba(0,0,0,0.16)" }};
      }});
      Plotly.react("plot", traces, layout, {{ responsive: true }});
    }}

    populatePairs();
    tierSel.addEventListener("change", populateSets);
    setSel.addEventListener("change", populateLifts);
    liftSel.addEventListener("change", loadAndRender);
    kindSel.addEventListener("change", () => {{ populatePairs(); loadAndRender(); }});
    pairSel.addEventListener("change", loadAndRender);
    document.getElementById("showRaw").addEventListener("change", loadAndRender);
    document.getElementById("hideRest").addEventListener("change", loadAndRender);
    document.getElementById("showSD").addEventListener("change", loadAndRender);
    document.getElementById("syncY").addEventListener("change", loadAndRender);

    fetch("./index.csv?v=" + Date.now(), {{ cache: "no-store" }}).then(r => r.text()).then(txt => {{
      INDEX_ROWS = parseCSV(txt);
      populateSets();
    }}).catch(() => {{
      statusEl.textContent = "Launch via `python3 scripts/view_rss.py` so the browser can read CSV files over localhost.";
    }});
  </script>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")
    return out_html
