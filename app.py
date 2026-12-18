"""
Logistic Regression Prediction App (Flask)
-----------------------------------------
Run:
    pip install -r requirements.txt
    python app.py
Open:  http://127.0.0.1:5000

Put logistic_regression.pkl in the same folder as this file.
"""
import os
import warnings

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template_string, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "logistic_regression.pkl")

# ---------------------------------------------------------------------------
# EDIT THESE if you know what the target classes mean in your dataset.
# ---------------------------------------------------------------------------
CLASS_LABELS = {0: "Class 0", 1: "Class 1"}
POSITIVE_CLASS_TITLE = "Probability of Class 1"
GENDER_OPTIONS = [(0, "Female"), (1, "Male")]  # change to match your encoding

app = Flask(__name__)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # sklearn version-mismatch warning
    model = joblib.load(MODEL_PATH)

FEATURES = list(model.feature_names_in_)
COEF = dict(zip(FEATURES, model.coef_[0].tolist()))

# Field definitions drive both the UI and the server-side validation.
FIELDS = [
    {"group": "Profile", "items": [
        {"name": "gender", "label": "Gender", "type": "toggle",
         "options": GENDER_OPTIONS, "default": 0},
        {"name": "scholarship", "label": "Scholarship", "type": "switch",
         "default": 0, "hint": "Does the student hold a scholarship?"},
    ]},
    {"group": "Background", "items": [
        {"name": "high_school_gpa", "label": "High school GPA", "type": "range",
         "min": 0, "max": 4, "step": 0.01, "default": 3.0, "unit": "/ 4"},
        {"name": "admission_score", "label": "Admission score", "type": "range",
         "min": 0, "max": 100, "step": 1, "default": 70, "unit": "/ 100"},
    ]},
    {"group": "Engagement & Wellbeing", "items": [
        {"name": "attendance_pct", "label": "Attendance", "type": "range",
         "min": 0, "max": 100, "step": 1, "default": 80, "unit": "%"},
        {"name": "study_hours_week", "label": "Study hours / week", "type": "range",
         "min": 0, "max": 60, "step": 1, "default": 10, "unit": "h"},
        {"name": "part_time_job_hours", "label": "Part-time job hours / week",
         "type": "range", "min": 0, "max": 40, "step": 1, "default": 5, "unit": "h"},
        {"name": "lms_logins_week", "label": "LMS logins / week", "type": "range",
         "min": 0, "max": 50, "step": 1, "default": 10, "unit": ""},
        {"name": "stress_index", "label": "Stress index", "type": "range",
         "min": 0, "max": 100, "step": 1, "default": 50, "unit": "/ 100"},
    ]},
    {"group": "Semester Performance", "items": [
        {"name": "sem1_gpa", "label": "Semester 1 GPA", "type": "range",
         "min": 0, "max": 4, "step": 0.01, "default": 3.0, "unit": "/ 4"},
        {"name": "sem1_credits_passed_pct", "label": "Sem 1 credits passed",
         "type": "range", "min": 0, "max": 100, "step": 1, "default": 85, "unit": "%"},
        {"name": "sem2_gpa", "label": "Semester 2 GPA", "type": "range",
         "min": 0, "max": 4, "step": 0.01, "default": 3.0, "unit": "/ 4"},
        {"name": "final_gpa", "label": "Final GPA", "type": "range",
         "min": 0, "max": 4, "step": 0.01, "default": 3.0, "unit": "/ 4"},
    ]},
]

FIELD_INDEX = {f["name"]: f for g in FIELDS for f in g["items"]}
missing = set(FEATURES) - set(FIELD_INDEX)
if missing:
    raise RuntimeError(f"Model expects features not defined in FIELDS: {missing}")


def parse_payload(data):
    """Validate input and return an ordered dict of floats."""
    values = {}
    for name in FEATURES:
        spec = FIELD_INDEX[name]
        raw = data.get(name, spec["default"])
        try:
            val = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"'{spec['label']}' must be a number.")
        if spec["type"] == "range" and not (spec["min"] <= val <= spec["max"]):
            raise ValueError(
                f"'{spec['label']}' must be between {spec['min']} and {spec['max']}."
            )
        values[name] = val
    return values


def predict(values):
    X = pd.DataFrame([values], columns=FEATURES)
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    p1 = float(proba[classes.index(1)])
    pred = int(model.predict(X)[0])

    contributions = [
        {"feature": n, "label": FIELD_INDEX[n]["label"],
         "value": COEF[n] * values[n]}
        for n in FEATURES
    ]
    contributions.sort(key=lambda c: abs(c["value"]), reverse=True)
    return {
        "prediction": pred,
        "label": CLASS_LABELS.get(pred, str(pred)),
        "probability": p1,
        "probabilities": {CLASS_LABELS.get(int(c), str(c)): float(p)
                          for c, p in zip(classes, proba)},
        "contributions": contributions,
        "intercept": float(model.intercept_[0]),
    }


@app.route("/")
def index():
    return render_template_string(
        PAGE, fields=FIELDS, title=POSITIVE_CLASS_TITLE,
        labels=CLASS_LABELS,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or request.form.to_dict()
    try:
        values = parse_payload(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(predict(values))


@app.route("/api/schema")
def api_schema():
    return jsonify({"features": FEATURES, "fields": FIELDS})


PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Logistic Regression Predictor</title>
<style>
:root{
  --bg:#f4f6fb; --card:#ffffff; --text:#1c2333; --muted:#6b7488; --line:#e3e7f0;
  --accent:#4f46e5; --accent-2:#7c3aed; --good:#10b981; --bad:#ef4444; --track:#e5e8f1;
  --shadow:0 6px 24px rgba(30,41,90,.08);
}
@media (prefers-color-scheme: dark){
  :root{--bg:#0e1220; --card:#171c2f; --text:#e8ecf8; --muted:#8f99b5; --line:#262d47;
        --track:#2a3250; --shadow:0 6px 24px rgba(0,0,0,.35);}
}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
  background:var(--bg);color:var(--text);line-height:1.45}
header{padding:28px 20px 8px;max-width:1200px;margin:0 auto}
header h1{margin:0;font-size:1.6rem;
  background:linear-gradient(90deg,var(--accent),var(--accent-2));
  -webkit-background-clip:text;background-clip:text;color:transparent;display:inline-block}
header p{margin:4px 0 0;color:var(--muted)}
.layout{max-width:1200px;margin:0 auto;padding:16px 20px 40px;
  display:grid;grid-template-columns:1.4fr 1fr;gap:20px;align-items:start}
@media(max-width:900px){.layout{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;
  padding:20px;box-shadow:var(--shadow);margin-bottom:16px}
.card h2{margin:0 0 14px;font-size:.8rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.field{margin-bottom:16px}
.field:last-child{margin-bottom:0}
.row{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:6px}
.row label{font-weight:600;font-size:.92rem}
.hint{color:var(--muted);font-size:.78rem}
.numwrap{display:flex;align-items:center;gap:6px}
.numwrap input[type=number]{width:78px;padding:5px 8px;border:1px solid var(--line);
  border-radius:8px;background:var(--bg);color:var(--text);font-size:.9rem;text-align:right}
.unit{color:var(--muted);font-size:.8rem;min-width:28px}
input[type=range]{width:100%;-webkit-appearance:none;appearance:none;height:8px;border-radius:99px;
  background:linear-gradient(90deg,var(--accent) var(--pct,50%),var(--track) var(--pct,50%));outline:none}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;
  background:#fff;border:3px solid var(--accent);cursor:pointer;box-shadow:0 2px 6px rgba(0,0,0,.25)}
input[type=range]::-moz-range-thumb{width:16px;height:16px;border-radius:50%;background:#fff;
  border:3px solid var(--accent);cursor:pointer}
.seg{display:inline-flex;background:var(--track);border-radius:10px;padding:3px}
.seg button{border:0;background:transparent;color:var(--text);padding:6px 16px;border-radius:8px;
  cursor:pointer;font-weight:600;font-size:.88rem}
.seg button.on{background:var(--accent);color:#fff}
.switch{position:relative;width:46px;height:26px}
.switch input{opacity:0;width:0;height:0}
.switch span{position:absolute;inset:0;background:var(--track);border-radius:99px;cursor:pointer;transition:.2s}
.switch span:before{content:"";position:absolute;width:20px;height:20px;left:3px;top:3px;
  background:#fff;border-radius:50%;transition:.2s}
.switch input:checked+span{background:var(--accent)}
.switch input:checked+span:before{transform:translateX(20px)}
.sticky{position:sticky;top:16px}
.gauge{display:block;margin:0 auto;max-width:300px;width:100%}
.verdict{text-align:center;margin-top:-6px}
.verdict .big{font-size:1.5rem;font-weight:800}
.verdict .sub{color:var(--muted);font-size:.9rem}
.pill{display:inline-block;padding:4px 12px;border-radius:99px;font-weight:700;font-size:.85rem;color:#fff;margin-top:8px}
.contrib{display:grid;grid-template-columns:130px 1fr 54px;gap:8px;align-items:center;
  font-size:.8rem;margin:6px 0}
.contrib .name{color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar{position:relative;height:12px;background:var(--track);border-radius:6px}
.bar i{position:absolute;top:0;bottom:0;border-radius:6px}
.bar:after{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:var(--muted);opacity:.6}
.contrib .v{text-align:right;font-variant-numeric:tabular-nums}
.legend{display:flex;gap:14px;font-size:.75rem;color:var(--muted);margin-top:10px}
.legend b{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:4px}
.actions{display:flex;gap:10px;flex-wrap:wrap}
.btn{border:0;padding:10px 16px;border-radius:10px;font-weight:700;cursor:pointer;font-size:.9rem}
.btn.primary{background:linear-gradient(90deg,var(--accent),var(--accent-2));color:#fff}
.btn.ghost{background:var(--track);color:var(--text)}
.err{color:var(--bad);font-size:.85rem;margin-top:8px;min-height:1em}
.note{color:var(--muted);font-size:.75rem;margin-top:10px}
</style>
</head>
<body>
<header>
  <h1>Logistic Regression Predictor</h1>
  <p>Adjust the inputs — the prediction updates live.</p>
</header>

<div class="layout">
  <form id="form" onsubmit="return false">
    {% for group in fields %}
    <div class="card">
      <h2>{{ group.group }}</h2>
      {% for f in group['items'] %}
      <div class="field" data-name="{{ f.name }}">
        {% if f.type == 'range' %}
          <div class="row">
            <label for="{{ f.name }}">{{ f.label }}</label>
            <div class="numwrap">
              <input type="number" id="{{ f.name }}_num" min="{{ f.min }}" max="{{ f.max }}"
                     step="{{ f.step }}" value="{{ f.default }}">
              <span class="unit">{{ f.unit }}</span>
            </div>
          </div>
          <input type="range" id="{{ f.name }}" name="{{ f.name }}" min="{{ f.min }}"
                 max="{{ f.max }}" step="{{ f.step }}" value="{{ f.default }}">
        {% elif f.type == 'toggle' %}
          <div class="row">
            <label>{{ f.label }}</label>
            <div class="seg" id="{{ f.name }}" data-value="{{ f.default }}">
              {% for v, t in f.options %}
              <button type="button" data-v="{{ v }}" class="{{ 'on' if v == f.default else '' }}">{{ t }}</button>
              {% endfor %}
            </div>
          </div>
        {% elif f.type == 'switch' %}
          <div class="row">
            <div><label>{{ f.label }}</label>
              {% if f.hint %}<div class="hint">{{ f.hint }}</div>{% endif %}</div>
            <label class="switch"><input type="checkbox" id="{{ f.name }}" {{ 'checked' if f.default else '' }}><span></span></label>
          </div>
        {% endif %}
      </div>
      {% endfor %}
    </div>
    {% endfor %}
  </form>

  <aside class="sticky">
    <div class="card">
      <h2>Prediction</h2>
      <svg class="gauge" viewBox="0 0 200 120">
        <defs>
          <linearGradient id="g" x1="0" x2="1">
            <stop offset="0" stop-color="#10b981"/><stop offset=".5" stop-color="#f59e0b"/>
            <stop offset="1" stop-color="#ef4444"/>
          </linearGradient>
        </defs>
        <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="var(--track)" stroke-width="16" stroke-linecap="round"/>
        <path id="arc" d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="url(#g)" stroke-width="16"
              stroke-linecap="round" pathLength="100" stroke-dasharray="0 100" style="transition:stroke-dasharray .5s"/>
        <text id="pct" x="100" y="92" text-anchor="middle" font-size="30" font-weight="800" fill="var(--text)">--</text>
        <text x="100" y="112" text-anchor="middle" font-size="9" fill="var(--muted)">{{ title }}</text>
      </svg>
      <div class="verdict">
        <div class="big" id="label">—</div>
        <div class="sub" id="sub"></div>
        <span class="pill" id="pill" style="display:none"></span>
      </div>
      <div class="err" id="err"></div>
    </div>

    <div class="card">
      <h2>What's driving this?</h2>
      <div id="contribs"></div>
      <div class="legend">
        <span><b style="background:var(--bad)"></b>pushes toward Class 1</span>
        <span><b style="background:var(--good)"></b>pushes toward Class 0</span>
      </div>
      <div class="note">Bars show coefficient × input (contribution to the log-odds).</div>
    </div>

    <div class="card">
      <div class="actions">
        <button class="btn primary" id="predictBtn">Predict</button>
        <button class="btn ghost" id="randomBtn">Random student</button>
        <button class="btn ghost" id="resetBtn">Reset</button>
      </div>
    </div>
  </aside>
</div>

<script>
const $ = (s, r=document) => r.querySelector(s);
const names = {{ fields | map(attribute='items') | sum(start=[]) | map(attribute='name') | list | tojson }};
const specs = {};
{% for g in fields %}{% for f in g['items'] %}specs["{{ f.name }}"] = {{ f | tojson }};
{% endfor %}{% endfor %}

function paintRange(r){
  const pct = (r.value - r.min) / (r.max - r.min) * 100;
  r.style.setProperty('--pct', pct + '%');
}
function getValues(){
  const v = {};
  names.forEach(n => {
    const s = specs[n], el = $('#'+n);
    if (s.type === 'range') v[n] = parseFloat(el.value);
    else if (s.type === 'switch') v[n] = el.checked ? 1 : 0;
    else v[n] = parseFloat(el.dataset.value);
  });
  return v;
}
function setValues(v){
  names.forEach(n => {
    const s = specs[n], el = $('#'+n);
    if (s.type === 'range'){ el.value = v[n]; $('#'+n+'_num').value = v[n]; paintRange(el); }
    else if (s.type === 'switch') el.checked = !!v[n];
    else { el.dataset.value = v[n];
      el.querySelectorAll('button').forEach(b => b.classList.toggle('on', parseFloat(b.dataset.v) === v[n])); }
  });
  schedule();
}

let timer;
function schedule(){ clearTimeout(timer); timer = setTimeout(run, 200); }

async function run(){
  $('#err').textContent = '';
  try{
    const res = await fetch('/api/predict', {method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify(getValues())});
    const d = await res.json();
    if(!res.ok) throw new Error(d.error || 'Request failed');
    render(d);
  }catch(e){ $('#err').textContent = e.message; }
}

function render(d){
  const p = d.probability * 100;
  $('#arc').setAttribute('stroke-dasharray', p + ' 100');
  $('#pct').textContent = p.toFixed(1) + '%';
  $('#label').textContent = d.label;
  $('#sub').textContent = Object.entries(d.probabilities)
      .map(([k,v]) => k + ': ' + (v*100).toFixed(1) + '%').join('   |   ');
  const pill = $('#pill');
  pill.style.display = 'inline-block';
  const conf = Math.max(d.probability, 1 - d.probability);
  pill.textContent = (conf > .85 ? 'High' : conf > .65 ? 'Moderate' : 'Low') + ' confidence';
  pill.style.background = d.prediction === 1 ? 'var(--bad)' : 'var(--good)';

  const max = Math.max(...d.contributions.map(c => Math.abs(c.value)), 1e-9);
  $('#contribs').innerHTML = d.contributions.slice(0, 8).map(c => {
    const w = Math.abs(c.value) / max * 50;
    const pos = c.value >= 0;
    const style = pos ? `left:50%;width:${w}%;background:var(--bad)`
                      : `right:50%;width:${w}%;background:var(--good)`;
    return `<div class="contrib"><span class="name" title="${c.label}">${c.label}</span>
      <div class="bar"><i style="${style}"></i></div>
      <span class="v">${c.value >= 0 ? '+' : ''}${c.value.toFixed(2)}</span></div>`;
  }).join('');
}

// wire up inputs
names.forEach(n => {
  const s = specs[n], el = $('#'+n);
  if (s.type === 'range'){
    const num = $('#'+n+'_num');
    paintRange(el);
    el.addEventListener('input', () => { num.value = el.value; paintRange(el); schedule(); });
    num.addEventListener('input', () => {
      let v = parseFloat(num.value);
      if (isNaN(v)) return;
      v = Math.min(Math.max(v, s.min), s.max);
      el.value = v; paintRange(el); schedule();
    });
  } else if (s.type === 'switch'){
    el.addEventListener('change', schedule);
  } else {
    el.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
      el.dataset.value = b.dataset.v;
      el.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
      schedule();
    }));
  }
});

$('#predictBtn').addEventListener('click', run);
$('#resetBtn').addEventListener('click', () => {
  const v = {}; names.forEach(n => v[n] = specs[n].default); setValues(v);
});
$('#randomBtn').addEventListener('click', () => {
  const v = {};
  names.forEach(n => {
    const s = specs[n];
    if (s.type === 'range'){
      const steps = Math.round((s.max - s.min) / s.step);
      v[n] = +(s.min + Math.floor(Math.random() * (steps + 1)) * s.step).toFixed(2);
    } else if (s.type === 'switch') v[n] = Math.round(Math.random());
    else v[n] = s.options[Math.floor(Math.random() * s.options.length)][0];
  });
  setValues(v);
});

run();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
