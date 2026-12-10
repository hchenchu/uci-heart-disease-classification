"""SecondLook: a second look at stress test results, for clinicians deciding who to prioritise for work-up.

Pages (top navigation)
  Assess     three steps: Patient -> Tests -> Result; add the patient to your list
  My list    everyone you have added or uploaded, highest score first
  About      who it is for, how well it works, the data and its limits
"""
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import heart_core as hc

APP_NAME = "SecondLook"
st.set_page_config(page_title=APP_NAME, page_icon="🔎", layout="wide", initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ palette (warm cream with a teal accent)
C = dict(
    CREAM="#FBF6EF", CARD="#FFFFFF", LINE="#EFE4D6", INK="#2F2A3A", MUTED="#7B7186",
    ACCENT="#1F8A80", ACCENT_SOFT="#DDF1EE", ACCENT_DARK="#166A62",   # teal brand accent
    BERRY="#B83A5E", BERRY_SOFT="#FBEAF0",      # flagged for review
    SAGE="#3E6FA8", SAGE_SOFT="#E8EFF8",        # not flagged (calm blue, distinct from the teal accent)
    SAND="#8C7F72", SAND_SOFT="#F2ECE4",        # awaiting stress test
    RED="#C23B30", RED_SOFT="#FCEBE8",          # cannot score
    HONEY="#B7791F", HONEY_SOFT="#FDF3E1",      # warnings
)

LOGO = ('<svg viewBox="0 0 48 48" width="{s}" height="{s}" aria-hidden="true">'
        '<circle cx="20" cy="20" r="14" fill="{ACCENT_SOFT}" stroke="{ACCENT}" stroke-width="3.5"/>'
        '<path d="M8.5 21h5l2.6-6.5 4.2 12.5 3.1-8.5 2 2.5h5" fill="none" stroke="{BERRY}" stroke-width="2.6" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        '<line x1="30.5" y1="30.5" x2="41" y2="41" stroke="{ACCENT}" stroke-width="5.5" stroke-linecap="round"/></svg>')


def logo(size=40):
    return LOGO.format(s=size, **C)


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, select, textarea, label {font-family: 'Nunito', 'Segoe UI', sans-serif !important;}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {visibility: hidden; height: 0;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {display: none;}
header[data-testid="stHeader"] {display: none;}
.block-container {padding: 1.6rem 2.4rem 3rem 2.4rem; max-width: 1080px;}

/* brand bar */
.brand {display: flex; align-items: center; gap: 12px;}
.brand .name {font-size: 1.65rem; font-weight: 800; color: INK; letter-spacing: -.3px; line-height: 1;}
.brand .name span {color: ACCENT;}
.brand .tag {font-size: .86rem; color: MUTED; margin-top: 3px;}
.pilot {font-size: .76rem; color: MUTED; text-align: center; margin: 26px 0 0 0;}

/* cards and text */
.card {background: CARD; border: 1px solid LINE; border-radius: 20px; padding: 20px 22px; box-shadow: 0 2px 10px rgba(120,90,60,.05);}
.card h4 {margin: 0 0 6px 0; font-size: 1.02rem; font-weight: 800; color: INK;}
.card p, .card li {font-size: .92rem; color: #4A4356; line-height: 1.55; margin: 0 0 6px 0;}
.card ul {padding-left: 18px; margin: 0;}
.ico {width: 40px; height: 40px; border-radius: 14px; display: flex; align-items: center; justify-content: center;
      font-size: 1.2rem; margin-bottom: 10px; background: ACCENT_SOFT;}
.h1 {font-size: 1.55rem; font-weight: 800; color: INK; margin: 26px 0 2px 0; letter-spacing: -.3px;}
.lead {font-size: 1rem; color: MUTED; margin: 0 0 14px 0;}
.h2 {font-size: 1.08rem; font-weight: 800; color: INK; margin: 22px 0 8px 0;}
.grid {display: grid; gap: 14px; margin: 4px 0 8px 0;}
.g2 {grid-template-columns: repeat(2, 1fr);} .g3 {grid-template-columns: repeat(3, 1fr);} .g4 {grid-template-columns: repeat(4, 1fr);}
@media (max-width: 860px) {.g3, .g4 {grid-template-columns: repeat(2, 1fr);}}
@media (max-width: 560px) {.grid {grid-template-columns: 1fr;}}
.fine {font-size: .8rem; color: MUTED; line-height: 1.5; margin: 4px 0 8px 0;}

/* stepper */
.stepper {display: flex; gap: 10px; margin: 22px 0 16px 0; flex-wrap: wrap;}
.st {display: flex; align-items: center; gap: 8px; padding: 7px 14px 7px 8px; border-radius: 999px;
     background: CARD; border: 1px solid LINE; font-size: .9rem; font-weight: 700; color: MUTED;}
.st .n {width: 24px; height: 24px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
        font-size: .8rem; background: SAND_SOFT; color: MUTED;}
.st.now {background: ACCENT_SOFT; border-color: ACCENT; color: ACCENT_DARK;}
.st.now .n {background: ACCENT; color: #fff;}
.st.done {color: INK;} .st.done .n {background: ACCENT_DARK; color: #fff;}
.ask {font-size: 1.25rem; font-weight: 800; color: INK; margin: 0 0 2px 0;}
.ask-sub {font-size: .9rem; color: MUTED; margin: 0 0 10px 0;}
.sub {font-size: .78rem; font-weight: 800; letter-spacing: .6px; text-transform: uppercase; color: ACCENT_DARK; margin: 8px 0 0 0;}
.sub-note {font-size: .82rem; color: MUTED; margin: 0 0 4px 0;}

/* result */
.result {display: flex; gap: 18px; align-items: flex-start; border-radius: 24px; padding: 22px 24px; margin: 0 0 14px 0; border: 1px solid;}
.result .badge {flex: 0 0 64px; height: 64px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
                font-size: 1.7rem; color: #fff; font-weight: 800;}
.result .k {font-size: .78rem; font-weight: 800; letter-spacing: .7px; text-transform: uppercase;}
.result h3 {margin: 2px 0 6px 0; font-size: 1.4rem; font-weight: 800; color: INK; letter-spacing: -.2px;}
.result p {margin: 4px 0; font-size: .95rem; color: #4A4356; line-height: 1.55;}
.r-flag {background: BERRY_SOFT; border-color: #F1C9D6;} .r-flag .badge {background: BERRY;} .r-flag .k {color: BERRY;}
.r-ok {background: SAGE_SOFT; border-color: #C9D9EE;} .r-ok .badge {background: SAGE;} .r-ok .k {color: SAGE;}
.r-wait {background: SAND_SOFT; border-color: #E3D8CA;} .r-wait .badge {background: SAND;} .r-wait .k {color: SAND;}
.r-stop {background: RED_SOFT; border-color: #F3C9C3;} .r-stop .badge {background: RED;} .r-stop .k {color: RED;}
.meter {position: relative; height: 14px; background: #EFE6DB; border-radius: 999px; margin: 6px 0 6px 0;}
.meter-fill {height: 14px; border-radius: 999px;}
.meter-mark {position: absolute; top: -6px; width: 4px; height: 26px; background: INK; border-radius: 2px;}
.meter-note {display: flex; justify-content: space-between; font-size: .8rem; color: MUTED;}
.gap {height: 10px;}
.summary {font-size: .9rem; color: #4A4356; background: CARD; border: 1px dashed LINE; border-radius: 14px; padding: 10px 14px; margin: 6px 0 12px 0;}
.note {font-size: .88rem; border-radius: 14px; padding: 10px 14px; margin: 0 0 8px 0; background: HONEY_SOFT; color: #7A4F0E; border: 1px solid #F3DDB2;}
.note.err {background: RED_SOFT; color: #8E2A22; border-color: #F3C9C3;}
.note.ok {background: ACCENT_SOFT; color: #155750; border-color: #B7E0DA;}

/* list page */
.empty {text-align: center; background: CARD; border: 1px dashed LINE; border-radius: 24px; padding: 36px 20px; margin: 10px 0;}
.empty h4 {font-size: 1.15rem; font-weight: 800; color: INK; margin: 10px 0 4px 0;}
.empty p {color: MUTED; font-size: .92rem; margin: 0;}
.privacy {font-size: .82rem; color: MUTED; margin: 2px 0 12px 0;}

/* about page dots */
.dots {display: grid; grid-template-columns: repeat(10, 14px); gap: 6px; margin: 10px 0 8px 0;}
.dot {width: 14px; height: 14px; border-radius: 50%;}
.big {font-size: 1.9rem; font-weight: 800; color: INK; line-height: 1.1;}
.legend {font-size: .8rem; color: MUTED; display: flex; gap: 14px; flex-wrap: wrap;}
.legend i {display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px;}
.flow {display: flex; align-items: stretch; gap: 10px;}
.flow .card {flex: 1;}
.flow .arrow {align-self: center; color: ACCENT; font-size: 1.4rem; font-weight: 800;}

/* widgets */
.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] button {border-radius: 999px !important; font-weight: 700; padding: .45rem 1.1rem;}
[data-testid="stCheckbox"] label p {font-size: .82rem; color: MUTED;}
/* a value marked "not measured" / "not done yet" is clearly faded */
[data-testid="stNumberInput"]:has(input:disabled), [data-testid="stSelectbox"]:has(input:disabled),
[data-testid="stSelectbox"]:has([aria-disabled="true"]) {opacity: .4;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 22px; background: CARD; border-color: LINE !important;}
[data-testid="stExpander"] details {border-radius: 18px; background: CARD; border-color: LINE;}
[data-testid="stExpander"] summary p {font-weight: 700;}
[data-testid="stButtonGroup"] button p {font-weight: 700;}
</style>
"""
for k in sorted(C, key=len, reverse=True):
    CSS = CSS.replace(k, C[k])
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def html(s):
    return "".join(line.strip() for line in s.splitlines())


def show(s):
    st.markdown(html(s), unsafe_allow_html=True)


def card(title, body, icon=""):
    ico = f'<div class="ico">{icon}</div>' if icon else ""
    return f'<div class="card">{ico}<h4>{title}</h4>{body}</div>'


def grid(n, items):
    show(f'<div class="grid g{n}">{"".join(items)}</div>')


def polish(chart):
    return (chart.configure_view(strokeWidth=0)
            .configure_axis(labelColor=C["MUTED"], titleColor=C["MUTED"], gridColor="#F0E8DD", domainColor="#E3D8CA",
                            labelFontSize=12, titleFontSize=12, titleFontWeight="normal", labelFont="Nunito",
                            titleFont="Nunito")
            .configure_legend(labelColor=C["MUTED"], titleColor=C["MUTED"], labelFont="Nunito", labelFontSize=12)
            .configure_title(color=C["INK"], fontSize=14, anchor="start", fontWeight=700, font="Nunito"))


def blank(v):
    return v is None or (isinstance(v, float) and np.isnan(v))


def fmt_val(f, v):
    if blank(v):
        return "not available"
    return hc.CHOICES[f][int(v)] if f in hc.CHOICES else f"{v:g}"


def short(f):
    return hc.LABELS[f].split(" (")[0]


@st.cache_resource(show_spinner="Setting up the model for first use. This takes about a minute.")
def get_artifacts():
    if not hc.artifacts_ready():
        import train
        train.main()
    return hc.load_artifacts()


art = get_artifacts()
stats, metrics, model = art["stats"], art["metrics"], art["model"]
deployed = metrics["results"][metrics["deployed"]]
test_m = deployed["test"]
THR = model["threshold"]

NA_ALLOWED = hc.OPTIONAL + hc.STRESS
DEFAULTS = {"age": 55.0, "sex": 1, "cp": 4, "trestbps": 130.0, "chol": 240.0, "fbs": 0,
            "restecg": 0, "thalach": 150.0, "exang": 0, "oldpeak": 1.0}
RESULT = {  # status -> (css class, symbol, label)
    "flag": ("r-flag", "▲", "Flagged for review"), "ok": ("r-ok", "○", "Not flagged"),
    "wait": ("r-wait", "◷", "Awaiting stress test"), "stop": ("r-stop", "✕", "Needs correction")}

# ------------------------------------------------------------------ session state
for f, v in DEFAULTS.items():
    st.session_state.setdefault(f, v)
    st.session_state.setdefault(f"na_{f}", False)
for k, v in {"pid": "", "queue": [], "step": 1, "flash": None, "page": "Assess", "last_page": "Assess",
             "added_pid": None}.items():
    st.session_state.setdefault(k, v)
# Keep form values alive on steps and pages where their widgets are not shown.
for key in list(st.session_state.keys()):
    if key in DEFAULTS or key.startswith("na_") or key == "pid":
        st.session_state[key] = st.session_state[key]


def go(page, step=None):
    st.session_state["page"] = page
    st.session_state["last_page"] = page
    if step:
        st.session_state["step"] = step


def keep_page():
    """Clicking the selected tab again would leave none selected; stay where we are."""
    if st.session_state["page"] is None:
        st.session_state["page"] = st.session_state["last_page"]
    st.session_state["last_page"] = st.session_state["page"]


def current_values():
    return {f: (None if st.session_state.get(f"na_{f}") and f in NA_ALLOWED else st.session_state[f])
            for f in hc.FEATURES}


# ------------------------------------------------------------------ list logic
def next_id(used):
    i = 1
    while f"P{i:03d}" in used:
        i += 1
    return f"P{i:03d}"


def record(pid, values):
    used = {r["patient_id"] for r in st.session_state["queue"]}
    rec = {"patient_id": pid or next_id(used), "added": datetime.now().strftime("%H:%M")}
    rec.update({f: (np.nan if blank(values.get(f)) else float(values[f])) for f in hc.FEATURES})
    return rec


def upsert(records):
    q = {r["patient_id"]: r for r in st.session_state["queue"]}
    added = updated = 0
    for r in records:
        updated += r["patient_id"] in q
        added += r["patient_id"] not in q
        q[r["patient_id"]] = r
    st.session_state["queue"] = list(q.values())
    return added, updated


def normalize_csv(df):
    """Map an uploaded table onto the model inputs. Returns (records, error message)."""
    work = df.copy()
    work.columns = [str(c).strip().lower() for c in work.columns]
    absent = [f for f in hc.FEATURES if f not in work.columns]
    if absent:
        return None, ("These columns are missing: " + ", ".join(absent) +
                      ". Keep every column, and leave a cell empty if the value is not available.")
    if len(work) > 2000:
        return None, "Please keep files to 2,000 rows or fewer."
    sex_num = pd.to_numeric(work["sex"], errors="coerce")
    work["sex"] = sex_num.fillna(work["sex"].astype(str).str.strip().str.lower().map(hc.SEX_WORDS))
    for f in hc.FEATURES:
        work[f] = pd.to_numeric(work[f], errors="coerce")
    ids = (work["patient_id"].astype(str).str.strip().replace({"nan": ""})
           if "patient_id" in work.columns else pd.Series([""] * len(work)))
    used = {r["patient_id"] for r in st.session_state["queue"]} | set(ids[ids != ""])
    recs = []
    for i, row in work.reset_index(drop=True).iterrows():
        pid = ids.iloc[i] or next_id(used)
        used.add(pid)
        rec = {"patient_id": pid, "added": datetime.now().strftime("%H:%M")}
        rec.update({f: row[f] for f in hc.FEATURES})
        recs.append(rec)
    return recs, None


def list_view():
    q = pd.DataFrame(st.session_state["queue"])
    out = hc.batch_assess(q[["patient_id"] + hc.FEATURES], art)
    out["added"] = q["added"].to_numpy()
    kind = np.select([out["decision"] == "Flag for work-up", out["decision"] == "Not flagged",
                      out["status"] == "Awaiting stress test"], ["flag", "ok", "wait"], "stop")
    out["kind"] = kind
    out["_g"] = pd.Series(kind).map({"flag": 0, "ok": 1, "wait": 2, "stop": 3}).to_numpy()
    out = out.sort_values(["_g", "score"], ascending=[True, False]).drop(columns="_g").reset_index(drop=True)
    out.insert(0, "rank", [str(i + 1) if k in ("flag", "ok") else "" for i, k in enumerate(out["kind"])])
    out["result"] = [f"{RESULT[k][1]}  {RESULT[k][2]}" for k in out["kind"]]
    return out


# ------------------------------------------------------------------ brand bar + navigation
top_l, top_r = st.columns([1.25, 1], vertical_alignment="center")
with top_l:
    show(f'<div class="brand">{logo(46)}<div><div class="name">Second<span>Look</span></div>'
         '<div class="tag">A second look after the stress test, so fewer sick patients slip through.</div>'
         '</div></div>')
with top_r:
    st.segmented_control("Go to", ["Assess", "My list", "About"], key="page", on_change=keep_page,
                         label_visibility="collapsed", width="stretch",
                         format_func=lambda p: {"Assess": "🔎 Assess", "My list": "📋 My list",
                                                "About": "ℹ️ About"}[p])
page = st.session_state["page"] or st.session_state["last_page"]


# ================================================================== ASSESS
PRESETS = {
    "Higher-risk man, 62": dict(age=62.0, sex=1, cp=4, trestbps=150.0, chol=268.0, fbs=0, restecg=2,
                                thalach=108.0, exang=1, oldpeak=3.0),
    "Lower-risk woman, 45": dict(age=45.0, sex=0, cp=2, trestbps=118.0, chol=190.0, fbs=0, restecg=0,
                                 thalach=172.0, exang=0, oldpeak=0.0),
    "Stress test not done yet": dict(age=58.0, sex=1, cp=4, trestbps=140.0, chol=250.0, fbs=0, restecg=0,
                                     thalach=150.0, exang=0, oldpeak=0.0, na=("thalach", "exang", "oldpeak")),
    "Cholesterol not measured": dict(age=58.0, sex=1, cp=3, trestbps=135.0, chol=240.0, fbs=0, restecg=0,
                                     thalach=140.0, exang=0, oldpeak=1.0, na=("chol",)),
    "Typing mistake (cholesterol 0)": dict(age=58.0, sex=1, cp=3, trestbps=135.0, chol=0.0, fbs=0,
                                           restecg=0, thalach=140.0, exang=0, oldpeak=1.0),
    "Young woman, 33": dict(age=33.0, sex=0, cp=2, trestbps=120.0, chol=200.0, fbs=0, restecg=0,
                            thalach=178.0, exang=0, oldpeak=0.0),
}


def load_values(values, pid=""):
    for f in hc.FEATURES:
        v = values.get(f)
        st.session_state[f"na_{f}"] = f in values.get("na", ()) or (blank(v) and f in NA_ALLOWED)
        st.session_state[f] = DEFAULTS[f] if blank(v) else (int(v) if f in hc.CHOICES else float(v))
    st.session_state["pid"] = pid
    st.session_state["added_pid"] = None


def load_preset(name):
    load_values(PRESETS[name])
    st.session_state["step"] = 3          # jump straight to the result for an example


def new_patient():
    load_values(DEFAULTS)
    go("Assess", 1)


def set_step(n):
    st.session_state["step"] = n


def field(f):
    # Greyed out while its "Not measured" / "Not done yet" box is ticked. The tick box is drawn below the
    # input, but its new value is already in session state when the page reruns, so this updates at once.
    off = f in NA_ALLOWED and bool(st.session_state.get(f"na_{f}"))
    label = hc.LABELS[f] + (" (not measured)" if off and f in hc.OPTIONAL else " (not done yet)" if off else "")
    if f in hc.CHOICES:
        v = st.selectbox(label, list(hc.CHOICES[f]), format_func=hc.CHOICES[f].get, key=f, disabled=off)
    else:
        integer = f != "oldpeak"
        v = st.number_input(label, min_value=-10.0, max_value=1000.0, disabled=off,
                            step=1.0 if integer else 0.1, format="%.0f" if integer else "%.1f", key=f)
    if f in NA_ALLOWED:
        st.checkbox("Not measured" if f in hc.OPTIONAL else "Not done yet", key=f"na_{f}")
    return v


def fields_row(names):
    for col, f in zip(st.columns(len(names)), names):
        with col:
            field(f)


def stepper(now):
    names = ["Patient", "Tests", "Result"]
    pills = []
    for i, n in enumerate(names, 1):
        cls = "now" if i == now else ("done" if i < now else "")
        mark = "✓" if i < now else str(i)
        pills.append(f'<div class="st {cls}"><div class="n">{mark}</div>{n}</div>')
    show('<div class="stepper">' + "".join(pills) + "</div>")


def summary_line(v):
    who = (f'{v["age"]:g}-year-old {"woman" if int(v["sex"]) == 0 else "man"}, '
           f'{hc.CHOICES["cp"][int(v["cp"])].lower()}')
    bits = [f"BP {v['trestbps']:g}"]
    bits.append("cholesterol not measured" if blank(v["chol"]) else f"cholesterol {v['chol']:g}")
    if not blank(v["thalach"]):
        bits.append(f"max HR {v['thalach']:g}")
    if not blank(v["oldpeak"]):
        bits.append(f"ST depression {v['oldpeak']:g}")
    if not blank(v["exang"]):
        bits.append("exercise angina" if int(v["exang"]) == 1 else "no exercise angina")
    pid = st.session_state["pid"].strip()
    return (f"<b>{pid}</b> · " if pid else "") + who + " · " + ", ".join(bits)


def result_kind(res):
    if res["errors"] or (res["missing"] and not res["awaiting_stress"]):
        return "stop"
    if res["awaiting_stress"]:
        return "wait"
    return "flag" if res["flagged"] else "ok"


def result_card(res, kind):
    cls, sym, label = RESULT[kind]
    if kind == "flag":
        head, body = ("Worth a closer look",
                      "<p>This patient resembles others who turned out to have heart disease on angiography. "
                      "Consider prioritising them for further work-up.</p>"
                      "<p>SecondLook is tuned to catch about 9 in 10 true cases, so some flags will be false "
                      "alarms. A flag is not a diagnosis.</p>")
    elif kind == "ok":
        head, body = ("Below the flag line, but not cleared",
                      "<p>SecondLook misses about 1 in 10 true cases and sees only ten values. "
                      "It knows nothing of the wider history or symptoms.</p>"
                      "<p>Carry on with your usual clinical judgement.</p>")
    elif kind == "wait":
        miss = ", ".join(short(m).lower() for m in res["missing"])
        head, body = ("No score until the stress test is in",
                      f"<p>Still needed: {miss}. SecondLook never guesses stress test results.</p>"
                      "<p>Add the patient to your list now and complete these when the report is back.</p>")
    else:
        items = "".join(f"<p>{e}</p>" for e in res["errors"]) or \
            f"<p>Missing: {', '.join(short(m) for m in res['missing'])}.</p>"
        head, body = ("Something needs fixing first", items)
    show(f'<div class="result {cls}"><div class="badge">{sym}</div><div><div class="k">{label}</div>'
         f'<h3>{head}</h3>{body}</div></div>')
    if res["scored"]:
        color = C["BERRY"] if kind == "flag" else C["SAGE"]
        show(f'<div class="meter"><div class="meter-fill" style="width:{res["score"] * 100:.0f}%;background:{color}">'
             f'</div><div class="meter-mark" style="left:{THR * 100:.0f}%"></div></div>'
             f'<div class="meter-note"><span>Score {res["score"]:.2f}</span>'
             f'<span>Flag line {THR:.2f}</span></div>'
             '<div class="fine">The score ranks patients from lower to higher concern. '
             'It is not the probability of disease.</div><div class="gap"></div>')


def drivers_chart(values):
    contrib = hc.explain(values, art)
    if not contrib:
        return
    df = pd.DataFrame({"factor": [f"{short(f)}: {fmt_val(f, values.get(f))}" for f in contrib],
                       "effect": list(contrib.values())})
    df["direction"] = np.where(df["effect"] > 0, "Raises concern", "Lowers concern")
    order = df.reindex(df["effect"].abs().sort_values(ascending=False).index)["factor"].tolist()
    chart = alt.Chart(df).mark_bar(cornerRadius=6).encode(
        x=alt.X("effect:Q", title="Push on the score, compared with an average patient in the training data"),
        y=alt.Y("factor:N", sort=order, title=None, axis=alt.Axis(labelLimit=340, labelOverlap=False)),
        color=alt.Color("direction:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Raises concern", "Lowers concern"], range=[C["BERRY"], C["SAGE"]])),
        tooltip=["factor", alt.Tooltip("effect:Q", format=".2f", title="effect")]).properties(height=alt.Step(28))
    st.altair_chart(polish(chart))
    show('<div class="fine">This shows how the model weighs each value, not the cause of anyone\'s condition. '
         'A value that was not measured is filled with a typical value.</div>')


def add_to_list():
    rec = record(st.session_state["pid"].strip(), current_values())
    added, updated = upsert([rec])
    st.session_state["pid"] = rec["patient_id"]
    st.session_state["added_pid"] = (rec["patient_id"], bool(updated))


def page_assess():
    step = st.session_state["step"]
    stepper(step)

    if step == 1:
        with st.container(border=True):
            show('<div class="ask">Who are we looking at?</div>'
                 '<div class="ask-sub">Start with the basics from the chart.</div>')
            st.text_input("Patient reference (optional)", key="pid", max_chars=20,
                          placeholder="e.g. MRN or initials, not a full name")
            fields_row(["age", "sex", "cp"])
            a, _, b = st.columns([1.2, 1, 1])
            with a.popover("✨ Try an example", width="stretch"):
                st.caption("Each example fills in the form and shows the result.")
                for name in PRESETS:
                    st.button(name, key=f"preset_{name}", on_click=load_preset, args=(name,), width="stretch")
            b.button("Next: tests  →", type="primary", on_click=set_step, args=(2,), width="stretch")

    elif step == 2:
        with st.container(border=True):
            show('<div class="ask">What did the tests show?</div>'
                 '<div class="ask-sub">From the resting measures, the ECG and the exercise stress test report.</div>'
                 '<div class="sub">Resting measures</div>'
                 '<div class="sub-note">Cholesterol and fasting blood sugar can be left as not measured.</div>')
            fields_row(["trestbps", "chol", "fbs"])
            show('<div class="sub">ECG and stress test report</div>'
                 '<div class="sub-note">Tick "not done yet" if the stress test is still to come.</div>')
            fields_row(["restecg", "thalach"])
            fields_row(["exang", "oldpeak"])
            res = hc.assess(current_values(), art)
            for e in res["errors"]:
                show(f'<div class="note err">✕ {e}</div>')
            a, _, b = st.columns([1, 1, 1.2])
            a.button("←  Back", on_click=set_step, args=(1,), width="stretch")
            b.button("See the result  →", type="primary", on_click=set_step, args=(3,), width="stretch",
                     disabled=bool(res["errors"]))

    else:
        values = current_values()
        res = hc.assess(values, art)
        kind = result_kind(res)
        show(f'<div class="summary">{summary_line(values)}</div>')
        result_card(res, kind)

        notes = [w for w in res["warnings"]]
        n_sim = None
        if not res["errors"]:
            n_sim = hc.similar_count(values["age"], values["sex"], stats)
            if n_sim < hc.MIN_SIMILAR:
                notes.append(f"Only {n_sim} patients like this ({'women' if int(values['sex']) == 0 else 'men'} "
                             f"within 5 years of age {values['age']:g}) were in the training data, "
                             "so treat the score with extra caution.")
        for w in dict.fromkeys(notes):
            show(f'<div class="note">⚠ {w}</div>')

        added = st.session_state["added_pid"]
        in_list = st.session_state["pid"].strip() in {r["patient_id"] for r in st.session_state["queue"]}
        a, b, c = st.columns(3)
        a.button("Update in my list" if in_list else "＋ Add to my list", type="primary", on_click=add_to_list,
                 width="stretch", disabled=kind == "stop")
        b.button("✎ Edit values", on_click=set_step, args=(2,), width="stretch")
        c.button("Start a new patient", on_click=new_patient, width="stretch")
        if added:
            pid, upd = added
            show(f'<div class="note ok">✓ {pid} {"updated in" if upd else "added to"} your list.</div>')
            st.button("📋 Open my list", on_click=go, args=("My list",))

        if res["scored"]:
            with st.expander("Why this score?"):
                drivers_chart(values)
        with st.expander("Data check"):
            if not res["warnings"] and not res["errors"]:
                show('<div class="note ok">✓ All values are within the ranges seen in training.</div>')
            if n_sim is not None:
                st.write(f"Similar patients in the training data: **{n_sim}** "
                         f"({'women' if int(values['sex']) == 0 else 'men'} within 5 years of age {values['age']:g}).")
            st.write("Cholesterol and fasting blood sugar may be left as not measured. Stress test values are "
                     "never estimated.")


# ================================================================== MY LIST
def add_uploaded(recs):
    added, updated = upsert(recs)
    st.session_state["flash"] = f"Added {added} patients" + (f", updated {updated}" if updated else "") + "."


def open_patient():
    pid = st.session_state.get("open_pid")
    rec = next((r for r in st.session_state["queue"] if r["patient_id"] == pid), None)
    if rec:
        load_values(rec, pid)
        res = hc.validate(current_values(), stats)
        go("Assess", 2 if res["awaiting_stress"] or res["errors"] else 3)


def remove_selected():
    drop = set(st.session_state.get("remove_pids", []))
    st.session_state["queue"] = [r for r in st.session_state["queue"] if r["patient_id"] not in drop]
    st.session_state["remove_pids"] = []


def clear_list():
    st.session_state["queue"] = []


def upload_box():
    with st.expander("📄 Upload a CSV file", expanded=not st.session_state["queue"]):
        a, b = st.columns(2)
        template = pd.DataFrame(columns=["patient_id"] + hc.FEATURES)
        a.download_button("Download the template", template.to_csv(index=False), "secondlook_template.csv",
                          "text/csv", width="stretch")
        demo = art["sample"].drop(columns=["actual_disease"], errors="ignore")
        b.button("Load the demo list", on_click=lambda: add_uploaded(normalize_csv(demo)[0]), width="stretch",
                 help="36 real patients from the held-out test set, plus 5 example rows that show the other states.")
        up = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
        st.caption("Columns: patient_id (optional), age, sex (1/M, 0/F), cp (1-4), trestbps, chol, fbs (0/1), "
                   "restecg (0-2), thalach, exang (0/1), oldpeak. Leave a cell empty if not available. "
                   "Re-uploading a patient_id replaces that patient, so you can upload again once stress tests are in.")
        if up is not None:
            try:
                recs, err = normalize_csv(pd.read_csv(up))
            except Exception as e:
                recs, err = None, f"That file could not be read: {e}"
            if err:
                show(f'<div class="note err">✕ {err}</div>')
            else:
                st.button(f"Add {len(recs)} patients to my list", type="primary", on_click=add_uploaded, args=(recs,))


def page_list():
    show('<div class="h1">My list</div>'
         '<div class="lead">Everyone you have added, with the highest concern first.</div>')
    a, b, _ = st.columns([1, 1, 2])
    a.button("＋ Add a patient", type="primary", on_click=new_patient, width="stretch")
    if st.session_state["flash"]:
        show(f'<div class="note ok">✓ {st.session_state["flash"]}</div>')
        st.session_state["flash"] = None

    if not st.session_state["queue"]:
        show(f'<div class="empty">{logo(56)}<h4>Your list is empty</h4>'
             '<p>Add a patient, or upload a file below. You can also load the demo list to look around.</p></div>')
        upload_box()
        show('<div class="privacy">🔒 The list stays in this browser tab only. Refreshing or closing the tab clears '
             'it, and nothing is saved on a server.</div>')
        return

    out = list_view()
    counts = out["kind"].value_counts()
    b.download_button("⬇ Download", out.drop(columns=["rank", "kind", "result"]).to_csv(index=False),
                      f"secondlook_list_{datetime.now():%Y%m%d}.csv", "text/csv", width="stretch")
    labels = {"flag": "▲ Flagged for review", "ok": "○ Not flagged", "wait": "◷ Awaiting stress test",
              "stop": "✕ Needs correction"}
    present = [k for k in labels if counts.get(k, 0)]
    shown = st.pills("Show", present, selection_mode="multi", default=present,
                     format_func=lambda k: f"{labels[k]}  ·  {int(counts.get(k, 0))}", label_visibility="collapsed",
                     key=f"filter_{'_'.join(f'{k}{int(counts.get(k, 0))}' for k in present)}")
    view = out[out["kind"].isin(shown or [])].copy()
    view["notes"] = (view["issues"].fillna("") + " " + view["caution"].fillna("")).str.strip()
    show_vals = st.toggle("Show entered values")
    cols = ["rank", "patient_id", "result", "score", "notes"]
    if show_vals:
        for f, opts in hc.CHOICES.items():
            view[f] = view[f].map(lambda v, o=opts: o.get(int(v), v) if pd.notna(v) else "")
        cols += hc.FEATURES + ["added"]
    st.dataframe(view[cols], hide_index=True, width="stretch", column_config={
        "rank": st.column_config.TextColumn("#", width="small"),
        "patient_id": st.column_config.TextColumn("Patient"),
        "result": st.column_config.TextColumn("Result"),
        "score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f"),
        "notes": st.column_config.TextColumn("Notes", width="large"),
        "added": st.column_config.TextColumn("Added"),
        **{f: (st.column_config.TextColumn(short(f)) if f in hc.CHOICES else st.column_config.NumberColumn(short(f)))
           for f in hc.FEATURES}})
    show(f'<div class="fine">Flag line {THR:.2f}. Scores rank patients and are not probabilities of disease.</div>')

    with st.expander("✎ Open, edit or remove patients"):
        a, b = st.columns(2, gap="large")
        with a:
            st.selectbox("Open a patient (for example, to add stress test results)", out["patient_id"].tolist(),
                         key="open_pid")
            st.button("Open", on_click=open_patient)
        with b:
            st.multiselect("Remove patients", out["patient_id"].tolist(), key="remove_pids")
            c1, c2 = st.columns(2)
            c1.button("Remove selected", on_click=remove_selected, width="stretch")
            c2.button("Clear the whole list", on_click=clear_list, width="stretch")
    upload_box()
    show('<div class="privacy">🔒 The list stays in this browser tab only. Refreshing or closing the tab clears it, '
         'and nothing is saved on a server. Download it to keep it, and avoid full names.</div>')


# ================================================================== ABOUT
def dots(n_a, color_a, color_b):
    return '<div class="dots">' + "".join(f'<div class="dot" style="background:{color_a}"></div>' for _ in range(n_a)) + \
           "".join(f'<div class="dot" style="background:{color_b}"></div>' for _ in range(100 - n_a)) + "</div>"


def page_about():
    show('<div class="h1">About SecondLook</div>'
         '<div class="lead">Who it is for, how well it works, and where it should not be trusted.</div>')
    rep = deployed.get("repeated")
    if rep:   # average over many random train/test splits (stabler than one split)
        recall, spec = rep["recall"]["mean"], rep["specificity"]["mean"]
    else:
        recall, spec = test_m["recall"], test_m["specificity"]
    data = metrics.get("data", {})
    t1, t2, t3 = st.tabs(["In short", "How well it works", "Data and limits"])

    with t1:
        show('<div class="flow">'
             + card("You enter the results", "<p>Ten values from the chart, the ECG and the exercise stress test "
                    "report.</p>", "📝")
             + '<div class="arrow">→</div>'
             + card("SecondLook takes a second look", "<p>It compares the patient with 851 others who went on to "
                    "angiography, and flags those who resemble patients with disease.</p>", "🔎")
             + '<div class="arrow">→</div>'
             + card("You decide", "<p>A flag means <i>worth a closer look</i>. Not flagged is not a clearance. "
                    "The clinical decision is always yours.</p>", "🩺")
             + "</div>")
        show('<div class="h2">Who it is for</div>')
        grid(3, [
            card("Made for", "<p>Cardiologists, cardiology NPs and PAs, and referring physicians reviewing patients "
                 "<b>after an exercise stress test</b>, deciding who to prioritise for imaging or angiography.</p>",
                 "👩‍⚕️"),
            card("Not made for", "<p>Screening the general population, patients without a stress test, or use by "
                 "patients on their own. It only learned from patients already referred for cardiac evaluation.</p>",
                 "🚫"),
            card("What it predicts", "<p>Whether a patient resembles those with <b>angiographic heart disease</b> "
                 "(a major vessel narrowed by more than 50%). It is tuned to catch about 9 in 10 true cases.</p>",
                 "🎯")])

    with t2:
        caught, cleared = int(round(recall * 100)), int(round(spec * 100))
        grid(2, [
            f'<div class="card"><div class="big">{caught} of 100</div>'
            f'<p>patients who <b>have</b> heart disease are flagged.</p>'
            f'{dots(caught, C["BERRY"], "#E3D8CA")}'
            f'<div class="legend"><span><i style="background:{C["BERRY"]}"></i>Flagged</span>'
            f'<span><i style="background:#E3D8CA"></i>Missed ({100 - caught})</span></div></div>',
            f'<div class="card"><div class="big">{100 - cleared} of 100</div>'
            f'<p>patients who <b>do not</b> have it are flagged anyway: the price of catching most cases.</p>'
            f'{dots(cleared, "#E3D8CA", C["BERRY"])}'
            f'<div class="legend"><span><i style="background:#E3D8CA"></i>Not flagged</span>'
            f'<span><i style="background:{C["BERRY"]}"></i>False alarm ({100 - cleared})</span></div></div>'])
        if rep:
            st.caption(f"Averaged over {rep['n_splits']} random splits. Each time, 80% of the {stats['n_total']} "
                       "patients trained the model and set the flag line, and the other 20% (never seen in "
                       f"training) were scored. Cases caught ranged {rep['recall']['p05']:.0%}–{rep['recall']['p95']:.0%} "
                       f"and false alarms {1 - rep['specificity']['p95']:.0%}–{1 - rep['specificity']['p05']:.0%} "
                       "across 9 in 10 of those splits.")
        else:
            st.caption(f"From {metrics['n_test']} real patients held back from training.")

        show('<div class="h2">What a flag means at your clinic</div>')
        train_prev = round(sum(c["pct_disease"] * c["n"] for c in stats["cohorts"].values()) / stats["n_total"] / 100, 2)
        rows = []
        for p in (0.2, 0.4, train_prev):
            r = hc.per_n(recall, spec, p, 100)
            rows.append({"If this share of your patients has disease": f"{p:.0%}",
                         "Flagged, per 100": f"{r['flagged']:.0f}",
                         "Flagged who have disease": f"{r['ppv']:.0%}",
                         "Missed, per 100": f"{r['fn']:.1f}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"The training data is about {train_prev:.0%} disease (last row). Where disease is less common, "
                   "more of the flags are false alarms, even though the share of cases caught stays the same.")

        with st.expander("At a new hospital"):
            rows = [{"Tested on": "VA" if c == "va" else c.capitalize(), "Patients": v["n"],
                     "% with disease": v["pct_disease"], "Cases caught": v["recall"],
                     "Healthy not flagged": v["specificity"], "ROC-AUC": v["roc_auc"]}
                    for c, v in deployed.get("by_cohort", {}).items()]
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("Trained on three hospitals and tested on the fourth. Cases caught holds up everywhere, but "
                       "at VA nearly everyone is flagged. Expect a worse trade-off at a new site until SecondLook is "
                       "checked on its own patients.")
        with st.expander("Models compared"):
            def rng(r, k):
                return f"{r[k]['mean']:.2f} ({r[k]['p05']:.2f}–{r[k]['p95']:.2f})"
            rows = []
            for k, r in metrics["results"].items():
                row = {"Model": {"xgboost": "XGBoost"}.get(r["model"], r["model"].replace("_", " ").capitalize())}
                if r.get("repeated"):
                    rep_r = r["repeated"]
                    row.update({"ROC-AUC": rng(rep_r, "roc_auc"), "Cases caught": rng(rep_r, "recall"),
                                "Healthy not flagged": rng(rep_r, "specificity")})
                else:
                    row.update({"ROC-AUC": r["test"]["roc_auc"], "Cases caught": r["test"]["recall"],
                                "Healthy not flagged": r["test"]["specificity"]})
                row["In use"] = "Yes" if k == metrics["deployed"] else ""
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("Average over random train/test splits, with the range covering 9 in 10 splits. The three "
                       "models overlap almost completely. Logistic regression is used because it did best in "
                       "cross-validation and its reasons are easy to show. Real patients only, no synthetic rows.")

    with t3:
        show('<div class="h2" style="margin-top:6px">How values are handled</div>')
        grid(3, [
            card("Required", "<p>Age, sex, chest pain type, resting blood pressure, resting ECG, maximum heart rate, "
                 "exercise angina and ST depression.</p>", "✅"),
            card("Never guessed", "<p>Stress test results are never filled in. Without them a patient is "
                 "<b>awaiting stress test</b> and is not scored.</p>", "◷"),
            card("May be left out", "<p>Cholesterol and fasting blood sugar, which are often not measured. A typical "
                 "value is used, and the result says so.</p>", "➖")])
        show('<div class="h2">Who is in the training data</div>')
        cohort = pd.DataFrame(stats["cohorts"]).T
        cohort.index = [("VA" if i == "va" else i.capitalize()) for i in cohort.index]
        cohort["Excluded"] = [data.get("by_cohort", {}).get(k, {}).get("n_excluded", 0) for k in stats["cohorts"]]
        cohort = cohort.rename(columns={"n": "Patients", "age_mean": "Mean age", "pct_female": "% female",
                                        "pct_disease": "% disease", "pct_chol_missing": "% no cholesterol"})
        st.dataframe(cohort[["Patients", "Excluded", "Mean age", "% female", "% disease", "% no cholesterol"]],
                     width="stretch")
        st.caption(f"{data.get('n_modeled', stats['n_total'])} of {data.get('n_raw', stats['n_total'])} patients "
                   "from the UCI Heart Disease data (Cleveland, Hungary, Switzerland, VA Long Beach). Excluded "
                   "patients were missing a required value, such as a stress test result.")
        ages = pd.concat([pd.DataFrame({"age": v, "Sex": "Women" if k == "0" else "Men"})
                          for k, v in stats["ages_by_sex"].items()])
        st.altair_chart(polish(alt.Chart(ages).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("age:Q", bin=alt.Bin(step=5), title="Age"), y=alt.Y("count():Q", title="Patients"),
            color=alt.Color("Sex:N", scale=alt.Scale(domain=["Women", "Men"], range=[C["ACCENT"], "#C9B8A6"]),
                            title=None, legend=alt.Legend(orient="top")))
            .properties(height=220, title="Age and sex: about 1 in 5 are women, few are under 40")))
        show('<div class="h2">Known limits</div>')
        grid(2, [
            card("The data", "<ul><li>Four hospitals, recorded in the 1980s</li><li>Few women and few patients under "
                 "40; SecondLook warns when a patient falls where the data is thin</li><li>No cholesterol values from "
                 "Switzerland</li></ul>"),
            card("The model", "<ul><li>Scores rank patients and are not probabilities</li><li>Ten values only; "
                 "slope, ca and thal were left out (often missing, little gain when tested)</li><li>A pilot, not a "
                 "cleared medical device, and not validated on current patients</li></ul>")])


# ------------------------------------------------------------------ router + footer
{"Assess": page_assess, "My list": page_list, "About": page_about}[page]()
show('<div class="pilot">SecondLook is a pilot decision-support tool, not a medical device. '
     'A clinician makes every final decision.</div>')
