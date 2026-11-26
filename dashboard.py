"""IronHalo operator dashboard (the user interface).

    streamlit run dashboard.py        (demo.py starts it for you)

Shows the live annotated video, the risk level, the machine state, alerts, the agent's
decision log with every tool call, distance charts and incident reports. A supervisor
approves or denies the agent's requests here; the buttons publish over MQTT.
"""
import datetime as dt
import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from ironhalo.bus import Topics, connect
from ironhalo.store import Store

st.set_page_config(page_title="IronHalo", layout="wide", initial_sidebar_state="collapsed")
cfg = yaml.safe_load(Path("configs/settings.yaml").read_text())
topics, LIVE = Topics(cfg["mqtt"]["prefix"]), Path(cfg["live_dir"])
HEX = {"SAFE": "#2E7D32", "CAUTION": "#A16207", "DANGER": "#C2410C", "CRITICAL": "#B42318"}
MD = {"SAFE": "green", "CAUTION": "orange", "DANGER": "orange", "CRITICAL": "red"}
RULES = {"SAFE": "no action", "CAUTION": "monitor", "DANGER": "warn", "CRITICAL": "STOP"}
MACHINE = {"STOP": "STOPPED", "SLOW": "SLOWED", "RESUME": "RUNNING", "RESET": "RUNNING"}

st.markdown("""<style>
.block-container {padding-top: 1.5rem; max-width: 1500px;}
.banner {padding: 14px 20px; border-radius: 10px; color: #fff; font-size: 1.3rem; font-weight: 700;
         display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap;}
.banner small {font-weight: 500; font-size: .92rem;}
.pill {display: inline-block; padding: 1px 9px; border-radius: 99px; font-size: .78rem; font-weight: 600;
       background: #2a3140; color: #d5dbe6; margin-left: 6px;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def store() -> Store:
    return Store(cfg["db_path"])


db = store()


def clock(ts) -> str:
    return dt.datetime.fromtimestamp(ts).strftime("%H:%M:%S") if ts else ""


def live_state() -> dict | None:
    try:
        return json.loads((LIVE / "state.json").read_text())
    except (OSError, ValueError):
        return None


def answer(approval_id: int, decision: str):
    bus = connect(cfg, f"dashboard-{time.time_ns() % 100000}")
    bus.publish(topics.approval_response, {"approval_id": approval_id, "decision": decision})
    time.sleep(0.3)
    bus.close()


st.title("IronHalo")
st.caption("Agentic AIoT machinery collision prevention · Team IronHalo, Sejong University")

with st.sidebar:
    every = st.slider("Refresh every (s)", 0.5, 5.0, 1.0, 0.5)
    runs = db.query("SELECT run_id, max(scenario) sc, min(wall_ts) ts FROM events GROUP BY run_id ORDER BY ts DESC")
    names = {r["run_id"]: f"{r['sc']} · {r['run_id']}" for r in runs}
    pick = st.selectbox("Run", ["live"] + list(names), format_func=lambda k: "Live run" if k == "live" else names[k])
    if st.button("Clear database"):
        db.clear()
        st.rerun()


@st.fragment(run_every=every)
def view():
    state = live_state()
    run_id = (state or {}).get("run_id") if pick == "live" else pick
    if not run_id:
        st.info("Waiting for data. Run `python demo.py`, or start `python broker.py`, `python services.py` "
                "and `python run.py --scenario approach --mqtt --realtime --live`.")
        return
    is_live = bool(state) and state["run_id"] == run_id
    if is_live:
        level = state["level"]
    else:
        last = db.query("SELECT level FROM events WHERE run_id=? ORDER BY t DESC LIMIT 1", (run_id,))
        level = last[0]["level"] if last else "SAFE"
    cmd = db.query("SELECT cmd FROM commands WHERE run_id=? ORDER BY id DESC LIMIT 1", (run_id,))
    machine = MACHINE[cmd[0]["cmd"]] if cmd else "RUNNING"
    decisions = db.query("SELECT * FROM decisions WHERE run_id=? ORDER BY id DESC", (run_id,))

    st.markdown(f'<div class="banner" style="background:{HEX[level]}"><span>{level}</span>'
                f'<small>fast rules: {RULES[level]} &nbsp;·&nbsp; machine: {machine}'
                f'{"" if is_live else " &nbsp;·&nbsp; finished run"}</small></div>', unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([3, 2], gap="large")
    with left:
        if is_live and (LIVE / "frame.jpg").exists():
            try:
                st.image((LIVE / "frame.jpg").read_bytes(), width="stretch")
            except OSError:
                pass
        else:
            st.caption("The live video shows while a run is playing.")
        pairs = state["pairs"] if is_live else []
        near = min(pairs, key=lambda p: p["distance_m"]) if pairs else None
        c = st.columns(4)

        def m(v):                       # short enough to fit the column
            return f"{v:.0f} m" if v >= 10 else f"{v:.1f} m"
        c[0].metric("Nearest worker", m(near["distance_m"]) if near else "-")
        c[1].metric("Time to collision", f"{near['ttc_s']:.1f} s" if near and near["ttc_s"] else "-")
        c[2].metric("Predicted closest", m(near["predicted_min_m"]) if near else "-")
        brains = [d["source"] for d in decisions if d["source"] != "triage"]
        c[3].metric("Agent brain", brains[0] if brains else "-")
        if is_live:
            st.caption("Distance method: " + ("calibrated ground plane" if state.get("calibrated")
                                              else "person-height ruler (estimate, errs on the safe side)"))

    with right:
        st.subheader("Supervisor approval")
        pending = db.query("SELECT * FROM approvals WHERE status='pending' ORDER BY id DESC")
        if not pending:
            st.caption("Nothing waiting for approval.")
        for a in pending:
            with st.container(border=True):
                st.markdown(f"**The agent asks to resume the machine.**  \n{a['reason']}")
                b1, b2 = st.columns(2)
                if b1.button("Approve", key=f"a{a['id']}", type="primary"):
                    answer(a["id"], "approve")
                    st.rerun()
                if b2.button("Deny", key=f"d{a['id']}"):
                    answer(a["id"], "deny")
                    st.rerun()
        done = db.query("SELECT status, resolved_ts FROM approvals WHERE run_id=? AND status!='pending' "
                        "ORDER BY id DESC LIMIT 2", (run_id,))
        for a in done:
            st.caption(f"Earlier request: {a['status']} at {clock(a['resolved_ts'])}")

        st.subheader("Alerts")
        alerts = db.query("SELECT * FROM alerts WHERE run_id=? ORDER BY id DESC LIMIT 8", (run_id,))
        if not alerts:
            st.caption("No alerts in this run.")
        for a in alerts:
            col = {"info": "blue", "warning": "orange", "critical": "red"}[a["severity"]]
            st.markdown(f":{col}[**{a['severity'].upper()}**] to **{a['target']}**: {a['message']}"
                        f"<span class='pill'>{clock(a['wall_ts'])}</span>", unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["Agent decision log", "Distance over time", "Events and commands", "Incident reports"])
    with t1:
        if not decisions:
            st.caption("No decisions yet. When the agent decides to do nothing, that is logged too, with its reason.")
        for d in decisions[:12]:
            calls = json.loads(d["tools"] or "[]")
            with st.expander(f"{d['level']} → {d['action']}: {d['reasoning'][:100]}", expanded=d is decisions[0]):
                st.markdown(f":{MD[d['level']]}[**{d['level']}**] → **{d['action']}**"
                            f"<span class='pill'>{d['source']}</span><span class='pill'>{d['latency_ms']:.0f} ms</span>"
                            f"<span class='pill'>{clock(d['wall_ts'])}</span>", unsafe_allow_html=True)
                st.write(d["reasoning"])
                if calls:
                    st.dataframe(pd.DataFrame([{"tool": c["tool"], "arguments": json.dumps(c["args"]),
                                                "result": json.dumps(c["result"])[:180]} for c in calls]),
                                 hide_index=True, width="stretch")
    with t2:
        tel = db.query("SELECT t, person_id, min(distance_m) d FROM telemetry WHERE run_id=? "
                       "GROUP BY t, person_id ORDER BY t", (run_id,))
        if tel:
            df = pd.DataFrame(tel).pivot_table(index="t", columns="person_id", values="d")
            df.columns = [f"worker {c} (m)" for c in df.columns]
            df["danger zone"], df["caution zone"] = cfg["risk"]["danger_m"], cfg["risk"]["caution_m"]
            st.line_chart(df, x_label="video time (s)", y_label="distance to machine (m)")
        else:
            st.caption("No distance data yet.")
    with t3:
        ev = db.query("SELECT t, previous, level, action AS rules, person_id AS worker, distance_m, ttc_s "
                      "FROM events WHERE run_id=? ORDER BY t DESC", (run_id,))
        st.dataframe(pd.DataFrame(ev), hide_index=True, width="stretch") if ev else st.caption("No events.")
        cmds = db.query("SELECT cmd, source, reason, latency_ms FROM commands WHERE run_id=? ORDER BY id DESC", (run_id,))
        if cmds:
            st.markdown("**Machine commands.** Latency = time from publish to the machine receiving it over MQTT.")
            st.dataframe(pd.DataFrame(cmds), hide_index=True, width="stretch")
    with t4:
        inc = db.query("SELECT * FROM incidents WHERE run_id=? ORDER BY id DESC", (run_id,))
        if not inc:
            st.caption("No incident reports in this run.")
        for i in inc:
            st.markdown(f":red[**{i['severity'].upper()}**]<span class='pill'>{clock(i['wall_ts'])}</span>",
                        unsafe_allow_html=True)
            st.write(i["summary"])


view()
