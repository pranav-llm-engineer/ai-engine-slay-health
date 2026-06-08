"""
SlayHealth Pathology Agent — Test Frontend
Usage: streamlit run frontend/streamlit_app.py
"""
import json
import httpx
import streamlit as st
import plotly.graph_objects as go
from pathlib import Path

API_BASE = "http://localhost:8000/api/v1"

# ─── Load test fixtures ────────────────────────────────────────────────────────
FIXTURES_DIR = Path(__file__).parent.parent / "tests" / "fixtures"

def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / f"{name}.json").read_text())


# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SlayHealth — Pathology Agent Tester",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 SlayHealth Pathology Agent — Test Harness")
st.caption("Phase 1 Testing Interface | Antigravity IDE Dev Build")

# ─── Sidebar: Load Test Case ──────────────────────────────────────────────────
with st.sidebar:
    st.header("Test Case Selection")
    
    mode = st.radio("Analysis Mode", ["Single Patient", "Couple Analysis"])
    
    if mode == "Single Patient":
        input_source = st.radio("Input Source", ["Standard Fixture", "Upload PDF", "Custom JSON"])

        if input_source == "Standard Fixture":
            test_case = st.selectbox("Choose fixture", ["anjali_hypothyroid", "amit_asthenozoospermia"])
            try:
                payload = load_fixture(test_case)
                st.json(payload, expanded=False)
            except Exception as e:
                st.error(f"Fixture not found: {e}")
                payload = None
                
        elif input_source == "Custom JSON":
            raw_json = st.text_area("Paste PathologyInput JSON", height=400)
            payload = json.loads(raw_json) if raw_json else None
            
        elif input_source == "Upload PDF":
            st.info("Upload a lab report PDF to automatically extract pathology data.")
            uploaded_file = st.file_uploader("Upload Lab Report PDF", type=["pdf"])
            if uploaded_file is not None:
                with st.spinner("Extracting parameters from PDF... this takes ~80 seconds."):
                    try:
                        extract_res = httpx.post(
                            f"{API_BASE}/ingestion/extract",
                            files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                            timeout=180.0
                        )
                        extract_res.raise_for_status()
                        payload = extract_res.json()
                        st.success("PDF extraction successful!")
                        with st.expander("View Extracted JSON"):
                            st.json(payload)
                    except Exception as e:
                        st.error(f"PDF Extraction failed: {e}")
                        payload = None
            else:
                payload = None

    else:
        st.subheader("Couple Mode")
        couple_input_source = st.radio("Input Source", ["Standard Fixture", "Upload PDFs"], key="couple_input")
        
        if couple_input_source == "Standard Fixture":
            st.write("Partner 1 (Female)")
            p1_case = st.selectbox("Partner 1 fixture", ["anjali_hypothyroid"])
            try:
                p1_payload = load_fixture(p1_case)
            except:
                p1_payload = None

            st.write("Partner 2 (Male)")
            p2_case = st.selectbox("Partner 2 fixture", ["amit_asthenozoospermia"])
            try:
                p2_payload = load_fixture(p2_case)
            except:
                p2_payload = None
                
            payload = {"partner_1": p1_payload, "partner_2": p2_payload} if p1_payload and p2_payload else None

        elif couple_input_source == "Upload PDFs":
            st.info("Upload lab report PDFs for both partners.")
            
            st.write("Partner 1 (Female)")
            p1_file = st.file_uploader("Upload Partner 1 PDF", type=["pdf"], key="p1_pdf")
            p1_payload = None
            if p1_file:
                with st.spinner("Extracting Partner 1 PDF..."):
                    try:
                        res1 = httpx.post(f"{API_BASE}/ingestion/extract", files={"file": (p1_file.name, p1_file.getvalue(), "application/pdf")}, timeout=180.0)
                        res1.raise_for_status()
                        p1_payload = res1.json()
                        st.success("Partner 1 extracted!")
                    except Exception as e:
                        st.error(f"P1 Extraction failed: {e}")

            st.write("Partner 2 (Male)")
            p2_file = st.file_uploader("Upload Partner 2 PDF", type=["pdf"], key="p2_pdf")
            p2_payload = None
            if p2_file:
                with st.spinner("Extracting Partner 2 PDF..."):
                    try:
                        res2 = httpx.post(f"{API_BASE}/ingestion/extract", files={"file": (p2_file.name, p2_file.getvalue(), "application/pdf")}, timeout=180.0)
                        res2.raise_for_status()
                        p2_payload = res2.json()
                        st.success("Partner 2 extracted!")
                    except Exception as e:
                        st.error(f"P2 Extraction failed: {e}")
                        
            payload = {"partner_1": p1_payload, "partner_2": p2_payload} if p1_payload and p2_payload else None

    run_btn = st.button("▶ Run Analysis", type="primary", use_container_width=True)

# ─── Main Panel ───────────────────────────────────────────────────────────────
if run_btn and payload:
    with st.spinner("Running agents... this may take up to 3 minutes for couple mode."):
        try:
            if mode == "Single Patient":
                response = httpx.post(
                    f"{API_BASE}/pathology/analyze",
                    json={"patient_input": payload},
                    timeout=180.0,
                )
                response.raise_for_status()
                result = response.json()
            else:
                response = httpx.post(
                    f"{API_BASE}/pathology/couple_analyze",
                    json=payload,
                    timeout=300.0, # couple analysis runs 10 sub-agents!
                )
                response.raise_for_status()
                couple_result = response.json()
                result = None # skip the single patient rendering
        except Exception as e:
            st.error(f"API Error: {e}")
            st.stop()
            
    if mode == "Couple Analysis" and "couple_result" in locals():
        st.subheader("🧬 Combined Fertility Potential Index (CFPI)")
        st.metric("CFPI Score", f"{couple_result['couple_synthesis'].get('cfpi_score', 0):.1f}/100")
        
        st.info(couple_result['couple_synthesis'].get('couple_narrative', ''))
        
        p1_sub_outputs = couple_result.get("partner_1_report", {}).get("sub_agent_outputs", [])
        p2_sub_outputs = couple_result.get("partner_2_report", {}).get("sub_agent_outputs", [])

        if p1_sub_outputs and p2_sub_outputs:
            st.subheader("🕸️ Couple Domain Radar")
            agent_labels = [o["agent_id"].replace("PATH_", "") for o in p1_sub_outputs]
            
            p1_scores = [o["domain_score"] for o in p1_sub_outputs]
            p2_scores = [o["domain_score"] for o in p2_sub_outputs]
            
            # Close the polygons
            agent_labels.append(agent_labels[0])
            p1_scores.append(p1_scores[0])
            p2_scores.append(p2_scores[0])

            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=p1_scores, theta=agent_labels, fill="toself", name="Partner 1 (Female)",
                line=dict(color="#FF007F"), fillcolor="rgba(255, 0, 127, 0.15)",
            ))
            fig.add_trace(go.Scatterpolar(
                r=p2_scores, theta=agent_labels, fill="toself", name="Partner 2 (Male)",
                line=dict(color="#00D4FF"), fillcolor="rgba(0, 212, 255, 0.15)",
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(range=[0, 100])),
                paper_bgcolor="rgba(0,0,0,0)",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("🚨 Collision Flags")
        for flag in couple_result['couple_synthesis'].get('collision_flags', []):
            st.warning(f"**{flag['risk_type']} ({flag['urgency']})**: {flag['message']}")
            
        st.subheader("🎯 Joint Interventions")
        for inv in couple_result['couple_synthesis'].get('joint_interventions', []):
            st.write(f"- {inv}")
            
        st.subheader("💡 Sub-Agent Key Insights")
        view_mode = st.radio("Insights View", ["Combined View", "Separate View"], horizontal=True)

        if view_mode == "Combined View":
            if p1_sub_outputs and p2_sub_outputs:
                for p1_out, p2_out in zip(p1_sub_outputs, p2_sub_outputs):
                    agent_name = p1_out['agent_id'].replace('PATH_', '')
                    with st.expander(f"Insights from {agent_name}"):
                        st.markdown("**👩 Partner 1 (Female)**")
                        for insight in p1_out.get("key_insights", []):
                            icon = "✅" if insight.get("insight_type") == "POSITIVE" else "⚠️" if insight.get("insight_type") == "NEGATIVE" else "ℹ️"
                            st.markdown(f"{icon} **{insight.get('insight_type', 'NEUTRAL')}**: {insight.get('description', '')}")
                        
                        st.markdown("---")
                        st.markdown("**👨 Partner 2 (Male)**")
                        for insight in p2_out.get("key_insights", []):
                            icon = "✅" if insight.get("insight_type") == "POSITIVE" else "⚠️" if insight.get("insight_type") == "NEGATIVE" else "ℹ️"
                            st.markdown(f"{icon} **{insight.get('insight_type', 'NEUTRAL')}**: {insight.get('description', '')}")
        else:
            if p1_sub_outputs:
                st.markdown("#### Partner 1 (Female)")
                for output in p1_sub_outputs:
                    insights = output.get("key_insights", [])
                    if insights:
                        with st.expander(f"Insights from {output['agent_id'].replace('PATH_', '')}"):
                            for insight in insights:
                                icon = "✅" if insight.get("insight_type") == "POSITIVE" else "⚠️" if insight.get("insight_type") == "NEGATIVE" else "ℹ️"
                                st.markdown(f"{icon} **{insight.get('insight_type', 'NEUTRAL')}**: {insight.get('description', '')}")
                                
            if p2_sub_outputs:
                st.markdown("#### Partner 2 (Male)")
                for output in p2_sub_outputs:
                    insights = output.get("key_insights", [])
                    if insights:
                        with st.expander(f"Insights from {output['agent_id'].replace('PATH_', '')}"):
                            for insight in insights:
                                icon = "✅" if insight.get("insight_type") == "POSITIVE" else "⚠️" if insight.get("insight_type") == "NEGATIVE" else "ℹ️"
                                st.markdown(f"{icon} **{insight.get('insight_type', 'NEUTRAL')}**: {insight.get('description', '')}")
            
        st.stop() # stop further rendering

    # ─── Score Dashboard ───────────────────────────────────────────────────
    st.subheader("📊 Domain Score Overview")
    col1, col2, col3 = st.columns(3)

    domain_report = result.get("domain_report", {})
    wcds = domain_report.get("domain_score", 0)
    col1.metric("Pathology WCDS", f"{wcds:.1f}/100",
                delta="↑ Optimal" if wcds >= 70 else "↓ Elevated Risk")

    sub_outputs = domain_report.get("sub_agent_outputs", [])
    col2.metric("Sub-agents completed", f"{len(sub_outputs)}/5")
    
    critical_flags = domain_report.get("critical_flags", [])
    col3.metric("Critical flags", len(critical_flags),
                delta="⚠️ Requires attention" if critical_flags else None)

    # ─── Radar Chart: Sub-Agent Scores ────────────────────────────────────
    if sub_outputs:
        st.subheader("🕸️ Sub-Agent Score Radar")
        agent_labels = [o["agent_id"].replace("PATH_", "") for o in sub_outputs]
        agent_scores = [o["domain_score"] for o in sub_outputs]
        agent_labels.append(agent_labels[0])  # Close the polygon
        agent_scores.append(agent_scores[0])

        fig = go.Figure(go.Scatterpolar(
            r=agent_scores, theta=agent_labels,
            fill="toself",
            line=dict(color="#00D4FF"),
            fillcolor="rgba(0, 212, 255, 0.15)",
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(range=[0, 100])),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ─── Domain Report Narrative ───────────────────────────────────────────
    report = domain_report.get("domain_report", {})
    if report:
        st.subheader("📋 Domain Agent Synthesis")
        st.info(report.get("domain_narrative", "No narrative generated"))
        st.markdown(f"**Clinical Hypothesis:** {report.get('synthesis_hypothesis', 'N/A')}")

        if report.get("priority_interventions"):
            st.subheader("🎯 Priority Interventions")
            for iv in report["priority_interventions"]:
                urgency_color = {"IMMEDIATE": "🔴", "URGENT": "🟡", "ROUTINE": "🟢"}.get(iv["urgency"], "⚪")
                st.markdown(f"{urgency_color} **#{iv['rank']} — {iv['action']}**")
                st.caption(f"Rationale: {iv['rationale']}")

    # ─── Critical Flags ────────────────────────────────────────────────────
    if critical_flags:
        st.subheader("⚠️ Critical Flags")
        for flag in critical_flags:
            with st.expander(f"🚨 {flag.get('parameter', 'Flag')} — {flag.get('urgency', 'N/A')}"):
                st.write(flag.get("message", "No message provided"))
                if flag.get("referral_required"):
                    st.caption("🩺 Clinician referral recommended")

    # ─── Sub-Agent Insights ────────────────────────────────────────────────
    if sub_outputs:
        st.subheader("💡 Sub-Agent Key Insights")
        for output in sub_outputs:
            insights = output.get("key_insights", [])
            if insights:
                with st.expander(f"Insights from {output['agent_id'].replace('PATH_', '')}"):
                    for insight in insights:
                        icon = "✅" if insight.get("insight_type") == "POSITIVE" else "⚠️" if insight.get("insight_type") == "NEGATIVE" else "ℹ️"
                        st.markdown(f"{icon} **{insight.get('insight_type', 'NEUTRAL')}**: {insight.get('description', '')}")

    # ─── Raw Sub-Agent Outputs ─────────────────────────────────────────────
    with st.expander("🔍 Raw Sub-Agent Outputs (Debug)"):
        for output in sub_outputs:
            st.json(output)

    # ─── Execution Log ─────────────────────────────────────────────────────
    with st.expander("📜 Execution Log"):
        for entry in domain_report.get("execution_log", []):
            st.text(entry)
        if domain_report.get("errors"):
            st.error("Errors: " + str(domain_report["errors"]))
