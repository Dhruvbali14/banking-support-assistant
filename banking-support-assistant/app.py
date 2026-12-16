"""Streamlit demo:  streamlit run app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
import streamlit as st

from pipeline import SupportAssistant

st.set_page_config(page_title="Demo Bank Support Assistant", page_icon="🏦", layout="wide")
st.title("🏦 Demo Bank – Support Assistant")
st.caption("Intent classification → knowledge retrieval → drafted reply (agent review required)")

mode = st.sidebar.selectbox("Generator", ["template", "local", "api"],
                            help="template = no LLM (CPU friendly); local = Qwen2.5-1.5B + LoRA; api = hosted model")
threshold = st.sidebar.slider("Escalate below this intent confidence", 0.0, 1.0, 0.5, 0.05)


@st.cache_resource(show_spinner="Loading models...")
def load(mode_):
    return SupportAssistant(generator=mode_)


bot = load(mode)
bot.conf_threshold = threshold

examples = ["My card hasn't arrived yet, it's been 10 days", "I see a payment I did not make",
            "Why was my top up reverted?", "How do I change my PIN?", "What's the weather like?"]
choice = st.selectbox("Try an example", [""] + examples)
query = st.text_area("Customer message", value=choice, height=100)

if st.button("Draft reply", type="primary") and query.strip():
    r = bot.answer(query.strip())
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("1. Intent")
        st.metric(r["intent"], f"{r['confidence']:.0%} confidence")
        st.write("Top 3:", ", ".join(f"{i} ({p:.0%})" for i, p in r["top_intents"]))
        st.subheader("2. Sources used")
        if r["sources"]:
            for s in r["sources"]:
                st.write(f"• **{s['title']}** (`{s['id']}`, similarity {s['score']})")
        else:
            st.write("_none_")
    with c2:
        st.subheader("3. Draft reply")
        if r["escalated"]:
            st.warning(f"Escalated to human agent – {r['reason']}")
        st.info(r["draft"])
        st.caption(f"Latency: {r['latency_s']:.2f}s")
