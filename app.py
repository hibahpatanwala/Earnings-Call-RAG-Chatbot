import os

import streamlit as st

from rag import RAGChatbot

st.set_page_config(page_title="Earnings-Call Q&A", page_icon="📈")
st.title("📈 Earnings-Call Q&A")
st.caption("Ask questions about TCS, Infosys, Wipro and HCLTech earnings calls. Answers come only from the transcripts.")


@st.cache_resource
def get_bot() -> RAGChatbot:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        try:  # only exists when deployed or when .streamlit/secrets.toml is present
            key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            key = None
    return RAGChatbot(api_key=key)


try:
    bot = get_bot()
except Exception as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.header("Settings")
    company = st.selectbox("Company filter", ["All", "TCS", "INFY", "WIPRO", "HCLTECH"])
    k = st.slider("Chunks to retrieve", 2, 10, 5)
    st.write(f"Indexed chunks: **{bot.store.count()}**")
    to_index = st.multiselect(
        "Companies to index", ["TCS", "INFY", "WIPRO", "HCLTECH"], default=["TCS"]
    )
    st.caption("Free tier is slow (about 20k tokens/min). Index one company at a time; progress is saved if you stop.")
    if st.button("Build / refresh index"):
        bar = st.progress(0.0, text="Starting...")

        def on_progress(done, total):
            bar.progress(done / max(total, 1), text=f"Embedded {done} of {total} new chunks")

        try:
            new, total = bot.build_index("transcripts", to_index or None, on_progress)
            bar.empty()
            st.success(f"Done: {new} new chunks indexed ({total} in selection).")
        except Exception as e:
            bar.empty()
            st.error(str(e))

question = st.text_input("Your question", placeholder="What did management say about attrition?")
if question:
    if bot.store.count() == 0:
        st.warning("Index is empty. Add transcripts to the 'transcripts' folder and click 'Build / refresh index'.")
    else:
        with st.spinner("Thinking..."):
            answer, hits = bot.ask(question, k, None if company == "All" else company)
        st.subheader("Answer")
        st.write(answer)
        with st.expander("Sources used"):
            for doc, meta, dist in hits:
                st.markdown(f"**{meta['company']} {meta['quarter']}** (similarity {1 - dist:.2f})")
                st.caption(doc[:400] + "...")
