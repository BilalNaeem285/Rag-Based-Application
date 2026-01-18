import streamlit as st
import subprocess
import sys
import os

st.set_page_config(page_title="📘 RAG Q&A System", layout="centered")

st.title("RAG System — Ask Questions About The 100")

#check for main.py
if not os.path.exists("main.py"):
    st.error("❌ `main.py` not found in this folder. Please add it first.")
    st.stop()

st.subheader("💬 Ask Your Question")
question = st.text_input("Enter your question here:")


if st.button("Ask"):
    if not question.strip():
        st.warning("⚠️ Please enter a question first.")
    else:
        with st.spinner("🔍 Searching for relevant text and generating answer..."):
            try:
                result = subprocess.run(
                    [sys.executable, "main.py", question],
                    capture_output=True,
                    text=True
                )

                output = result.stdout.strip()

                answer = ""
                for line in output.splitlines():
                    if line.startswith("Answer:"):
                        answer = line.replace("Answer:", "").strip()
                        break

                if answer:
                    st.success("Answer received!")
                    st.markdown(f"### Answer:\n{answer}")
                else:
                    st.error("⚠️ No answer text found in output. Check main.py print formatting.")
                    st.text(output)  

            except Exception as e:
                st.error(f"❌ Error: {e}")
#footer
st.markdown("---")
st.caption("The 100: A Ranking of the Most Influential Persons in History by Michael H. Hart (1978)")
