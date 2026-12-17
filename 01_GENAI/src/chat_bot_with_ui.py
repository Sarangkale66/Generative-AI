
import streamlit as st

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

st.set_page_config(page_title="AI Teaching Assistant", page_icon="🤖")

st.title("🤖 AI Teaching Assistant")
st.caption("Ask anything and learn in simple language.")

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)

# short term memory
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = [
        SystemMessage("""
        you are a teaching assitant and you have to answer everything in simple short 
        and single sentence
        """)
    ]

conversation_history = st.session_state.conversation_history

# Display previous messages
for message in conversation_history:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.write(message.content)

    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.write(message.content)

# Chat input
query = st.chat_input("Ask your question...")

if query:
    with st.chat_message("user"):
        st.write(query)

    conversation_history.append(HumanMessage(content=query))

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = model.invoke(conversation_history)
            text = response.content
            conversation_history.append(AIMessage(content=text))
            st.write(text)

print(conversation_history)
