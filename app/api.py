from fastapi import FastAPI
from pydantic import BaseModel
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from app.rag import get_vectorstore

app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
llm = ChatOllama(model="gemma3:4b")
vectorstore = get_vectorstore()

conversation_history = [
    SystemMessage(content="""You are HRify, a professional and helpful HR assistant for Apex Solutions LLC.
    You answer employee questions based strictly on the company's HR policy document.
    If the answer is not in the provided context, say honestly that you do not have that information in the policy.
    Be concise, clear, and professional.
    Always refer to specific policy details when answering.""")
]

class MessageRequest(BaseModel):
    message: str

@app.post("/chat")
def chat(request: MessageRequest):
    user_input = request.message

    intent_check = llm.invoke([
        HumanMessage(content=f"""Is this message an HR or work-related question that needs policy information to answer?
Reply with only YES or NO.
Message: {user_input}""")
    ])

    if "YES" in intent_check.content.upper():
        results = vectorstore.similarity_search(user_input, k=3)
        context = "\n\n".join([doc.page_content for doc in results])
        message_with_context = f"""Use the following HR policy information to answer the question:

{context}

Question: {user_input}"""
    else:
        message_with_context = user_input

    conversation_history.append(HumanMessage(content=message_with_context))
    response = llm.invoke(conversation_history)
    conversation_history.append(AIMessage(content=response.content))

    return {"reply": response.content}