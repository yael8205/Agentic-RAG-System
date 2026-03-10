import os
import asyncio
import gradio as gr
from typing import List
from pydantic import BaseModel, Field
from pinecone import Pinecone
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.workflow import StartEvent, StopEvent, Workflow, step, Event
from llama_index.core.llms import ChatMessage
from llama_index.core.program import LLMTextCompletionProgram
from dotenv import load_dotenv


load_dotenv()

COHERE_KEY = os.getenv("COHERE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = "myindex"

Settings.embed_model = CohereEmbedding(api_key=COHERE_KEY, model_name="embed-multilingual-v3.0")
Settings.llm = Cohere(api_key=COHERE_KEY, model="command-r-08-2024")

class Decision(BaseModel):
    title: str = Field(description="כותרת ההחלטה הטכנית")
    summary: str = Field(description="סיכום ההחלטה")

class Rule(BaseModel):
    rule: str = Field(description="הנחיה או כלל עבודה")
    scope: str = Field(description="התחום עליו הכלל חל")

class WarningItem(BaseModel):
    area: str = Field(description="אזור רגיש")
    message: str = Field(description="תוכן האזהרה")

class ExtractedData(BaseModel):
    decisions: List[Decision]
    rules: List[Rule]
    warnings: List[WarningItem]

print("⚙️  טוען מסמכים ומחלץ נתונים מובנים (שלב ג')...")
documents = SimpleDirectoryReader("./source_docs").load_data()
node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=20)
nodes = node_parser.get_nodes_from_documents(documents)

extraction_program = LLMTextCompletionProgram.from_defaults(
    output_cls=ExtractedData,
    prompt_template_str="מתוך הטקסט הבא, חלץ החלטות, חוקים ואזהרות: {context}",
    llm=Settings.llm
)

structured_db = {"decisions": [], "rules": [], "warnings": []}
for node in nodes:
    try:
        extracted = extraction_program(context=node.get_content())
        structured_db["decisions"].extend(extracted.decisions)
        structured_db["rules"].extend(extracted.rules)
        structured_db["warnings"].extend(extracted.warnings)
    except: continue

pc = Pinecone(api_key=PINECONE_API_KEY)
pinecone_index = pc.Index(INDEX_NAME)
vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex(nodes, storage_context=storage_context)
retriever = VectorIndexRetriever(index=index, similarity_top_k=3)

print("✅ המערכת מוכנה עם Routing ו-Extraction!")


class RetrievalEvent(Event):
    context: str
    question: str

class RAGWorkflow(Workflow):
    
    @step
    async def router(self, ev: StartEvent) -> RetrievalEvent | StopEvent:
        """שלב הניתוב: מחליט בין חיפוש סמנטי לשליפה מובנית"""
        query = ev.get("query")
        
        structured_keywords = ["רשימה", "כל ה", "חוקים", "אזהרות", "החלטות"]
        is_structured = any(word in query for word in structured_keywords)

        if is_structured:
            context_data = str(structured_db)
            prompt = f"מתוך הנתונים המובנים: {context_data}\n ענה על השאלה: {query}"
            response = await Settings.llm.achat([ChatMessage(role="user", content=prompt)])
            return StopEvent(result=f"📊 [שליפה מובנית]: {response.message.content}")
        
        return RetrievalEvent(context="", question=query)

    @step
    async def retrieve(self, ev: RetrievalEvent) -> RetrievalEvent | StopEvent:
        """חיפוש סמנטי ב-Pinecone (אם הניתוב לא בחר ב-Structured)"""
        source_nodes = retriever.retrieve(ev.question)
        if not source_nodes:
            return StopEvent(result="לא נמצא מידע.")
        
        context_text = "\n".join([n.get_content() for n in source_nodes])
        return RetrievalEvent(context=context_text, question=ev.question)

    @step
    async def synthesize(self, ev: RetrievalEvent) -> StopEvent:
        """ניסוח תשובה סופית (סמנטי)"""
        user_msg = ChatMessage(role="user", content=f"הקשר: {ev.context}\nשאלה: {ev.question}")
        response = await Settings.llm.achat([user_msg])
        return StopEvent(result=response.message.content)

worker = RAGWorkflow(timeout=60)

async def chat_interface(question):
    try:
        result = await worker.run(query=question)
        return str(result)
    except Exception as e:
        return f"🔴 שגיאה: {str(e)}"

demo = gr.Interface(fn=chat_interface, inputs="text", outputs="text", title="🚀 Agentic RAG - Phase C")

if __name__ == "__main__":
    demo.launch()