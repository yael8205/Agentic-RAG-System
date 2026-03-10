# 🚀 Agentic RAG System - Phase C (Structured Extraction & Routing)

מערכת RAG מתקדמת המאחדת תיעוד מכלי פיתוח (Cursor, Claude Code) לשכבת ידע אחת חכמה. המערכת משלבת חיפוש סמנטי (Vector Search) יחד עם חילוץ נתונים מובנים (Data Extraction) כדי לספק תשובות מדויקות לשאלות מורכבות.

## 🛠️ טכנולוגיות
- **Framework:** LlamaIndex (Workflows, Structured Extraction)
- **LLM & Embeddings:** Cohere (Command-R, Multilingual-v3)
- **Vector DB:** Pinecone
- **UI:** Gradio

## 🌟 יכולות עיקריות
1. **Event-Driven Workflow:** שימוש בארכיטקטורת צעדים (Steps) ואירועים (Events).
2. **Hybrid Routing:** ניתוב חכם בין חיפוש סמנטי ב-Vector DB לבין שליפה מובנית מתוך JSON Database שחולץ אוטומטית.
3. **Structured Data Extraction:** חילוץ אוטומטי של החלטות טכניות, חוקי UI ואזהרות מתוך קבצי Markdown.
4. **Confidence Scoring:** מנגנון הגנה המונע תשובה כאשר רמת הרלוונטיות של המידע נמוכה.

## 🚀 איך להריץ?
1. התקנת דרישות:
   ```bash
   pip install llama-index llama-index-vector-stores-pinecone llama-index-llms-cohere llama-index-embeddings-cohere pinecone-client gradio nest_asyncio