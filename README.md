# KG-contextualized Learning Recommendation Chatbot

Demo implementation for the seminar paper:

> Supporting Student Decisions on Learning Recommendations: An LLM-Based Chatbot with Knowledge Graph Contextualization for Conversational Explainability and Mentoring

The implementation follows the paper's core pipeline:

```text
student question
-> intent classifier
-> dialogue manager
-> Neo4j KG context builder
-> prompt builder
-> OpenAI GPT-4o mini
-> answer or mentor fallback
```

## 1. Setup

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` or edit the existing `.env`:

```text
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4o-mini
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=12345678
NEO4J_DATABASE=test
```

## 2. Start Neo4j

Use Neo4j Desktop or Docker. Docker example:

```powershell
docker run --name seminar-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/12345678 neo4j:5
```

If you use a different password or database name, update `.env`.

## 3. Import KG

The demo KG is stored in `data/kg_ai_uet_demo.json`.

Import it into Neo4j:

```powershell
python scripts/import_kg_to_neo4j.py --clear
```

`--clear` deletes existing data in the configured Neo4j database before import. Do this only for the demo database.

## 4. Check Context Builder

Run:

```powershell
python scripts/check_kg_context.py
```

This verifies Neo4j connectivity and prints a sample prompt built from KG facts.

## 5. Run App

```powershell
streamlit run app.py
```

Open the local URL Streamlit prints in the terminal.

## Demo Questions

Try these:

```text
Vì sao em được khuyến nghị học Học máy?
Môn Mô hình ngôn ngữ lớn và ứng dụng cần học gì trước?
Xử lý ngôn ngữ tự nhiên giúp gì cho mục tiêu trở thành kỹ sư NLP?
Học sâu liên quan thế nào đến Trí tuệ nhân tạo tạo sinh?
Nếu em muốn xây dựng hệ thống RAG thì nên học các môn nào?
Hệ thống khuyến nghị giống hay khác Mô hình ngôn ngữ lớn và ứng dụng ở điểm nào?
Ngày mai thời tiết thế nào?
```

The last question should trigger rephrasing or mentor fallback.

## Module Layout

```text
app.py
src/
  config.py
  context_builder.py
  dialogue_manager.py
  intent_classifier.py
  json_loader.py
  llm_client.py
  neo4j_repository.py
  prompt_builder.py
  schema.py
scripts/
  import_kg_to_neo4j.py
  check_kg_context.py
data/
  kg_ai_uet_demo.json
  demo_student_profiles.json
```

## Notes

- Course and prerequisite facts are loaded from Neo4j, not hardcoded in app logic.
- GPT-4o mini is constrained by prompt rules to answer only from retrieved KG context.
- Mentor support is implemented as a dialogue state and UI fallback for seminar demo.
