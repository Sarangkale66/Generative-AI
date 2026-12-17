# 🏢 Teacher's Guide: Building & Improving Company AI Assistant
> **A Beginner-Friendly RAG Curriculum for 7th Grade Students**  
> **Source Documents:** [Clef Employee Handbook](https://github.com/clef/handbook.git) (39 Markdown policies)  
> **Core Concepts Taught:** Document Loaders, Text Splitters, Vector Databases, Retrievers, Prompts, and LLMs  
> **Rule Followed:** *NO Runnables used, NO complex piping (`|`), and NO BM25Retriever used.*

---

## 🎯 Teaching Strategy: Dual Architecture

This project provides **two complementary teaching formats**:

1. **🌟 The 2-File Simple Format (Perfect for Beginners)**:
   * **File 1 (`create_source_data.py`)**: Loads documents, chunks them, embeds with FastEmbed, and saves to Chroma.
   * **File 2 (`rag_assistant.py`)**: Loads Chroma, sets up retriever + prompt + LLM, and runs the interactive `while True:` loop!
2. **🏗️ The Multi-File Modular Format (Production-Level)**:
   * Step-by-step files in `src/` (`step1` to `step4` / `step6`) demonstrating modular software engineering for advanced students.

---

## 🛠️ Setting Up from Scratch (Teacher's Checklist)

### 1. Open Terminal in your Project Folder
```powershell
cd RAG
```

### 2. Create and Activate Virtual Environment
```powershell
uv venv .venv --python 3.14
.\.venv\Scripts\Activate.ps1
```

### 3. Install Required Packages
```powershell
uv pip install -r requirements.txt
```

### 4. Clone Knowledge Base
```powershell
git clone https://github.com/clef/handbook.git public/clef_handbook
```

---

## 🚀 How to Run the 2-File Version in Class

### Track 1: Unimproved Baseline
```powershell
cd unimprove_company_ai_assistant

# Step 1: Create the vector database
python create_source_data.py

# Step 2: Chat with the assistant (Press 0 to exit)
python rag_assistant.py
```

### Track 2: Improved Assistant (with MMR & Memory)
```powershell
cd ../improve_company_ai_assistant

# Step 1: Create the vector database
python create_source_data.py

# Step 2: Chat with memory (Press 0 to exit)
python rag_assistant.py
```

---

## 🔗 Quick Links to Project Guides
* 📖 [Unimproved Assistant Guide](unimprove_company_ai_assistant/README.md)
* 📖 [Improved Assistant Guide](improve_company_ai_assistant/README.md)
