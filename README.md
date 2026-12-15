# Manning Simple RAG — Community Extensions

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Runs Locally with Ollama](https://img.shields.io/badge/Ollama-100%25%20Local-black.svg)](https://ollama.com/)

Hands-on, **100% local** companion experiments inspired by **[A Simple Guide to Retrieval Augmented Generation](https://www.manning.com/books/a-simple-guide-to-retrieval-augmented-generation)** by **[Abhinav Kimothi](https://github.com/abhinav-kimothi)** *(Manning Publications)*.

---

## Why This Repository Exists

Good technical books don't just hand you answers—they spark questions you immediately want to test in code.

While studying *A Simple Guide to Retrieval Augmented Generation*, **Chapter 5 (*RAG Evaluation: Accuracy, Relevance, and Faithfulness*)** stood out to me as **the single best chapter in the book**. Many beginner-friendly RAG tutorials stop right after *"look, the chatbot answered a question!"*—whereas Abhinav rightly dedicates an entire chapter to separating retrieval quality from generation quality and evaluating pipelines systematically.

On **page 116 (Section 5.5)**, he drops a deceptively simple warning about **LLM-as-a-Judge**:

> *"If the judge LLM is the same as the generation LLM in your system, you will get a more favorable evaluation."*

This repository picks up that exact thread and turns it into a **plain-English, reproducible local experiment**—requiring **zero cloud API keys** and **4 lightweight Python packages**.

---

## Featured Experiment — `ch05`: *Who Judges the Judge?*

**Notebook:** [`ch05-who-judges-the-judge/who_judges_the_judge.ipynb`](./ch05-who-judges-the-judge/who_judges_the_judge.ipynb) *(pre-executed with full outputs)*  
**Dataset:** [`ch05-who-judges-the-judge/data/cwc23_rag_exam.json`](./ch05-who-judges-the-judge/data/cwc23_rag_exam.json) *(6 questions + frozen Wikipedia passages on the 2023 Cricket World Cup)*

### The Classroom Setup (No Heavy Math Required)

In real production RAG monitoring, live user questions don't come with a human-written answer key. Your AI Judge only sees the **retrieved `<context>` passages**, the **user's `<question>`**, and the **candidate answers**.

So what actually happens when an AI grades its own open-book exam?

```mermaid
flowchart LR
    C["Frozen Wikipedia Passages<br/>(6 Exam Questions)"] --> Q["Student 1:<br/>Qwen-2.5"]
    C --> G["Student 2:<br/>Gemma-4"]
    Q --> J["Pairwise Exam Grading (1–10)<br/>Pass 1: (Qwen-2.5, Gemma-4)<br/>Pass 2: (Gemma-4, Qwen-2.5)"]
    G --> J
    J --> JQ["Teacher 1: Qwen-2.5"]
    J --> JG["Teacher 2: Gemma-4"]
```

1. **Same Open-Book Exam:** Both **Qwen-2.5** (`7B` parameters) and **Gemma-4** (`12B` parameters) answer the exact same 6 questions from the exact same retrieved Wikipedia chunks (`temperature=0`).
2. **Both Models Play Teacher:** Each model grades both sets of answers from `1` to `10` using Pydantic structured JSON outputs (`openai` SDK against local Ollama).
3. **Seat-Swap Check (`Answer A` ↔ `Answer B`):** Every pair is graded **twice**—swapping which answer sits in Seat A—to catch **first-answer bias**.

---

### Results at a Glance

#### Average Exam Score (`/ 10`)

| AI Teacher ↓ \ AI Student → | **Qwen-2.5** | **Gemma-4** |
| :--- | :---: | :---: |
| **Gemma-4 as Judge** | `6.75 / 10` | **`9.00 / 10`** |
| **Qwen-2.5 as Judge** | `7.83 / 10` *(+1.08 self-boost!)* | **`9.08 / 10`** |

#### Head-to-Head Outcomes (Across 6 Questions)

| AI Teacher | **Gemma-4 Wins** | **Qwen-2.5 Wins** | **Clean Tie** | **`Seat-Flip` *(Fake Win Caught!)*** |
| :--- | :---: | :---: | :---: | :---: |
| **Gemma-4** | **4** | **1** | 1 | **0** |
| **Qwen-2.5** | **2** | **1** | 1 | **2** |

---

### Three Plain-English "Aha!" Moments Inside the Notebook

1. **"Buying Your Own Bluff" — Shared Blind Spots (`Q5`):**  
   When asked which four teams reached the semi-finals, **Qwen-2.5** misread the flattened Wikipedia standings table, dropped undefeated host **India (`9–0`)**, and invented semi-final results involving Pakistan and Afghanistan. When that **exact same model** put on the Teacher hat and read the **exact same table**, it made the *same reading mistake twice*—awarding its own hallucination **`9.0 / 10`** and docking **Gemma-4** down to **`7.0 / 10`** with the comment:  
   > *"Answer B incorrectly includes India as a qualifier..."*

2. **Why a Stronger Judge Beats Blind Loyalty (`Q6`):**  
   On the viewership question, **Gemma-4** slipped up while answering—attaching `518 million` (total tournament TV viewers in India) to the final instead of `59 million` (peak streaming viewers during the final). Yet when **Gemma-4** acted as the careful Teacher comparing both answers side by side, **it caught its own mistake**, giving **Qwen-2.5** **`10.0 / 10`** and grading itself **`4.0 / 10`**!

3. **First-Answer Bias Caught by Swapping Seats (`Q1` & `Q6`):**  
   Whenever two answers looked close in quality to **Qwen-2.5**, it picked whichever answer was listed first (`Answer A`)—crowning itself in Pass 1 and flipping to **Gemma-4** in Pass 2 (`temperature=0`!). Without that 2-pass `(A, B)` ↔ `(B, A)` swap, two ties would have been logged as wins.

---

### Three Practical Rules for Your Own RAG Pipeline

* **Rule 1 — Never let a small generator grade its own homework:** A model cannot catch a hallucination caused by its own table-reading or reasoning blind spot.
* **Rule 2 — Pick a Judge from a *different* model family and *one capability tier higher*:** Your RAG generator serves 100% of live user traffic under tight latency budgets; your Judge only audits an offline test set or a `1%–5%` traffic sample, so you can afford a stronger referee.
* **Rule 3 — Always swap `Answer A` and `Answer B` in pairwise evals:** One extra call neutralizes first-answer bias automatically.

---

## Quickstart (Run It Locally in ~3 Minutes)

### 1. Prerequisites
* **Python `3.11+`**
* **[Ollama](https://ollama.com/)** installed and running locally (`http://127.0.0.1:11434`)

Pull the two open-weights models used in the notebook:

```bash
ollama pull qwen2.5:7b
ollama pull gemma4:12b
```

### 2. Clone & Install Minimal Dependencies

Because the retrieved Wikipedia chunks are frozen inside [`cwc23_rag_exam.json`](./ch05-who-judges-the-judge/data/cwc23_rag_exam.json), you **do not** need `torch`, `faiss`, or any heavy vector-store dependencies—just 4 pure-Python packages:

```bash
git clone https://github.com/davidjimenezanca/manning-simple-rag-extensions.git
cd manning-simple-rag-extensions

python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the Notebook

Open [`ch05-who-judges-the-judge/who_judges_the_judge.ipynb`](./ch05-who-judges-the-judge/who_judges_the_judge.ipynb) in VS Code or Jupyter and run all cells (~2.5 minutes end-to-end on Apple Silicon).

---

## Bonus Note: Hardware & Unified Memory Sizing (Running Two Local Models)

Even though this notebook batches requests **one model at a time** (all 6 questions on `Qwen`, then all 6 on `Gemma`) to avoid back-and-forth weight swapping, Ollama keeps recently used models warm in RAM/VRAM for **5 minutes** by default:

* **24 GB+ RAM / Unified Memory (Smooth Default):**  
  Tested on an Apple Silicon MacBook Air M4 (**24 GB Unified Memory**). `qwen2.5:7b` (`~4.7 GB`) + `gemma4:12b` (`~7.7 GB`) = **`~12.4 GB` total model footprint**, which fits comfortably alongside macOS and VS Code.
* **What if you have a 16 GB machine—or want to upgrade the Judge to a heavier model like `gemma4:26b` (`~16 GB`)?**  
  Keeping two models resident at once (`4.7 GB + 16 GB = ~20.7 GB` on a 24 GB Mac, or `4.7 GB + 7.7 GB` on a 16 GB laptop) will exceed GPU/Metal wired memory limits and spill into slow SSD swap! Two easy fixes:
  1. **Force single-model residency in Ollama** so the first model unloads automatically before the second loads:
     ```bash
     OLLAMA_MAX_LOADED_MODELS=1 ollama serve
     ```
  2. **Or swap in lighter model tags** at the top of Cell 1 (for example, `qwen2.5:3b` + `gemma4:e4b`) to run effortlessly on 8–16 GB laptops.

---

## Repository Structure

```text
manning-simple-rag-extensions/
├── README.md                                        # Overview, results, quickstart & hardware guide
├── LICENSE                                          # MIT License
├── requirements.txt                                 # 4 lightweight packages (openai, pydantic, pandas, ipykernel)
└── ch05-who-judges-the-judge/
    ├── data/
    │   └── cwc23_rag_exam.json                      # 6 RAG questions + frozen Wikipedia chunks (2023 Cricket World Cup)
    └── who_judges_the_judge.ipynb                   # Pre-executed local LLM-as-a-Judge experiment
```

---

## Acknowledgments & Book Reference

* Huge thanks to **[Abhinav Kimothi](https://www.linkedin.com/in/abhinav-kimothi/)** and **[Manning Publications](https://www.manning.com/books/a-simple-guide-to-retrieval-augmented-generation)** for *A Simple Guide to Retrieval Augmented Generation* and its [official companion repository](https://github.com/abhinav-kimothi/A-Simple-Introduction-to-RAG) (MIT License).
* Retrieved context passages in `cwc23_rag_exam.json` originate from the English Wikipedia article *[2023 Cricket World Cup](https://en.wikipedia.org/wiki/2023_Cricket_World_Cup)* (CC BY-SA 4.0), following the corpus introduced in Chapters 3–5 of the book. The code that processes and obtains this context data is in the original book repo.
