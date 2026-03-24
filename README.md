# Chatbot Accuracy Evaluation

This repository provides an automated test report generator for Chatbot responses using **LangChain** and **OpenAI**. It evaluates a set of question/answer pairs against a chatbot's actual responses.

## Setup Instructions

1. **Install Dependencies**
   It's recommended to create a virtual environment first, then run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API Keys**
   Copy the `.env.example` to `.env` and fill in your OpenAI API key. This key is used by LangChain's LLM Evaluator (acting as a judge).
   ```bash
   cp .env.example .env
   ```

3. **Define Test Cases**
   Add your test questions and expected answers to `test_cases.json`.

4. **Run the Evaluation**
   Execute the script to start the evaluation process:
   ```bash
   python evaluate.py
   ```

## How It Works

- The test uses LangChain's `load_evaluator("qa", ...)` which employs an LLM to judge the correctness of the chatbot's answer based on the test case's `expected_answer`.
- Wait for the script to finish and you will see a detailed output on your terminal.
- A final CSV report named `accuracy_test_report.csv` will be generated with a pass/fail grade and the AI judge's reasoning for each question evaluated.
