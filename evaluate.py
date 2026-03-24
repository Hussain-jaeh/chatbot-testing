import json
import csv
import os
from dotenv import load_dotenv

# Modern LangChain (LCEL) imports for structured outputs
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

load_dotenv()

class EvaluationResult(BaseModel):
    """The result of the accuracy evaluation."""
    score: int = Field(description="1 if the actual answer factually matches the expected answer for the question, 0 otherwise.")
    reasoning: str = Field(description="A brief explanation of why the score was given.")

def get_chatbot_response(question: str) -> str:
    """Mock function representing the actual application's chatbot."""
    responses = {
        "What are the store hours for the downtown branch?": "The downtown branch is open 9 AM to 8 PM Monday to Friday, and 10 AM to 6 PM on the weekends.",
        "Do you offer international shipping?": "Yes, we ship internationally to over 100 countries.",
        "What is the return policy for electronics?": "You can return electronics within 30 days of purchase with original packaging and a receipt.",
        "How can I contact customer support?": "You can email us at help@example.com or call 1-800-999-0000 anytime between 9 AM and 5 PM EST.",
        "Does the premium plan include cloud storage?": "Yes, it absolutely does! It includes 1TB of secure cloud storage."
    }
    return responses.get(question, "I'm sorry, I don't know the answer to that.")

def main():
    if not os.getenv("GOOGLE_API_KEY"):
        print("WARNING: GOOGLE_API_KEY is not set in environment or .env file.")
        print("Please configure your `.env` file first.")
        return

    # Modern LangChain evaluation using LCEL and Structured Outputs with Google Gemini
    eval_llm = ChatGoogleGenerativeAI(temperature=0.0, model="gemini-2.0-flash-lite")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert accuracy evaluation judge. Evaluate the chatbot's answer against the expected/reference answer for the given question. "
                   "Provide a binary score (1 = Passed, 0 = Failed). The factual content must align, though phrasing can differ."),
        ("user", "QUESTION: {question}\nEXPECTED ANSWER: {expected_answer}\nACTUAL ANSWER: {actual_answer}")
    ])
    
    # Create the LCEL chain
    eval_chain = prompt | eval_llm.with_structured_output(EvaluationResult)

    test_cases_file = "test_cases.json"
    print(f"Loading test cases from {test_cases_file}...")
    with open(test_cases_file, "r") as f:
        test_cases = json.load(f)

    print(f"Running evaluation on {len(test_cases)} test cases...")
    report_data = []

    for idx, case in enumerate(test_cases, 1):
        question = case["question"]
        expected_answer = case["expected_answer"]
        actual_answer = get_chatbot_response(question)
        
        print(f"Evaluating {idx}/{len(test_cases)}: {question}")
        
        # Invoke the evaluator chain
        result: EvaluationResult = eval_chain.invoke({
            "question": question,
            "expected_answer": expected_answer,
            "actual_answer": actual_answer
        })
        
        status = "PASSED" if result.score == 1 else "FAILED"
        
        report_data.append({
            "Question": question,
            "Expected Answer": expected_answer,
            "Actual Answer": actual_answer,
            "Score": result.score,
            "Status": status,
            "Reasoning": result.reasoning.strip()
        })

    report_file = "accuracy_test_report.csv"
    with open(report_file, "w", newline="", encoding="utf-8") as rf:
        fieldnames = ["Question", "Expected Answer", "Actual Answer", "Score", "Status", "Reasoning"]
        writer = csv.DictWriter(rf, fieldnames=fieldnames)
        writer.writeheader()
        for row in report_data:
            writer.writerow(row)
            
    passed = sum(1 for r in report_data if r["Status"] == "PASSED")
    accuracy = (passed / len(report_data)) * 100
    
    print("\n--- Evaluation Complete ---")
    print(f"Total Test Cases: {len(test_cases)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(test_cases) - passed}")
    print(f"Overall Accuracy: {accuracy:.2f}%")
    print(f"Detailed report saved to {report_file}")

if __name__ == "__main__":
    main()
