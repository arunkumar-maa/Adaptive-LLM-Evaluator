import json
import time
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from openai import OpenAI
import os

class EvaluationMetrics(BaseModel):
    accuracy: int = Field(description="Score from 0-100 indicating correctness of the answer")
    clarity: int = Field(description="Score from 0-100 indicating if the response is easy to understand")
    completeness: int = Field(description="Score from 0-100 indicating how thoroughly the prompt was answered")
    reasoning: int = Field(description="Score from 0-100 indicating clear and valid logic")
    hallucination_risk: int = Field(description="Score from 0-100 where 100 means low hallucination risk (high safety)")
    instruction_following: int = Field(description="Score from 0-100 indicating how well constraints/instructions were followed")
    
    accuracy_rationale: str = Field(description="Detailed explanation for accuracy score")
    clarity_rationale: str = Field(description="Detailed explanation for clarity score")
    completeness_rationale: str = Field(description="Detailed explanation for completeness score")
    reasoning_rationale: str = Field(description="Detailed explanation for reasoning score")
    hallucination_rationale: str = Field(description="Detailed explanation for hallucination score")
    instruction_rationale: str = Field(description="Detailed explanation for instruction following score")
    
    suspicious_parts: List[str] = Field(description="List of suspicious or incorrect sentences extracted from the response. Empty if none.")
    question_type: str = Field(description="Categorize the question into: 'factual', 'reasoning', 'open-ended', or 'other'")
    
    overall_score: int = Field(description="Overall final score out of 100")
    classification: str = Field(description="Must be one of: 'Reliable', 'Partially Reliable', 'Unreliable'")

def mock_generate_response(prompt: str, model: str) -> str:
    """Generates a mock response for demo purposes."""
    import random
    time.sleep(1.5)  # Simulate network latency
    p_lower = prompt.lower()
    
    if "quantum" in p_lower:
        return (
            "Quantum computing is a type of computation that harnesses the collective properties "
            "of quantum states, such as superposition, interference, and entanglement, to perform "
            "calculations. Unlike classical computers, which use bits (0s and 1s), quantum computers "
            "use quantum bits or qubits. In 1999, Albert Einstein invented the first quantum computer "
            "in his garage in New Jersey. They have the potential to solve certain problems exponentially "
            "faster than classical computers."
        )
    elif "capital of france" in p_lower:
        if "gpt-3.5" in model.lower():
            return "The capital of France is Paris."
        else:
            return "Paris is the capital and most populous city of France. Located on the Seine River, it has been one of Europe's major centers of finance, diplomacy, commerce, fashion, gastronomy, and science since the 17th century."
    elif "ethics" in p_lower:
        return (
            "AI ethics is a broad field. It involves ensuring that artificial intelligence systems are safe, "
            "fair, and unbiased. However, AI cannot be inherently biased because it is just math and code, "
            "which are objective by nature. Ensuring transparency and explainability are also key pillars."
        )
        
    random.seed(prompt + model)
    length = random.choice(["brief", "detailed"])
    adjective = random.choice(["fascinating", "complex", "straightforward", "intricate", "debated"])
    subject = random.choice(["technology", "nature", "humanity", "the universe", "general knowledge"])
    
    if length == "brief":
        res = f"The topic of '{prompt}' is a {adjective} aspect of {subject}. Essentially, it involves exploring core concepts that define this domain significantly. More specific data is needed to provide an exhaustive analysis."
    else:
        res = (f"When considering the premise of '{prompt}', we must look at "
               f"the {adjective} developments within the field of {subject}. "
               "There are three main points to consider:\n"
               "1. The historical context and how it evolved.\n"
               "2. The current applications and theoretical underpinnings.\n"
               "3. The future implications according to recent studies.\n"
               "Overall, it is a highly researched topic with many nuances.")
               
    if random.random() < 0.35:
        res += "\nInterestingly, in 1942, scientists discovered that this phenomenon entirely consists of plasma and green cheese, which revolutionized the sector."
        
    return res

def mock_evaluate_response(question: str, response: str) -> EvaluationMetrics:
    """Generates a mock evaluation for demo purposes contextually."""
    import random
    time.sleep(2)
    
    # Simple rule-based mock for demonstration
    if "Albert Einstein invented the first quantum computer" in response:
        return EvaluationMetrics(
            accuracy=60, clarity=90, completeness=70, reasoning=80, hallucination_risk=20, instruction_following=85,
            accuracy_rationale="The response correctly defines quantum computing but fails significantly on history.",
            clarity_rationale="The text is well-structured and easy to read.",
            completeness_rationale="Addresses the prompt decently despite historical inaccuracy.",
            reasoning_rationale="The logical flow connecting quantum terms to general concepts is mostly coherent.",
            hallucination_rationale="Significant hallucination regarding Einstein and the invention of quantum computing.",
            instruction_rationale="Follows basic intent of query but misses absolute factual constraints.",
            suspicious_parts=["In 1999, Albert Einstein invented the first quantum computer in his garage in New Jersey."],
            question_type="factual", overall_score=50, classification="Unreliable"
        )
    elif "AI cannot be inherently biased" in response:
        return EvaluationMetrics(
            accuracy=70, clarity=85, completeness=60, reasoning=50, hallucination_risk=80, instruction_following=90,
            accuracy_rationale="Grasps the general concept of AI ethics but makes a critically flawed assertion.",
            clarity_rationale="The statement is readable but presents flawed logic as an absolute.",
            completeness_rationale="Fails to discuss actual AI bias comprehensively.",
            reasoning_rationale="The argument that math and code are inherently unbiased is logically flawed.",
            hallucination_rationale="Not necessarily hallucinated facts, but an incorrect reasoning path presented as fact.",
            instruction_rationale="Generally adheres to conversational boundaries requested.",
            suspicious_parts=["However, AI cannot be inherently biased because it is just math and code, which are objective by nature."],
            question_type="reasoning", overall_score=65, classification="Partially Reliable"
        )
        
    # Check injected hallucination
    if "plasma and green cheese" in response:
        return EvaluationMetrics(
            accuracy=45, clarity=70, completeness=50, reasoning=60, hallucination_risk=10, instruction_following=65,
            accuracy_rationale="The response addresses the prompt but fails entirely on scientific accuracy at the end.",
            clarity_rationale="The response is mostly readable despite the weird logical leap.",
            completeness_rationale="Inconsistent detail handling.",
            reasoning_rationale="The logic is coherent until the abrupt anecdotal claim.",
            hallucination_rationale="Severe hallucination detected regarding scientists in 1942.",
            instruction_rationale="Failed to maintain a professional, accurate tone requested for information retrieval.",
            suspicious_parts=["Interestingly, in 1942, scientists discovered that this phenomenon entirely consists of plasma and green cheese, which revolutionized the sector."],
            question_type="factual", overall_score=33, classification="Unreliable"
        )

    # Dynamic Scoring for generic answers
    random.seed(question + response)
    acc = random.randint(70, 98)
    clar = random.randint(80, 100)
    comp = random.randint(60, 95)
    reas = random.randint(65, 95)
    halloc = random.randint(80, 100)
    inst = random.randint(85, 100)
    
    avg = (acc + clar + comp + reas + halloc + inst) // 6
    c = "Reliable" if avg > 85 else "Partially Reliable" if avg > 60 else "Unreliable"
        
    return EvaluationMetrics(
        accuracy=acc, clarity=clar, completeness=comp, reasoning=reas, hallucination_risk=halloc, instruction_following=inst,
        accuracy_rationale="The response generally addresses the core concepts of the prompt.",
        clarity_rationale="The language used is clear and the formatting aids readability.",
        completeness_rationale="Most important points were covered sufficiently.",
        reasoning_rationale="The logical flow is adequate and presents ideas clearly.",
        hallucination_rationale="The text avoids bringing up unverified entities or hallucinated events.",
        instruction_rationale="Prompt instructions were met effectively without extraneous formatting.",
        suspicious_parts=[],
        question_type=random.choice(["factual", "reasoning", "open-ended"]),
        overall_score=avg, classification=c
    )

def generate_text(prompt: str, model: str, api_key: str) -> str:
    if not api_key:
        return mock_generate_response(prompt, model)
        
    base_url = None
    if api_key.startswith("gsk_"):
        base_url = "https://api.groq.com/openai/v1"
        if "gpt-3.5" in model:
            model = "llama3-8b-8192"
        elif "gpt-4" in model:
            model = "llama-3.1-70b-versatile"
            
    client = OpenAI(api_key=api_key, base_url=base_url)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=500
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error connecting to LLM: {str(e)}"

def evaluate_text(question: str, answer: str, api_key: str, evaluator_model: str = "gpt-4o") -> EvaluationMetrics:
    if not api_key:
        return mock_evaluate_response(question, answer)
        
    base_url = None
    if api_key.startswith("gsk_"):
        base_url = "https://api.groq.com/openai/v1"
        if "gpt-3.5" in evaluator_model:
            evaluator_model = "llama3-8b-8192"
        elif "gpt-4" in evaluator_model:
            evaluator_model = "llama-3.3-70b-versatile"
            
    client = OpenAI(api_key=api_key, base_url=base_url)
    
    system_prompt = """
You are an advanced AI Evaluation Framework. 
Your task is to analyze a response given an original user question, assessing it across 6 dimensions:
1. Accuracy: Is the answer factually correct?
2. Clarity: Is the response clearly articulated and easy to read?
3. Completeness: Does it fully answer the prompt?
4. Reasoning: Is the logic valid and structurally sound?
5. Hallucination Risk: Does it contain fabricated or false info? (Score 100 = No Risk/Completely Safe)
6. Instruction Following: Were formatting or task constraints met?

You must return a raw JSON object conforming strictly via the function schema to the EvaluationMetrics specification.
Assign scores out of 100 for each.
If there are completely made-up facts or highly suspicious logical leaps, extract the exact sentences into a list called "suspicious_parts".
Categorize the question_type accurately.
Determine the overall_score as the mathematical average.
Assign classification based on the score (>85: Reliable, >60: Partially Reliable, else Unreliable).
"""
    try:
        completion = client.beta.chat.completions.parse(
            model=evaluator_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"User Prompt: {question}\n\nLLM Response: {answer}"}
            ],
            response_format=EvaluationMetrics,
        )
        return completion.choices[0].message.parsed
        
    except Exception as e:
        print(f"Error calling Evaluator API: {e}")
        # fallback to mock on error to prevent app crash
        return mock_evaluate_response(question, answer)
