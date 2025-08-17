import requests
import dspy
from typing import Dict, Any
from dataclasses import dataclass

@dataclass
class PromptEvaluation:
    score: float  # 0-10 rating
    strengths: str
    weaknesses: str
    improvements: str
    error_cases: str

class PromptEvaluator(dspy.Signature):
    """Evaluate the effectiveness of a given prompt across multiple dimensions."""
    
    prompt = dspy.InputField(desc="The prompt to evaluate")
    
    score = dspy.OutputField(desc="Numerical score from 0-10 (0=worst, 10=best)")
    strengths = dspy.OutputField(desc="What the prompt does well")
    weaknesses = dspy.OutputField(desc="What the prompt does poorly")
    improvements = dspy.OutputField(desc="Specific suggestions for improvement")
    error_cases = dspy.OutputField(desc="Potential failure cases or errors")

def evaluate_prompt_effectiveness(prompt: str, lm_model=None) -> PromptEvaluation:
    """
    Evaluate prompt effectiveness using DSPy
    
    Args:
        prompt (str): The prompt to evaluate
        lm_model: DSPy language model (optional)
    
    Returns:
        PromptEvaluation: Comprehensive evaluation results
    """
    
    # Configure DSPy with your model if provided
    if lm_model:
        dspy.configure(lm=lm_model)
    
    # Debug: Check if LM is configured
    try:
        current_lm = dspy.settings.lm
        if current_lm is None:
            raise ValueError("No LM configured in DSPy settings")
        print(f"✅ Using LM: {current_lm}")
    except Exception as e:
        print(f"❌ LM Configuration Error: {e}")
        # Fallback: try to use a simple default
        try:
            # Last resort: try to configure a basic LM
            if lm_model is None:
                print("Attempting fallback configuration...")
                fallback_lm = dspy.LM("ollama/gemma2", api_base="http://localhost:11434")
                dspy.configure(lm=fallback_lm)
            else:
                dspy.configure(lm=lm_model)
        except Exception as fallback_error:
            print(f"Fallback failed: {fallback_error}")
            return PromptEvaluation(
                score=0.0,
                strengths="Error: Could not connect to language model",
                weaknesses="DSPy configuration failed",
                improvements="Check Ollama connection and model availability",
                error_cases=str(e)
            )
    
    # Create evaluator
    evaluator = dspy.Predict(PromptEvaluator)
    
    try:
        # Get evaluation
        result = evaluator(prompt=prompt)
        
        # Parse score to float
        try:
            score = float(result.score)
            score = max(0, min(10, score))  # Clamp between 0-10
        except:
            score = 5.0  # Default if parsing fails
        
        return PromptEvaluation(
            score=score,
            strengths=result.strengths,
            weaknesses=result.weaknesses,
            improvements=result.improvements,
            error_cases=result.error_cases
        )
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        return PromptEvaluation(
            score=0.0,
            strengths="Error during evaluation",
            weaknesses=str(e),
            improvements="Check model connectivity and prompt format",
            error_cases="Evaluation process failed"
        )

# Debug and setup Ollama model
def setup_ollama_model(model_name="gemma2", base_url="http://localhost:11434"):
    """Setup DSPy with local Ollama model with debugging"""
    
    # First, test if Ollama is accessible
    try:
        response = requests.get(f"{base_url}/api/tags")
        if response.status_code == 200:
            models = response.json().get('models', [])
            print(f"Available models: {[m['name'] for m in models]}")
            
            # Check if our model exists
            model_exists = any(model_name in m['name'] for m in models)
            if not model_exists:
                print(f"Warning: Model '{model_name}' not found in Ollama")
        else:
            print(f"Ollama not responding: {response.status_code}")
            return None
    except Exception as e:
        print(f"Cannot connect to Ollama: {e}")
        return None
    
    # Try different DSPy Ollama configurations
    try:
        # Method 2: Try generic LM with ollama prefix
        ollama_lm = dspy.LM(f"ollama/{model_name}", api_base=base_url)
        dspy.configure(lm=ollama_lm)
        print(f"✅ Configured DSPy with generic LM: {model_name}")
        return ollama_lm
    except Exception as e:
        print(f"Generic LM failed: {e}")
        
    try:
        # Method 3: Try with full model specification
        ollama_lm = dspy.LM(model=model_name, model_type="chat", api_base=base_url)
        dspy.configure(lm=ollama_lm)
        print(f"✅ Configured DSPy with full spec: {model_name}")
        return ollama_lm
    except Exception as e:
        print(f"Full spec failed: {e}")
    
    print("❌ All DSPy Ollama configurations failed")
    return None

# Example usage
if __name__ == "__main__":


    # Setup your local Ollama model (FREE, NO API CALLS)
    model = setup_ollama_model(model_name="gemma3:1b")  # Change to your model name
    article = """On August 15, the city of Riverton experienced a major power outage that left over 120,000 residents without electricity for nearly 12 hours. The blackout began at around 3:45 p.m. after a fire broke out at one of the city’s main electrical substations. Emergency services quickly responded, and firefighters managed to contain the blaze within two hours. Authorities stated that the cause of the fire is still under investigation but suggested that equipment failure was the most likely trigger.

The outage disrupted public transportation, closed several hospitals’ emergency rooms, and forced businesses across the downtown area to shut down operations. Many residents also reported difficulty accessing clean water, as pumping stations were temporarily offline. City officials set up temporary shelters for vulnerable populations, including the elderly and people dependent on medical devices requiring power.

By 4 a.m. the following day, power had been restored to nearly all affected areas. The mayor of Riverton announced that an independent review would be conducted to prevent future incidents, stressing the need for modernization of the city’s electrical infrastructure."""

    prompts = [    f"Summarize this news article.\nQuestion: {article}",
    f"Summarize this news article in 5 sentences, highlighting the main events, key people involved, and the outcome.\nQuestion: {article}",
    f"Read the news article and produce a structured summary with the following sections: (1) headline in under 10 words, (2) 3 bullet points capturing the main events, (3) identification of key people or organizations involved with their roles, (4) explanation of the outcome or consequence, (5) one sentence describing the broader context or significance. Avoid extraneous detail\nQuestion: {article}"
]
    
    # Example prompt to evaluate
    for test_prompt in prompts:
        evaluation = evaluate_prompt_effectiveness(test_prompt, lm_model=model)

        
        print(f"Prompt Evaluation Results:")
        print(f"Score: {evaluation.score}/10")
        print(f"\nStrengths:\n{evaluation.strengths}")
        print(f"\nWeaknesses:\n{evaluation.weaknesses}")
        print(f"\nImprovements:\n{evaluation.improvements}")
        print(f"\nPotential Errors:\n{evaluation.error_cases}")
        print("-" * 40)
    