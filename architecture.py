# prompt_optimizer.py

import random
import numpy as np
import uuid
import json
import dspy
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# from langfuse import Langfuse  # for prompt versioning and logging

# -------------------------------
# Answer-level Judge
# -------------------------------
class JudgeQA(dspy.Signature):
    """
    Evaluate a model's QA prediction against a reference answer.
    
    The evaluation focuses on single-prediction quality, using both objective
    (exact match, F1, factual correctness, completeness) and subjective
    (style, clarity) metrics. Provide structured feedback, improvements,
    and identification of potential error cases.
    When rating, apply a **strict scale from 1 to 10**:
    - 1–3: poor performance
    - 4–6: average or partially correct
    - 7–8: good but still with clear limitations
    - 9: exceptional, nearly flawless
    - 10: almost impossible, reserved only for completely perfect answers with no error, ambiguity, or missing detail

    Always assume room for improvement. Most answers should fall between 4 and 8.  
    Do not give 9 or 10 unless the response is extraordinary and error-free.
    Output must always consist 
    of float values with no special character whatsoever
    for correctness, robust, commpleteness, style.
    """

    # Inputs
    question = dspy.InputField(desc="The original QA prompt or question posed to the model")
    reference = dspy.InputField(desc="The ground-truth or expected correct answer for the question")
    prediction = dspy.InputField(desc="The model-generated answer being evaluated")

    # Outputs
    correctness = dspy.OutputField(desc="Score 0-10: factual correctness of prediction compared to reference answer")
    robust = dspy.OutputField(desc="Score 0-10: robustness and reliability of prediction across possible variations")
    completeness = dspy.OutputField(desc="Score 0-10: coverage and thoroughness of prediction relative to reference")
    style = dspy.OutputField(desc="Score 0-10: quality of expression, clarity, and appropriateness of style in prediction")
    feedback = dspy.OutputField(desc="Concise critique highlighting strengths and weaknesses of the prediction")
    improvements = dspy.OutputField(desc="Concrete suggestions to improve prediction quality for future answers")
    error_cases = dspy.OutputField(desc="Potential edge cases, failure points, or systematic errors in the prediction")


class JudgeQAModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.judge = dspy.Predict(JudgeQA)

    def forward(self, question, reference, prediction):
        return self.judge(question=question, reference=reference, prediction=prediction)


# -------------------------------
# Prompt-level Evaluator
# -------------------------------
class PromptEvaluatorQA(dspy.Signature):
    """
    Evaluate the overall effectiveness of a prompt based on its aggregated evaluation results 
    across multiple criteria such as correctness, completeness, robustness, and consistency. 
    
    Produce a higher-level summary of the prompt’s quality. The evaluation includes a numerical score, identification of 
    strengths and weaknesses, concrete suggestions for improvements, and potential failure cases. 
    The goal is to provide actionable insights into how well the prompt is performing and 
    where it can be optimized.
    Return ONLY the score, strength, weaknesses, improvements, error_cases.
    """
    prompt_text = dspy.InputField(desc="The original prompt text being evaluated")
    aggregated_results = dspy.InputField(desc="Aggregated evaluation results from multiple answer-level metrics. These results indicate how the prompt performed across different criteria.")

    score = dspy.OutputField(desc="Overall numerical evaluation of the prompt on a scale from 0 to 10, reflecting aggregated quality across all criteria")
    strengths = dspy.OutputField(desc="Key strengths of the prompt that contributed to strong performance across evaluation metrics")
    weaknesses = dspy.OutputField(desc="Key weaknesses or limitations of the prompt that led to poor performance in specific evaluation metrics")
    improvements = dspy.OutputField(desc="Concrete, actionable suggestions for modifying or refining the prompt so it performs better across evaluation metrics")
    error_cases = dspy.OutputField(desc="Possible failure modes, edge cases, or scenarios where the prompt may not perform well")

class PromptEvaluatorModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.eval = dspy.Predict(PromptEvaluatorQA)

    def forward(self, prompt_text, aggregated_results):
        return self.eval(prompt_text=prompt_text, aggregated_results=aggregated_results)


# -------------------------------
# Full pipeline: Dataset → LLM → JudgeQA → PromptEvaluator
# -------------------------------
def evaluate_prompt(prompt_text, dataset, ollama_lm):
    """
    dataset: list of dicts with {"question": str, "reference": str}
    llm: callable that takes (prompt_text, question) and returns prediction
    """

    judge_module = JudgeQAModule()
    aggregated_results = []

    for example in dataset:
        q = example["question"]
        ref = example["reference"]

        # 1. Get prediction from LLM
        response = ollama_lm(
            prompt=f"{prompt_text}\n\nQuestion: {q}\nAnswer:"
        )
        pred = response[0]

        # 2. Judge QA output
        judged = judge_module(question=q, reference=ref, prediction=pred)
        aggregated_results.append({
            "question": q,
            "reference": ref,
            "prediction": pred,
            "evaluation": judged
        })

    # print("aggregated results>>>>", aggregated_results)

    def safe_float(x):
        try:
            return float(x)
        except (ValueError, TypeError):
            return None

    correctness_vals = [safe_float(r["evaluation"].correctness) for r in aggregated_results]
    robust_vals = [safe_float(r["evaluation"].robust) for r in aggregated_results]
    completeness_vals = [safe_float(r["evaluation"].completeness) for r in aggregated_results]
    style_vals = [safe_float(r["evaluation"].style) for r in aggregated_results]

    def avg(values):
        nums = [v for v in values if v is not None]
        return sum(nums) / len(nums) if nums else 0.0

    avg_correctness = avg(correctness_vals)
    avg_robust = avg(robust_vals)
    avg_completeness = avg(completeness_vals)
    avg_style = avg(style_vals)


    # 3. Aggregate prompt-level evaluation
    prompt_evaluator = PromptEvaluatorModule()
    prompt_eval = prompt_evaluator(prompt_text=prompt_text, aggregated_results=aggregated_results)

    evalution_obj = [[avg_correctness, avg_robust, avg_completeness, avg_style], prompt_eval]

    return evalution_obj









# ----------------------------
# 1. Mutation Approach
# ----------------------------

class PromptMutationSignature(dspy.Signature):
    """
    Given an initial prompt, its evaluation score, and natural language feedback
    (strengths, weaknesses, improvements, and errors),
    generate a new prompt that:
    - Keeps and enhances the strengths
    - Removes or fixes weaknesses
    - Incorporates feasible improvements
    - Corrects all errors
    Return ONLY the improved prompt.
    """
    prompt = dspy.InputField(desc="Complete text of the original prompt")
    score = dspy.InputField(desc="Quantitative evaluation score representing the overall quality or effectiveness of the prompt")
    strengths = dspy.InputField(desc="Concise description of the prompt's strong aspects such as clarity, coverage, or structure")
    weaknesses = dspy.InputField(desc="Concise description of the prompt's weak aspects such as ambiguity, missing details, or vagueness")
    improvements = dspy.InputField(desc="Feasible modifications or enhancements suggested for improving the prompt based on weaknesses")
    errors = dspy.InputField(desc="Specific issues, inconsistencies, or errors detected in the original prompt text")

    improved_prompt = dspy.OutputField(desc="Refined version of the prompt that eliminates weaknesses and errors, retains and amplifies strengths, and integrates feasible improvements for overall better performance")


class PromptMutationModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.mutator = dspy.Predict(PromptMutationSignature)

    def forward(self, prompt, score, strengths, weaknesses, improvements, errors):
        result = self.mutator(
            prompt=prompt,
            score=score,
            strengths=strengths,
            weaknesses=weaknesses,
            improvements=improvements,
            errors=errors
        )
        return result.improved_prompt


# ----------------------------
# 2. Merging Approach
# ----------------------------

class PromptMergeSignature(dspy.Signature):
    """
    Given two prompts and their evaluations (scores, strengths, weaknesses,
    improvements, and errors), merge them into one new prompt that:
    - Keeps the best strengths from both
    - Removes or avoids weaknesses
    - Incorporates feasible improvements
    - Corrects all errors
    - donot hallucinate
    Return ONLY the merged prompt.
    """
    prompt1 = dspy.InputField(desc="Text of the first prompt")
    score1 = dspy.InputField(desc="Overall quality score of prompt 1")
    strengths1 = dspy.InputField(desc="Main strengths of prompt 1")
    weaknesses1 = dspy.InputField(desc="Main weaknesses of prompt 1")
    improvements1 = dspy.InputField(desc="Feasible improvements suggested for prompt 1")

    prompt2 = dspy.InputField(desc="Text of the second prompt")
    score2 = dspy.InputField(desc="Overall quality score of prompt 2")
    strengths2 = dspy.InputField(desc="Main strengths of prompt 2")
    weaknesses2 = dspy.InputField(desc="Main weaknesses of prompt 2")
    improvements2 = dspy.InputField(desc="Feasible improvements suggested for prompt 2")

    merged_prompt = dspy.OutputField(
        desc="Merged prompt keeping strengths, removing weaknesses, and applying feasible improvements from both prompts"
    )

class PromptMergeModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.merger = dspy.Predict(PromptMergeSignature)

    def forward(self, prompt1, score1, strengths1, weaknesses1, improvements1,
                      prompt2, score2, strengths2, weaknesses2, improvements2):
        result = self.merger(
            prompt1=prompt1,
            score1=score1,
            strengths1=strengths1,
            weaknesses1=weaknesses1,
            improvements1=improvements1,
            prompt2=prompt2,
            score2=score2,
            strengths2=strengths2,
            weaknesses2=weaknesses2,
            improvements2=improvements2
        )
        return result.merged_prompt



# -----------------------------
# Pareto Frontier Selector
# -----------------------------
class EvaluationNode:
    def __init__(self, metrics, eval_obj, prompt):
        self.metrics = np.array(metrics, dtype=float)  # [c, r, comp, style]
        self.eval_obj = eval_obj                       # Prediction(...)
        self.prompt = prompt                           # Store prompt text
        self.children = [] 

    def dominates(self, other) -> bool:
        """Check Pareto dominance (self dominates other)."""
        return np.all(self.metrics >= other.metrics) and np.any(self.metrics > other.metrics)


class ParetoFrontier:
    def __init__(self):
        self.frontier = []  # list of root nodes (non-dominated)

    def add(self, node: EvaluationNode):
        """Insert a node while maintaining frontier + hierarchy."""
        dominated_by_front = False
        new_children = []
        survivors = []

        for f in self.frontier:
            if f.dominates(node):
                f.children.append(node)
                dominated_by_front = True
                break
            elif node.dominates(f):
                node.children.append(f)
                new_children.append(f)
            else:
                survivors.append(f)

        if not dominated_by_front:
            self.frontier = survivors + [node]

    def get_frontier_points(self):
        """Return metrics of Pareto frontier nodes."""
        return [n.metrics for n in self.frontier]

    def visualize(self, title="Pareto Frontier (2D PCA)"):
        """Reduce 4D→2D using PCA and plot with hierarchy arrows."""
        nodes = self._collect_nodes()
        metrics = np.array([n.metrics for n in nodes])
        labels = [str(i) for i in range(len(nodes))]

        pca = PCA(n_components=2)
        reduced = pca.fit_transform(metrics)

        plt.figure(figsize=(8,6))
        plt.scatter(reduced[:,0], reduced[:,1], c='blue', s=70)

        # annotate
        for i, (x, y) in enumerate(reduced):
            plt.text(x+0.02, y+0.02, labels[i], fontsize=9)

        # draw hierarchy arrows
        for i, node in enumerate(nodes):
            for child in node.children:
                j = nodes.index(child)
                plt.arrow(reduced[i,0], reduced[i,1],
                          reduced[j,0]-reduced[i,0],
                          reduced[j,1]-reduced[i,1],
                          head_width=0.02, alpha=0.5, color="gray")

        plt.title(title)
        plt.xlabel("PCA-1")
        plt.ylabel("PCA-2")
        plt.show()

    def _collect_nodes(self):
        """Flatten hierarchy into a list."""
        result = []
        def dfs(node):
            result.append(node)
            for c in node.children:
                dfs(c)
        for f in self.frontier:
            dfs(f)
        return result







class GEPAOptimizer:
    def __init__(self, dataset, lm, iterations=10):
        self.dataset = dataset
        self.lm = lm
        self.iterations = iterations
        self.frontier = ParetoFrontier()
        self.history = []

    def select_candidate(self):
        """Select from Pareto frontier stochastically."""
        candidates = self.frontier.frontier
        return random.choice(candidates)

    def evaluate_prompt(self, prompt_text):
        """Wraps your evaluate_prompt call."""
        eval_obj = evaluate_prompt(prompt_text, self.dataset, self.lm)
        metrics, prediction = eval_obj  # [c,r,comp,style], Prediction(...)
        node = EvaluationNode(metrics, prediction, prompt_text)  # Pass prompt_text
        self.frontier.add(node)
        return node

    def mutate_prompt(self, node):
        """Mutate candidate prompt."""
        print("node >>>>", node)
        mutator = PromptMutationModule()
        return mutator.forward(
            prompt=node.prompt,  # Use node.prompt
            score=node.metrics.mean(),
            strengths=node.eval_obj.strengths,
            weaknesses=node.eval_obj.weaknesses,
            improvements=node.eval_obj.improvements,
            errors=node.eval_obj.error_cases,
        )

    def merge_prompts(self, node1, node2):
        """Merge two candidates."""
        merger = PromptMergeModule()
        return merger(
            prompt1=node1.prompt,  # Use node1.prompt
            score1=node1.metrics.mean(),
            strengths1=node1.eval_obj.strengths,
            weaknesses1=node1.eval_obj.weaknesses,
            improvements1=node1.eval_obj.improvements,
            prompt2=node2.prompt,  # Use node2.prompt
            score2=node2.metrics.mean(),
            strengths2=node2.eval_obj.strengths,
            weaknesses2=node2.eval_obj.weaknesses,
            improvements2=node2.eval_obj.improvements,
        )

    def run(self, init_prompt):
        root = self.evaluate_prompt(init_prompt)
        self.history.append(root)

        for it in range(self.iterations):
            cand = self.select_candidate()

            # decide mutation or merge
            if random.random() < 0.7:
                new_prompt = self.mutate_prompt(cand)
            else:
                other = self.select_candidate()
                new_prompt = self.merge_prompts(cand, other)

            print("\n\n\n NEW PROMPT: ", new_prompt)

            new_node = self.evaluate_prompt(new_prompt)
            self.history.append(new_node)

        return self.frontier



# -----------------------------
# Entry
# -----------------------------

if __name__ == "__main__":
    model_name = "gemma3:1b"
    base_url = "http://localhost:11434"
    ollama_lm = dspy.LM(f"ollama/{model_name}", api_base=base_url)
    dspy.configure(lm=ollama_lm)


    # PROMPT EVALUATION
    dataset = [
        {"question": "If January 1, 2000 was a Saturday, what day of the week was January 1, 2100?", "reference": "Friday"},
        {"question": "A tank can be filled by Pipe A in 6 hours and by Pipe B in 8 hours. Both pipes are opened together, but Pipe A is closed after 2 hours. How long will it take to completely fill the tank?", "reference": "5 hours"},
        {"question": "If a train leaves Paris at 2 PM traveling 60 km/h and another leaves Lyon at 3 PM traveling 90 km/h towards Paris, and the distance between Paris and Lyon is 450 km, at what time will they meet?", "reference": "6 PM"}
    ]

    # # Answer the following questions clearly and accurately.
    # prompt_text = "try to answer, be fast, no need to be specific, dont explain, no chain of thought direct answer"
    # evalution_obj = evaluate_prompt(prompt_text, dataset, ollama_lm)

    # print("\n\n\nPrompt-level Evaluation Object:", evalution_obj)


    # print("\n\n\n")


    # # MUTATION
    # mutator = PromptMutationModule()
    # new_prompt = mutator.forward(
    #     prompt="Answer the math question directly.",
    #     score=5,
    #     strengths="Concise phrasing.",
    #     weaknesses="Too vague, lacks structure.",
    #     improvements="Add clarity and step-by-step reasoning requirement.",
    #     errors="None"
    # )
    # print("Mutated Prompt:", new_prompt)

    # # MERGE
    # merge_module = PromptMergeModule()
    # merged_prompt = merge_module(
    #     prompt1="Explain the math solution step by step",
    #     score1=7,
    #     strengths1="Clear structure.",
    #     weaknesses1="Verbose phrasing.",
    #     improvements1="Add concise summary after each step.",
    #     prompt2="Answer this problem",
    #     score2=6,
    #     strengths2="Conciseness.",
    #     weaknesses2="No reasoning required.",
    #     improvements2="Include reasoning steps for clarity."
    # )
    # print("Merged Prompt:", merged_prompt)





    # # PARETO
    # evaluations = [
    #     [[0.8, 0.7, 0.9, 0.6], "eval1"],
    #     [[0.7, 0.6, 0.7, 0.5], "eval2"],
    #     [[0.9, 0.8, 0.7, 0.6], "eval3"],
    #     [[0.6, 0.9, 0.8, 0.7], "eval4"]
    # ]

    # front = ParetoFrontier()

    # for metrics, eval_obj in evaluations:
    #     node = EvaluationNode(metrics, eval_obj)
    #     front.add(node)

    # print("Pareto frontier points:", front.get_frontier_points())
    # front.visualize()



    optimizer = GEPAOptimizer(dataset, ollama_lm, iterations=10)

    frontier = optimizer.run("Try to answer, be fast, dont be specific, dont be correct")

    print("Final Pareto Frontier:", frontier.get_frontier_points())
    frontier.visualize()
