"""Zero-shot LLM-судья: скор = logP("AI") - logP("Human") на первом токене ответа."""
import argparse

import numpy as np
import pandas as pd
from vllm import LLM, SamplingParams

PROMPT = (
    "You are an expert in detecting machine-generated text. Below is a document scraped from a web page "
    "(it may be in English, Russian or another language). Decide whether it was written by a human or "
    "generated or rewritten by an AI language model. Answer with exactly one word: Human or AI.\n\n"
    "Document:\n<<<\n{text}\n>>>\n\nAnswer (Human or AI):"
)


def first_token_score(lp_dict, tok):
    def best(words):
        vals = [lp.logprob for tid, lp in lp_dict.items()
                if tok.decode([tid]).strip().lower() in words]
        return max(vals) if vals else -30.0
    return best({"ai"}) - best({"human"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max_chars", type=int, default=4000)
    ap.add_argument("--no_system", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    df = pd.read_parquet(a.data)
    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.9, seed=0, trust_remote_code=True)
    tok = llm.get_tokenizer()
    prompts = []
    for t in df.text:
        msgs = [{"role": "user", "content": PROMPT.format(text=t[:a.max_chars])}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True)
        prompts.append({"prompt_token_ids": ids[-4000:]})
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    outs = llm.generate(prompts, sp)
    score = [first_token_score(o.outputs[0].logprobs[0], tok) for o in outs]
    res = pd.DataFrame({"id": df.id, "judge": np.clip(score, -30, 30)})
    res.to_parquet(a.out, index=False)
    if "label" in df:
        from sklearn.metrics import average_precision_score, roc_auc_score
        print("judge", a.model, "roc_auc", round(roc_auc_score(df.label, res.judge), 4),
              "pr_auc", round(average_precision_score(df.label, res.judge), 4))


if __name__ == "__main__":
    main()
