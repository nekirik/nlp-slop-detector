"""Генерация LLM-текстов одним генератором через vLLM по таблице заданий."""
import argparse
import random

import pandas as pd
from vllm import LLM, SamplingParams

from prompts import build


def to_messages(prompt, system_ok):
    if system_ok:
        return [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": prompt}]
    return [{"role": "user", "content": prompt}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="parquet: src_id, text, lang, task, generator")
    ap.add_argument("--generator", required=True, help="имя генератора в jobs")
    ap.add_argument("--model", required=True, help="HF id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_system", action="store_true")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enforce_eager", action="store_true")
    a = ap.parse_args()

    jobs = pd.read_parquet(a.jobs)
    jobs = jobs[jobs.generator == a.generator].reset_index(drop=True)
    llm = LLM(a.model, max_model_len=a.max_model_len, gpu_memory_utilization=0.9, seed=a.seed,
              trust_remote_code=True, dtype="bfloat16",
              enforce_eager=a.enforce_eager)
    tok = llm.get_tokenizer()
    rng = random.Random(f"{a.generator}-{a.seed}")
    prompts, params, out_langs = [], [], []
    for i, r in jobs.iterrows():
        prompt, out_lang = build(r.text, r.lang, r.task, rng)
        ids = tok.apply_chat_template(to_messages(prompt, not a.no_system), add_generation_prompt=True)
        ids = ids[: a.max_model_len - a.max_tokens]
        prompts.append({"prompt_token_ids": ids})
        params.append(SamplingParams(temperature=rng.choice([0.6, 0.8, 1.0]), top_p=0.95,
                                     max_tokens=a.max_tokens, seed=a.seed * 100003 + i, repetition_penalty=1.05))
        out_langs.append(out_lang)
    outs = llm.generate(prompts, params)
    jobs["prompt_lang"] = out_langs
    jobs["gen_text"] = [o.outputs[0].text.strip() for o in outs]
    jobs["finish"] = [o.outputs[0].finish_reason for o in outs]
    jobs.drop(columns=["text"]).to_parquet(a.out, index=False)
    print(a.generator, len(jobs), jobs.finish.value_counts().to_dict())


if __name__ == "__main__":
    main()
