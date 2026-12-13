# Обучение и эксперименты

Данные уже разложены по путям из команд ниже.

Всё запускалось на одной H100 (`avi-ef-gpu-llm32`). Окружения: `requirements-research.txt` (vLLM 0.9.2 для
генерации и судьи) и `requirements.txt` (обучение и разметка). Сид 0 везде.

| шаг | команда |
|---|---|
| срезы CC | `python src/cc_collect.py --crawl CC-MAIN-2019-13 --n_files 1 --seed 0 --out data/cc/train_CC-MAIN-2019-13_0.parquet` (краулы и сиды — в DATA_CARD.md) |
| задания генерации | `python src/build_jobs.py --cc data/cc/train_*.parquet --out data/jobs.parquet` |
| генерация | `python src/generate.py --jobs data/jobs.parquet --generator <имя> --model <hf id> --out data/gen/<имя>.parquet` |
| корпус | `python src/assemble.py --jobs data/jobs.parquet --gen_glob "data/gen/*.parquet" --extra_human data/jobs_extra_human.parquet --out data/corpus.parquet --out_unbalanced data/corpus_unbalanced.parquet` |
| конфаундеры | `python src/confounders.py --sets data/corpus_unbalanced.parquet data/corpus.parquet data/public.parquet --out runs/report/confounders.json` |
| фолды public | `python src/public_folds.py && for k in 0 1 2 3 4; do python src/with_public.py --fold $k; done` |
| TF-IDF | `python src/method_tfidf.py --train data/corpus.parquet --eval data/sets/{val,test,public}.parquet --out_dir runs/m/tfidf` |
| признаки | `bash runs_feat.sh data/corpus.parquet runs/feat/corpus.parquet` |
| LightGBM | `python src/method_feat.py --train data/corpus.parquet --feat_dir runs/feat --eval val test public --out_dir runs/m/feat_all` |
| XLM-R | `python src/train_enc.py --train data/corpus.parquet --model FacebookAI/xlm-roberta-large --attn eager --max_len 512 --bs 16 --lr 1e-5 --epochs 2 --eval data/sets/test.parquet data/sets/public.parquet --out_dir runs/m/xlmr` |
| Qwen-1.5B кл. | то же с `--model Qwen/Qwen2.5-1.5B --max_len 1024 --lr 2e-5 --epochs 1` |
| LLM-судья | `python src/judge.py --data data/sets/public.parquet --model Qwen/Qwen2.5-7B-Instruct --out runs/judge_public.parquet` |
| LOGO | `--exclude_generator <имя>` у методов, затем `python src/logo_report.py --methods tfidf feat_all xlmr` |
| устойчивость | `python src/robust_jobs.py`, генерация, `python src/robust_sets.py` |
| ансамбль | `python src/ensemble.py --runs xlmr=runs/m/xlmr_pub tfidf=runs/m/tfidf_pub feat=runs/m/feat_pub2` |
| доля в CC | `python src/prep_share.py`, разметка `data/sets/share_sample.parquet`, `python src/cc_share.py ...` |
| метрики | `python src/report.py --runs runs/m/* --sets data/sets/{val,test,public}.parquet --out runs/report/all.csv` |

GPU на `llm32` периодически падает с CUDA-ошибками и зависает; поэтому обучение сохраняет чекпоинты и
продолжается с них (`retry.sh`), признаки считаются кусками, а `hangkill.sh` снимает зависшие процессы.
