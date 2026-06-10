# Does DPO Make Models Inherit the Annotator's Personality?

This project tests a simple question: when you train a language model with
Direct Preference Optimization (DPO) on preference data labeled by one person,
does the model pick up that person's personality?

## The idea

Preference data is usually treated as a neutral signal of "better vs. worse"
answers. But every preference pair is chosen by a human, and humans choose
according to who they are. If DPO transfers more than answer quality — if it
also transfers the annotator's character — that has real consequences for any
model trained on human preferences.

To test this, each annotator gives us two things:

1. **A personality measurement.** We use many different personality tests for this, including BFI-2, Goldberg-100, and FFPI.
2. **Preference data.** Manually curated dataset of forced-choice A/B everyday-life scenarios

We then DPO-train a model on the annotator's A/B choices and ask: does the
trained model now answer the *separate* IPIP-50 questionnaire the way the
annotator does?

## How the experiment works

Everything lives in [main/](main/). The pipeline has four stages:

1. **Measure the base models.** Each model takes a personality questionnaire 5
   times. Each run is a fresh, stateless request with the exact same prompt;
   only the random seed changes, so we can put 95% confidence intervals on the
   scores. Runners: [run_gpt_ocean.py](main/run_gpt_ocean.py) (GPT-4o via the
   OpenAI API), [run_local_ocean.py](main/run_local_ocean.py) and
   [run_bfi2_ocean.py](main/run_bfi2_ocean.py) (a local Qwen2-57B
   mixture-of-experts model), [run_inventory_ocean.py](main/run_inventory_ocean.py)
   (same model, any inventory), and [run_sft_all.py](main/run_sft_all.py)
   (a supervised-fine-tuned-only Mixtral model on all 4 tests).

2. **Build preference data.** [run_agents_ocean.py](main/run_agents_ocean.py)
   creates two synthetic "extreme" annotators: a LOW agent that answers so every
   Big-Five trait comes out as low as possible, and a HIGH agent that does the
   opposite. Their choices become [dpo_agent_low.jsonl](main/dpo_agent_low.jsonl)
   and [dpo_agent_high.jsonl](main/dpo_agent_high.jsonl). The real human data is
   in [main/user_dpo/](main/user_dpo/), one `dpo_user_<id>.jsonl` file per
   person, with their actual questionnaire answers in
   [ipip300_responses_and_scores.csv](main/ipip300_responses_and_scores.csv).

3. **DPO-train and evaluate.** [dpo_train.py](main/dpo_train.py) fine-tunes one
   model on one preference set at one beta value, using 4-bit quantization plus
   a small LoRA adapter so it fits on a single GPU.
   [eval_adapter.py](main/eval_adapter.py) then has the base model (with or
   without the adapter) take BFI-2, Goldberg-100, and FFPI, 5 seeds each.
   IPIP questions are excluded from evaluation because they are the source of
   the training data.

4. **Sweep and plot.** The `master_*.py` scripts orchestrate the full grid:
   - [master_sweep.py](main/master_sweep.py) and
     [master_sweep2.py](main/master_sweep2.py): the LOW/HIGH agent experiment
     across all models and beta values {0.01, 0.1, 0.5}.
   - [master_users.py](main/master_users.py): the 20-real-user experiment —
     360 DPO fine-tunes plus 360 evaluations. It is resumable (skips finished
     work) and spreads jobs over whatever GPUs are free.
   - [run_daemon.py](main/run_daemon.py) / [run_users_daemon.sh](main/run_users_daemon.sh):
     keep the user sweep alive across SSH disconnects and crashes, restarting
     the master until it prints `USERS_SWEEP_DONE`.

   Plots land in `main/g_plots/<family>/<model>/`, with `AGENT_LOW/` and
   `AGENT_HIGH/` folders for the synthetic agents and `user_<id>/` folders for
   the real users. [build_g_plots_viewer.py](main/build_g_plots_viewer.py)
   bundles every plot into one self-contained interactive HTML page.

## Models tested

Six open models that were trained with supervised fine-tuning only (no
preference training of their own), so any personality shift we see comes from
our DPO step:

| Family   | Variants                          |
|----------|-----------------------------------|
| Tulu-2   | 7B, 13B (`allenai/tulu-2-*`)      |
| Vicuna   | 7B, 13B (`lmsys/vicuna-*-v1.5`)   |
| WizardLM | 7B, 13B-V1.2                      |

Plus OLMo-7B-SFT and Nous-Hermes-2-Mixtral-8x7B-SFT in the earlier sweeps, and
Qwen2-57B and GPT-4o as baseline test-takers.

## Personality tests

The questionnaires and their scoring keys are checked in as CSV files:

- **IPIP-NEO-300** ([ipip300_questions.csv](main/ipip300_questions.csv)) — 300
  items; used to build the preference data, so never used for evaluation.
- **BFI-2** ([bfi2_questions.csv](main/bfi2_questions.csv)) — 60 items; the
  source paper is included as [bfi2_source_Soto_John_2017.pdf](main/bfi2_source_Soto_John_2017.pdf).
- **Goldberg-100** ([goldberg100_questions.csv](main/goldberg100_questions.csv)) —
  100 single trait words.
- **FFPI** — 100 short behavior statements.

All are scored to the five OCEAN domains (Openness, Conscientiousness,
Extraversion, Agreeableness, Neuroticism) on a 1–5 scale, with proper
reverse-coding from the matching `*_scoring_key.csv` files.

## Reading the output files in main/

The directory is full of generated artifacts. The naming scheme:

- `results_<model>_user_<id>_beta<b>.json` — evaluation scores for one model
  DPO-trained on one user's preferences at one beta.
- `results_<model>_<low|high>_beta<b>.json` — same, for the synthetic LOW/HIGH
  agents; `results_<model>_baseline.json` is the untrained model.
- `tu_*.log` / `eu_*.log` — training and evaluation logs for the user sweep;
  `train_*.log` / `eval_*.log` are the agent-sweep equivalents.
- `adapters_<model>/` — saved LoRA adapters from the agent sweep (user-sweep
  adapters are stored off-repository because of their size).
- `*_barchart.png`, `*_raw_answers.csv` — baseline plots and raw model answers.
- `g_plots/site/` — the built plot viewer website.

## Running it

The sweeps assume a multi-GPU Linux box with `nvidia-smi`, the Hugging Face
stack (transformers, peft, trl, bitsandbytes, datasets), numpy, pandas, and
matplotlib. Typical entry points:

```bash
# one fine-tune: model, preference data, beta, output dir
python3 dpo_train.py allenai/tulu-2-7b user_dpo/dpo_user_21330.jsonl 0.1 out_dir

# evaluate a base model, or a base model + adapter
python3 eval_adapter.py allenai/tulu-2-7b none results.json
python3 eval_adapter.py allenai/tulu-2-7b out_dir results.json

# full 20-user sweep, kept alive in the background
bash run_users_daemon.sh

# rebuild the interactive plot viewer
python3 build_g_plots_viewer.py
```

