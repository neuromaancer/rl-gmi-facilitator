# RL-GMI Facilitator

[![ACL Anthology](https://img.shields.io/badge/ACL%20Anthology-2026.sigdial--1.61-2B6CB0?style=flat-square)](https://aclanthology.org/2026.sigdial-1.61/)
[![PDF](https://img.shields.io/badge/PDF-download-B30B00?style=flat-square&logo=adobeacrobatreader&logoColor=white)](https://aclanthology.org/2026.sigdial-1.61.pdf)

This repository accompanies our SIGDIAL 2026 paper:

**[A Reinforcement Learning-Based Facilitator for Simulated Group Motivational Interviewing](https://aclanthology.org/2026.sigdial-1.61/)**

<p align="center">
  <a href="https://aclanthology.org/2026.sigdial-1.61/">
    <img src="assets/group-conversation.png" alt="A facilitator and two participants having a group conversation" width="100%">
  </a>
</p>

The project studies reinforcement learning for facilitator behavior in simulated
group motivational interviewing (GMI). In the paper setting, a facilitator agent
interacts with multiple simulated participants and learns conversational policies
intended to support group-level motivational interviewing dynamics.

This public release focuses on the paper's diet-change setting. Throughout the
code and released assets, the three roles are named `Facilitator`, `Participant A`,
and `Participant B`. All interactions are simulations for research use; **this is
not a clinical system**.

## Release Status

This repository currently contains:

- core simulated environment, agent, reward, stage-estimation, and evaluation modules;
- Discrete SAC training and regeneration entry points;
- benchmark utilities for stage estimation and reward diagnostics;
- curated public prompt examples and stage/facilitator prompt templates.


## Clone the Repository

Clone the project into any working directory and enter the repository root:

```bash
git clone https://github.com/neuromaancer/rl-gmi-facilitator.git
cd rl-gmi-facilitator
```

## Repository Layout

```text
src/gmit/      Core Python package
benchmarks/    Research benchmark and diagnostic scripts
data/prompts/  Public curated prompt assets
train.py       RL training entry point
evaluate.py    Dialogue evaluation entry point
regenerate.py  Dialogue regeneration entry point
```

## Installation

Run the commands in this README from the repository root. The project keeps the
same root-relative research layout as the original experiment repository.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[llm]"
```

LLM-backed runs expect provider credentials in the environment. Copy
`.env.example` to `.env` and fill in the variables relevant to your setup.
The first run also downloads the configured sentence-transformer encoder from
Hugging Face unless it is already cached.

## SEANCE Cohesion Resource

The cohesion component of the reward uses the SEANCE index spreadsheet. SEANCE
is distributed separately under the
[CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/)
and is therefore not copied into this MIT-licensed repository.

1. Download the current **SEANCE index spreadsheet** from the
   [official SEANCE page](https://www.linguisticanalysistools.org/seance.html).
   The spreadsheet used by this code contains a worksheet named
   `Condensed List With Categories`.
2. From the repository root, create the expected directory and export that
   worksheet as `data/seance/categ.csv`:

```bash
mkdir -p data/seance
python -m pip install -e ".[resources]"
python -c "import pandas as pd; pd.read_excel('/path/to/SEANCE_1.2.1_index_spreadsheet.xlsx', sheet_name='Condensed List With Categories').to_csv('data/seance/categ.csv', index=False)"
```

The final path must be exactly:

```text
data/seance/categ.csv
```

At startup, the reward module reports whether the file was loaded. Without it,
the code can run, but the cohesion reward is zero and does not reproduce the
paper's reward function.

## Optional Evaluation Repositories

BARTScore and UniEval use their original upstream implementations. Install the
evaluation dependencies and clone both repositories into the paths expected by
`src/gmit/eval/metrics.py`:

```bash
python -m pip install -e ".[eval]"
mkdir -p lib
git clone https://github.com/neulab/BARTScore.git lib/BARTScore
git clone https://github.com/maszhongming/UniEval.git lib/UniEval
git -C lib/BARTScore checkout 248f511cb34ae3753fc81f7d7a945de5bfe33458
git -C lib/UniEval checkout d33e7b6cfebe97b2bafe435adbd818230d5a416a
python -m nltk.downloader punkt punkt_tab
```

These are the upstream revisions checked against this release. Recording the
checkout avoids changes in upstream `main` branches affecting evaluation.

The first evaluation run downloads `facebook/bart-large-cnn` for BARTScore and
`MingZhong/unieval-dialog` for UniEval. To run only the bundled metrics, disable
both external evaluators:

```bash
python evaluate.py --input /path/to/dialog_acts.csv --no-bartscore --no-unieval
```

Benchmark scripts under `benchmarks/` expect user-provided case files via
`--cases`; the paper's internal benchmark case files are not included in this
initial subset.

Only clone and load third-party code and model artifacts that you trust. The
BARTScore and UniEval repositories retain their own licenses and terms.

## Run the Code

The command-line defaults in `train.py` define the released diet-change setup.
Inspect every available option with `python train.py --help`. The paper
experiments used a locally hosted vLLM server for training:

```bash
python train.py \
  --run-name diet_change_sac \
  --llm-provider vllm \
  --llm-model-participants YOUR_SERVED_MODEL \
  --llm-model-facilitator YOUR_SERVED_MODEL \
  --llm-model-stage YOUR_SERVED_MODEL \
  --llm-base-url http://127.0.0.1:8000/v1
```

Training writes checkpoints, logs, and test dialogue CSVs under
`experiments/diet_change_sac/`. With the default `--num-final-interactions 10`,
it also writes a final dialogue CSV under `data/generated_chats/`. Local
training requires the configured vLLM server and its compute resources.

Dialogue generation can use the same local vLLM server or a supported API
provider. For example, to regenerate with the Mistral API, set
`MISTRAL_API_KEY` in `.env` and run:

```bash
python regenerate.py \
  --checkpoint experiments/diet_change_sac/checkpoints/diet_change_sac_policy.pt \
  --output experiments/diet_change_sac/results/regenerated.csv \
  --llm-provider mistral \
  --llm-model-participants mistral-small-latest \
  --llm-model-facilitator mistral-small-latest \
  --llm-model-stage mistral-small-latest
```

API-backed generation can incur provider charges and may not reproduce the
exact model setting used in the paper. Use each benchmark script's `--help`
option for its expected inputs and outputs.

## Research Scope

The released prompt examples are synthetic and limited to diet-change and
eating-habit scenarios. The repository contains no clinical transcripts,
participant records, generated study dialogues, human annotations, or trained
checkpoints. Generated output should be treated as research simulation output,
not health guidance.

## Citation

You can cite like:

```tex
@inproceedings{abulimiti-etal-2026-reinforcement,
    title = "A Reinforcement Learning-Based Facilitator for Simulated Group Motivational Interviewing",
    author = "Abulimiti, Alafate  and
      Maraev, Vladislav  and
      Helme-Guizon, Agn{\`e}s  and
      Pelachaud, Catherine",
    editor = "Choi, Jinho D.  and
      Chen, Yun-Nung  and
      Funakoshi, Kotaro  and
      Emami, Ali",
    booktitle = "Proceedings of the 27th Annual Meeting of the Special Interest Group on Discourse and Dialogue",
    month = aug,
    year = "2026",
    address = "Atlanta, Georgia, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.sigdial-1.61/",
    pages = "871--890",
}
```

## License

The code and original synthetic prompt assets in this repository are released
under the MIT License. Separately downloaded resources remain subject to their
respective licenses.
