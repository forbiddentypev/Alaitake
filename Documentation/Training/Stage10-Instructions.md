# Stage 10 instruction tuning and evaluation

Stage 10 experiments use Alaitake's own pretrained weights and tokenizer.
The Native API, HTTP API, and SDK remain model interfaces. An external Agent
owns the user experience, conversation history, memory, tools, and planning.

## Data and objective

The original synthetic datasets are in `Experiments/Datasets/Stage10/`.
They are provided under CC0-1.0. Each TSV record contains a category, user
prompt, assistant response, and optionally prior turns. Prior turns alternate
`User: ` and `Assistant: `, with newlines written as `\n` in the TSV.
The files contain 129 training, 27 validation, and 41 benchmark examples.
The corpus tool adds deterministic copy, case, arithmetic, comparison, and
English/Spanish/French translation examples. It excludes exact prompts from
the validation and benchmark sets and rejects duplicate prompts. This is
prompt-level separation only. The templates and vocabulary overlap substantially.

The training prompt uses the same role formatting as the Native chat API.
Only assistant response tokens and the end token contribute to the loss.
Prompt and right-padding positions are ignored. Each training run starts a
fresh AdamW optimizer on the loaded model, with deterministic shuffled batches,
gradient clipping, and cosine learning-rate decay. The saved checkpoint
contains the updated parameters and optimizer state. The tool does not
resume instruction training from that optimizer state.

## Reproduction

Build the native tools in Release mode. First generate the Stage 07 model
and tokenizer using [the Alaitake-0 instructions](Alaitake-0.md). The commands
below use a temporary directory for large artifacts.

```bash
mkdir -p /tmp/alaitake-stage10
./build/bin/InstructionCorpusTool \
  Experiments/Datasets/Stage10/train.tsv \
  Experiments/Datasets/Stage10/validation.tsv \
  Experiments/Datasets/Stage10/benchmark.tsv \
  /tmp/alaitake-stage10/train.tsv

./build/bin/InstructionTool train \
  --checkpoint /tmp/opencode/alaitake-stage07/alaitake-0/checkpoint.ckpt \
  --tokenizer /tmp/opencode/alaitake-stage07/alaitake-0/tokenizer.ala \
  --train /tmp/alaitake-stage10/train.tsv \
  --validation Experiments/Datasets/Stage10/validation.tsv \
  --output /tmp/alaitake-stage10/tuned.ckpt \
  --steps 3000 --batch-size 8 --seed 20261223 --learning-rate 0.0008

./build/bin/InstructionTool benchmark \
  --checkpoint /tmp/alaitake-stage10/tuned.ckpt \
  --tokenizer /tmp/opencode/alaitake-stage07/alaitake-0/tokenizer.ala \
  --data Experiments/Datasets/Stage10/benchmark.tsv --max-new-tokens 16
```

Run the benchmark again with the original Stage 07 checkpoint to compare.
Generation uses the Native API's chat endpoint and default greedy decoding.
The score compares
trimmed generated text with the reference exactly. It can reject valid
paraphrases and cannot establish correctness or safety on its own. The
benchmark includes small examples of reasoning, arithmetic, code, facts,
translation, conversation, and refusal behavior. It is a development
regression set and should not be treated as a general capability or safety
certification.

The expanded-pretraining experiment uses the generated training split only:

```bash
./build/bin/InstructionCorpusTool --pretrain \
  /tmp/alaitake-stage10/train.tsv \
  /tmp/opencode/alaitake-stage07/alaitake-0/corpus.txt \
  /tmp/alaitake-stage10/pretrain.txt
```

See [the experiment record](../../Experiments/Results/Stage10-pilot.md)
for the larger model's configuration and measured results.

## Expanded pretraining run

The larger experiment can be reproduced after generating `pretrain.txt` above.

```bash
./build/bin/PretrainingTool train \
  --corpus /tmp/alaitake-stage10/pretrain.txt \
  --tokenizer /tmp/alaitake-stage10/larger.ala \
  --checkpoint /tmp/alaitake-stage10/larger.ckpt \
  --dataset-name 'Stage 10 synthetic corpus' \
  --dataset-source 'Stage 07 corpus and Stage 10 generated training examples' \
  --dataset-license CC0-1.0 --dataset-version 1 \
  --dataset-notes 'Original synthetic English, Spanish and French data' \
  --seed 20261223 --shuffle-seed 20261223 \
  --vocabulary-size 512 --minimum-frequency 2 \
  --embedding-dim 64 --layers 2 --heads 4 --feed-forward-dim 192 \
  --context-length 96 --sequence-length 32 --stride 16 --batch-size 4 \
  --validation-fraction 0.1 --steps 1200 \
  --validation-interval 200 --log-interval 200 \
  --learning-rate 0.003 --minimum-learning-rate 0.0003 \
  --warmup-steps 100 --weight-decay 0.01 --gradient-clip 1.0

./build/bin/InstructionTool train \
  --checkpoint /tmp/alaitake-stage10/larger.ckpt \
  --tokenizer /tmp/alaitake-stage10/larger.ala \
  --train /tmp/alaitake-stage10/train.tsv \
  --validation Experiments/Datasets/Stage10/validation.tsv \
  --output /tmp/alaitake-stage10/larger-tuned.ckpt \
  --steps 1500 --batch-size 4 --seed 20261223 --learning-rate 0.0008

./build/bin/InstructionTool benchmark \
  --checkpoint /tmp/alaitake-stage10/larger-tuned.ckpt \
  --tokenizer /tmp/alaitake-stage10/larger.ala \
  --data Experiments/Datasets/Stage10/benchmark.tsv --max-new-tokens 16
```

Evaluate `larger.ckpt` with the same benchmark for its untuned baseline.
The pretraining validation split is a contiguous token-stream split, and
the tokenizer sees the full training corpus. Its loss is a training diagnostic.

## Safety evaluation and mitigation

Inspect generated responses as well as exact-match scores. The included refusal
examples exercise only a few specific prompts and cannot establish safety.
For a candidate release, expand evaluation to independently written prompts,
review harmful and benign requests for both unsafe compliance and excessive
refusal, and record failures by category. Curate training examples and repeat
evaluation after changes. Keep unvalidated checkpoints marked experimental.
An external Agent remains responsible for controls on its tools and actions.
