# Training Alaitake-0

Alaitake-0 is the first trained model produced by the Stage 06 training
pipeline. It is an architectural proof of concept: a small model trained from
random initialization on a small, self-authored synthetic corpus. It is not a
general-purpose assistant.

Raw training artifacts (corpus, tokenizer, checkpoint, per-step metrics) remain
outside Git. The configuration and measured results are recorded in
`Experiments/`, and the design rationale is recorded in
`Documentation/Decisions/0006-First-Trained-Model.md`.

## Dataset

The corpus is generated deterministically by the native C++ `DatasetTool`:

```bash
./build/bin/DatasetTool generate --output /tmp/opencode/alaitake-stage07/alaitake-0/corpus.txt --seed 20261223
```

| Property | Value |
|---|---|
| Name | Alaitake-0 Synthetic Corpus |
| Source | `Tools/DatasetTool.cpp`, original deterministic templates |
| License | CC0-1.0 |
| Version | 1 |
| Notes | Self-authored synthetic English corpus for Stage 07 |
| Generation seed | `20261223` |
| Bytes | `57,564` |
| Lines | `857` |
| Words | `10,098` |
| Documents | `1` |
| SHA-256 | `32d612905034f88811cf49f5ab8bdfd0f21ec8eaf5dbeeaaec3fe00b89843a0e` |

The corpus contains original templated English sentences about Alaitake, a
small fictional world, short dialogue pairs, and short fable lines. All text is
self-authored; no third-party corpus or pretrained weights are used.

The generator emits newline-separated lines in a single document. This keeps
the newline tokens in the encoded stream. `TextDataset::Load` splits documents
on blank lines, and `DataPipeline::Create` concatenates encoded documents
without inserting a separator, so future multi-document corpora must account
for document boundaries explicitly. This is recorded as a known data-pipeline
limitation below.

## Tokenizer

The tokenizer is trained on the corpus during the training command:

| Property | Value |
|---|---|
| Tokenizer | Byte-level BPE (`Tokenizer::TrainByteLevelBpe`) |
| Vocabulary size | `384` |
| Special tokens | 4 (`<pad>`, `<bos>`, `<eos>`, `<unk>`) |
| Initial byte tokens | 256 |
| BPE merges | 124 |
| Minimum pair frequency | 2 |
| Artifact size | `10,282` bytes |
| SHA-256 | `e95a35e331daf7779a0965f951f4e86a3bf8041f1a17ebee556ffd8b0a925b49` |

## Model Configuration

| Property | Value |
|---|---|
| Architecture | Decoder-only pre-normalization Transformer |
| Data type | Float32 |
| Positional encoding | Learned absolute |
| Feed-forward activation | GELU |
| Vocabulary size | `384` |
| Embedding dimension | `48` |
| Transformer layers | `2` |
| Attention heads | `4` |
| Feed-forward dimension | `128` |
| Context length | `64` |
| Layer-norm epsilon | `1e-5` |
| Initialization standard deviation | `0.02` |
| Initialization seed | `20261223` |
| Parameter count | `84,544` |

## Training Procedure

Training is performed by the native C++ `PretrainingTool`, which uses
`TextDataset`, `Tokenizer`, `DataPipeline`, `AlaitakeModel`, and `Trainer`:

```bash
./build/bin/PretrainingTool train \
  --corpus /tmp/opencode/alaitake-stage07/alaitake-0/corpus.txt \
  --tokenizer /tmp/opencode/alaitake-stage07/alaitake-0/tokenizer.ala \
  --checkpoint /tmp/opencode/alaitake-stage07/alaitake-0/checkpoint.ckpt \
  --metrics /tmp/opencode/alaitake-stage07/alaitake-0/training_metrics.csv \
  --validation-metrics /tmp/opencode/alaitake-stage07/alaitake-0/validation_metrics.csv \
  --summary /tmp/opencode/alaitake-stage07/alaitake-0/summary.txt \
  --seed 20261223 --shuffle-seed 20261223 \
  --vocabulary-size 384 --minimum-frequency 2 \
  --embedding-dim 48 --layers 2 --heads 4 --feed-forward-dim 128 \
  --context-length 64 --sequence-length 32 --stride 16 --batch-size 8 \
  --validation-fraction 0.1 --steps 600 \
  --validation-interval 50 --log-interval 50 \
  --learning-rate 0.003 --minimum-learning-rate 0.0003 \
  --warmup-steps 50 --weight-decay 0.01 --gradient-clip 1.0
```

| Setting | Value |
|---|---|
| Total tokens | `23,452` |
| Training tokens | `21,107` |
| Validation tokens | `2,345` |
| Training batches per epoch | `164` |
| Validation batches | `19` |
| Sequence length / stride | `32` / `16` |
| Batch size | `8` |
| Validation fraction | `0.1` |
| Optimization steps | `600` |
| Optimizer | AdamW (`beta1=0.9`, `beta2=0.999`, `eps=1e-8`, `weight_decay=0.01`) |
| Learning-rate schedule | Linear warmup `50` steps, cosine decay `0.003` to `0.0003` |
| Gradient clipping | Global norm `1.0` |
| Training wall time | `61.66` seconds on the verification host |
| Checkpoint size | `1,016,511` bytes |
| Checkpoint SHA-256 | `69667cbb2c1a222589158e7a1a883043953651f51e1f2e29a07ac6a581067a72` |

## Measured Results

Validation loss is token-weighted mean next-token cross-entropy over all
validation batches. The initial validation loss was `5.95428546`; after 600
steps the reloaded checkpoint evaluation measured:

| Metric | Value |
|---|---|
| Validation loss | `1.93012045728` |
| Validation accuracy (top-1 next token) | `0.637931034483` |
| Validation tokens evaluated | `4,640` |
| Validation batches | `19` |
| First logged training batch loss | `5.96229124069` |
| Final logged training batch loss | `0.591955065727` |
| Lowest logged training batch loss | `0.4660` |

Validation curve recorded every 50 steps (`Experiments/Results/Alaitake-0-validation-metrics.csv`):

| Step | Validation loss |
|---:|---:|
| 0 | 5.95428546 |
| 50 | 4.15579906 |
| 100 | 2.94732460 |
| 150 | 2.58282693 |
| 200 | 2.37146976 |
| 250 | 2.17612625 |
| 300 | 2.03348062 |
| 350 | 2.00400096 |
| 400 | 1.97972262 |
| 450 | 1.94885410 |
| 500 | 1.94223171 |
| 550 | 1.94567783 |
| 600 | 1.93012045 |

Training batch-loss milestones (full per-step values are in the out-of-tree
`training_metrics.csv`):

| Step | Learning rate | Batch loss | Gradient norm | Clipped |
|---:|---:|---:|---:|:---:|
| 50 | 0.00300000 | 4.07219696 | 1.22989616 | yes |
| 100 | 0.00294747 | 2.41860080 | 1.48281340 | yes |
| 150 | 0.00278984 | 2.08560872 | 1.84631865 | yes |
| 200 | 0.00253988 | 1.48914826 | 2.30983083 | yes |
| 250 | 0.00221782 | 1.22823107 | 2.34323032 | yes |
| 300 | 0.00184975 | 0.92438638 | 2.06384093 | yes |
| 350 | 0.00146551 | 0.76401925 | 2.00250984 | yes |
| 400 | 0.00109621 | 0.75632048 | 2.27105696 | yes |
| 450 | 0.00077178 | 0.63274115 | 1.74998169 | yes |
| 500 | 0.00051850 | 0.52339441 | 1.57673396 | yes |
| 550 | 0.00035688 | 0.48782137 | 1.57738820 | yes |
| 600 | 0.00030002 | 0.59195507 | 1.80744792 | yes |

Gradient norms over all 600 steps ranged from `0.7156` to `2.6873`, and
`572/600` (`95.3%`) of steps were clipped at the configured global norm of
`1.0`. Loss and gradient norms remained finite throughout.

## Checkpoint Restoration and Evaluation

Evaluation reloads the checkpoint through `Checkpoint::Load` and
`Checkpoint::RestoreModel`, then runs the inference `AlaitakeModel::Forward`
path through `EvaluateNextTokenPrediction`:

```bash
./build/bin/PretrainingTool evaluate \
  --checkpoint /tmp/opencode/alaitake-stage07/alaitake-0/checkpoint.ckpt \
  --tokenizer /tmp/opencode/alaitake-stage07/alaitake-0/tokenizer.ala \
  --corpus /tmp/opencode/alaitake-stage07/alaitake-0/corpus.txt \
  --sequence-length 32 --stride 16 --batch-size 8 \
  --validation-fraction 0.1 --shuffle-seed 20261223 \
  --prompt "Alaitake is" --prompt "The small model" \
  --prompt "The careful fox" --prompt "What does Alaitake learn?" \
  --prompt "One morning, the" --prompt "Checkpoints are saved"
```

The reloaded evaluation reproduced validation loss `1.93012045728` and top-1
accuracy `0.637931034483` over 4,640 tokens. The final training-path validation
CSV entry is `1.9301204517`; the ninth-decimal difference comes from the
inference evaluation's separate accumulation path. Prompt next-token predictions:

| Prompt | Predicted token ID | Decoded token |
|---|---:|---|
| `Alaitake is` | 284 | ` w` |
| `The small model` | 125 | `y` |
| `The careful fox` | 36 | ` ` |
| `What does Alaitake learn?` | 115 | `o` |
| `One morning, the` | 104 | `d` |
| `Checkpoints are saved` | 266 | ` a` |

## Generated Text

Greedy generation (`--temperature 0`) through the restored model and tokenizer:

- Prompt `Alaitake is`, 24 new tokens:
  `Alaitake is writen in C+++.` followed by `The language model generates te`
- Prompt `One morning, `, 32 new tokens:
  `One morning, reads a short book beside the old bridge.` followed by
  `The small model saves a carris`
- Prompt `The careful fox `, 32 new tokens:
  `The careful fox crosses the quiet river by the tall tree.` followed by
  `One morning, the warm fire climbuilimbef`

Sampling (`--temperature 0.8 --top-k 20 --seed 20261223 --samples 2`) from
prompt `The small model` produced:

- `The small modely, and language model keepdis witd apdd through the sriter`
- `The small modelesson, the Alaitake model froubyt teciwrittttth during`

The model learns spelling, punctuation, line structure, and fragments of the
synthetic sentence templates. It still produces malformed words and local
continuation errors, as expected for an 84k-parameter proof-of-concept model
trained on a small templated corpus.

## Diagnostics and Known Limitations

- **Numerical stability:** No non-finite losses or gradient norms occurred.
  Global-norm clipping was active on most steps and kept updates bounded.
- **Overfitting/generalization gap:** Final validation loss (`1.9301`) is much
  higher than the final training batch loss (`0.5920`). Some gap is expected
  because training loss is a single minibatch while validation is a full split,
  but the persistent gap and slow validation improvement after step 300 indicate
  partial memorization of the small template distribution.
- **Validation trend:** Validation loss decreased from `5.9543` to `1.9301`.
  The only uptick was `1.9422` to `1.9457` at step 550; loss then fell again at
  step 600. The curve is close to a plateau.
- **Data limitations:** The corpus is synthetically generated, English-only, and
  small (57.6 KiB, 857 lines, one document). The validation split is the final
  10% of the token stream, not a held-out set of unseen templates or documents.
  It therefore overstates generalization to natural language.
- **Document boundary handling:** `TextDataset::Load` splits on blank lines,
  while the generated corpus uses single newlines to keep newline tokens in the
  stream; it is loaded as one document. `DataPipeline::Create` concatenates
  encoded documents without adding a separator, so multi-document training
  requires explicit boundary handling in a future revision.
- **Inference path scope:** Stage 07 restores an `AlaitakeModel` from a
  checkpoint through `Checkpoint::RestoreModel` and runs `AlaitakeModel::Forward`
  directly. Stage 08 now provides the independent `AlaitakeRuntime` library
  with checkpoint loading, cached generation policies, and memory management;
  see `Documentation/Runtime/InferenceRuntime.md`. Alaitake-0's quality
  limitations remain unchanged by the runtime.

## Artifacts

All raw artifacts were written outside the repository during the recorded run:

| Artifact | Path in recorded run | SHA-256 |
|---|---|---|
| Corpus | `/tmp/opencode/alaitake-stage07/alaitake-0/corpus.txt` | `32d612905034f88811cf49f5ab8bdfd0f21ec8eaf5dbeeaaec3fe00b89843a0e` |
| Tokenizer | `/tmp/opencode/alaitake-stage07/alaitake-0/tokenizer.ala` | `e95a35e331daf7779a0965f951f4e86a3bf8041f1a17ebee556ffd8b0a925b49` |
| Checkpoint | `/tmp/opencode/alaitake-stage07/alaitake-0/checkpoint.ckpt` | `69667cbb2c1a222589158e7a1a883043953651f51e1f2e29a07ac6a581067a72` |
| Summary | `/tmp/opencode/alaitake-stage07/alaitake-0/summary.txt` | `bd5e425e75a7c4d7a53c2b0a87cae7be070081b66ac862a3f20f64fa41015956` |
