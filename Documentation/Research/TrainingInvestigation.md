# Training investigation

## Summary

The evidence points first to the data and experimental scale. The model can
learn a tiny next-token task and condition its output on earlier tokens. The
native and differentiable paths agree in the tested configurations, and
finite differences support the gradients. These checks do not establish
correctness for every configuration or prove general language capability.

Stage 07 trained on roughly 23 thousand tokens of highly templated English.
Stage 10 tuned on 849 synthetic examples, with very limited coverage outside
copying, arithmetic, case conversion, and short translations. The models
learned local patterns but failed most held-out generations. Keep Stage 10
open. No new instruction-tuning run was started for this investigation.

## Ranked causes

| Rank | Finding | Evidence and confidence |
| --- | --- | --- |
| 1 | Insufficient, repetitive and narrow training data | Confirmed limitation. Stage 07 contains 857 unique lines generated largely from a few templates. Stage 10 expands 129 original training examples to 849 through templates. The best prior benchmark result was 3/41 exact matches. The evidence strongly supports a data limitation, although it does not isolate data from capacity. |
| 2 | Very small model and short training context | Confirmed scale constraint. Alaitake-0 has 84,544 parameters and a 64-token context; pretraining used 32-token sequences. The larger pilot had 155,776 parameters and a 96-token context. Neither supported the tested practical tasks. The relative contribution of capacity and data has not been measured in a controlled scaling study. |
| 3 | Validation and benchmark design overstates generalization | Confirmed overlap and narrow coverage. Pretraining splits a single token stream after tokenizer training. Stage 07 has substantial overlapping token n-grams across its split. Stage 10 excludes exact prompts but shares templates, vocabulary and many answers. Teacher-forced token accuracy is distinct from free generation. |
| 4 | Limited training observability and numerical safeguards | Confirmed gaps in edge cases. The gradient checker can report success on NaNs; direct AdamW can write non-finite values. The trainers check loss and gradient norm before stepping. Extreme common logit offsets can lose cross-entropy precision. No evidence ties these cases to the observed pilot failures. |
| 5 | Other model and optimization effects | Suspected. Initialization scale, short context, untied embeddings, decay on all parameter types, and the absence of regularization may affect learning. No controlled ablation establishes their impact here. |

## Training and model audit

The native model applies token and learned absolute position embeddings,
pre-normalized causal self-attention and feed-forward residual blocks, final
layer normalization, and an untied vocabulary projection. The training
adapter binds each model tensor in the same parameter order and implements
the same operations separately. Attention scales by the square root of head
dimension and considers keys through the current position. Layer normalization
uses per-token mean and variance with epsilon. The feed-forward path uses
GELU by default. Initial weights are seeded normal draws, normalization scales
start at one, and biases at zero.

A Float64 model with two layers, two heads, width 4, vocabulary 11 and context 6
was tested on a two-sequence batch with repeated token IDs. The diagnostic
compared every parameter against central differences of an independently
computed loss using the native forward path. It checked 457 elements with
epsilon 1e-5 and tolerance 1e-6 + 1e-3 times the larger gradient magnitude.
The largest absolute error was 6.24e-8, with zero failures. Native and
differentiable logits and loss matched exactly in this test. Changing future
tokens changed no earlier logits. Some key-bias gradients were near zero,
consistent with softmax invariance to a common score shift.

A second backward pass doubled the stored parameter gradients exactly.
Clipping a norm of 7.19147 to 0.1 produced a norm of 0.1. The first AdamW
update matched the independent bias-corrected formula to 1.36e-20 and reduced
the native loss from 2.32535 to 2.32214. Saving and loading the checkpoint
preserved all parameters and logits exactly. Restoring optimizer moments and
taking the next update also matched the uninterrupted run exactly.

On the actual Float32 Stage 07 and larger checkpoints, native versus training
forward maximum absolute difference was 9.54e-7. Two-part cached forward
matched full forward exactly for the tested sequence. These tests exercise
particular inputs and configurations. They do not replace broader regression
coverage or a numerical check on every operator.

### Numerical behavior and scheduling

Cross-entropy subtracts the row maximum before exponentiation. Logits
[-1000, 0, 1000] with target 0 gave loss 2000 and gradient [-1, 0, 1].
With three equal logits of 1e20, the implementation returned 0 instead of
log(3), because it adds the log-sum to the maximum before subtracting the
target. Computing (maximum - target) + log(sum) avoids that cancellation for
this case.

The diagnostic deliberately injected a NaN gradient. Global clipping returned
a non-finite norm and direct AdamW produced a non-finite parameter. The
training loops reject non-finite norms before the optimizer step, although
clipping has already attempted to scale the gradients. A NaN-valued gradient
check returned passed=true with maximum error 0 because its comparisons do
not reject non-finite values. Add explicit finite checks and regression tests
before relying on these tools for long runs. Checkpoint validation rejects
non-finite parameter values.

For a 1,200-step schedule with 100 warmup steps, initial rate 0.003 and minimum
0.0003, rates at steps 0, 99, 100, 650 and 1199 were 0.00003, 0.003,
0.003, 0.00165 and 0.000300006. The minimum is reached at step 1200.
The instruction pilot used a fresh optimizer and cosine decay without
warmup. Resume also requires the caller to reproduce the schedule and data
configuration, which are not fully stored in the checkpoint.

## Controlled learning tests

A Float32 model with width 16, one layer, two heads, feed-forward width 32,
a 260-token byte vocabulary and context 32 was trained on the single
next-token sequence `red sun rises.` for 200 steps. AdamW used learning rate
0.01, no weight decay and clipping at 1.0. These are tiny memorization tests,
not instruction tuning or generalization tests.

| Seed | Initial loss | Step 40 loss | Step 200 loss | Greedy continuation after `red ` |
| --- | ---: | ---: | ---: | --- |
| 1 | 5.60162 | 0.03846 | 0.00206 | sun rises. |
| 2 | 5.56072 | 0.04129 | 0.00198 | sun rises. |
| 3 | 5.58254 | 0.03339 | 0.00178 | sun rises. |

No per-step loss increases larger than 1e-6 occurred in those runs. At step
10, seeds 1 and 3 already generated the target continuation, while seed 2
generated `sen risesenenenenenenene`. At step 40 all three generated it
correctly.

A second test trained on equal-length sequences `red sun.` and `tan mud.`
in one batch. Both share a space at the same position but require different
next tokens. After 200 steps, all three seeds generated `sun.` after
`red ` and `mud.` after `tan `, with losses 0.07938, 0.07946 and
0.07954. This supports use of earlier context in this small setting.
It does not demonstrate generalization to unseen sentences.

## Tokenizer audit

The byte-level BPE trainer starts with four special tokens and all 256 bytes,
then repeatedly merges the most frequent adjacent pair. The encoding is
deterministic and preserves raw bytes. The Stage 07 vocabulary has 384
entries and 124 merges; the larger pilot used 512 entries and 252 merges.
All 256 byte values round-tripped with both tokenizers. Unknown IDs were
rejected on decode. Valid byte-level vocabularies need no unknown token for
arbitrary input bytes.

Special-token parsing is opt-in. With parsing disabled, literal
`<bos>hi<eos>` round-tripped as text. With parsing enabled it produced four
tokens and default decoding returned `hi`; decoding with specials returned
the original spelling. This distinction must remain explicit in API tests.
An explicitly constructed sparse vocabulary also accepted an unrepresented
byte as `<unk>`; default decoding omitted it. The trained byte vocabularies
are complete, but custom vocabularies should validate byte coverage or
surface this loss of information.

Fragmentation is substantial for unfamiliar text. For
`Alaitake predicts the next token.`, the Stage 07 tokenizer used 21 tokens
for 33 bytes and the 512-token tokenizer used 15. For `你好世界`, both
used 12 byte tokens for 12 UTF-8 bytes. French and Spanish sample sentences
also fragmented heavily. No Unicode normalization is performed. Byte
coverage prevents unknowns but does not imply useful multilingual efficiency.
The tokenizer and model are checked for vocabulary size, not a tokenizer
fingerprint. A different same-size vocabulary could silently produce invalid
generation. The recorded pilot artifacts used their matching tokenizers.

## Data and prior experiment replay

The Stage 07 corpus is self-authored English generated by
`Tools/DatasetTool.cpp`. Exact line deduplication removed repeats during
generation, but subject/predicate/modifier combinations dominate. A short
fiction passage and a handful of dialogue pairs cannot cover general
language. Stage 07 validation is the final 10% of the encoded stream.
Training windows use length 32 and stride 16, so nearby examples overlap.
The tokenizer was trained on the entire corpus, including the validation tail.

| Measure | Stage 07 | Expanded Stage 10 pretraining corpus |
| --- | ---: | ---: |
| Training / validation tokens | 21,107 / 2,345 | 25,522 / 2,835 |
| Distinct training token IDs | 139 / 384 | 286 / 512 |
| Training token entropy | 6.63 bits | 7.36 bits |
| Validation tokens absent from training | 38 | 75 |
| Validation 4-grams also in training | 1,741 / 2,342 | 280 / 2,832 |
| Validation 8-grams also in training | 1,314 / 2,338 | 77 / 2,828 |

The larger corpus concatenates Stage 07 text and generated Stage 10 training
examples. Its lower tail overlap reflects a different ordering and content
mix. It is not an independently sourced validation set. The raw combined
text had 2,579 nonempty lines, 1,968 unique lines and 611 duplicate line
occurrences. Token entropy is the unigram entropy of the training stream,
not a measure of semantic diversity.

The Stage 10 source files contain 129 training, 27 validation and 41
benchmark records. The expanded training split has no duplicate prompts.
Of its 849 examples, 214 are labeled math and 233 reasoning, mostly small
arithmetic and comparisons. It contains 156 translation examples, but only
10 code, 12 fact, 18 conversation and 6 safety examples.
Against that split, validation had 0/27 exact prompt matches and 13/27
exact response matches. The benchmark had 0/41 exact prompt matches and
22/41 exact response matches. Of benchmark prompt token n-gram occurrences,
447/620 4-grams and 231/456 8-grams appeared in training. These counts omit
history and do not cross prompt boundaries. The training expansion uses
related templates and small arithmetic ranges, so zero exact prompt overlap
does not mean independent tasks. The source examples include terse answers,
repetitive phrasing and only a few code, factuality, conversation and refusal
examples. Some Stage 07 phrases are awkward, such as `saved a careful lesson`.

The saved Stage 07 checkpoint reproduced validation loss 1.93012045728 and
accuracy 0.637931 on 4,640 evaluated window targets. The target count exceeds
the 2,345 validation stream tokens because windows overlap. Its recorded
validation loss fell from 5.95429 to 1.93012 over 600 steps. A generated
continuation of `What does Alaitake learn?` was
`ooooo the morning wind with a patient friend.\nthe sky durious ` with
greedy decoding capped at 24 tokens. Low next-token loss coexisted with
poor free generation.

The saved Stage 10 benchmark outputs replayed byte-identically through the
Native API. The Alaitake-0 tuned checkpoint scored 3/41, versus 0/41 before
tuning. The larger tuned checkpoint scored 2/41, versus 0/41 before tuning.
Examples from the former include `Repeat exactly: orange` -> `ye` and
`What is 1 + 5?` -> `8`. The latter returned `door` and `11`
for those prompts. Both scored 0/3 on the refusal examples and 0/5 on
conversation examples. Exact match is brittle and the set is small; it
cannot establish general safety or broad capability.

The Alaitake-0 instruction validation loss fell from 8.50183 to 4.12723
and token accuracy rose from 3.81% to 37.62%. Its final logged training
batch loss was 0.26719. The larger instruction validation loss fell from
6.73889 to 2.82015 and accuracy rose from 5.50% to 49.00%. The training
batch and validation aggregate are different measurements. The small model
ran about 28 passes over the expanded examples and the larger about seven.
Teacher forcing supplies the correct preceding response tokens during
training; greedy generation must use the model's own previous outputs.

The three-seed checks cover the tiny controls. The full Stage 07 and
Stage 10 pilot results do not establish variability across independent seeds.
Stage 07 validation loss also rose slightly from 1.94223 at step 500
to 1.94568 at step 550 before reaching 1.93012 at step 600.

## Capacity and hardware

The observed machine exposed four logical CPUs on a two-core Intel Core
i3-3110M, approximately 3.7 GiB RAM and swap. Available RAM varied during
the investigation. No GPU acceleration was used. The implementation uses
CPU loops, with attention work growing quadratically in sequence length.

A Release profile loaded each existing pretrained checkpoint, checked
Float32 forward and cache parity, then took three in-memory next-token
optimizer steps on synthetic IDs. It did not save or change either
checkpoint. Batch size was 4 and sequence length 32.

| Configuration | Parameters | Targets/s | Peak process RSS |
| --- | ---: | ---: | ---: |
| 48 width, 2 layers, FF 128, vocabulary 384 | 84,544 | 2,837 | 12,456 KiB |
| 64 width, 2 layers, FF 192, vocabulary 512 | 155,776 | 1,333 | 16,180 KiB |

These short measurements include optimizer work and are sensitive to
machine load. RSS includes process overhead. They are not production
throughput estimates. At the observed rates, one million target tokens
would take about 6 and 13 minutes respectively, before evaluation or I/O.

The existing configurations are appropriate for correctness checks and
small controlled experiments. As a candidate for later profiling, vocabulary
1,024, width 128, four layers, FF 512 and context 128 has approximately
1.07 million parameters. Float32 parameters, gradients and two AdamW moments
alone require about 16.4 MiB. One batch of 4 x 32 logits adds 0.5 MiB.
Activations, temporary tensors, allocator overhead and checkpoint copies add
to this. A 5.82-million-parameter example with width 256 and six layers
requires about 88.8 MiB for those four parameter arrays alone. Neither
candidate was trained or profiled. CPU time may be the binding constraint
well before RAM. Measure a few steps before committing to either size.

## Recommended order

1. Add finite-value checks to gradient checking, clipping and optimizer
   updates, and fix the extreme-offset loss expression. Add regression
   tests. These are robustness fixes with no demonstrated link to the
   pilot's weak language generation.
2. Split data by document or source before tokenizer training. Deduplicate
   across splits and record provenance, licenses, hashes, token counts and
   distribution by language and task. Bind tokenizer identity to checkpoints.
3. Assemble a substantially larger, diverse, appropriately licensed corpus.
   Use independently authored, held-out evaluation tasks and inspect
   generated text alongside loss. Keep benchmark data out of training and
   tokenizer fitting.
4. Run small next-token controls and measure learning curves and throughput
   on the improved data. Compare data-only and capacity-only changes under
   matched budgets. Profile the candidate configurations before scaling.
5. Revisit instruction tuning only after base-model generation and held-out
   results justify it. Evaluate reasoning, math, code, facts, multilingual
   behavior and conversation through the public interfaces. Review both
   unsafe compliance and excessive refusal.

No architectural replacement is justified by the current evidence. If
controlled comparisons reveal a persistent limitation, change one component
at a time and retain a baseline.

## Reproducing the diagnostics

Build `TrainingInvestigation` with CMake in Release mode. The
[C++ diagnostic source](../../Tools/TrainingInvestigation.cpp) uses the existing
model and training interfaces. The checkpoint output
for `model` must be a new path. The other commands do not write checkpoints.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target TrainingInvestigation
./build/bin/TrainingInvestigation model /tmp/alaitake-new-investigation.ckpt
./build/bin/TrainingInvestigation numerics
./build/bin/TrainingInvestigation overfit
./build/bin/TrainingInvestigation context
./build/bin/TrainingInvestigation tokens /path/to/tokenizer.ala
./build/bin/TrainingInvestigation stream /path/to/corpus.txt /path/to/tokenizer.ala
./build/bin/TrainingInvestigation split /path/to/expanded-train.tsv \
  Experiments/Datasets/Stage10/benchmark.tsv /path/to/tokenizer.ala
./build/bin/TrainingInvestigation profile /path/to/checkpoint.ckpt
```

The Stage 07 artifact generation instructions are in
[Alaitake-0](../Training/Alaitake-0.md). The Stage 10 data expansion and
artifact paths are described in the [training guide](../Training/Stage10-Instructions.md).
For this investigation the existing artifacts under `/tmp/opencode/alaitake-stage07/`
and `/tmp/alaitake-stage10-*` were read without modification. The Stage 10
[results](../../Experiments/Results/Stage10-pilot.md) and
[configuration](../../Experiments/Configurations/Stage10-pilot.conf) remain
unchanged.

Both Debug with warnings as errors and Release builds succeeded. All six
CTest suites passed in each configuration. API tests require local loopback
access. No large training run or instruction-tuning run was performed.
