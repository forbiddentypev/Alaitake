# Controlled pretraining plan

## Status

This is a proposal. No controlled pretraining runs have been started. The
Stage 07 and Stage 10 checkpoints and results remain unchanged. The purpose is
to separate the effects of data quantity, data diversity and model capacity
before deciding whether to resume instruction tuning.

## Numerical foundation

The confirmed edge cases in the [training investigation](TrainingInvestigation.md)
were addressed in the working tree.

- Cross-entropy computes the log-sum term after subtracting the target from
  the maximum, preserving small losses for large common logit offsets.
- Gradient checking rejects non-finite losses, perturbations and gradients.
- Global clipping rejects non-finite norms before changing gradients.
- AdamW validates every proposed update before changing any parameter or
  moment. Non-finite inputs and values outside the parameter precision fail
  without a partial update.

Regression tests cover the large-offset loss and gradient, non-finite analytic
and perturbed losses, invalid gradients, clipping without mutation, and
atomic optimizer rejection including a Float32 overflow. Debug and Release
CTest suites each passed all six suites. The C++ diagnostic tool also passed
its full-model finite-difference and checkpoint-resume checks after the fixes.
The investigation records the earlier behavior. Running its `numerics`
diagnostic now shows the corrected loss and rejection of invalid values.

## Questions and controls

1. Does a larger unique training set help at a fixed number of target tokens?
2. Does a more diverse set help at the same unique-token count?
3. Does the larger model improve held-out loss and generated text at the same
   target-token budget, and at what CPU cost?

Use a 2 x 2 x 2 design. Every model starts from random initialization. Hold the
tokenizer, context length, sequence length, batch size, optimizer, schedule,
evaluation set and decoding settings constant. Record the exact configuration,
seed, data hashes, source licenses and measured wall time for every run.

| Factor | Level A | Level B |
| --- | --- | --- |
| Unique training tokens | 8,192 | 24,576 |
| Diversity | Narrative prose from multiple sources | Balanced narrative, explanatory prose, dialogue and technical prose |
| Model | Width 48, 2 layers, 4 heads, FF 128 | Width 64, 2 layers, 4 heads, FF 192 |

Both models use vocabulary 512, context 96, Float32 and the current
architecture. These configurations have 98,496 and 155,776 parameters,
respectively. The smaller model differs from the measured Stage 07 model
because vocabulary and context are held equal. This experiment estimates
capacity effects under equal token budgets. It does not equalize FLOPs.
Report elapsed time and target tokens per second alongside quality.
Unique training tokens here means token positions in the deduplicated
corpus before repeated sampling, not distinct vocabulary IDs.

For each diversity level, select the smaller set as a nested subset of the
larger one. Match token counts across diversity levels within 2% and record
actual counts. Keep language fixed to English for this comparison. A later
multilingual study would need its own language-balanced splits. Use multiple
independent sources in each domain and record domain proportions, document
counts and duplicate rates. Avoid generated template combinations as a
substitute for source diversity.

## Data preparation

1. Collect original or appropriately licensed material and record provenance.
   Split by source or document before fitting a tokenizer. Reserve independent
   validation and final evaluation documents, targeting at least 4,096 tokens
   each if available. Keep these sets fixed across all cells.
2. Deduplicate exact and near-duplicate documents across splits. Review
   suspicious matches and record exclusions. Preserve document boundaries
   with explicit separators or reset windows at boundaries.
3. Train one byte-level BPE tokenizer on a fixed, training-only calibration
   subset shared by all cells. Record its hash and coverage. The tokenizer
   must never see validation or final evaluation text. Count its calibration
   data separately from model-training tokens.
4. Write immutable manifests with document IDs, hashes, split, domain, license,
   token counts and tokenizer hash. Check that training windows cannot cross
   into validation or between documents. The current DataPipeline splits one
   stream, so independent split loading and boundary-aware windows must be
   implemented and tested before running this design.
5. Create a separate fixed set of natural-text prefix/continuation pairs from
   held-out sources. Store prompts and references outside the training data
   and tokenizer calibration set. Reserve a final set for one evaluation
   after selecting a configuration.

## Budget and run order

Start with a dry validation of manifests and a three-step profiling run on
new temporary paths. Record peak RSS and time. Stop if the data boundaries
or numerical checks fail.

The proposed screening pass uses the four data cells with the smaller model,
one seed and 24,576 target tokens per cell. With batch 4 and sequence length
32, this is 192 optimizer steps per cell and 98,304 target tokens in total.
It checks data handling and resource estimates. Its scores are exploratory.

If the screening pass is useful, the main comparison uses all eight cells
and seeds 11, 22 and 33. Each run receives 98,304 target tokens, or 768 steps
with batch 4 and length 32. The budget is approximately 12 passes over 8,192
unique tokens or four over 24,576, before boundary and batching effects.
Use the same sampled-target budget in each cell and report actual unique
and repeated targets. Fix a 38-step warmup, cosine decay from 0.003 to
0.0003, AdamW weight decay 0.01 and global clipping at 1.0. Record any dropped
or padded targets. Do not reuse optimizer state across runs.

The main comparison totals 24 runs and 2,359,296 target tokens. The screening
pass is additional. Do not launch it until the manifests, preflight profile
and budget have been reviewed. Stop a run on non-finite loss, gradients or
updates, memory pressure, or a budget overrun. Save new checkpoints under
unique run IDs and never overwrite earlier artifacts.

## Evaluation

Evaluate at initialization and fixed token intervals, using the same held-out
windows for every cell. Report token-weighted cross-entropy, perplexity
`exp(loss)` when finite, next-token accuracy and per-domain results. Report
training and validation curves with token counts, clipped-step fraction,
gradient norms, throughput and peak RSS.

At the same intervals, generate from a fixed set of held-out natural-text
prefixes with greedy decoding, a fixed 32-token limit and identical stop
rules. Record every output and stop reason. Measure exact continuation match
as a strict diagnostic, empty or repeated outputs, and distinct generated
n-grams. Have a reviewer score a blinded sample for coherence, fluency and
relevance on a 0–2 scale per dimension, retaining examples of failures.
Report sample counts and per-domain breakdowns. These measures describe
completion quality and cannot certify general instruction following.

Compare matched cells by seed and report the median and range across seeds.
Inspect whether gains are consistent across held-out domains and generated
text. A loss improvement without better generation is insufficient to advance.
Keep the final evaluation set untouched until a configuration is selected.

## Resource estimates

The observed machine has four logical CPUs, two physical cores and about
3.7 GiB RAM. No GPU is required. After the numerical fixes, three-step
Release profiles at batch 4 and length 32 measured approximately 1,926
targets/s and 12,284 KiB peak RSS for the 84,544-parameter checkpoint, and
1,142 targets/s and 16,116 KiB for the 155,776-parameter checkpoint. These
short synthetic profiles include optimizer updates and are sensitive to load.
The proposed smaller model has a different vocabulary and needs profiling.

Float32 parameters, gradients and two AdamW moments require approximately
1.50 MiB and 2.38 MiB for the proposed models. A batch of 4 x 32 x 512
Float32 logits adds 0.25 MiB per tensor. Activations, graph intermediates,
temporary buffers, checkpoint serialization and the process add overhead.
Measure actual peak RSS before starting any run.

At the measured rates, the main comparison would take roughly 28 minutes
of update time. Allow additional time for the wider vocabulary of the smaller
model, evaluation, checkpoint I/O and machine load. Treat 30–90 minutes as a
planning range, not a guarantee. The screening pass is approximately one to
two minutes of update time. Re-estimate after the preflight and stop if
the available RAM or time budget is insufficient.

No architectural change is proposed. Review results before deciding whether
to expand the corpus, optimize CPU execution or profile a larger model.
