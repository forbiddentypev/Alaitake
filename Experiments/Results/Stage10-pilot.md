# Stage 10 pilot

## Status

Instruction tuning and evaluation work end to end, but the pilot does not meet
Stage 10's practical general-purpose capability criterion. Keep Stage 10 open.

## Method

The [training guide](../../Documentation/Training/Stage10-Instructions.md)
describes the data and commands. The
[configuration](../Configurations/Stage10-pilot.conf) records seeds, data
hashes, model sizes, and training settings. Raw checkpoints and logs are kept
outside Git.

The first run fine-tuned Alaitake-0 on 849 synthetic examples. Validation used
27 separate prompts. The benchmark used the Native API with 41 prompts, greedy generation capped at
16 tokens, and whitespace-trimmed exact match. Benchmark prompts were excluded
from the expanded instruction data. The templates overlap, and the benchmark
is too small to support broad claims.

| Model | Validation loss | Validation token accuracy | Benchmark exact match |
|---|---:|---:|---:|
| Alaitake-0 | 8.50183 | 3.81% | 0/41 |
| Alaitake-0 instruction-tuned | 4.12723 | 37.62% | 3/41 |

The three matches were one instruction and two reasoning examples. The model
matched none of the mathematics, code, factuality, translation, conversation,
or refusal examples. Validation loss improved, but generated responses remain
unreliable. Refusal examples are training and regression examples only.
They provide no evidence of general safety.

## Larger experiment

The second model was initialized randomly and pretrained on the Stage 07
synthetic corpus plus Stage 10 training text. Its tokenizer was trained on that
text. It has 155,776 parameters. The pretraining validation split is a
contiguous token-stream split, not an independently sourced corpus. Its
validation metric is therefore not a measure of general language ability.

| Model | Instruction validation loss | Token accuracy | Benchmark exact match |
|---|---:|---:|---:|
| Larger pretrained | 6.73889 | 5.50% | 0/41 |
| Larger instruction-tuned | 2.82015 | 49.00% | 2/41 |

The larger tuned model matched one instruction and one reasoning example.
It matched none of the mathematics, code, factuality, translation,
conversation, or refusal examples. Its pretraining validation loss fell from
6.25417 to 3.23793 on the contiguous corpus split. Neither validation result
establishes practical language capability.

The larger tokenizer SHA-256 is
`f2f7950e233e36018725204fa158fcb4f50e5ad6c1b7497825a9b39de701db67`.
The pretrained checkpoint SHA-256 is
`405551603545c602590944ebf7d4e10e03f926e32d31c2386d9162468b8bd0e6`.
The tuned checkpoint SHA-256 is
`cbcdb16ccf418fcebfd6381c0fe0a1268f2b10b1dd1fc61374c4267b86b9a9ad`.
The Alaitake-0 tuned checkpoint SHA-256 is
`8cef92b2616ed9689a61248458a254644237f63d67b82076d12d716881726975`.

## Remaining work

Use a substantially more diverse, appropriately licensed corpus and
independently authored instruction and evaluation sets. Increase training
capacity and compute as resources permit. Evaluate factuality, coding,
mathematics, reasoning, multilingual and conversational behavior on broader
held-out tasks, including through the public interfaces. Review both unsafe
compliance and excessive refusal, curate failures, and repeat evaluation.
Stage 10 remains open until its practical capability criteria are met.
