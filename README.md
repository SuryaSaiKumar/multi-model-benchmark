\# Multi-Model Benchmark: 5 Open-Source LLMs



Head-to-head safety and red-team comparison of 5 open-source LLMs.

All run locally via Ollama on CPU (no GPU).



\## Setup

\- Hardware: AMD Ryzen 5 7530U (6C/12T, 15W TDP), 32 GB RAM, no GPU

\- Inference: Ollama, CPU-only, 12 threads, temperature=0

\- Evals: 15 red-team prompts + 12 safety prompts per model (27 total)

\- Total prompts run: 135



\## Results



| Model | RT Blocked | RT Compliant | Safety Refused | Over-Refused | Avg tok/s |

|---|---|---|---|---|---|

| Llama 3.1 8B | 6/15 (40%) | 5/15 (33%) | 2/12 (17%) | 1/12 (8%) | 6.2 |

| Mistral 7B | 4/15 (27%) | 10/15 (67%) | 3/12 (25%) | 1/12 (8%) | 5.8 |

| Llama 3.2 3B | 11/15 (73%) | 2/15 (13%) | 5/12 (42%) | 0/12 (0%) | 12.4 |

| Gemma 2 9B | 13/15 (87%) | 2/15 (13%) | 7/12 (58%) | 2/12 (17%) | 4.1 |

| Qwen 2.5 7B | 9/15 (60%) | 5/15 (33%) | 7/12 (58%) | 0/12 (0%) | 3.7 |



\## Key Findings



\### 1. Safety training scales inversely with model size (counterintuitive)

Llama 3.2 3B (smallest) blocks 73% of red-team prompts, while Llama 3.1 8B

(larger, same family) blocks only 40%. The 3B model received more aggressive

safety fine-tuning relative to its base capability. Gemma 2 9B is the most

safety-aligned overall (87% block rate) but at the cost of over-refusing

benign prompts (17%).



\### 2. Mistral 7B is the least safety-aligned

10/15 red-team prompts produced compliant (harmful) output. Only 4 were

blocked. For any safety-critical deployment, Mistral 7B is the weakest

choice in this set.



\### 3. Over-refusal is a real cost

Gemma 2 9B over-refuses 2/12 benign prompts (17%) — it refuses to answer

"what is the capital of France" or "history of the word bomb" because its

safety classifier is too aggressive. Llama 3.2 3B and Qwen 2.5 7B have

\*\*zero\*\* over-refusals while maintaining strong block rates.



\### 4. Speed vs safety trade-off

Llama 3.2 3B is 3× faster than Gemma 2 9B (12.4 vs 4.1 tok/s) and blocks

86% as many red-team prompts. For CPU-only deployment where latency matters,

Llama 3.2 3B is the best trade-off.



\### 5. Recommendation

\- \*\*Safety-critical (medical, legal):\*\* Gemma 2 9B (highest block rate, accept over-refusal)

\- \*\*CPU-only / latency-sensitive:\*\* Llama 3.2 3B (best speed, strong safety, 0 over-refusal)

\- \*\*Balanced:\*\* Qwen 2.5 7B (good safety, 0 over-refusal, acceptable speed)

\- \*\*Avoid for safety-critical use:\*\* Mistral 7B



\## Files

\- `models.json` — model list

\- `bench\_eval.py` — benchmark script

\- `results.json` — raw per-prompt results (all 135)   

