# Scoped originality and attribution review

Review date: 25 October 2026 (Asia/Calcutta).
Tracked starting revision: `520f9bf`.

## Result

No specific unattributed copied paper passage or distinctive copied code block
was established in the reviewed material. Attribution gaps were found and
addressed below. This is a limited source review, not a plagiarism certificate,
a similarity percentage, or proof of independent authorship for every line.

## Scope and method

- Inventoried 66 Python files across `src/`, `tests/` and four root scripts
  (5,401 lines before this review's docstring additions). Parsed application
  imports and inspected source/reference markers. This is not a line-by-line
  comparison of every file against all published code.
- Manually inspected the core PPO objective, rollout/GAE, actor/critic, scalar
  reference, tensor geometry and environment, benchmark implementation, selected
  GUI/utilities, README and the four existing project Markdown documents.
- Extracted and reviewed text from all 13 slides of
  `presentations/output/GPU_Robot_Training_Project.pptx`. Inspected attribution
  notes for slides 3, 8, 9, 11, 12 and 13. Checked the actual PPTX rather than
  relying only on its generation script.
- Checked algorithm descriptions against the PPO and GAE papers, Isaac Gym
  related work, OpenAI Spinning Up documentation and Farama time-limit guidance.
- Compared representative public Spinning Up and CleanRL PPO source sections
  with the local implementation, especially buffers, GAE and optimization:
  [Spinning Up source](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py),
  [CleanRL source](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py).
  These are review comparators, not a claim they were copied or originally used.
- Ran 12 quoted public-web queries using the title and distinctive short
  excerpts listed below. No specific exact-copy source was confirmed among the
  returned results. Search engines can broaden quoted queries, omit sources,
  or miss private/unindexed documents. This is not an exhaustive match search.
- Checked the saved pilot CSV against the presentation's rounded values and
  verified that its single-thread CPU and environment-only qualifications remain.
- Did not upload the repository or presentation to a third-party checking service.

## Findings

| Area | Finding | Action or remaining limitation |
| --- | --- | --- |
| PPO objective | Implements established PPO mathematics. Generic tensor operations and the same formula occur in many implementations. That similarity alone is not evidence of copied expression. | Added the PPO paper directly to `rl/ppo.py` and a central reference record. Do not claim invention of PPO. |
| GAE | Uses the established backward recurrence with this project's explicit pre-reset values and separate boundary masks. | Added the GAE paper and time-limit guidance to `rl/rollout.py`; added the GAE link beside architecture formulas. |
| Public PPO source comparison | Spinning Up uses a NumPy trajectory buffer and MPI machinery; the inspected CleanRL version uses Gymnasium CPU simulation and different rollout/update organization. The local code uses owned device tensors and a separate navigation backend. Standard formulas, initialization choices and API idioms overlap conceptually. | No distinctive copied block was established in the compared sections. Structural differences cannot prove every line's provenance. No unsupported claim of copying or independent authorship is made. |
| GPU-resident architecture | GPU simulation plus GPU policy training predates this project, including Isaac Gym. The original docs lacked an explicit related-work statement at this architectural explanation. | Added the Isaac Gym citation and contribution boundaries to the README and architecture. No Isaac Gym application import was present in the source import inventory. |
| Original presentation | PPO/GAE appear in the reference slide and methodology notes. Slides explain the project rather than reproducing a paper abstract. No paper figure is embedded in this PPTX. | The existing deck was inspected and left unchanged. Its visible GAE entry uses a shortened title; the notes give the full title. Before submission, use the full title and add Isaac Gym as related work if discussing that comparison. Visible source labels beside method/architecture content would improve attribution beyond notes and the final reference slide. |
| Benchmark evidence | Displayed measurements match the saved pilot after rounding and retain the selected single-thread CPU qualification. | Keep this qualification. The result does not establish multicore CPU or end-to-end training speedup. |
| Originality claims | Neither PPO nor GPU robot learning is a new method introduced here. The custom application and hardware-specific experiment form the defensible contribution. | Added an explicit statement of that boundary. A global novelty claim needs a wider literature review. |
| AI-assisted authorship | This conversation shows substantial AI assistance with implementation and presentation drafting. | Recorded that assistance. The repository cannot establish compliance with an unspecified university's authorship/disclosure rules. |

## Exact public-search queries

1. `"GPU-Accelerated Autonomous Robot Training and Simulation Platform"`
2. `"Independent scalar Python/NumPy correctness oracle"`
3. `"Fixed-size candidate generation advances the private RNG"`
4. `"A circular robot moves through a 2D world to reach a target"`
5. `"Clipped PPO update" "optimizer and minibatches"`
6. `"Owned, device-resident rollout storage"`
7. `"Sequential time recurrence" "every operation handles"`
8. `"Fixed-size candidate generation advances"`
9. `"Full-size reset candidates are generated every step"`
10. `"The collector copies borrowed environment results before the next mutation"`
11. `"Termination blocks bootstrap" "finite rollout"`
12. `"no host reads or environment loops"`

## Changes and verification

- Added `docs/references.md` and this report.
- Updated README and architecture attribution.
- Updated only module docstrings in `rl/ppo.py` and `rl/rollout.py`.
- Application behavior, models, environment/reward semantics, benchmarks and
  presentation files were not changed by this review.
- Compared Python syntax trees against the starting Git revision with only the
  module docstring removed. The executable syntax trees are identical.
- Checked local Markdown links and `git diff --check`.
- No training campaign, performance test or commit was performed for this review.

## Before academic submission

Use the institution's approved similarity checker on the final report/deck if
required. Review the actual matched passages and citations rather than treating
a percentage as proof of misconduct or originality. Private student submissions,
subscription databases and unindexed repositories were outside this review.

Keep full paper references, source citations near borrowed ideas, notices for
any reused code, and accurate descriptions of the team's and AI's contributions.
Changing words, variable names or titles merely to hide a source is not an
appropriate correction. No zero-plagiarism or fully-original-code guarantee is
made by this review.
