# Reference papers

This folder indexes the research ORAH builds on: agents that control robots through code, tools, and feedback. Each entry was checked against the paper's own arXiv abstract page (title, authors, year, license). PDFs are stored only when the arXiv page shows a Creative Commons license that allows redistribution (CC BY 4.0). Every other paper is linked only, because the default arXiv non-exclusive license does not allow redistribution.

Years are the arXiv first submission year. Author lists show the first author "et al." when there are more than three.

## Agentic harnesses for robots

| Title | Authors | Year | Link | Stored | Why it matters to ORAH |
|---|---|---|---|---|---|
| On Agentic Manipulation Policies (AMP1) | Omid Bagherieh et al. (includes Chen Chen) | 2026 | [arXiv 2611.09892](https://arxiv.org/abs/2611.09892), [project page](https://apple-aiml-research.github.io/ml-amp/) | Link only (arXiv non-exclusive license) | Closest relative: a reference harness where a general model drives arms directly. |
| VIA: Visual Interface Agent for Robot Control | Hengyuan Hu et al. | 2026 | [arXiv 2607.11119](https://arxiv.org/abs/2607.11119) | PDF, CC BY 4.0: [2026-via.pdf](2026-via.pdf) | Off the shelf coding agents operate real robots through a tool interface, as ORAH does over MCP. |
| RoboARCade: Benchmarking Agentic Robot Control | Satvik Sharma et al. | 2026 | [arXiv 2611.08209](https://arxiv.org/abs/2611.08209) | PDF, CC BY 4.0: [2026-roboarcade.pdf](2026-roboarcade.pdf) | Benchmark for agentic robot control; a model for the planned `orah eval`. |
| ManiAgent: An Agentic Framework for General Robotic Manipulation | Yi Yang et al. | 2025 | [arXiv 2510.11660](https://arxiv.org/abs/2510.11660) | Link only (arXiv non-exclusive license) | Multi agent manipulation pipeline; contrasts with ORAH's single agent plus critic design. |

## Code as policy

| Title | Authors | Year | Link | Stored | Why it matters to ORAH |
|---|---|---|---|---|---|
| Code as Policies: Language Model Programs for Embodied Control | Jacky Liang et al. | 2022 | [arXiv 2209.07753](https://arxiv.org/abs/2209.07753) | Link only (arXiv non-exclusive license) | Origin of having a model write robot programs, the basis of ORAH code execution. |
| CaP-X: A Framework for Benchmarking and Improving Coding Agents for Robot Manipulation | Letian Fu et al. | 2026 | [arXiv 2603.22435](https://arxiv.org/abs/2603.22435) | CC BY 4.0, link only: 34 MB | Measures frontier coding agents as manipulation policies; shows what scaffolding they need. |
| VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models | Wenlong Huang et al. | 2023 | [arXiv 2307.05973](https://arxiv.org/abs/2307.05973) | Link only (arXiv non-exclusive license) | Language to spatial targets via perception; informs the camera to motion path. |
| ProgPrompt: Generating Situated Robot Task Plans using Large Language Models | Ishika Singh et al. | 2022 | [arXiv 2209.11302](https://arxiv.org/abs/2209.11302) | Link only (arXiv non-exclusive license) | Programmatic prompts with assertions on world state; related to ORAH's checks before acting. |
| Self-Evolving Coding Agents: From Digital Programs to Physical-World Intelligence | Hongcheng Gao et al. | 2026 | [arXiv 2609.35432](https://arxiv.org/abs/2609.35432) | Link only (arXiv non-exclusive license) | Coding agents that improve their own programs; relevant to the skill library roadmap. |

## LLM planning and feedback

| Title | Authors | Year | Link | Stored | Why it matters to ORAH |
|---|---|---|---|---|---|
| Do As I Can, Not As I Say: Grounding Language in Robotic Affordances (SayCan) | Michael Ahn et al. | 2022 | [arXiv 2204.01691](https://arxiv.org/abs/2204.01691) | Link only (arXiv non-exclusive license) | Grounds model plans in what the robot can do, the idea behind ORAH's safety and path checks. |
| Inner Monologue: Embodied Reasoning through Planning with Language Models | Wenlong Huang et al. | 2022 | [arXiv 2207.05608](https://arxiv.org/abs/2207.05608) | Link only (arXiv non-exclusive license) | Closed loop feedback from scene and success detection; the pattern behind critic judging. |
| MobiAgent: Dual-Loop Recursive Policy Self-Improvement for Long-Horizon Mobile Manipulation | Chenzhi Liu et al. | 2026 | [arXiv 2610.03476](https://arxiv.org/abs/2610.03476) | Link only (arXiv non-exclusive license) | Inner and outer feedback loops for long horizon tasks; a reference for run level judging. |

## Skill libraries

| Title | Authors | Year | Link | Stored | Why it matters to ORAH |
|---|---|---|---|---|---|
| Voyager: An Open-Ended Embodied Agent with Large Language Models | Guanzhi Wang et al. | 2023 | [arXiv 2305.16291](https://arxiv.org/abs/2305.16291) | Link only (arXiv non-exclusive license) | Growing library of verified code skills; the model for ORAH's skill library. |

## Notes

- AMP1 (Apple) and VIA are the closest systems to ORAH. VIA's arXiv page lists no project page.
- CaP-X's arXiv page lists no project page; the PDF is CC BY 4.0 but 34 MB, so it is linked, not stored.
