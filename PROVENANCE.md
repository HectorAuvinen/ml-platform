# Source provenance

This monorepo collects source snapshots rather than rewriting the original Git
histories. Original repositories and their commit histories remain intact.

| Component | Origin | Source revision |
|---|---|---|
| Adapter experiments | HectorAuvinen/adapter_experiments | 800114d52b985fb7a6136e765a10db123fce7c33 (main) |
| CG4MCTG reproduction | HectorAuvinen/CG4MCTG | bad21bbb2d57a6b24b7aac0f143b09991beb9990 (reproduction_branch) |
| PEFT-MCTG | HectorAuvinen/peft_mctg | 2255569470da6a5c5d0c9c712150db755363810d (reproduction_branch) |
| PEFT API | HectorAuvinen/peft-app | 1683f1fd09f03ccdd7be65a9cbb2cf52d1abff13 (main) |
| Agent service | HectorAuvinen/agent-service | ec50112ff7e8ec77c6f90aa605e8386473bd93b9 (main) |

CG4MCTG is derived from [Zhong et al., ACL 2024](https://aclanthology.org/2024.acl-long.351/).
Both MCTG directories retain their original MIT license and citation information.
The original research is credited to its authors; Hector's experimental
extensions and service code are separate contributions. No blanket license is
asserted for components for which the source repository did not specify one.

- Adapter experiment code, configurations and notebooks are included; dataset caches,
  output directories and model weights are excluded.
- CG4MCTG baseline and PEFT-MCTG extensions use the original benchmark resources.
  Download test cases from the original public CG4MCTG repository as described below.
- Large PEFT-MCTG evaluation notebooks, thesis LaTeX drafts and generated results
  stay in the original repository. The thesis summary in the README is based on
  the abstract and conclusion in the `report` branch, a7e691861c116aebb1478f1ae40bec7af4ed022b.
- Agent-service source, migrations, tests, lockfile and Docker configuration are
  included; live homelab-specific scripts, deployment instructions and CI image
  publishing have not been copied. The public example defaults to local services.
- The PEFT API is an incomplete scaffold, not an ML inference implementation.

## Benchmark inputs

The benchmark fixture files and protocol submodule originate from the public
[CG4MCTG repository](https://github.com/tqzhong/CG4MCTG) and
[compmctg_protocols](https://github.com/Zhaoyi-Li21/compmctg_protocols).
Follow the original dataset terms. To reproduce the benchmark, clone the pinned
public source and copy `evaluation/test_cases/` to each MCTG experiment directory;
initialize the protocols submodules with `git submodule update --init`.
Large model checkpoints and external datasets are not included.

## Migration checks

Source syntax and service tests are checked separately; historical GPU
training/evaluation is not rerun by this migration.
