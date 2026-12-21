# Provenance

| Component | Origin | Revision |
|---|---|---|
| Adapter experiments | HectorAuvinen/adapter_experiments | 800114d52b985fb7a6136e765a10db123fce7c33 |
| CG4MCTG reproduction | HectorAuvinen/CG4MCTG | bad21bbb2d57a6b24b7aac0f143b09991beb9990 |
| PEFT-MCTG | HectorAuvinen/peft_mctg | 2255569470da6a5c5d0c9c712150db755363810d |
| PEFT API | HectorAuvinen/peft-app | 1683f1fd09f03ccdd7be65a9cbb2cf52d1abff13 |
| Agent service | HectorAuvinen/agent-service | ec50112ff7e8ec77c6f90aa605e8386473bd93b9 |

Thesis results: `peft_mctg/report`, a7e691861c116aebb1478f1ae40bec7af4ed022b.

CG4MCTG is derived from [Zhong et al., ACL 2024](https://aclanthology.org/2024.acl-long.351/).
Both MCTG components retain their [original](research/cg4mctg-baseline/LICENSE)
[MIT licenses](research/peft-mctg/LICENSE). Dataset terms apply independently.

## Benchmark inputs

```bash
git submodule update --init
```

Retrieve `evaluation/test_cases/` from the
[CG4MCTG source](https://github.com/tqzhong/CG4MCTG) and copy it into both MCTG
experiment directories. Download external datasets and model checkpoints as
specified by each experiment configuration. Generated caches, notebook outputs
and model weights are excluded from version control.
