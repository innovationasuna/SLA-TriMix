"""RoboSynChallenge stage 3: one SLA model per task, fine-tuned from the stage-2 weights on that task's real data only
(sla_robosynchallenge_real_<task>, ten configs).

Each config is sla_robosynchallenge_real10 (stage 2) with the data sources cut down to the one task; everything else,
including the normalization asset (sla_robosynchallenge_real10, the stage-2 statistics, not recomputed per task), is
the stage-2 object as is. The task list, dataset paths and stage-2 validation come from the SLA_MT_MANIFEST manifest,
read when the stage-2 module is imported; only the chosen task's dataset is opened when its config builds a loader.
Steps, save interval and the stage-2 params path are set on the command line by stage3_run.sh.
"""

import dataclasses

# Imported as a module: the external-config scanner registers only TrainConfig attributes and lists of them, so the
# stage-1 and stage-2 configs are not registered a second time from here (duplicate names abort config loading).
import openpi.external_config.train_robosynchallenge_real10 as _stage2


def _single_task(source):
    return dataclasses.replace(
        _stage2.real10_config,
        name=f"sla_robosynchallenge_real_{source.name}",
        # One source: the mixed sampler draws it with probability 1 whatever its stage-2 weight.
        data=dataclasses.replace(_stage2.real10_config.data, sources=(source,)),
    )


single_task_configs = [_single_task(source) for source in _stage2.real10_config.data.sources]
