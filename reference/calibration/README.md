# Calibration repo, for reference

Copied from the original `calibration` repository so the port in `src/madcal/training/` can be
checked against it. Nothing imports these files; they depend on that repo's `functions/` and
`models_classes/` packages.

| Original | Port |
|---|---|
| `posthoc.py` `TemperatureHead`, `ATSHead`, `postHOC.trainloop` | `madcal.training.heads`, `madcal.training.loop` |
| `vae4llm.py` `VALM` (sampling at z, `sampleC=False`) | `madcal.training.heads.ViperHead`, `madcal.training.loop` |
| `llmLoader.py` `LLMloader.dataloader(tvt=True, seed=...)` | `madcal.training.data.passage_loaders` |
| `llmMeta.py` `posthoc`, `vae4llm`, `initializationScale` | `madcal.training.hyperparams` |
| `calibrationFunctions.py` `calibre4ECE` | `madcal.training.loop.selection_ece` |
| `miscellaneousFunctions.py` `set_seed` | `madcal.training.loop.set_seed` |
| `train_evaluate_seeds.py` | `madcal.training.seeds` |
