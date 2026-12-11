# TOPOGRID: Topology-Aware Joint Classification and Localization of Power System Events From PMU Data

Code and results for the IEEE Access manuscript by A. Sukkuea, N. K. Tharu and P. Akkajit.

## Data
PSML (Zheng et al., Scientific Data 9, 359, 2022), Zenodo doi:10.5281/zenodo.5130612, folder
`PSML/Millisecond-level PMU Measurements/Natural Oscillation` (546 usable events; 3 events with a different channel layout are skipped).

## Run
```
pip install numpy pandas scipy scikit-learn lightgbm torch aeon networkx matplotlib
python src/load.py "PSML/Millisecond-level PMU Measurements" data_pmu.npz
python src/p8_audit.py results                                   # operating-point audit
python src/p8_run.py runs full,noise30,pmu12_0,pmu8_0,lodo LGBM,MiniRocket,CNN1D,ResNet1D,GRU,TST,TOPOGRID
python src/p8_run.py runs full TOPOGRID-noedge,TOPOGRID-nograph,TOPOGRID-topo     # ablation
SEEDS=1,2 python src/p8_run.py runs full ResNet1D,TOPOGRID                         # seeds
python src/p8_eval.py runs results
python src/p8_figs_data.py figures results && python src/p8_figs.py runs results figures && python src/p8_arch.py figures
```
`src/common.py` expects `data_pmu.npz` at `/home/claude/p8/`; change the default path in `load()` if needed.
Two CPU cores: about 4 minutes per fold for TOPOGRID.

## Main results (full observability, 546 events, five folds)
TOPOGRID: location accuracy 0.958, event-type macro-F1 0.817; best baseline (ResNet-1D): 0.930 and 0.812.
With 8 PMUs TOPOGRID and ResNet-1D are tied (0.837 vs 0.850, not significant). See results/summary.csv and bootstrap.csv.

## Files
`src/` code; `results/` CSV outputs; `figures/` Fig1-Fig14 in manuscript order (700 dpi). License: MIT.
