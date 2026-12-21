# Datasheet: diabetic_data.csv

| Item | Value |
|---|---|
| Name | Diabetes 130-US Hospitals for Years 1999-2008 |
| Source | UCI Machine Learning Repository (Clore, Cios, DeShazo and Strack, 2014), https://doi.org/10.24432/C5230J; study: Strack et al. (2014), BioMed Research International |
| Licence | CC BY 4.0 (sharing and adaptation allowed with credit); de-identified |
| File | `data/raw/diabetic_data.csv`, supplied with the brief; ID tables in `data/reference/IDS_mapping.csv` |
| Size | 101,766 encounters, 49 columns, 71,518 patients |
| Target | `readmitted`: `<30` = 1 (11,357 encounters, 11.2 %); `>30` and `NO` = 0 |
| Missing values | written `?` (e.g. weight 96.9 %, payer code 39.6 %, medical specialty); `None` in the lab fields means "not tested", a real category |
| Exclusions | expired or hospice discharges (IDs 11, 13, 14, 19, 20, 21): 2,423 encounters; 99,343 modelling encounters remain |
| Split | patient-aware, seed 42 (`results/split_assignment.csv`): 69,538 train, 14,899 validation, 14,906 test encounters; no patient in two sets |
| Folds | five patient-grouped training folds (`results/training_folds.csv`), shared by the Data Science track |
| Time | no dates; rows are sorted by patient and are in time order within a patient |
| Sensitive fields | race and gender: never model inputs, used only for the fairness checks |
