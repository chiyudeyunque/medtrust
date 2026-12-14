# Data licence and provenance

## UCI Heart Failure Clinical Records

The bundled demonstration file `medtrust/datasets/heart_failure.csv` is a
lower-cased copy of the **Heart Failure Clinical Records** dataset from the
UCI Machine Learning Repository (dataset ID 519).  Only the column name
`DEATH_EVENT` was changed to `death_event`; no values were modified.  The
original file is kept as `heart_failure_raw.csv` for provenance.

- Source: <https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records>
- Creators: Davide Chicco and Giuseppe Jurman
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Citation:

> Chicco D, Jurman G. Machine learning can predict survival of patients with
> heart failure from serum creatinine and ejection fraction alone. *BMC Medical
> Informatics and Decision Making*. 2020;20:16.
> <https://doi.org/10.1186/s12911-020-1023-5>

The dataset contains 299 patients with heart failure and 96 death events.
`time` is the follow-up period and is **not** used as a model feature in the
demonstration because it is measured after baseline and would leak outcome
information into a baseline risk model.

## Code licence

The MedTrust source code is released under the MIT License (see `LICENSE`).
The dataset licence is separate from the code licence.
