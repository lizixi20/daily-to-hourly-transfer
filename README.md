# Daily-to-hourly transfer improves global hourly flood prediction in ungauged basins

Companion code for *Daily-to-hourly transfer improves global hourly flood prediction in ungauged basins* by Zixi Li, Mahmut Tudaji, Yi Nan, Jiayin Xiao, Xiannan Wu and Fuqiang Tian. Version 1.0.0. MIT License.

The model transfers the evolving state of a daily rainfall–runoff network to hourly runoff predictions. A six-hourly update gives each target hour access to the most recent complete daily weather window. Six first-stage forecasts feed ten second-stage members. A seventeenth candidate multiplies the first-stage mean by 1.25 during teacher coverage. Validation data determine the final, signed ensemble weights. Hours without a valid calendar-day teacher state use the frozen hourly baseline.

## Installation and example

The example runs on a CPU. It was tested on x86-64 Linux with Python 3.12.13, PyTorch 2.7.1, NumPy 2.4.4 and SciPy 1.17.1. From the extracted directory, run the following commands in a Linux shell.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python example.py
```

The default example took about 9 seconds and used about 0.75 GiB of memory on an Intel Xeon Platinum 8368 with two PyTorch CPU threads. Dependency installation time depends mainly on the PyTorch download. The example runs offline after installation.

The example fits the transfer members on two synthetic basins, selects their weights on later hours from those basins, and predicts 96 hours at a third basin. The default budget is one epoch per trainable member, including precursor fits. Set `--epochs 50` to allow up to 50 epochs with early stopping after three successive epochs without improvement in median validation-basin NSE. The highest-scoring weights are retained. Use `--output DIRECTORY` to choose the output location.

| Output | Contents |
|---|---|
| `output/predictions.csv` | 96 rows for SYN-3. The columns give the local hour index, calendar-teacher coverage, generated runoff target, frozen hourly baseline and final transfer prediction. Runoff is in mm/h. |
| `output/ensemble_weights.csv` | 17 named candidates and their signed validation weights, summing to one. |

In the supplied example, 72 test hours have teacher coverage. In the other 24 hours the transfer prediction equals the hourly baseline. For a numerical check, the first test row is local hour 9360 with observed, baseline and transfer runoff of approximately 0.17675, 0.12501 and 0.20057 mm/h, respectively, in the tested environment.

## Example inputs

`synthetic.npz` contains three generated catchments with 395 complete local days each. `generate_synthetic.py` recreates its arrays with a fixed random seed. The upstream daily LSTM, hourly recurrence and readouts in `example.py` use seeded synthetic weights. They supply teacher states, a baseline prediction and recurrent features to the transfer model. The study used trained daily and multi-timescale networks at these interfaces.

| Array | Shape | Meaning |
|---|---|---|
| `weather` | 3 × 9,480 × 3 | Hourly precipitation (mm), potential evaporation (mm) and mean air temperature (°C), in that order. Index zero starts at local midnight. |
| `attributes` | 3 × 25 | Standardized synthetic catchment descriptors. The example maps column 13 (zero-based) to climatological annual runoff for the runoff-scale input. |
| `runoff` | 3 × 9,480 | Generated hourly runoff depth (mm/h). |
| `teacher_available` | 3 × 395 × 4 | Availability of the midnight, 06:00, 12:00 and 18:00 updates. The midnight anchor for array day j ends at the start of day j+1. |
| `partition` | 3 × 9,480 | 0 for history or unused targets, 1 for training, 2 for validation and 3 for testing. |

## Model interfaces

- `rolling.py` forms 366 consecutive 24-hour weather aggregates for each teacher update. Their precipitation and evaporation inputs are totals, and temperature is a mean. A frozen 256-unit LSTM returns h, c, Δh and Δc at the final daily step. The four PCA bases are fitted on covered training basin-days, using up to 65,536 days. Each component supplies 16 whitened coordinates with an eigenvalue floor of 0.01.
- `features.py` assembles the calendar anchor, rolling states, lagged teacher readouts and meteorological histories. For a 00:00 target the latest eligible phase is 18:00 on the previous day. The 01:00 target can use the window ending at midnight.
- `members.py` implements the neural member architectures and losses. `members.json` gives the configured widths, sampling strides, learning rates, initialization dependencies and candidate order.
- `transfer.py` fits the first stage, freezes its forecasts, fits the second stage and calibrates the combination. Calibration uses basin-normalized validation error matrices with equal basin weights. The nonnegative final prediction is in mm/h.

To use another frozen teacher and hourly baseline, adapt `example_inputs` in `example.py`. Supply the daily LSTM, its runoff readout and input scaling, and the hourly baseline's predictions, 256-dimensional penultimate representations, recurrent weights and pre-window hidden and cell states. The hourly adapter also uses the frozen output head and runoff scaling. Keep each basin's history contiguous on its local clock. Define the development and held-out basins before fitting the state projection, transfer members and ensemble weights.
