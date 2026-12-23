# Global Weather Intelligence 🌍

**RNN vs GRU vs LSTM — predicting tomorrow's temperature direction for 104 cities worldwide**

Given the last 30 days of weather (9 variables) for any of 104 cities across 6 continents, will tomorrow be warmer than today? Three recurrent neural networks were trained from scratch on identical chronological splits and compared honestly — including a GRU the original brief did not ask for.

## Results (held-out test set, 59,696 sequences)

| Model | Test accuracy | F1 score | Parameters |
|---|---|---|---|
| Baseline (always "warmer") | 50.37% | — | — |
| Simple RNN (64 units) | 64.49% | 0.624 | 4,801 |
| LSTM (64 units) | 65.74% | 0.633 | 19,009 |
| **GRU (64 units)** | **66.02%** 🏆 | **0.636** | 14,465 |

The GRU won: its simpler two-gate design suited this data best, beating the LSTM with 24% fewer parameters. All three models beat the baseline by 14–16 points.

- Best city (GRU): **Amsterdam — 73.34%**
- Hardest cities (GRU): **Istanbul and Miami — tied at 61.15%**
- All three models correct together: 32,460 of 59,696 test days; all wrong: 14,421
- GRU led most months; LSTM took January, February and November

## Dataset (self-collected)

- **Source:** Open-Meteo archive API, collected city by city
- **104 cities, 6 continents, 11 years** (1 Jan 2015 – 31 Dec 2025)
- **417,872 rows** — 4,018 days per city, 0 missing values, 0 duplicates (validated)
- **9 daily variables:** mean / max / min temperature, precipitation, relative humidity, surface pressure, max wind speed, shortwave radiation, dew point

## Method

- Task: binary classification — tomorrow warmer than today, from a 30-day window
- Per-city chronological splits (no shuffling, no leakage): train 289,328 / validation 59,488 / test 59,696 sequences
- Per-city scaling using training years only
- Same training setup for all three models: seed 42, Adam, batch size 256, up to 15 epochs, early stopping on validation loss (patience 3), best-epoch checkpointing
- Trained on CPU, one model at a time, each best model downloaded immediately after training

## Live demo

The interactive demo runs the trained GRU **live in the browser** — pick any of the 104 cities, see its last 30 days, and move the temperature/humidity sliders to watch the prediction change. Browser inference was verified against the trained model (error < 0.000001).

## Repository contents

- `global_weather_intelligence.ipynb` — full notebook: collection, validation, preparation, training, analysis
- `city_data_backup.zip` — the 104-city dataset (417,872 rows)
- `rnn_best.keras`, `gru_best.keras`, `lstm_best.keras` — best-epoch model weights
- `index.html` — the live demo (single file, weights embedded)
- `results_summary.json`, `per_city_accuracy.csv`, `monthly_accuracy.csv`, `test_predictions.csv`
- `fig_accuracy.png`, `fig_val_loss.png`

## Author

**Muhammad Kaif** — SU92-BSCSM-F23-690
BSCS, Superior University · Deep Learning, Assignment 3 Part (B)
GitHub: [kaiffy12](https://github.com/kaiffy12)
