# Train Delay Predictor
**Try it here:** https://ml-train-delay-predictor-dgivwqfqk5uk6jhzvrhc73.streamlit.app

Predicts how late a running Indian train will be at its next station, using the
delay at the previous station plus fog and rain. It covers four trains:
12004, 12301, 12624 and 12951.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

## Results

Each model learned from trips in 2020-2024 and was checked on 2025.

| Model | Average error on 2025 |
|---|---|
| Decision tree | 6.67 min |
| **Random forest (used in the app)** | **6.53 min** |
| Gradient boosting | 6.74 min |
| LSTM | 6.57 min (6.35 to 6.57 with different random starts) |

The random forest was then tested on 2026 trips (January to August): average error
**6.24 minutes**, R2 **0.58**, and 93% of predictions within 15 minutes. Always
guessing the usual delay is wrong by 10.9 minutes.

## Limits

- It misses sudden big delays, and guesses too low when a train is many hours late.
- It only works for a train that is already running.
- Fog comes from the nearest airport with good data, which can be over 100 km away.
- Fog and rain are typed in by hand.
- This is a student project. Do not use it to plan a real journey.

## Files

- `clean_trains.py`, `clean_fog.py`, `join_data.py`: clean and join the data
- `train_tree.py`, `train_forest.py`, `train_boosting.py`, `train_lstm.py`: train the models (the LSTM also needs `tensorflow`)
- `app.py`: the web page

The raw files are too big for this repository, so the cleaning scripts need them
downloaded first. The training scripts only need `trains_final.csv`, which is included.

## Data credits

- Train running history: [yadavsaurabh/indian-railways-runs](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs) on Hugging Face, GPL-3.0. Cleaned and joined with weather here.
- Fog: airport weather reports from the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/), Iowa State University.
- Rain: [Weather data by Open-Meteo.com](https://open-meteo.com/), CC BY 4.0. Added up over 6 hours here.

This project is not connected to Indian Railways.
