# Traffic flow app

A Streamlit app for exploring hourly traffic volume and predicting it from time and weather features. **Status: method prototype.**

## Read this first: about the data

The traffic records in `Data/merged_traffic.csv` come from a public highway dataset with hourly volume, weather and holiday fields (2012 to 2018, including US holidays). **It is not Nairobi data.** Every record shares one placeholder coordinate (central Nairobi), so the map and road-type views are illustrative only. Nothing in this app should be read as a statement about traffic in Nairobi or any other Kenyan city.

The prediction model is a pre-trained scikit-learn model saved in `Models/traffic_model.joblib`. The training code is not included in this repository, and no accuracy figures are published here.

## What it shows

- Exploration of traffic volume by hour, weather and holiday
- Predictions from the saved model for a chosen set of conditions
- A map view (illustrative, see above)

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## What would make it a real Nairobi project

Local traffic counts with real coordinates, a documented training notebook, and a held-out evaluation.
