# Stock Price Forecasting with LSTM

This project forecasts a stock's daily closing price using a two-layer LSTM neural network. It pulls price history from Yahoo Finance, explores the data, and trains a model that learns from the previous 50 trading days to predict the next close.

The current dataset covers more than 3,800 trading days of Apple (AAPL) prices, but the download notebook works for any ticker.

## How it works

1. **Get the data.** `notebook/datav.ipynb` asks for a ticker and a start date, then downloads daily Open, High, Low, Close, and Volume data with `yfinance` and saves it to `notebook/dataVII.csv`.
2. **Explore it.** `notebook/EDA.ipynb` checks for missing values, looks for outliers with box plots, and reviews summary statistics.
3. **Train the model.** `notebook/MODELTRAINING.ipynb` does the forecasting:
   - Scales closing prices to a 0 to 1 range with `MinMaxScaler`
   - Splits the data by date, using the first 80% for training and the last 20% for testing, so the model never sees future prices while it learns
   - Turns the series into sliding 50-day windows
   - Trains a stacked LSTM for 30 epochs with the Adam optimizer and mean squared error loss
   - Plots predicted prices against actual prices on the test set

## Model architecture

| Layer | Details |
| --- | --- |
| LSTM | 50 units, returns sequences |
| Dropout | 20% |
| LSTM | 50 units |
| Dropout | 20% |
| Dense | 25 units |
| Dense | 1 unit, the predicted closing price |

## Project structure

```
mlProjects/
├── notebook/
│   ├── datav.ipynb            # downloads stock data from Yahoo Finance
│   ├── EDA.ipynb              # exploratory data analysis
│   ├── MODELTRAINING.ipynb    # LSTM training and evaluation
│   └── dataVII.csv            # downloaded AAPL price data
├── sec/
│   ├── components/
│   │   ├── data_ingestion.py       # reads raw data and writes train/test splits
│   │   ├── data_transformation.py  # imputing and scaling with scikit-learn
│   │   └── model.py                # model training module, in progress
│   ├── pipeline/
│   │   └── train_pipeline.py       # end-to-end training pipeline, in progress
│   ├── logger.py              # timestamped log files
│   ├── exception.py           # custom exceptions with file and line details
│   └── utils.py               # saves preprocessing objects
├── artifacts/                 # raw, train, and test CSVs from the pipeline
├── requirments.txt
└── setup.py
```

The notebooks hold the complete workflow. The `sec` package is a work in progress that moves the same steps into a modular pipeline with logging and error handling.

## Getting started

```bash
git clone https://github.com/sashwot/mlProjects.git
cd mlProjects
pip install -r requirments.txt
pip install tensorflow seaborn dill jupyter
jupyter notebook
```

Then run the notebooks in order: `datav.ipynb`, `EDA.ipynb`, and `MODELTRAINING.ipynb`.

## Tech stack

Python, TensorFlow and Keras, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, and yfinance

## Next steps

- Report RMSE and MAE on the test set and compare them with a naive baseline that predicts tomorrow's close is the same as today's
- Finish `model.py` and `train_pipeline.py` so the whole workflow runs from the command line
- Switch the pipeline's train/test split from random to date-based, matching the notebook
- Add features such as trading volume and moving averages, and try forecasting more than one day ahead

## Disclaimer

This is a learning project. It isn't financial advice, and its predictions shouldn't be used to make trading decisions.
