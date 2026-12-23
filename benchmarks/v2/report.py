import argparse
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, default=BASE_DIR, help='predicted_stock.csv가 있는 폴더')
args = parser.parse_args()

######################
# (1) Evaluation Function
######################
def range_loss(actual, low, high):
    """Pinball loss of the 10% and 90% quantiles, as a percentage of the price"""
    loss = 0
    for bound, q in ((low, 0.1), (high, 0.9)):
        error = (actual - bound) / actual
        loss += np.maximum(q * error, (q - 1) * error).mean()
    return loss * 100


def evaluate_predictions(data, target_columns, forecast_horizon):
    """
    This function compares actual vs. predicted values (7 trading days ahead)
    and computes various metrics such as MAE, MSE, RMSE, MAPE, and Accuracy.

    - MAE (Mean Absolute Error): Average absolute error between actual and predicted
      (lower is better, same unit as original data)
    - MSE (Mean Squared Error): Average of squared errors
      (lower is better)
    - RMSE (Root Mean Squared Error): Square root of MSE
      (lower is better, often used with MAE)
    - MAPE (Mean Absolute Percentage Error): Error as a percentage of the actual values
      (lower is better)
    - Accuracy (%): Computed as 100 - MAPE, serving as a simple accuracy measure
    - Naive MAPE (%): MAPE of simply assuming the price will not change.
      The model is only useful if its MAPE is lower than this.
    - Average Rise MAPE (%): MAPE of always assuming the average past rise
    - Direction Accuracy (%): How often the predicted up/down direction was right
    - Always Up Accuracy (%): Direction accuracy of always predicting a rise

    - Range Hit (%): How often the actual price fell inside the 80% range (ideal: 80)
    - Range Loss: Quality of the range, considering both width and hits (lower is better)
    - Fixed Range Loss: Range Loss of a range whose width never changes

    The file only contains the test period (never used for training).
    """

    metrics = []

    for col in target_columns:
        predicted_col = f'{col}_Predicted'
        actual_col = f'{col}_Actual'

        # Check if the columns exist
        if predicted_col not in data.columns or actual_col not in data.columns:
            print(f"Skipping {col}: Columns not found in data")
            continue

        # Retrieve predicted and actual values
        predicted = data[predicted_col]
        # Shift the actual values by forecast_horizon days
        # so that today's prediction aligns with actual values 7 days ahead
        actual = data[actual_col].shift(-forecast_horizon)

        # Use only valid (non-NaN) indices
        valid_idx = predicted.notna() & actual.notna()
        predicted = predicted[valid_idx]
        actual = actual[valid_idx]
        current = data.loc[valid_idx, actual_col]

        if len(predicted) == 0:
            print(f"Skipping {col}: No valid prediction/actual pairs.")
            continue

        # Calculate metrics
        mae = mean_absolute_error(actual, predicted)
        mse = mean_squared_error(actual, predicted)
        rmse = mse ** 0.5
        mape = (abs((actual - predicted) / actual).mean()) * 100
        accuracy = 100 - mape
        naive_mape = (abs((actual - current) / actual).mean()) * 100
        average_rise = data.loc[valid_idx, f'{col}_AverageRise']
        average_rise_mape = (abs((actual - average_rise) / actual).mean()) * 100
        direction_accuracy = ((predicted > current) == (actual > current)).mean() * 100
        always_up_accuracy = (actual > current).mean() * 100

        low, high, fixed_low, fixed_high = (
            data.loc[valid_idx, f'{col}_{name}'] for name in ('Low', 'High', 'FixedLow', 'FixedHigh'))

        metrics.append({
            'Stock': col,
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'MAPE (%)': mape,
            'Accuracy (%)': accuracy,
            'Naive MAPE (%)': naive_mape,
            'Average Rise MAPE (%)': average_rise_mape,
            'Direction Accuracy (%)': direction_accuracy,
            'Always Up Accuracy (%)': always_up_accuracy,
            'Range Hit (%)': actual.between(low, high).mean() * 100,
            'Range Loss': range_loss(actual, low, high),
            'Fixed Range Loss': range_loss(actual, fixed_low, fixed_high)
        })

    return pd.DataFrame(metrics)

###############################
# (2) Future Rise Analysis
###############################
def analyze_rise_predictions(data, target_columns):
    """
    This function looks at the last row of the DataFrame (most recent date),
    compares actual vs. predicted values, and calculates rise/fall information
    and the expected price change in percentage.
    """

    last_row = data.iloc[-1]
    results = []

    for col in target_columns:
        last_actual_price = last_row.get(f'{col}_Actual', np.nan)
        predicted_future_price = last_row.get(f'{col}_Predicted', np.nan)

        # Determine rise/fall and rise percentage
        if pd.notna(last_actual_price) and pd.notna(predicted_future_price):
            predicted_rise = predicted_future_price > last_actual_price
            expected_change = ((predicted_future_price - last_actual_price) / last_actual_price) * 100
        else:
            predicted_rise = np.nan
            expected_change = np.nan

        results.append({
            'Stock': col,
            'Last Actual Price': last_actual_price,
            'Predicted Future Price': predicted_future_price,
            'Range Low': last_row.get(f'{col}_Low', np.nan),
            'Range High': last_row.get(f'{col}_High', np.nan),
            'Predicted Rise': predicted_rise,
            'Expected Change (%)': expected_change
        })

    return pd.DataFrame(results)

#######################################
# (3) Buy/Sell Recommendation and Analysis
#######################################
def generate_recommendation(row):
    """
    Example logic:
    - (Predicted Rise == True) and (Expected Change > 0) => BUY
    - (Expected Change > 2) => STRONG BUY
    - Otherwise => SELL
    """
    expected_change = row.get('Expected Change (%)', 0)
    predicted_rise = row.get('Predicted Rise', False)

    if pd.isna(expected_change) or pd.isna(predicted_rise):
        return "No Data"

    if predicted_rise and expected_change > 0:
        if expected_change > 2:
            return "STRONG BUY"
        else:
            return "BUY"
    else:
        return "SELL"

def generate_analysis(row):
    """
    Provides a one-line comment for each entry.
    Stock: stock name
    Expected Change (%): predicted price change
    """
    stock_name = row['Stock']
    expected_change = row.get('Expected Change (%)', 0)
    predicted_rise = row.get('Predicted Rise', False)

    if pd.isna(expected_change) or pd.isna(predicted_rise):
        return f"{stock_name}: Not enough data"

    if predicted_rise:
        return f"{stock_name} is expected to rise by about {expected_change:.2f}%. Consider buying or holding."
    else:
        return f"{stock_name} is expected to fall by about {-expected_change:.2f}%. A cautious approach is recommended."

#######################
# (4) Main Code
#######################
# File path setting
predicted_file_path = args.out / 'predicted_stock.csv'

# 1) Load Data
data = pd.read_csv(predicted_file_path, parse_dates=['날짜'])

# 2) Target columns
target_columns = [
    'QQQ ETF'
]
forecast_horizon = 7  # predicting 7 trading days ahead

# 3) Evaluate predictions
evaluation_results = evaluate_predictions(data, target_columns, forecast_horizon)
print("============ Evaluation Results ============")
print(evaluation_results)

# 4) Analyze future rise
rise_results = analyze_rise_predictions(data, target_columns)
print("============ Rise Predictions ============")
print(rise_results)

# 5) Merge DataFrames (evaluation metrics + rise analysis)
final_results = pd.merge(evaluation_results, rise_results, on='Stock', how='outer')

# 6) Sort by expected change (descending order)
final_results = final_results.sort_values(by='Expected Change (%)', ascending=False)

# 7) Generate buy/sell recommendations and analysis
final_results['Recommendation'] = final_results.apply(generate_recommendation, axis=1)
final_results['Analysis'] = final_results.apply(generate_analysis, axis=1)

# Reorder columns
column_order = [
    'Stock',
    'MAE', 'MSE', 'RMSE', 'MAPE (%)', 'Accuracy (%)',
    'Naive MAPE (%)', 'Average Rise MAPE (%)', 'Direction Accuracy (%)', 'Always Up Accuracy (%)',
    'Range Hit (%)', 'Range Loss', 'Fixed Range Loss',
    'Last Actual Price', 'Predicted Future Price', 'Range Low', 'Range High', 'Predicted Rise', 'Expected Change (%)',
    'Recommendation', 'Analysis'
]
final_results = final_results[column_order]

# 8) Save final results to CSV
final_output_path = args.out / 'final_stock_analysis.csv'
final_results.to_csv(final_output_path, index=False, encoding='utf-8-sig')
print(f"\nFinal combined results saved to {final_output_path}\n")

# 9) Print final report
print("=============== Final Report ===============")
print(final_results.set_index('Stock').T.to_string())

# 10) Warn when the model is no better than simple baselines
baseline = final_results[['Naive MAPE (%)', 'Average Rise MAPE (%)']].min(axis=1)
for name in final_results.loc[final_results['MAPE (%)'] >= baseline, 'Stock']:
    print(f"\n[주의] {name}: 모델 오차가 단순 예측(가격 유지 또는 평균 상승)보다 작지 않습니다. "
          "위 추천을 신뢰할 수 없습니다.")
