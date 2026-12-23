"""개선 전 코드(benchmarks/before)의 성능 측정.

사용법: python benchmarks/measure_before.py {asis|holdout} total.csv 결과폴더 [epochs]
  asis    : 원본 predict.py -> report.py 흐름 그대로 (실행을 막는 부분만 치환)
  holdout : 같은 모델을 앞 80%로만 학습하고, 학습에 쓰지 않은 뒤 20%로 평가
"""
import hashlib, json, re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import tensorflow as tf

mode, csv, out = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 50
out.mkdir(parents=True, exist_ok=True)
BEFORE = Path(__file__).resolve().parent / "before"
SEED = 42
tf.keras.utils.set_random_seed(SEED)


def sub(src, old, new):
    assert src.count(old) == 1, f"치환 대상이 1개가 아님: {old!r}"
    return src.replace(old, new)


def load(name):
    src = (BEFORE / name).read_text(encoding="utf-8")
    src = sub(src, "from google.colab import drive\ndrive.mount('/content/drive')", "")
    return src.replace("/content/drive/My Drive/total.csv", str(csv)).replace(
        "/content/drive/My Drive", str(out))


src = load("predict.py")
# 최신 pandas에서 실행되도록 하는 치환 (계산 내용은 동일)
src = sub(src, "data.fillna(method='ffill', inplace=True)", "data = data.ffill()")
src = sub(src, "data.fillna(method='bfill', inplace=True)", "data = data.bfill()")
src = sub(src, "data = data.apply(pd.to_numeric, errors='coerce')",
          "_c = data.columns.drop('날짜'); data[_c] = data[_c].apply(pd.to_numeric, errors='coerce')")
src = sub(src, "epochs=50", f"epochs={epochs}").replace("verbose=1", "verbose=2")

if mode == "holdout":
    # 스케일러와 학습 모두 앞 80%만 사용. 정답(i+6)이 80% 안에 있는 샘플만 학습.
    src = sub(src, "stock_scaler.fit_transform(data[target_columns])",
              "stock_scaler.fit(train_data[target_columns]).transform(data[target_columns])")
    src = sub(src, "econ_scaler.fit_transform(data[economic_features])",
              "econ_scaler.fit(train_data[economic_features]).transform(data[economic_features])")
    src = sub(src, "for i in range(lookback, len(data_scaled) - forecast_horizon):",
              "for i in range(lookback, train_size - forecast_horizon + 1):")

g = {"__name__": "predict_before"}
exec(compile(src, "before/predict.py", "exec"), g)

# 입력은 i-1행까지, 정답은 i+6행
price = g["data"]["QQQ ETF"].to_numpy(float)
dates = g["data"]["날짜"].to_numpy()
pred = g["predicted_prices_actual"][:, 0]
i = np.arange(90, len(price))
keep = i + 6 < len(price)
if mode == "holdout":
    keep &= i >= g["train_size"]
i, p = i[keep], pred[keep]
actual, last = price[i + 6], price[i - 1]


def score(p):
    e = p - actual
    return {"MAE": float(np.abs(e).mean()), "RMSE": float((e ** 2).mean() ** .5),
            "MAPE_%": float(np.abs(e / actual).mean() * 100)}


moved = actual != last
result = {
    "mode": mode, "epochs": epochs, "seed": SEED, "samples": int(len(i)),
    "period": [str(dates[i[0]])[:10], str(dates[i[-1]])[:10]],
    "model": score(p), "naive_last_price": score(last),
    "direction_accuracy_%": float(((p > last) == (actual > last))[moved].mean() * 100),
    "always_up_accuracy_%": float((actual > last)[moved].mean() * 100),
    "final_train_loss": float(g["history"].history["loss"][-1]),
    "data_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
    "tensorflow": tf.__version__, "pandas": pd.__version__,
}
(out / f"{mode}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps(result, ensure_ascii=False, indent=2))
if mode == "asis":
    exec(compile(load("report.py"), "before/report.py", "exec"), {"__name__": "report_before"})
