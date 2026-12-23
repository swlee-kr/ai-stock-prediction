import argparse
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, LayerNormalization, MultiHeadAttention, Add, GlobalAveragePooling1D
)
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
import matplotlib
matplotlib.use('Agg')  # 창을 띄우지 않고 PNG 파일로 저장
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BASE_DIR = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--data', type=Path, default=BASE_DIR / 'total.csv')
parser.add_argument('--out', type=Path, default=BASE_DIR, help='결과를 저장할 폴더')
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(42)  # 실행할 때마다 같은 조건에서 비교하기 위함

# Transformer Encoder 정의
def transformer_encoder(inputs, num_heads, ff_dim, dropout=0.1):
    attention_output = MultiHeadAttention(num_heads=num_heads, key_dim=inputs.shape[-1])(inputs, inputs)
    attention_output = Dropout(dropout)(attention_output)
    attention_output = Add()([inputs, attention_output])
    attention_output = LayerNormalization(epsilon=1e-6)(attention_output)

    ffn = Dense(ff_dim, activation="relu")(attention_output)
    ffn = Dense(inputs.shape[-1])(ffn)
    ffn_output = Dropout(dropout)(ffn)
    ffn_output = Add()([attention_output, ffn_output])
    ffn_output = LayerNormalization(epsilon=1e-6)(ffn_output)

    return ffn_output

# Transformer 모델 정의
def build_transformer_with_two_inputs(stock_shape, econ_shape, num_heads, ff_dim, target_size):
    stock_inputs = Input(shape=stock_shape)
    stock_encoded = stock_inputs
    for _ in range(4):  # 4개의 Transformer Layer
        stock_encoded = transformer_encoder(stock_encoded, num_heads=num_heads, ff_dim=ff_dim)
    stock_encoded = Dense(64, activation="relu")(stock_encoded)

    econ_inputs = Input(shape=econ_shape)
    econ_encoded = econ_inputs
    for _ in range(4):  # 4개의 Transformer Layer
        econ_encoded = transformer_encoder(econ_encoded, num_heads=num_heads, ff_dim=ff_dim)
    econ_encoded = Dense(64, activation="relu")(econ_encoded)

    merged = Add()([stock_encoded, econ_encoded])
    merged = Dense(128, activation="relu")(merged)
    merged = Dropout(0.2)(merged)
    merged = GlobalAveragePooling1D()(merged)
    outputs = Dense(target_size)(merged)

    return Model(inputs=[stock_inputs, econ_inputs], outputs=outputs)

print("Loading data...")
data = pd.read_csv(args.data, parse_dates=['날짜'])
data.sort_values(by='날짜', inplace=True)

forecast_horizon = 7  # 예측 기간 (7거래일 후를 예측)

# target_columns = [
#     '애플', '마이크로소프트', '아마존', '구글 A', '구글 C',
#     '메타', '테슬라', '엔비디아', '페이팔', '어도비',
#     '넷플릭스', '컴캐스트', '펩시코', '인텔', '시스코',
#     '브로드컴', '텍사스 인스트루먼트', '퀄컴', '코스트코', '암젠'
# ]

target_columns = [
    'QQQ ETF'
]

economic_features = [
    '10년 기대 인플레이션율',
    '장단기 금리차',
    '기준금리',
    '미시간대 소비자 심리지수',
    '실업률',
    '2년 만기 미국 국채 수익률',
    '10년 만기 미국 국채 수익률',
    '금융스트레스지수',
    '소비자 물가지수',
    '30년 고정금리 모기지',
    '미국 달러 환율',
    '가계 부채 비율',
    'GDP 성장률',
    '나스닥 종합지수',
    'S&P 500 지수',
    '금 가격',
    '달러 인덱스',
    '나스닥 100',
    'S&P 500 ETF',
    # 'QQQ ETF',
    '러셀 2000 ETF',
    '다우 존스 ETF',
    'VIX 지수'
]

print("Handling missing values...")
# 뒤의 값으로 앞을 채우면(bfill) 미래 정보가 섞이므로 앞의 값으로만 채운다.
data = data[['날짜'] + target_columns + economic_features].ffill().dropna().reset_index(drop=True)

lookback = 90

print("Scaling data...")
train_size = int(len(data) * 0.8)
train_data = data.iloc[:train_size]

# 스케일러는 학습 구간에만 맞춘다. 전체에 맞추면 테스트 구간의 최고/최저가가 새어 들어간다.
stock_scaler = MinMaxScaler().fit(train_data[target_columns])
econ_scaler = MinMaxScaler().fit(train_data[economic_features])
stock_scaled = stock_scaler.transform(data[target_columns])
econ_scaled = econ_scaler.transform(data[economic_features])

# 기준일(오늘) i까지의 lookback일을 입력으로 받아 i + forecast_horizon일의 가격을 예측한다.
# 마지막 기준일은 데이터의 마지막 날이므로 아직 오지 않은 미래도 예측한다.
base_idx = np.arange(lookback - 1, len(data))
X_stock_full = np.stack([stock_scaled[i - lookback + 1:i + 1] for i in base_idx])
X_econ_full = np.stack([econ_scaled[i - lookback + 1:i + 1] for i in base_idx])

# 정답 날짜까지 학습 구간 안에 있는 샘플만 학습에 사용한다.
is_train = base_idx + forecast_horizon < train_size
X_stock_train = X_stock_full[is_train]
X_econ_train = X_econ_full[is_train]
y_train = stock_scaled[base_idx[is_train] + forecast_horizon]

print("Building Transformer model...")
stock_shape = (lookback, len(target_columns))
econ_shape = (lookback, len(economic_features))

model = build_transformer_with_two_inputs(stock_shape, econ_shape, num_heads=8, ff_dim=256, target_size=len(target_columns))
model.compile(optimizer=Adam(learning_rate=0.0001), loss='mse', metrics=['mae'])
model.summary()

print("Training model...")
history = model.fit([X_stock_train, X_econ_train], y_train, epochs=args.epochs, batch_size=32, verbose=2)

print("Performing full predictions...")
predicted_prices = model.predict([X_stock_full, X_econ_full], verbose=2)
predicted_prices_actual = stock_scaler.inverse_transform(predicted_prices)

# 날짜 = 기준일, Predicted = 기준일의 7거래일 뒤 예측가, Actual = 기준일의 실제가
result_data = pd.DataFrame({'날짜': data['날짜'].iloc[base_idx].dt.strftime('%Y-%m-%d').to_numpy()})
# 기준일이 테스트 구간에 있는 행만 성능 평가에 사용한다.
result_data['구간'] = np.where(base_idx >= train_size, 'test', 'train')
for idx, col in enumerate(target_columns):
    result_data[f'{col}_Predicted'] = predicted_prices_actual[:, idx]
    result_data[f'{col}_Actual'] = data[col].iloc[base_idx].to_numpy()

output_file_path = args.out / 'predicted_stock.csv'
result_data.to_csv(output_file_path, index=False, encoding='utf-8-sig')
print(f"Predictions saved to {output_file_path}")

plt.figure(figsize=(12, 6))
plt.plot(history.history['loss'], label='Train Loss')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig(args.out / 'training_loss.png', dpi=120)
plt.close()

for col in target_columns:
    plt.figure(figsize=(12, 6))
    plt.plot(pd.to_datetime(result_data['날짜']), result_data[f'{col}_Actual'], label='Actual (Today)', alpha=0.7)
    plt.plot(pd.to_datetime(result_data['날짜']), result_data[f'{col}_Predicted'], label='Predicted (7 trading days later)', alpha=0.7)
    plt.title(f'{col} - Actual(Today) vs Predicted(7 trading days later)')
    plt.xlabel('Date (Today)')
    plt.ylabel('Price')
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid()
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.gcf().autofmt_xdate()
    plt.savefig(args.out / f'prediction_{col}.png', dpi=120)
    plt.close()
