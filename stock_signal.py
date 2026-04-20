import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# -----------------------------
# CONFIG
# -----------------------------
STOCK = "TATAMOTORS.NS"   # Change this later
DAYS = 60                 # How much history to fetch

# -----------------------------
# FETCH DATA
# -----------------------------
end_date = datetime.today()
start_date = end_date - timedelta(days=DAYS)

df = yf.download(STOCK, start=start_date, end=end_date)

if df.empty:
    print("No data fetched. Check stock symbol.")
    exit()

df = df[['Close', 'Volume']]

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------

# Price momentum (3-day return)
df['price_change_3d'] = df['Close'].pct_change(3)

# Volume moving average (10 days)
df['vol_avg_10d'] = df['Volume'].rolling(window=10).mean()

# Volume spike ratio
df['vol_spike'] = df['Volume'] / df['vol_avg_10d']

# -----------------------------
# SCORING LOGIC
# -----------------------------

def momentum_score(x):
    if x > 0.03:
        return 2
    elif x > 0:
        return 1
    elif x < -0.03:
        return -2
    elif x < 0:
        return -1
    else:
        return 0

def volume_score(x):
    if x > 1.5:
        return 2
    elif x > 1.2:
        return 1
    else:
        return 0

df['momentum_score'] = df['price_change_3d'].apply(momentum_score)
df['volume_score'] = df['vol_spike'].apply(volume_score)

df['total_score'] = df['momentum_score'] + df['volume_score']

# -----------------------------
# LATEST SIGNAL
# -----------------------------
latest = df.iloc[-1]

print("\n===== STOCK SIGNAL =====")
print(f"Stock: {STOCK}")
print(f"Date: {df.index[-1].date()}")
print(f"Close Price: {latest['Close']:.2f}")

print("\n--- Signals ---")
print(f"3-Day Price Change: {latest['price_change_3d']:.2%}")
print(f"Volume Spike Ratio: {latest['vol_spike']:.2f}")

print("\n--- Scores ---")
print(f"Momentum Score: {latest['momentum_score']}")
print(f"Volume Score: {latest['volume_score']}")
print(f"Total Score: {latest['total_score']}")

# -----------------------------
# DECISION
# -----------------------------
if latest['total_score'] >= 3:
    print("\n👉 SIGNAL: BUY")
elif latest['total_score'] <= -2:
    print("\n👉 SIGNAL: AVOID / BEARISH")
else:
    print("\n👉 SIGNAL: NO CLEAR ACTION")
