import pandas as pd
import numpy as np
import logging
from scipy.signal import argrelextrema

# Thiết lập logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('rsi_divergence_min_3_periods.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

def calculate_rsi(data, period=14):
    """Tính RSI cho dữ liệu giá."""
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_rsi_divergence_defined(
    data,
    period=14,
    overbought=65,
    oversold=35,
    neutral=50,
    long_neutral_upper=60,
    short_neutral_lower=40,
    strong_slope_threshold=0.05,  # Sửa: Giảm từ 0.08 xuống 0.05
    persistence_threshold=2,
    momentum_period=5,
    divergence_lookback=20,
    failure_swing_threshold=5,
    divergence_depth_threshold=0.02,  # Sửa: Giảm từ 0.03 xuống 0.02
    min_divergence_periods=3,
    external_signal=None
):
    """Xác nhận tín hiệu Long/Short từ nguồn khác dựa trên RSI chuyên sâu với phân kỳ tối thiểu 3 kỳ.
    Hàm không tạo tín hiệu Long/Short mà chỉ đánh giá tín hiệu đầu vào, gợi ý mức độ xác nhận (Mạnh/Trung tính/Không nên) và lý do.

    Args:
        data (pd.DataFrame): Dữ liệu với các cột ['Date', 'Close'].
        period (int): Chu kỳ tính RSI (mặc định 14).
        overbought (float): Ngưỡng quá mua (mặc định 65).
        oversold (float): Ngưỡng quá bán (mặc định 35).
        neutral (float): Ngưỡng trung tính (mặc định 50).
        long_neutral_upper (float): Giới hạn trên vùng trung tính cho Long (mặc định 60).
        short_neutral_lower (float): Giới hạn dưới vùng trung tính cho Short (mặc định 40).
        strong_slope_threshold (float): Ngưỡng độ dốc RSI cho tín hiệu mạnh (mặc định 0.05).
        persistence_threshold (int): Số kỳ liên tục trong vùng quá mua/bán (mặc định 2).
        momentum_period (int): Chu kỳ tính momentum RSI (mặc định 5).
        divergence_lookback (int): Số kỳ nhìn lại để tìm phân kỳ (mặc định 20).
        failure_swing_threshold (int): Số kỳ nhìn lại để tìm failure swings (mặc định 5).
        divergence_depth_threshold (float): Ngưỡng độ sâu phân kỳ (mặc định 0.02).
        min_divergence_periods (int): Số kỳ tối thiểu giữa đáy/đỉnh giá và RSI (mặc định 3).
        external_signal (pd.Series): Series chứa tín hiệu Long/Short từ nguồn khác (mặc định None).

    Returns:
        pd.DataFrame: DataFrame chứa các cột ['Date', 'Close', 'RSI', 'Confirmation', 'Confirmation_Strength', 
                                             'Region', 'Confirmation_Reasons', 'Divergence', 
                                             'Divergence_Depth', 'Persistence', 'Momentum', 
                                             'Failure_Swing', 'Trend_Strength'].
    """
    logger.info("Bắt đầu xác nhận tín hiệu RSI với phân kỳ tối thiểu 3 kỳ")

    # Kiểm tra dữ liệu đầu vào
    if not all(col in data.columns for col in ['Date', 'Close']):
        logger.error("Dữ liệu đầu vào thiếu cột 'Date' hoặc 'Close'")
        raise ValueError("Dữ liệu đầu vào phải chứa cột 'Date' và 'Close'")
    if external_signal is not None and len(external_signal) != len(data):
        logger.error("Độ dài external_signal không khớp với dữ liệu")
        raise ValueError("external_signal phải có cùng độ dài với data")
    
    # Tính RSI
    rsi = calculate_rsi(data, period)
    
    # Khởi tạo các mảng kết quả
    confirmations = ['Not Recommended'] * len(data)
    confirmation_strengths = ['None'] * len(data)
    regions = ['Neutral'] * len(data)
    confirmation_reasons = [[] for _ in range(len(data))]
    divergence = [None] * len(data)
    divergence_depth = [0.0] * len(data)
    persistence = [0] * len(data)
    rsi_momentum = [0.0] * len(data)
    failure_swing = [None] * len(data)
    trend_strength = ['Neutral'] * len(data)

    # Tính độ dốc RSI
    rsi_slope = rsi.diff().rolling(window=5).mean()
    
    # Tính momentum RSI
    rsi_momentum = rsi.diff(periods=momentum_period)
    
    # Xác định vùng RSI
    for i in range(len(data)):
        curr_rsi = rsi.iloc[i]
        if curr_rsi >= overbought:
            regions[i] = 'Overbought'
        elif curr_rsi <= oversold:
            regions[i] = 'Oversold'
        else:
            regions[i] = 'Neutral'

        # Tính persistence
        if i >= persistence_threshold:
            if all(rsi.iloc[i-j] >= overbought for j in range(persistence_threshold)):
                persistence[i] = persistence_threshold
            elif all(rsi.iloc[i-j] <= oversold for j in range(persistence_threshold)):
                persistence[i] = persistence_threshold

    # Tìm đỉnh/đáy của giá và RSI
    price_highs = argrelextrema(data['Close'].values, np.greater, order=5)[0]
    price_lows = argrelextrema(data['Close'].values, np.less, order=5)[0]
    rsi_highs = argrelextrema(rsi.values, np.greater, order=5)[0]
    rsi_lows = argrelextrema(rsi.values, np.less, order=5)[0]

    # Tìm phân kỳ
    for i in range(divergence_lookback, len(data)):
        curr_price = data['Close'].iloc[i]
        curr_rsi = rsi.iloc[i]
        
        # Tìm phân kỳ tăng (Bullish Divergence)
        for low_idx in price_lows:
            if i - low_idx >= min_divergence_periods and i - low_idx <= divergence_lookback:
                price_low = data['Close'].iloc[low_idx]
                rsi_low = rsi.iloc[low_idx]
                for prev_low_idx in price_lows:
                    if low_idx - prev_low_idx >= min_divergence_periods and low_idx - prev_low_idx <= divergence_lookback:
                        prev_price_low = data['Close'].iloc[prev_low_idx]
                        prev_rsi_low = rsi.iloc[prev_low_idx]
                        if price_low < prev_price_low and rsi_low > prev_rsi_low:
                            depth = (rsi_low - prev_rsi_low) / prev_rsi_low
                            if depth > divergence_depth_threshold:
                                divergence[i] = 'Bullish Divergence'
                                divergence_depth[i] = depth

        # Tìm phân kỳ giảm (Bearish Divergence)
        for high_idx in price_highs:
            if i - high_idx >= min_divergence_periods and i - high_idx <= divergence_lookback:
                price_high = data['Close'].iloc[high_idx]
                rsi_high = rsi.iloc[high_idx]
                for prev_high_idx in price_highs:
                    if high_idx - prev_high_idx >= min_divergence_periods and high_idx - prev_high_idx <= divergence_lookback:
                        prev_price_high = data['Close'].iloc[prev_high_idx]
                        prev_rsi_high = rsi.iloc[prev_high_idx]
                        if price_high > prev_price_high and rsi_high < prev_rsi_high:
                            depth = (prev_rsi_high - rsi_high) / prev_rsi_high
                            if depth > divergence_depth_threshold:
                                divergence[i] = 'Bearish Divergence'
                                divergence_depth[i] = depth

        # Tìm phân kỳ ẩn tăng (Bullish Hidden Divergence)
        for low_idx in rsi_lows:
            if i - low_idx >= min_divergence_periods and i - low_idx <= divergence_lookback:
                price_low = data['Close'].iloc[low_idx]
                rsi_low = rsi.iloc[low_idx]
                for prev_low_idx in rsi_lows:
                    if low_idx - prev_low_idx >= min_divergence_periods and low_idx - prev_low_idx <= divergence_lookback:
                        prev_price_low = data['Close'].iloc[prev_low_idx]
                        prev_rsi_low = rsi.iloc[prev_low_idx]
                        if price_low > prev_price_low and rsi_low < prev_rsi_low:
                            depth = (prev_rsi_low - rsi_low) / prev_rsi_low
                            if depth > divergence_depth_threshold:
                                divergence[i] = 'Bullish Hidden Divergence'
                                divergence_depth[i] = depth

        # Tìm phân kỳ ẩn giảm (Bearish Hidden Divergence)
        for high_idx in rsi_highs:
            if i - high_idx >= min_divergence_periods and i - high_idx <= divergence_lookback:
                price_high = data['Close'].iloc[high_idx]
                rsi_high = rsi.iloc[high_idx]
                for prev_high_idx in rsi_highs:
                    if high_idx - prev_high_idx >= min_divergence_periods and high_idx - prev_high_idx <= divergence_lookback:
                        prev_price_high = data['Close'].iloc[prev_high_idx]
                        prev_rsi_high = rsi.iloc[prev_high_idx]
                        if price_high < prev_price_high and rsi_high > prev_rsi_high:
                            depth = (rsi_high - prev_rsi_high) / prev_rsi_high
                            if depth > divergence_depth_threshold:
                                divergence[i] = 'Bearish Hidden Divergence'
                                divergence_depth[i] = depth

    # Xác định failure swing
    for i in range(failure_swing_threshold, len(data)):
        if i in rsi_lows:
            prev_low_idx = [idx for idx in rsi_lows if idx < i][-1] if len([idx for idx in rsi_lows if idx < i]) > 0 else None
            if prev_low_idx and rsi.iloc[i] > rsi.iloc[prev_low_idx] and data['Close'].iloc[i] > data['Close'].iloc[prev_low_idx]:
                failure_swing[i] = 'Bullish'
        if i in rsi_highs:
            prev_high_idx = [idx for idx in rsi_highs if idx < i][-1] if len([idx for idx in rsi_highs if idx < i]) > 0 else None
            if prev_high_idx and rsi.iloc[i] < rsi.iloc[prev_high_idx] and data['Close'].iloc[i] < data['Close'].iloc[prev_high_idx]:
                failure_swing[i] = 'Bearish'

    # Xác định độ mạnh xu hướng RSI
    rsi_volatility = rsi.rolling(window=20).std()
    for i in range(20, len(data)):
        if rsi_volatility.iloc[i] > rsi_volatility.mean():
            trend_strength[i] = 'Volatile'
        else:
            trend_strength[i] = 'Stable'

    # Xác nhận tín hiệu
    for i in range(max(divergence_lookback, failure_swing_threshold, momentum_period), len(data)):
        curr_rsi = rsi.iloc[i]
        curr_rsi_slope = rsi_slope.iloc[i] if not pd.isna(rsi_slope.iloc[i]) else 0
        curr_persistence = persistence[i]
        curr_momentum = rsi_momentum.iloc[i] if not pd.isna(rsi_momentum.iloc[i]) else 0
        curr_divergence = divergence[i]
        curr_divergence_depth = divergence_depth[i]
        curr_failure_swing = failure_swing[i]
        curr_trend_strength = trend_strength[i]
        curr_signal = external_signal.iloc[i] if external_signal is not None else None
        reasons = []

        # Xác nhận tín hiệu Long
        is_strong_long = (
            curr_rsi <= oversold and
            curr_divergence in ['Bullish Divergence', 'Bullish Hidden Divergence'] and
            curr_divergence_depth > divergence_depth_threshold and
            curr_rsi_slope >= strong_slope_threshold and
            curr_persistence >= persistence_threshold and
            curr_momentum > 0
            # Bỏ yêu cầu trend_strength == 'Volatile'
        )
        is_neutral_long = (
            oversold < curr_rsi <= long_neutral_upper and
            curr_divergence in ['Bullish Divergence', 'Bullish Hidden Divergence'] and
            curr_divergence_depth > divergence_depth_threshold
        )
        is_reversal_long = (
            curr_rsi <= oversold and
            i > 0 and rsi.iloc[i-1] > oversold
        )

        # Xác nhận tín hiệu Short
        is_strong_short = (
            curr_rsi >= overbought and
            curr_divergence in ['Bearish Divergence', 'Bearish Hidden Divergence'] and
            curr_divergence_depth > divergence_depth_threshold and
            curr_rsi_slope <= -strong_slope_threshold and
            curr_persistence >= persistence_threshold and
            curr_momentum < 0
            # Bỏ yêu cầu trend_strength == 'Volatile'
        )
        is_neutral_short = (
            short_neutral_lower <= curr_rsi < overbought and
            curr_divergence in ['Bearish Divergence', 'Bearish Hidden Divergence'] and
            curr_divergence_depth > divergence_depth_threshold
        )
        is_reversal_short = (
            curr_rsi >= overbought and
            i > 0 and rsi.iloc[i-1] < overbought
        )

        if curr_signal == 'Long':
            if is_strong_long:
                confirmations[i] = 'Confirmed'
                confirmation_strengths[i] = 'Strong'
                reasons.append("Tín hiệu Long được xác nhận mạnh: RSI trong vùng quá bán, có phân kỳ tăng.")
            elif is_neutral_long:
                confirmations[i] = 'Confirmed'
                confirmation_strengths[i] = 'Neutral (30–60)'
                reasons.append("Tín hiệu Long được xác nhận trung tính: RSI trong vùng trung tính, có phân kỳ tăng.")
            else:
                confirmations[i] = 'Not Recommended'
                if curr_rsi > long_neutral_upper:
                    reasons.append(f"RSI không ở vùng quá bán hoặc trung tính (>{long_neutral_upper})")
                if curr_divergence not in ['Bullish Divergence', 'Bullish Hidden Divergence']:
                    reasons.append("Không có phân kỳ tăng hoặc ẩn tăng, hoặc khoảng cách đáy < 3 kỳ")
                if curr_divergence_depth <= divergence_depth_threshold:
                    reasons.append(f"Độ sâu phân kỳ RSI không đủ (≤{divergence_depth_threshold})")
                if curr_rsi_slope < strong_slope_threshold:
                    reasons.append(f"Độ dốc RSI không đủ mạnh (<{strong_slope_threshold})")
                if curr_persistence < persistence_threshold:
                    reasons.append(f"RSI không duy trì đủ lâu trong vùng quá bán (<{persistence_threshold} kỳ)")
                if curr_momentum <= 0:
                    reasons.append("Momentum RSI không đủ mạnh cho Long")
                if not is_reversal_long:
                    reasons.append("RSI không thoát khỏi vùng quá bán")

        elif curr_signal == 'Short':
            if is_strong_short:
                confirmations[i] = 'Confirmed'
                confirmation_strengths[i] = 'Strong'
                reasons.append("Tín hiệu Short được xác nhận mạnh: RSI trong vùng quá mua, có phân kỳ giảm.")
            elif is_neutral_short:
                confirmations[i] = 'Confirmed'
                confirmation_strengths[i] = 'Neutral (40–65)'
                reasons.append("Tín hiệu Short được xác nhận trung tính: RSI trong vùng quá mua hoặc trung tính.")
            else:
                confirmations[i] = 'Not Recommended'
                if curr_rsi < short_neutral_lower:
                    reasons.append(f"RSI không ở vùng quá mua hoặc trung tính (<{short_neutral_lower})")
                if curr_divergence not in ['Bearish Divergence', 'Bearish Hidden Divergence']:
                    reasons.append("Không có phân kỳ giảm hoặc ẩn giảm, hoặc khoảng cách đỉnh < 3 kỳ")
                if curr_divergence_depth <= divergence_depth_threshold:
                    reasons.append(f"Độ sâu phân kỳ RSI không đủ (≤{divergence_depth_threshold})")
                if curr_rsi_slope >= -strong_slope_threshold:
                    reasons.append(f"Độ dốc RSI không đủ mạnh (≥{-strong_slope_threshold})")
                if curr_persistence < persistence_threshold:
                    reasons.append(f"RSI không duy trì đủ lâu trong vùng quá mua (<{persistence_threshold} kỳ)")
                if curr_momentum >= 0:
                    reasons.append("Momentum RSI không đủ mạnh cho Short")
                if not is_reversal_short:
                    reasons.append("RSI không thoát khỏi vùng quá mua")

        confirmation_reasons[i] = reasons

        # Thêm thông tin giá vào log
        logger.debug(f"RSI check at index {i}: Close={data['Close'].iloc[i]:.4f}, RSI={curr_rsi:.2f}, "
                     f"Slope={curr_rsi_slope:.4f}, Persistence={curr_persistence}, "
                     f"Momentum={curr_momentum:.2f}, Divergence={curr_divergence}, "
                     f"Divergence_Depth={curr_divergence_depth:.4f}, "
                     f"Failure_Swing={curr_failure_swing}, Trend_Strength={curr_trend_strength}, "
                     f"External_Signal={curr_signal}, Confirmation={confirmations[i]}, "
                     f"Strength={confirmation_strengths[i]}, Region={regions[i]}, "
                     f"Reasons={', '.join(reasons)}")

    result = pd.DataFrame({
        'Date': data['Date'],
        'Close': data['Close'],
        'RSI': rsi,
        'Confirmation': confirmations,
        'Confirmation_Strength': confirmation_strengths,
        'Region': regions,
        'Confirmation_Reasons': confirmation_reasons,
        'Divergence': divergence,
        'Divergence_Depth': divergence_depth,
        'Persistence': persistence,
        'Momentum': rsi_momentum,
        'Failure_Swing': failure_swing,
        'Trend_Strength': trend_strength
    })

    logger.info(f"Hoàn tất xác nhận RSI. Số tín hiệu xác nhận: {sum(1 for c in confirmations if c == 'Confirmed')}")
    return result