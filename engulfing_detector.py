import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import warnings
import configparser

# Thiết lập logging để ghi lại thông tin xử lý và lỗi
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Tắt các cảnh báo không cần thiết từ pandas
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

# Hàm đọc cấu hình từ file engulfing_detector.txt
def load_config(file_path='engulfing_detector.txt'):
    """Đọc các ngưỡng từ file cấu hình."""
    config = configparser.ConfigParser()
    config.read(file_path)
    if not config.has_section('DEFAULT'):
        logger.error("File cấu hình không hợp lệ hoặc không tồn tại")
        raise FileNotFoundError("File cấu hình không hợp lệ hoặc không tồn tại")
    
    config_dict = {
        'min_body_percentage': float(config['DEFAULT'].get('min_body_percentage', 1.2)),
        'min_body_to_range': float(config['DEFAULT'].get('min_body_to_range', 0.15)),
        'max_shadow_ratio': float(config['DEFAULT'].get('max_shadow_ratio', 0.6)),
        'min_vwap_ratio': float(config['DEFAULT'].get('min_vwap_ratio', 0.08)),
        'atr_threshold': float(config['DEFAULT'].get('atr_threshold', 0.5)),
        'volume_threshold': float(config['DEFAULT'].get('volume_threshold', 0.6)),
        'gap_threshold': float(config['DEFAULT'].get('gap_threshold', 0.3)),
        'doji_threshold': float(config['DEFAULT'].get('doji_threshold', 0.1)),
        'rsi_bullish_threshold': float(config['DEFAULT'].get('rsi_bullish_threshold', 40)),
        'rsi_bearish_threshold': float(config['DEFAULT'].get('rsi_bearish_threshold', 60)),
        'stoch_bullish_threshold': float(config['DEFAULT'].get('stoch_bullish_threshold', 30)),
        'stoch_bearish_threshold': float(config['DEFAULT'].get('stoch_bearish_threshold', 70)),
        'adx_threshold': float(config['DEFAULT'].get('adx_threshold', 25)),
        'vwap_slope_threshold': float(config['DEFAULT'].get('vwap_slope_threshold', 0.05)),
        'momentum_threshold': float(config['DEFAULT'].get('momentum_threshold', 0.5)),
        'prob_threshold': float(config['DEFAULT'].get('prob_threshold', 65)),
        'min_criteria': int(config['DEFAULT'].get('min_criteria', 2)),
        'fibonacci_tolerance': float(config['DEFAULT'].get('fibonacci_tolerance', 0.02)),
        'bollinger_upper_threshold': float(config['DEFAULT'].get('bollinger_upper_threshold', 0.95)),
        'bollinger_lower_threshold': float(config['DEFAULT'].get('bollinger_lower_threshold', 1.05)),
        'min_body_percentage_15m': float(config['DEFAULT'].get('min_body_percentage_15m', 1.0)),
        'min_body_to_range_15m': float(config['DEFAULT'].get('min_body_to_range_15m', 0.1)),
        'max_shadow_ratio_15m': float(config['DEFAULT'].get('max_shadow_ratio_15m', 0.8)),
        'min_vwap_ratio_15m': float(config['DEFAULT'].get('min_vwap_ratio_15m', 0.04)),
        'volume_threshold_prev_15m': float(config['DEFAULT'].get('volume_threshold_prev_15m', 0.4)),
        'rsi_bullish_threshold_15m': float(config['DEFAULT'].get('rsi_bullish_threshold_15m', 45)),
        'rsi_bearish_threshold_15m': float(config['DEFAULT'].get('rsi_bearish_threshold_15m', 55)),
        'stoch_bullish_threshold_15m': float(config['DEFAULT'].get('stoch_bullish_threshold_15m', 40)),
        'stoch_bearish_threshold_15m': float(config['DEFAULT'].get('stoch_bearish_threshold_15m', 60)),
        'adx_threshold_15m': float(config['DEFAULT'].get('adx_threshold_15m', 20)),
        'prob_threshold_15m': float(config['DEFAULT'].get('prob_threshold_15m', 60)),
        'min_criteria_15m': int(config['DEFAULT'].get('min_criteria_15m', 1)),
    }
    logger.info("Đã tải cấu hình từ file")
    return config_dict

# Hàm kiểm tra nến nhấn chìm tăng (Bullish Engulfing)
def is_bullish_engulfing(prev_candle, curr_candle, min_body_percentage):
    """Kiểm tra mô hình Bullish Engulfing với tỷ lệ thân nến tối thiểu."""
    prev_bearish = prev_candle['Close'] < prev_candle['Open']
    curr_bullish = curr_candle['Close'] > curr_candle['Open']
    engulfing_body = (curr_candle['Close'] > prev_candle['Open']) and (curr_candle['Open'] < prev_candle['Close'])
    curr_body = abs(curr_candle['Close'] - curr_candle['Open'])
    prev_body = abs(prev_candle['Close'] - prev_candle['Open'])
    body_condition = curr_body > prev_body * float(min_body_percentage)  # Ép kiểu min_body_percentage thành float
    result = prev_bearish and curr_bullish and engulfing_body and body_condition
    logger.debug(f"Bullish Engulfing check: prev_bearish={prev_bearish}, curr_bullish={curr_bullish}, "
                 f"engulfing_body={engulfing_body}, body_condition={body_condition}")
    return result

# Hàm kiểm tra nến nhấn chìm giảm (Bearish Engulfing)
def is_bearish_engulfing(prev_candle, curr_candle, min_body_percentage):
    """Kiểm tra mô hình Bearish Engulfing với tỷ lệ thân nến tối thiểu."""
    prev_bullish = prev_candle['Close'] > prev_candle['Open']
    curr_bearish = curr_candle['Close'] < curr_candle['Open']
    engulfing_body = (curr_candle['Close'] < prev_candle['Open']) and (curr_candle['Open'] > prev_candle['Close'])
    curr_body = abs(curr_candle['Close'] - curr_candle['Open'])
    prev_body = abs(prev_candle['Close'] - prev_candle['Open'])
    body_condition = curr_body > prev_body * float(min_body_percentage)  # Ép kiểu min_body_percentage thành float
    result = prev_bullish and curr_bearish and engulfing_body and body_condition
    logger.debug(f"Bearish Engulfing check: prev_bullish={prev_bullish}, curr_bearish={curr_bearish}, "
                 f"engulfing_body={engulfing_body}, body_condition={body_condition}")
    return result

# Hàm kiểm tra tính hợp lệ của nến Engulfing
def is_valid_engulfing(prev_candle, curr_candle, min_body_percentage, min_body_to_range, 
                      max_shadow_ratio, min_vwap_ratio):
    """Kiểm tra tính hợp lệ của nến Engulfing dựa trên các tiêu chí về thân, bóng, và VWAP.
    
    Args:
        prev_candle (pd.Series): Dữ liệu nến trước đó.
        curr_candle (pd.Series): Dữ liệu nến hiện tại.
        min_body_percentage (float): Tỷ lệ thân nến tối thiểu.
        min_body_to_range (float): Tỷ lệ thân nến so với biên độ.
        max_shadow_ratio (float): Tỷ lệ bóng nến tối đa.
        min_vwap_ratio (float): Tỷ lệ thân nến so với khoảng cách VWAP.
    
    Returns:
        bool: True nếu nến hợp lệ, False nếu không.
    """
    curr_body = abs(curr_candle['Close'] - curr_candle['Open'])
    curr_range = curr_candle['High'] - curr_candle['Low']
    upper_shadow = curr_candle['High'] - max(curr_candle['Open'], curr_candle['Close'])
    lower_shadow = min(curr_candle['Open'], curr_candle['Close']) - curr_candle['Low']
    shadow_ratio = (upper_shadow + lower_shadow) / curr_body if curr_body > 0 else float('inf')
    body_to_range = curr_body / curr_range if curr_range > 0 else 0
    vwap = curr_candle.get('VWAP', curr_candle['Close'])
    vwap_condition = curr_body > abs(curr_candle['Close'] - vwap) * min_vwap_ratio
    result = (
        body_to_range >= min_body_to_range and
        shadow_ratio <= max_shadow_ratio and
        vwap_condition
    )
    logger.debug(f"Valid Engulfing check: body_to_range={body_to_range:.2f}, shadow_ratio={shadow_ratio:.2f}, "
                 f"vwap_condition={vwap_condition}")
    return result

# Hàm tính ATR
def calculate_atr(data, period=14):
    """Tính Average True Range (ATR) để đo lường biến động giá.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
        period (int): Chu kỳ tính ATR (mặc định 14).
    
    Returns:
        pd.Series: Giá trị ATR.
    """
    high_low = data['High'] - data['Low']
    high_close = abs(data['High'] - data['Close'].shift())
    low_close = abs(data['Low'] - data['Close'].shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = true_range.rolling(window=period).mean()
    logger.debug(f"Calculated ATR with period={period}")
    return atr

# Hàm tính RSI
def calculate_rsi(data, period=14):
    """Tính Relative Strength Index (RSI) để xác định vùng quá mua/quá bán.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
        period (int): Chu kỳ tính RSI (mặc định 14).
    
    Returns:
        pd.Series: Giá trị RSI.
    """
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rs = rs.replace([np.inf, -np.inf], np.nan)
    rsi = 100 - (100 / (1 + rs))
    logger.debug(f"Calculated RSI with period={period}")
    return rsi

# Hàm tính MACD
def calculate_macd(data, fast=12, slow=26, signal=9):
    """Tính MACD và đường tín hiệu để xác định xu hướng.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
        fast (int): Chu kỳ EMA nhanh (mặc định 12).
        slow (int): Chu kỳ EMA chậm (mặc định 26).
        signal (int): Chu kỳ EMA tín hiệu (mặc định 9).
    
    Returns:
        tuple: (MACD, Signal Line).
    """
    exp1 = data['Close'].ewm(span=fast, adjust=False).mean()
    exp2 = data['Close'].ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    logger.debug(f"Calculated MACD with fast={fast}, slow={slow}, signal={signal}")
    return macd, signal_line

# Hàm tính Bollinger Bands
def calculate_bollinger_bands(data, period=20, std_dev=2):
    """Tính Bollinger Bands để xác định vùng giá biến động.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
        period (int): Chu kỳ tính SMA (mặc định 20).
        std_dev (float): Độ lệch chuẩn (mặc định 2).
    
    Returns:
        tuple: (Upper Band, Lower Band).
    """
    sma = data['Close'].rolling(window=period).mean()
    std = data['Close'].rolling(window=period).std()
    upper_band = sma + std_dev * std
    lower_band = sma - std_dev * std
    logger.debug(f"Calculated Bollinger Bands with period={period}, std_dev={std_dev}")
    return upper_band, lower_band

# Hàm tính Fibonacci Retracement
def calculate_fibonacci_levels(data, period=20):
    """Tính các mức Fibonacci Retracement để xác định vùng hỗ trợ/kháng cự.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
        period (int): Chu kỳ tính (mặc định 20).
    
    Returns:
        tuple: (Fib 38.2%, Fib 61.8%).
    """
    high = data['High'].rolling(window=period).max()
    low = data['Low'].rolling(window=period).min()
    fib_382 = low + (high - low) * 0.382
    fib_618 = low + (high - low) * 0.618
    logger.debug(f"Calculated Fibonacci levels with period={period}")
    return fib_382, fib_618

# Hàm tính VWAP
def calculate_vwap(data):
    """Tính Volume Weighted Average Price (VWAP) để xác định giá trung bình có trọng số.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
    
    Returns:
        pd.Series: Giá trị VWAP.
    """
    typical_price = (data['High'] + data['Low'] + data['Close']) / 3
    vwap = (typical_price * data['Volume']).cumsum() / data['Volume'].cumsum()
    logger.debug("Calculated VWAP")
    return vwap

# Hàm kiểm tra Doji
def is_doji(candle, threshold):
    """Kiểm tra nến Doji dựa trên tỷ lệ thân nến so với biên độ.
    
    Args:
        candle (pd.Series): Dữ liệu nến (Open, Close, High, Low).
        threshold (float): Ngưỡng tỷ lệ thân nến.
    
    Returns:
        bool: True nếu là nến Doji, False nếu không.
    """
    body = abs(candle['Close'] - candle['Open'])
    range_candle = candle['High'] - candle['Low']
    result = body <= range_candle * threshold if range_candle > 0 else False
    logger.debug(f"Doji check: body={body:.4f}, range={range_candle:.4f}, result={result}")
    return result

# Hàm tính Stochastic
def calculate_stochastic(data, k_period=14, d_period=3):
    """Tính Stochastic Oscillator để xác định vùng quá mua/quá bán.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
        k_period (int): Chu kỳ tính %K (mặc định 14).
        d_period (int): Chu kỳ tính %D (mặc định 3).
    
    Returns:
        tuple: (%K, %D).
    """
    lowest_low = data['Low'].rolling(window=k_period).min()
    highest_high = data['High'].rolling(window=k_period).max()
    k = 100 * (data['Close'] - lowest_low) / (highest_high - lowest_low)
    d = k.rolling(window=d_period).mean()
    logger.debug(f"Calculated Stochastic with k_period={k_period}, d_period={d_period}")
    return k, d

# Hàm tính ADX
def calculate_adx(data, period=14):
    """Tính Average Directional Index (ADX) để đo lường sức mạnh xu hướng.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
        period (int): Chu kỳ tính ADX (mặc định 14).
    
    Returns:
        pd.Series: Giá trị ADX.
    """
    high_diff = data['High'].diff()
    low_diff = -data['Low'].diff()
    plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
    minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
    tr = calculate_atr(data, period)
    plus_di = 100 * plus_dm.rolling(window=period).mean() / tr
    minus_di = 100 * minus_dm.rolling(window=period).mean() / tr
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
    adx = dx.rolling(window=period).mean()
    logger.debug(f"Calculated ADX with period={period}")
    return adx

# Hàm tính Ichimoku
def calculate_ichimoku(data):
    """Tính Ichimoku Cloud để xác định xu hướng và vùng hỗ trợ/kháng cự.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
    
    Returns:
        tuple: (Tenkan-sen, Kijun-sen, Senkou Span A, Senkou Span B).
    """
    high_9 = data['High'].rolling(window=9).max()
    low_9 = data['Low'].rolling(window=9).min()
    high_26 = data['High'].rolling(window=26).max()
    low_26 = data['Low'].rolling(window=26).min()
    tenkan = (high_9 + low_9) / 2
    kijun = (high_26 + low_26) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(26)
    senkou_b = ((data['High'].rolling(window=52).max() + data['Low'].rolling(window=52).min()) / 2).shift(26)
    logger.debug("Calculated Ichimoku Cloud")
    return tenkan, kijun, senkou_a, senkou_b

# Hàm kiểm tra Three Line Strike
def is_three_line_strike(data, index):
    """Kiểm tra mô hình Three Line Strike để xác định đảo chiều mạnh.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
        index (int): Vị trí nến hiện tại.
    
    Returns:
        bool: True nếu là mô hình Three Line Strike, False nếu không.
    """
    if index < 3:
        return False
    prev3 = data.iloc[index-3:index]
    curr = data.iloc[index]
    if all(prev3['Close'] < prev3['Open']):
        result = curr['Close'] > prev3['Open'].max() and curr['Open'] < prev3['Close'].min()
    elif all(prev3['Close'] > prev3['Open']):
        result = curr['Close'] < prev3['Open'].min() and curr['Open'] > prev3['Close'].max()
    else:
        result = False
    logger.debug(f"Three Line Strike check at index {index}: result={result}")
    return result

# Hàm tính Momentum
def calculate_momentum(data, period=10):
    """Tính Momentum để đo lường tốc độ thay đổi giá.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
        period (int): Chu kỳ tính Momentum (mặc định 10).
    
    Returns:
        pd.Series: Giá trị Momentum.
    """
    momentum = data['Close'].diff(period)
    logger.debug(f"Calculated Momentum with period={period}")
    return momentum

# Hàm kiểm tra Gap
def is_valid_gap(prev_candle, curr_candle, atr, threshold):
    """Kiểm tra khoảng cách giá hợp lệ so với ATR.
    
    Args:
        prev_candle (pd.Series): Dữ liệu nến trước đó.
        curr_candle (pd.Series): Dữ liệu nến hiện tại.
        atr (float): Giá trị ATR hiện tại.
        threshold (float): Ngưỡng tỷ lệ gap so với ATR.
    
    Returns:
        bool: True nếu gap hợp lệ, False nếu không.
    """
    gap = abs(curr_candle['Open'] - prev_candle['Close'])
    result = gap < atr * threshold if pd.notna(atr) else False
    logger.debug(f"Gap check: gap={gap:.4f}, atr={atr:.4f}, result={result}")
    return result

# Hàm kiểm tra xác nhận xu hướng
def is_trend_confirmed(data, index, period=5):
    """Kiểm tra xu hướng trước đó để xác nhận tín hiệu Engulfing.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
        index (int): Vị trí nến hiện tại.
        period (int): Chu kỳ tính xu hướng (mặc định 5).
    
    Returns:
        bool: True nếu xu hướng được xác nhận, False nếu không.
    """
    if index < period:
        return False
    trend = data['Close'].iloc[index-period:index].mean()
    curr_close = data['Close'].iloc[index]
    prev_candle = data.iloc[index-1]
    result = curr_close > trend if prev_candle['Close'] < prev_candle['Open'] else curr_close < trend
    logger.debug(f"Trend confirmation check at index {index}: trend={trend:.4f}, curr_close={curr_close:.4f}, result={result}")
    return result

# Hàm kiểm tra mô hình Harami/Piercing
def is_harami_or_piercing(prev_candle, curr_candle, is_bullish):
    """Kiểm tra mô hình Harami hoặc Piercing để xác nhận tín hiệu.
    
    Args:
        prev_candle (pd.Series): Dữ liệu nến trước đó.
        curr_candle (pd.Series): Dữ liệu nến hiện tại.
        is_bullish (bool): True nếu kiểm tra mô hình tăng, False nếu giảm.
    
    Returns:
        bool: True nếu là mô hình Harami/Piercing, False nếu không.
    """
    if is_bullish:
        result = curr_candle['Open'] > prev_candle['Close'] and curr_candle['Close'] < prev_candle['Open']
    else:
        result = curr_candle['Open'] < prev_candle['Close'] and curr_candle['Close'] > prev_candle['Open']
    logger.debug(f"Harami/Piercing check: is_bullish={is_bullish}, result={result}")
    return result

# Hàm kiểm tra dữ liệu đầu vào
def validate_input_data(data):
    """Kiểm tra tính hợp lệ của dữ liệu đầu vào.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV.
    
    Returns:
        bool: True nếu dữ liệu hợp lệ, False nếu không.
    """
    required_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
    if not all(col in data.columns for col in required_columns):
        logger.error(f"Dữ liệu thiếu cột: {', '.join(set(required_columns) - set(data.columns))}")
        return False
    if data[required_columns].isna().any().any():
        logger.warning("Dữ liệu chứa giá trị NaN")
        return False
    if not pd.api.types.is_datetime64_any_dtype(data['Date']):
        logger.error("Cột Date không phải định dạng datetime")
        return False
    logger.info("Dữ liệu đầu vào hợp lệ")
    return True

# Hàm phát hiện mô hình Engulfing cho các khung 1h, 4h, 1d
def detect_engulfing_patterns(data, config=None):
    """Phát hiện mô hình Engulfing cho các khung 1h, 4h, 1d với 19 tiêu chí xác nhận.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV (Date, Open, High, Low, Close, Volume).
        config (dict): Từ điển chứa các ngưỡng cấu hình.
    
    Returns:
        tuple: (pd.DataFrame: Kết quả tín hiệu, list: Danh sách pending checks).
    """
    logger.info("Bắt đầu phát hiện mô hình Engulfing")
    if config is None:
        config = load_config()
    
    if not validate_input_data(data):
        logger.error("Dữ liệu đầu vào không hợp lệ, trả về kết quả rỗng")
        return pd.DataFrame(), []

    signals = [None] * len(data)
    probabilities = [0.0] * len(data)
    invalid_reasons = [[] for _ in range(len(data))]
    atr_signals = [None] * len(data)
    volume_signals = [None] * len(data)
    gap_signals = [None] * len(data)
    doji_signals = [None] * len(data)
    confirm_signals = [None] * len(data)
    rsi_signals = [None] * len(data)
    macd_signals = [None] * len(data)
    context_signals = [None] * len(data)
    bb_signals = [None] * len(data)
    fib_signals = [None] * len(data)
    vwap_signals = [None] * len(data)
    pattern_signals = [None] * len(data)
    stoch_signals = [None] * len(data)
    adx_signals = [None] * len(data)
    tls_signals = [None] * len(data)
    ichimoku_signals = [None] * len(data)
    vwap_slope_signals = [None] * len(data)
    momentum_signals = [None] * len(data)
    combined_signals = [None] * len(data)
    pending_checks = []

    # Tính toán chỉ báo một lần để tối ưu hóa
    atr = calculate_atr(data)
    rsi = calculate_rsi(data)
    macd, signal_line = calculate_macd(data)
    volume_ma = data['Volume'].rolling(window=20).mean()
    upper_bb, lower_bb = calculate_bollinger_bands(data)
    fib_382, fib_618 = calculate_fibonacci_levels(data)
    vwap = calculate_vwap(data)
    data = data.copy()
    data['VWAP'] = vwap
    stoch_k, stoch_d = calculate_stochastic(data)
    adx = calculate_adx(data)
    tenkan, kijun, senkou_a, senkou_b = calculate_ichimoku(data)
    momentum = calculate_momentum(data)
    logger.info("Hoàn tất tính toán chỉ báo")

    for i in range(2, len(data)):
        prev_candle = data.iloc[i-1]
        curr_candle = data.iloc[i]
        next_candle = data.iloc[i+1] if i+1 < len(data) else None
        invalid = []

        # Kiểm tra mô hình cơ bản
        is_bullish = is_bullish_engulfing(prev_candle, curr_candle, config['min_body_percentage'])
        is_bearish = is_bearish_engulfing(prev_candle, curr_candle, config['min_body_percentage'])
        is_valid = is_valid_engulfing(
            prev_candle, curr_candle,
            config['min_body_percentage'],
            config['min_body_to_range'],
            config['max_shadow_ratio'],
            config['min_vwap_ratio']
        )

        if not (is_bullish or is_bearish):
            invalid.append("Không hợp lệ theo tiêu chí cơ bản")
        if not is_valid:
            invalid.append("Thân nến nhỏ so với VWAP hoặc bóng nến quá dài")

        # Tiêu chí 1: ATR
        curr_atr = atr.iloc[i]
        if pd.notna(curr_atr) and abs(curr_candle['Close'] - curr_candle['Open']) > curr_atr * config['atr_threshold']:
            atr_signals[i] = 'Valid'
        else:
            invalid.append("Thân nến nhỏ hơn ATR threshold")

        # Tiêu chí 2: Volume
        if pd.notna(volume_ma.iloc[i]) and data['Volume'].iloc[i] > volume_ma.iloc[i] * config['volume_threshold']:
            volume_signals[i] = 'Valid'
        else:
            invalid.append("Volume thấp")

        # Tiêu chí 3: Gap
        if is_valid_gap(prev_candle, curr_candle, curr_atr, config['gap_threshold']):
            gap_signals[i] = 'Valid'
        else:
            invalid.append("Khoảng cách giá không đủ lớn")

        # Tiêu chí 4: Doji
        if is_doji(prev_candle, config['doji_threshold']):
            doji_signals[i] = 'Valid'
        else:
            invalid.append("Nến trước không phải Doji")

        # Tiêu chí 5: Confirmation
        if next_candle is not None and (
            (is_bullish and next_candle['Close'] > curr_candle['Close']) or
            (is_bearish and next_candle['Close'] < curr_candle['Close'])
        ):
            confirm_signals[i] = 'Valid'
        else:
            invalid.append("Nến xác nhận không phù hợp")

        # Tiêu chí 6: RSI
        curr_rsi = rsi.iloc[i]
        if pd.notna(curr_rsi) and (
            (is_bullish and curr_rsi < config['rsi_bullish_threshold']) or
            (is_bearish and curr_rsi > config['rsi_bearish_threshold'])
        ):
            rsi_signals[i] = 'Valid'
        else:
            invalid.append("RSI không ở vùng quá mua/quá bán")

        # Tiêu chí 7: MACD
        curr_macd = macd.iloc[i]
        curr_signal = signal_line.iloc[i]
        if pd.notna(curr_macd) and pd.notna(curr_signal) and (
            (is_bullish and curr_macd > curr_signal) or
            (is_bearish and curr_macd < curr_signal)
        ):
            macd_signals[i] = 'Valid'
        else:
            invalid.append("Độ dốc MACD không phù hợp")

        # Tiêu chí 8: Context
        if is_trend_confirmed(data, i):
            context_signals[i] = 'Valid'
        else:
            invalid.append("Bối cảnh xu hướng không rõ ràng")

        # Tiêu chí 9: Bollinger Bands
        if pd.notna(upper_bb.iloc[i]) and pd.notna(lower_bb.iloc[i]):
            if (is_bullish and curr_candle['Close'] <= lower_bb.iloc[i] * config['bollinger_lower_threshold']) or \
               (is_bearish and curr_candle['Close'] >= upper_bb.iloc[i] * config['bollinger_upper_threshold']):
                bb_signals[i] = 'Valid'
            else:
                invalid.append("Giá không gần/vượt Bollinger Bands")
        else:
            invalid.append("Không đủ dữ liệu cho Bollinger Bands")

        # Tiêu chí 10: Fibonacci
        if pd.notna(fib_382.iloc[i]) and pd.notna(fib_618.iloc[i]):
            close = curr_candle['Close']
            if abs(close - fib_382.iloc[i]) / close < config['fibonacci_tolerance'] or \
               abs(close - fib_618.iloc[i]) / close < config['fibonacci_tolerance']:
                fib_signals[i] = 'Valid'
            else:
                invalid.append("Không gần mức Fibonacci")
        else:
            invalid.append("Không đủ dữ liệu cho Fibonacci")

        # Tiêu chí 11: VWAP
        if pd.notna(vwap.iloc[i]) and abs(curr_candle['Close'] - vwap.iloc[i]) < curr_atr * config['atr_threshold']:
            vwap_signals[i] = 'Valid'
        else:
            invalid.append("Giá đóng không vượt đủ xa")

        # Tiêu chí 12: Pattern (Harami/Piercing)
        if is_harami_or_piercing(prev_candle, curr_candle, is_bullish):
            pattern_signals[i] = 'Valid'
        else:
            invalid.append("Không có xác nhận Harami/Piercing")

        # Tiêu chí 13: Stochastic
        if pd.notna(stoch_k.iloc[i]) and (
            (is_bullish and stoch_k.iloc[i] < config['stoch_bullish_threshold']) or
            (is_bearish and stoch_k.iloc[i] > config['stoch_bearish_threshold'])
        ):
            stoch_signals[i] = 'Valid'
        else:
            invalid.append("Stochastic không ở vùng quá mua/quá bán")

        # Tiêu chí 14: ADX
        if pd.notna(adx.iloc[i]) and adx.iloc[i] < config['adx_threshold']:
            adx_signals[i] = 'Valid'
        else:
            invalid.append("ADX không thấp, xu hướng mạnh")

        # Tiêu chí 15: Three Line Strike
        if is_three_line_strike(data, i):
            tls_signals[i] = 'Valid'
        else:
            invalid.append("Không có mô hình Three Line Strike")

        # Tiêu chí 16: Ichimoku
        if pd.notna(senkou_a.iloc[i]) and pd.notna(senkou_b.iloc[i]):
            if (is_bullish and curr_candle['Close'] > max(senkou_a.iloc[i], senkou_b.iloc[i])) or \
               (is_bearish and curr_candle['Close'] < min(senkou_a.iloc[i], senkou_b.iloc[i])):
                ichimoku_signals[i] = 'Valid'
            else:
                invalid.append("Không gần mây Ichimoku hoặc không có giao cắt Tenkan/Kijun")
        else:
            invalid.append("Không đủ dữ liệu cho Ichimoku")

        # Tiêu chí 17: VWAP Slope
        vwap_slope = vwap.diff().iloc[i] if pd.notna(vwap.iloc[i]) else 0
        if abs(vwap_slope) > curr_atr * config['vwap_slope_threshold'] if pd.notna(curr_atr) else False:
            vwap_slope_signals[i] = 'Valid'
        else:
            invalid.append("Độ dốc VWAP không đủ lớn")

        # Tiêu chí 18: Momentum
        if pd.notna(momentum.iloc[i]) and abs(momentum.iloc[i]) > curr_atr * config['momentum_threshold']:
            momentum_signals[i] = 'Valid'
        else:
            invalid.append("Momentum không đủ mạnh")

        # Tiêu chí 19: Combined Signal
        criteria_met = sum([
            atr_signals[i] == 'Valid',
            volume_signals[i] == 'Valid',
            gap_signals[i] == 'Valid',
            doji_signals[i] == 'Valid',
            confirm_signals[i] == 'Valid',
            rsi_signals[i] == 'Valid',
            macd_signals[i] == 'Valid',
            context_signals[i] == 'Valid',
            bb_signals[i] == 'Valid',
            fib_signals[i] == 'Valid',
            vwap_signals[i] == 'Valid',
            pattern_signals[i] == 'Valid',
            stoch_signals[i] == 'Valid',
            adx_signals[i] == 'Valid',
            tls_signals[i] == 'Valid',
            ichimoku_signals[i] == 'Valid',
            vwap_slope_signals[i] == 'Valid',
            momentum_signals[i] == 'Valid'
        ])
        probability = (criteria_met / 18) * 100
        probabilities[i] = probability

        if criteria_met >= config['min_criteria'] and probability >= config['prob_threshold']:
            combined_signals[i] = 'Long' if is_bullish else 'Short' if is_bearish else None
            if is_bullish and is_valid:
                signals[i] = 'Long'
            elif is_bearish and is_valid:
                signals[i] = 'Short'
        elif (is_bullish or is_bearish) and probability >= config['prob_threshold']:
            pending_checks.append({
                'index': i,
                'type': 'Bullish' if is_bullish else 'Bearish',
                'probability': probability
            })
            signals[i] = 'Potential'
        invalid_reasons[i] = invalid

    atr_signals = [None, None] + atr_signals[2:]
    volume_signals = [None, None] + volume_signals[2:]
    gap_signals = [None, None] + gap_signals[2:]
    doji_signals = [None, None] + doji_signals[2:]
    confirm_signals = [None, None] + confirm_signals[2:]
    rsi_signals = [None, None] + rsi_signals[2:]
    macd_signals = [None, None] + macd_signals[2:]
    context_signals = [None, None] + context_signals[2:]
    bb_signals = [None, None] + bb_signals[2:]
    fib_signals = [None, None] + fib_signals[2:]
    vwap_signals = [None, None] + vwap_signals[2:]
    pattern_signals = [None, None] + pattern_signals[2:]
    stoch_signals = [None, None] + stoch_signals[2:]
    adx_signals = [None, None] + adx_signals[2:]
    tls_signals = [None, None] + tls_signals[2:]
    ichimoku_signals = [None, None] + ichimoku_signals[2:]
    vwap_slope_signals = [None, None] + vwap_slope_signals[2:]
    momentum_signals = [None, None] + momentum_signals[2:]
    combined_signals = [None, None] + combined_signals[2:]

    result = pd.DataFrame({
        'Date': data['Date'],
        'Signal': signals,
        'Probability': probabilities,
        'Invalid_Reasons': invalid_reasons,
        'ATR_Signal': atr_signals,
        'Volume_Signal': volume_signals,
        'Gap_Signal': gap_signals,
        'Doji_Signal': doji_signals,
        'Confirmation_Signal': confirm_signals,
        'RSI_Signal': rsi_signals,
        'MACD_Signal': macd_signals,
        'Context_Signal': context_signals,
        'Bollinger_Signal': bb_signals,
        'Fibonacci_Signal': fib_signals,
        'VWAP_Signal': vwap_signals,
        'Pattern_Signal': pattern_signals,
        'Stochastic_Signal': stoch_signals,
        'ADX_Signal': adx_signals,
        'ThreeLineStrike_Signal': tls_signals,
        'Ichimoku_Signal': ichimoku_signals,
        'VWAP_Slope_Signal': vwap_slope_signals,
        'Momentum_Signal': momentum_signals,
        'Combined_Signal': combined_signals
    })

    logger.info(f"Hoàn tất phát hiện Engulfing. Tín hiệu: {sum(1 for s in signals if s in ['Long', 'Short'])} Long/Short, "
                f"{sum(1 for s in signals if s == 'Potential')} Potential")
    return result, pending_checks

# Hàm phát hiện mô hình Engulfing tối ưu cho khung 15m
def detect_engulfing_patterns_15m(data, config=None):
    """Phát hiện mô hình Engulfing tối ưu cho khung 15m với các ngưỡng điều chỉnh.
    
    Args:
        data (pd.DataFrame): Dữ liệu OHLCV (Date, Open, High, Low, Close, Volume).
        config (dict): Từ điển chứa các ngưỡng cấu hình.
    
    Returns:
        tuple: (pd.DataFrame: Kết quả tín hiệu, list: Danh sách pending checks).
    """
    logger.info("Bắt đầu phát hiện mô hình Engulfing cho khung 15m")
    if config is None:
        config = load_config()
    
    if not validate_input_data(data):
        logger.error("Dữ liệu đầu vào không hợp lệ, trả về kết quả rỗng")
        return pd.DataFrame(), []

    signals = [None] * len(data)
    probabilities = [0.0] * len(data)
    invalid_reasons = [[] for _ in range(len(data))]
    atr_signals = [None] * len(data)
    volume_signals = [None] * len(data)
    gap_signals = [None] * len(data)
    doji_signals = [None] * len(data)
    confirm_signals = [None] * len(data)
    rsi_signals = [None] * len(data)
    macd_signals = [None] * len(data)
    context_signals = [None] * len(data)
    bb_signals = [None] * len(data)
    fib_signals = [None] * len(data)
    vwap_signals = [None] * len(data)
    pattern_signals = [None] * len(data)
    stoch_signals = [None] * len(data)
    adx_signals = [None] * len(data)
    tls_signals = [None] * len(data)
    ichimoku_signals = [None] * len(data)
    vwap_slope_signals = [None] * len(data)
    momentum_signals = [None] * len(data)
    combined_signals = [None] * len(data)
    pending_checks = []

    # Tính toán chỉ báo một lần để tối ưu hóa
    atr = calculate_atr(data, period=10)
    rsi = calculate_rsi(data, period=10)
    macd, signal_line = calculate_macd(data, fast=6, slow=13, signal=5)
    volume_ma = data['Volume'].rolling(window=10).mean()
    upper_bb, lower_bb = calculate_bollinger_bands(data, period=10)
    fib_382, fib_618 = calculate_fibonacci_levels(data, period=10)
    vwap = calculate_vwap(data)
    data = data.copy()
    data['VWAP'] = vwap
    stoch_k, stoch_d = calculate_stochastic(data, k_period=10, d_period=3)
    adx = calculate_adx(data, period=10)
    tenkan, kijun, senkou_a, senkou_b = calculate_ichimoku(data)
    momentum = calculate_momentum(data, period=5)
    logger.info("Hoàn tất tính toán chỉ báo cho khung 15m")

    for i in range(2, len(data)):
        prev_candle = data.iloc[i-1]
        curr_candle = data.iloc[i]
        next_candle = data.iloc[i+1] if i+1 < len(data) else None
        invalid = []

        # Kiểm tra mô hình cơ bản
        is_bullish = is_bullish_engulfing(prev_candle, curr_candle, config['min_body_percentage_15m'])
        is_bearish = is_bearish_engulfing(prev_candle, curr_candle, config['min_body_percentage_15m'])
        is_valid = is_valid_engulfing(
            prev_candle, curr_candle,
            config['min_body_percentage_15m'],
            config['min_body_to_range_15m'],
            config['max_shadow_ratio_15m'],
            config['min_vwap_ratio_15m']
        )

        if not (is_bullish or is_bearish):
            invalid.append("Không hợp lệ theo tiêu chí cơ bản")
        if not is_valid:
            invalid.append("Thân nến nhỏ so với VWAP hoặc bóng nến quá dài")

        # Tiêu chí 1: ATR
        curr_atr = atr.iloc[i]
        if pd.notna(curr_atr) and abs(curr_candle['Close'] - curr_candle['Open']) > curr_atr * config['atr_threshold']:
            atr_signals[i] = 'Valid'
        else:
            invalid.append("Thân nến nhỏ hơn ATR threshold")

        # Tiêu chí 2: Volume
        if pd.notna(volume_ma.iloc[i]) and data['Volume'].iloc[i] > volume_ma.iloc[i] * config['volume_threshold'] and \
           prev_candle['Volume'] > volume_ma.iloc[i-1] * config['volume_threshold_prev_15m']:
            volume_signals[i] = 'Valid'
        else:
            invalid.append("Volume thấp")

        # Tiêu chí 3: Gap
        if is_valid_gap(prev_candle, curr_candle, curr_atr, config['gap_threshold']):
            gap_signals[i] = 'Valid'
        else:
            invalid.append("Khoảng cách giá không đủ lớn")

        # Tiêu chí 4: Doji
        if is_doji(prev_candle, config['doji_threshold']):
            doji_signals[i] = 'Valid'
        else:
            invalid.append("Nến trước không phải Doji")

        # Tiêu chí 5: Confirmation
        if next_candle is not None and (
            (is_bullish and next_candle['Close'] > curr_candle['Close']) or
            (is_bearish and next_candle['Close'] < curr_candle['Close'])
        ):
            confirm_signals[i] = 'Valid'
        else:
            invalid.append("Nến xác nhận không phù hợp")

        # Tiêu chí 6: RSI
        curr_rsi = rsi.iloc[i]
        if pd.notna(curr_rsi) and (
            (is_bullish and curr_rsi < config['rsi_bullish_threshold_15m']) or
            (is_bearish and curr_rsi > config['rsi_bearish_threshold_15m'])
        ):
            rsi_signals[i] = 'Valid'
        else:
            invalid.append("RSI không ở vùng quá mua/quá bán")

        # Tiêu chí 7: MACD
        curr_macd = macd.iloc[i]
        curr_signal = signal_line.iloc[i]
        if pd.notna(curr_macd) and pd.notna(curr_signal) and (
            (is_bullish and curr_macd > curr_signal) or
            (is_bearish and curr_macd < curr_signal)
        ):
            macd_signals[i] = 'Valid'
        else:
            invalid.append("Độ dốc MACD không phù hợp")

        # Tiêu chí 8: Context
        if is_trend_confirmed(data, i, period=3):
            context_signals[i] = 'Valid'
        else:
            invalid.append("Bối cảnh xu hướng không rõ ràng")

        # Tiêu chí 9: Bollinger Bands
        if pd.notna(upper_bb.iloc[i]) and pd.notna(lower_bb.iloc[i]):
            if (is_bullish and curr_candle['Close'] <= lower_bb.iloc[i] * config['bollinger_lower_threshold']) or \
               (is_bearish and curr_candle['Close'] >= upper_bb.iloc[i] * config['bollinger_upper_threshold']):
                bb_signals[i] = 'Valid'
            else:
                invalid.append("Giá không gần/vượt Bollinger Bands")
        else:
            invalid.append("Không đủ dữ liệu cho Bollinger Bands")

        # Tiêu chí 10: Fibonacci
        if pd.notna(fib_382.iloc[i]) and pd.notna(fib_618.iloc[i]):
            close = curr_candle['Close']
            if abs(close - fib_382.iloc[i]) / close < config['fibonacci_tolerance'] or \
               abs(close - fib_618.iloc[i]) / close < config['fibonacci_tolerance']:
                fib_signals[i] = 'Valid'
            else:
                invalid.append("Không gần mức Fibonacci")
        else:
            invalid.append("Không đủ dữ liệu cho Fibonacci")

        # Tiêu chí 11: VWAP
        if pd.notna(vwap.iloc[i]) and abs(curr_candle['Close'] - vwap.iloc[i]) < curr_atr * config['atr_threshold']:
            vwap_signals[i] = 'Valid'
        else:
            invalid.append("Giá đóng không vượt đủ xa")

        # Tiêu chí 12: Pattern (Harami/Piercing)
        if is_harami_or_piercing(prev_candle, curr_candle, is_bullish):
            pattern_signals[i] = 'Valid'
        else:
            invalid.append("Không có xác nhận Harami/Piercing")

        # Tiêu chí 13: Stochastic
        if pd.notna(stoch_k.iloc[i]) and (
            (is_bullish and stoch_k.iloc[i] < config['stoch_bullish_threshold_15m']) or
            (is_bearish and stoch_k.iloc[i] > config['stoch_bearish_threshold_15m'])
        ):
            stoch_signals[i] = 'Valid'
        else:
            invalid.append("Stochastic không ở vùng quá mua/quá bán")

        # Tiêu chí 14: ADX
        if pd.notna(adx.iloc[i]) and adx.iloc[i] < config['adx_threshold_15m']:
            adx_signals[i] = 'Valid'
        else:
            invalid.append("ADX không thấp, xu hướng mạnh")

        # Tiêu chí 15: Three Line Strike
        if is_three_line_strike(data, i):
            tls_signals[i] = 'Valid'
        else:
            invalid.append("Không có mô hình Three Line Strike")

        # Tiêu chí 16: Ichimoku
        if pd.notna(senkou_a.iloc[i]) and pd.notna(senkou_b.iloc[i]):
            if (is_bullish and curr_candle['Close'] > max(senkou_a.iloc[i], senkou_b.iloc[i])) or \
               (is_bearish and curr_candle['Close'] < min(senkou_a.iloc[i], senkou_b.iloc[i])):
                ichimoku_signals[i] = 'Valid'
            else:
                invalid.append("Không gần mây Ichimoku hoặc không có giao cắt Tenkan/Kijun")
        else:
            invalid.append("Không đủ dữ liệu cho Ichimoku")

        # Tiêu chí 17: VWAP Slope
        vwap_slope = vwap.diff().iloc[i] if pd.notna(vwap.iloc[i]) else 0
        if abs(vwap_slope) > curr_atr * config['vwap_slope_threshold'] if pd.notna(curr_atr) else False:
            vwap_slope_signals[i] = 'Valid'
        else:
            invalid.append("Độ dốc VWAP không đủ lớn")

        # Tiêu chí 18: Momentum
        if pd.notna(momentum.iloc[i]) and abs(momentum.iloc[i]) > curr_atr * config['momentum_threshold']:
            momentum_signals[i] = 'Valid'
        else:
            invalid.append("Momentum không đủ mạnh")

        # Tiêu chí 19: Combined Signal
        criteria_met = sum([
            atr_signals[i] == 'Valid',
            volume_signals[i] == 'Valid',
            gap_signals[i] == 'Valid',
            doji_signals[i] == 'Valid',
            confirm_signals[i] == 'Valid',
            rsi_signals[i] == 'Valid',
            macd_signals[i] == 'Valid',
            context_signals[i] == 'Valid',
            bb_signals[i] == 'Valid',
            fib_signals[i] == 'Valid',
            vwap_signals[i] == 'Valid',
            pattern_signals[i] == 'Valid',
            stoch_signals[i] == 'Valid',
            adx_signals[i] == 'Valid',
            tls_signals[i] == 'Valid',
            ichimoku_signals[i] == 'Valid',
            vwap_slope_signals[i] == 'Valid',
            momentum_signals[i] == 'Valid'
        ])
        probability = (criteria_met / 18) * 100
        probabilities[i] = probability

        if criteria_met >= config['min_criteria_15m'] and probability >= config['prob_threshold_15m']:
            combined_signals[i] = 'Long' if is_bullish else 'Short' if is_bearish else None
            if is_bullish and is_valid:
                signals[i] = 'Long'
            elif is_bearish and is_valid:
                signals[i] = 'Short'
        elif (is_bullish or is_bearish) and probability >= config['prob_threshold_15m']:
            pending_checks.append({
                'index': i,
                'type': 'Bullish' if is_bullish else 'Bearish',
                'probability': probability
            })
            signals[i] = 'Potential'
        invalid_reasons[i] = invalid

    atr_signals = [None, None] + atr_signals[2:]
    volume_signals = [None, None] + volume_signals[2:]
    gap_signals = [None, None] + gap_signals[2:]
    doji_signals = [None, None] + doji_signals[2:]
    confirm_signals = [None, None] + confirm_signals[2:]
    rsi_signals = [None, None] + rsi_signals[2:]
    macd_signals = [None, None] + macd_signals[2:]
    context_signals = [None, None] + context_signals[2:]
    bb_signals = [None, None] + bb_signals[2:]
    fib_signals = [None, None] + fib_signals[2:]
    vwap_signals = [None, None] + vwap_signals[2:]
    pattern_signals = [None, None] + pattern_signals[2:]
    stoch_signals = [None, None] + stoch_signals[2:]
    adx_signals = [None, None] + adx_signals[2:]
    tls_signals = [None, None] + tls_signals[2:]
    ichimoku_signals = [None, None] + ichimoku_signals[2:]
    vwap_slope_signals = [None, None] + vwap_slope_signals[2:]
    momentum_signals = [None, None] + momentum_signals[2:]
    combined_signals = [None, None] + combined_signals[2:]

    result = pd.DataFrame({
        'Date': data['Date'],
        'Signal': signals,
        'Probability': probabilities,
        'Invalid_Reasons': invalid_reasons,
        'ATR_Signal': atr_signals,
        'Volume_Signal': volume_signals,
        'Gap_Signal': gap_signals,
        'Doji_Signal': doji_signals,
        'Confirmation_Signal': confirm_signals,
        'RSI_Signal': rsi_signals,
        'MACD_Signal': macd_signals,
        'Context_Signal': context_signals,
        'Bollinger_Signal': bb_signals,
        'Fibonacci_Signal': fib_signals,
        'VWAP_Signal': vwap_signals,
        'Pattern_Signal': pattern_signals,
        'Stochastic_Signal': stoch_signals,
        'ADX_Signal': adx_signals,
        'ThreeLineStrike_Signal': tls_signals,
        'Ichimoku_Signal': ichimoku_signals,
        'VWAP_Slope_Signal': vwap_slope_signals,
        'Momentum_Signal': momentum_signals,
        'Combined_Signal': combined_signals
    })

    logger.info(f"Hoàn tất phát hiện Engulfing 15m. Tín hiệu: {sum(1 for s in signals if s in ['Long', 'Short'])} Long/Short, "
                f"{sum(1 for s in signals if s == 'Potential')} Potential")
    return result, pending_checks

# Hàm bổ sung để thống kê các lý do không hợp lệ
def summarize_invalid_reasons(invalid_reasons):
    """Thống kê các lý do không hợp lệ để phân tích.
    
    Args:
        invalid_reasons (list): Danh sách các lý do không hợp lệ.
    
    Returns:
        dict: Từ điển với số lần xuất hiện của mỗi lý do.
    """
    reasons_summary = {}
    for reasons in invalid_reasons:
        for reason in reasons:
            reasons_summary[reason] = reasons_summary.get(reason, 0) + 1
    logger.info(f"Tóm tắt lý do không hợp lệ: {reasons_summary}")
    return reasons_summary

# Hàm bổ sung để kiểm tra tín hiệu mạnh
def is_strong_signal(probability, criteria_met, config=None):
    """Kiểm tra xem tín hiệu có được coi là mạnh hay không.
    
    Args:
        probability (float): Xác suất tín hiệu.
        criteria_met (int): Số tiêu chí đạt được.
        config (dict): Từ điển chứa các ngưỡng cấu hình.
    
    Returns:
        bool: True nếu tín hiệu mạnh, False nếu không.
    """
    if config is None:
        config = load_config()
    result = probability >= config['prob_threshold'] and criteria_met >= config['min_criteria']
    logger.debug(f"Strong signal check: probability={probability:.2f}, criteria_met={criteria_met}, result={result}")
    return result