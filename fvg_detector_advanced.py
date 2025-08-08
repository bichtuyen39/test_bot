import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
from datetime import datetime
import pyarrow.parquet as pq
import pyarrow as pa
import os
import logging
from scipy.signal import argrelextrema
from ta.volatility import AverageTrueRange
from ta.trend import ADXIndicator
from ta.trend import MACD

# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Định nghĩa class lưu trữ thông tin FVG/IFVG
@dataclass
class FVGRegion:
    type: str  # Loại: 'Bullish FVG', 'Bearish FVG', 'Bullish IFVG', 'Bearish IFVG', 'True Gap'
    start_time: datetime
    end_time: datetime
    low_price: float
    high_price: float
    volume: float
    confluence: List[str]
    size: float
    is_valid: bool
    is_mitigated: bool
    timeframe: str
    atr: float
    rsi: Optional[float]
    macd: Optional[float]
    volume_profile_score: float
    value_area_high: float
    value_area_low: float
    poc: float
    timeframes_confluence: List[str]

class FVGDetectorAdvanced:
    def __init__(
        self,
        data_dict: Dict[str, pd.DataFrame],
        timeframes: List[str] = ['15M', '1H', '4H', '1D'],
        volume_threshold: float = 1.5,
        gap_size_threshold: float = 0.001,  # Từ test_functions - Copy.py để tăng số vùng FVG
        true_gap_threshold: float = 0.02,
        atr_period: int = 14,
        rsi_period: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        lookback: int = 20,
        fib_tolerance: float = 0.01,
        num_bins: int = 50,
        value_area_percentage: float = 0.7,
        adx_period: int = 14,
        adx_threshold: float = 20.0,
        prob_threshold: float = 65.0,
        min_body_percentage: float = 1.2,
        min_body_to_range: float = 0.15,
        doji_threshold: float = 0.12,
        hammer_threshold: float = 0.3,
        shadow_ratio: float = 2.0
        ):
        """
        Khởi tạo FVGDetectorAdvanced với hỗ trợ đa khung thời gian và phát hiện Mitigated FVG, True Gap, mô hình nến đảo chiều.

        Parameters:
        - data_dict: Dictionary chứa DataFrame cho mỗi khung thời gian
        - timeframes: Danh sách khung thời gian ('15M', '1H', '4H', '1D')
        - volume_threshold: Ngưỡng khối lượng cho IFVG
        - gap_size_threshold: Ngưỡng kích thước khoảng trống FVG
        - true_gap_threshold: Ngưỡng kích thước cho True Gap
        - atr_period, rsi_period, macd_*: Tham số chỉ báo
        - lookback: Số nến nhìn lại
        - fib_tolerance: Độ lệch Fibonacci
        - num_bins: Số bin tối thiểu cho Volume Profile
        - value_area_percentage: Tỷ lệ Value Area
        - adx_period, adx_threshold: Tham số ADX để lọc sideways
        - prob_threshold, min_body_percentage, min_body_to_range, doji_threshold, hammer_threshold, shadow_ratio: Tham số cho mô hình nến
        """
        self.data_dict = {tf: data.copy() for tf, data in data_dict.items()}
        self.timeframes = [tf.upper() for tf in timeframes if tf.upper() in ['15M', '1H', '4H', '1D']]
        self.volume_threshold = volume_threshold
        self.gap_size_threshold = gap_size_threshold
        self.true_gap_threshold = true_gap_threshold
        self.atr_period = atr_period
        self.rsi_period = rsi_period
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.lookback = lookback
        self.fib_tolerance = fib_tolerance
        self.num_bins = num_bins
        self.value_area_percentage = value_area_percentage
        self.adx_period = adx_period
        self.adx_threshold = adx_threshold
        self.prob_threshold = prob_threshold
        self.min_body_percentage = min_body_percentage
        self.min_body_to_range = min_body_to_range
        self.doji_threshold = doji_threshold
        self.hammer_threshold = hammer_threshold
        self.shadow_ratio = shadow_ratio
        self.validate_data()
        self.calculate_indicators()

    def validate_data(self):
        """Kiểm tra dữ liệu đầu vào cho các khung thời gian."""
        for tf in self.timeframes:
            if tf not in self.data_dict:
                logger.error(f"Thiếu dữ liệu cho khung thời gian {tf}")
                raise ValueError(f"Thiếu dữ liệu cho khung thời gian {tf}")
            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume', 'datetime']
            if not all(col in self.data_dict[tf].columns for col in required_columns):
                logger.error(f"Dữ liệu khung {tf} thiếu cột: {required_columns}")
                raise ValueError(f"Dữ liệu khung {tf} thiếu cột cần thiết")
            if len(self.data_dict[tf]) < max(self.rsi_period, self.atr_period, self.macd_slow, self.adx_period):
                logger.warning(f"Dữ liệu khung {tf} không đủ ({len(self.data_dict[tf])} nến) để tính chỉ báo")
        logger.info("Dữ liệu hợp lệ cho các khung: %s", self.timeframes)
    def calculate_atr(self, data, period=None):
        """Tính ATR cho dữ liệu giá."""
        if period is None:
            period = self.atr_period
        if len(data) < period:
            logger.warning(f"Dữ liệu không đủ ({len(data)} nến) để tính ATR với period={period}")
            return pd.Series(np.nan, index=data.index, name='atr')    
        atr_indicator = AverageTrueRange(high=data['High'], low=data['Low'], close=data['Close'], window=period)
        return atr_indicator.average_true_range()

    def calculate_rsi(self, data, period=None):
        """Tính RSI cho dữ liệu giá."""
        if period is None:
            period = self.rsi_period
        if len(data) < period:
            logger.warning(f"Dữ liệu không đủ ({len(data)} nến) để tính RSI với period={period}")
            return pd.Series(np.nan, index=data.index, name='rsi')
        delta = data['Close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    def calculate_macd(self, data, fast=None, slow=None, signal=None):
        """Tính MACD và signal line."""
        if fast is None:
            fast = self.macd_fast
        if slow is None:
            slow = self.macd_slow
        if signal is None:
            signal = self.macd_signal
        if len(data) < max(fast, slow, signal):
            logger.warning(f"Dữ liệu không đủ ({len(data)} nến) để tính MACD với fast={fast}, slow={slow}, signal={signal}")
            return pd.Series(np.nan, index=data.index, name='macd'), pd.Series(np.nan, index=data.index, name='macd_signal')
        macd_indicator = MACD(close=data['Close'], window_fast=fast, window_slow=slow, window_sign=signal)
        return macd_indicator.macd(), macd_indicator.macd_signal()

    def calculate_adx(self, data, period=None):
        """Tính ADX cho dữ liệu giá."""
        if period is None:
            period = self.adx_period
        if len(data) < period:
            logger.warning(f"Dữ liệu không đủ ({len(data)} nến) để tính ADX với period={period}")
            return pd.Series(np.nan, index=data.index, name='adx')    
        adx_indicator = ADXIndicator(high=data['High'], low=data['Low'], close=data['Close'], window=period)
        return adx_indicator.adx()

    def calculate_volume_profile(self, data: pd.DataFrame, start_idx: int, end_idx: int) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        """Tính Volume Profile với POC và bin động."""
        prices = []
        volumes = []
        atr = self.calculate_atr(data).iloc[end_idx-1] if end_idx > 0 else 0.01
        price_range = data['High'].iloc[start_idx:end_idx].max() - data['Low'].iloc[start_idx:end_idx].min()
        
        # Safeguard against zero or negative price range and small ATR
        if price_range <= 0:
            logger.warning(f"Price range is zero or negative at indices {start_idx}:{end_idx}, using default bins")
            num_bins = self.num_bins
        else:
            atr = max(atr, 0.01)  # Ensure ATR is not too small
            num_bins = max(self.num_bins, int(price_range / (atr / 10)))
            num_bins = min(num_bins, 1000)  # Cap maximum bins to prevent excessive computation

        for i in range(start_idx, end_idx):
            high = data['High'].iloc[i]
            low = data['Low'].iloc[i]
            volume = data['Volume'].iloc[i]
            price_steps = np.linspace(low, high, num=10)
            weights = np.ones(10) / 10
            prices.extend(price_steps)
            volumes.extend([volume * w for w in weights])

        if not prices:
            logger.warning(f"No prices calculated for volume profile at indices {start_idx}:{end_idx}")
            return np.array([]), np.array([]), 0.0, 0.0, 0.0

        price_min, price_max = min(prices), max(prices)
        if price_min == price_max:
            logger.warning(f"Price min equals price max at indices {start_idx}:{end_idx}, using default bins")
            bins = np.linspace(price_min - 0.01, price_max + 0.01, self.num_bins)
        else:
            bins = np.linspace(price_min, price_max, num_bins)
        
        volumes_hist, bin_edges = np.histogram(prices, bins=bins, weights=volumes)

        poc_idx = np.argmax(volumes_hist)
        poc = (bin_edges[poc_idx] + bin_edges[poc_idx + 1]) / 2 if len(bin_edges) > 1 else price_min

        total_volume = sum(volumes_hist)
        target_volume = total_volume * self.value_area_percentage
        sorted_indices = np.argsort(volumes_hist)[::-1]
        cumulative_volume = 0
        vah, val = price_max, price_min
        for idx in sorted_indices:
            cumulative_volume += volumes_hist[idx]
            if cumulative_volume >= target_volume:
                vah = bin_edges[idx + 1]
                val = bin_edges[idx]
                break

        logger.debug("Volume Profile: POC=%.4f, VAH=%.4f, VAL=%.4f, Bins=%d", poc, vah, val, num_bins)
        return bin_edges, volumes_hist, vah, val, poc

    def calculate_indicators(self):
        """Tính các chỉ báo kỹ thuật cho từng khung thời gian."""
        for tf in self.timeframes:
            data = self.data_dict[tf]
            if len(data) < max(self.rsi_period, self.atr_period, self.macd_slow, self.adx_period):
                logger.warning(f"Dữ liệu khung {tf} không đủ ({len(data)} nến) để tính chỉ báo")
                continue
            # Tính ATR
            atr = self.calculate_atr(data)
            if not isinstance(atr, pd.Series):
                atr = pd.Series(atr, index=data.index, name='atr')
            data.loc[:, 'atr'] = atr
            # Tính RSI
            rsi = self.calculate_rsi(data)
            if not isinstance(rsi, pd.Series):
                rsi = pd.Series(rsi, index=data.index, name='rsi')
            data.loc[:, 'rsi'] = rsi
            # Tính MACD
            macd, signal = self.calculate_macd(data)
            if not isinstance(macd, pd.Series):
                macd = pd.Series(macd, index=data.index, name='macd')
            if not isinstance(signal, pd.Series):
                signal = pd.Series(signal, index=data.index, name='macd_signal')
            data.loc[:, 'macd'] = macd
            data.loc[:, 'macd_signal'] = signal
            # Tính ADX
            adx = self.calculate_adx(data)
            if not isinstance(adx, pd.Series):
                adx = pd.Series(adx, index=data.index, name='adx')
            data.loc[:, 'adx'] = adx
        logger.info("Đã tính các chỉ báo cho các khung thời gian: %s", self.timeframes)
    def calculate_fibonacci_levels(self, data: pd.DataFrame, start_idx: int, end_idx: int) -> List[float]:
        """Tính Fibonacci Retracement."""
        high = data['High'].iloc[start_idx:end_idx].max()
        low = data['Low'].iloc[start_idx:end_idx].min()
        diff = high - low
        levels = [low + level * diff for level in [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]]
        logger.debug("Fibonacci levels từ %d đến %d: %s", start_idx, end_idx, levels)
        return levels

    def detect_order_block(self, data: pd.DataFrame, idx: int) -> Optional[Tuple[float, float]]:
        """Phát hiện Order Block."""
        if idx < 2:
            return None
        prev_candle = data.iloc[idx - 1]
        if prev_candle['Close'] > prev_candle['Open']:
            return (prev_candle['Low'], prev_candle['High'])
        elif prev_candle['Close'] < prev_candle['Open']:
            return (prev_candle['Low'], prev_candle['High'])
        return None

    def detect_breaker_block(self, data: pd.DataFrame, idx: int) -> Optional[Tuple[float, float]]:
        """Phát hiện Breaker Block."""
        if idx < 10:
            return None
        swing_highs = argrelextrema(data['High'].iloc[:idx].values, np.greater, order=5)[0]
        swing_lows = argrelextrema(data['Low'].iloc[:idx].values, np.less, order=5)[0]
        if len(swing_highs) > 0 and data['Close'].iloc[idx] > data['High'].iloc[swing_highs[-1]]:
            return (data['Low'].iloc[swing_highs[-1]], data['High'].iloc[swing_highs[-1]])
        if len(swing_lows) > 0 and data['Close'].iloc[idx] < data['Low'].iloc[swing_lows[-1]]:
            return (data['Low'].iloc[swing_lows[-1]], data['High'].iloc[swing_lows[-1]])
        return None

    def detect_liquidity_grab(self, data: pd.DataFrame, idx: int) -> Optional[Tuple[float, float]]:
        """Phát hiện Liquidity Grab."""
        if idx < 5:
            return None
        swing_highs = argrelextrema(data['High'].iloc[:idx].values, np.greater, order=5)[0]
        swing_lows = argrelextrema(data['Low'].iloc[:idx].values, np.less, order=5)[0]
        if len(swing_highs) > 0 and data['High'].iloc[idx] > data['High'].iloc[swing_highs[-1]]:
            return (data['High'].iloc[swing_highs[-1]], data['High'].iloc[idx])
        if len(swing_lows) > 0 and data['Low'].iloc[idx] < data['Low'].iloc[swing_lows[-1]]:
            return (data['Low'].iloc[idx], data['Low'].iloc[swing_lows[-1]])
        return None

    def is_valid_candle_pattern(self, candle_1: pd.Series, candle_2: Optional[pd.Series] = None, 
                              candle_3: Optional[pd.Series] = None) -> Tuple[bool, List[str]]:
        """Kiểm tra tính hợp lệ của các mô hình nến."""
        reasons = []
        valid = True
        candles = [candle_1] if candle_2 is None else [candle_1, candle_2] if candle_3 is None else [candle_1, candle_2, candle_3]
        
        try:
            for candle in candles:
                body = abs(candle['Close'] - candle['Open'])
                range_candle = candle['High'] - candle['Low']
                if range_candle == 0 or body < range_candle * self.min_body_to_range:
                    reasons.append(f"Thân nến quá nhỏ so với biên độ: {body/range_candle:.2%}")
                    valid = False
                upper_shadow = candle['High'] - max(candle['Open'], candle['Close'])
                lower_shadow = min(candle['Open'], candle['Close']) - candle['Low']
                shadow_ratio = (upper_shadow + lower_shadow) / body if body > 0 else float('inf')
                if shadow_ratio > 0.6:
                    reasons.append(f"Bóng nến quá dài: {shadow_ratio:.2f}")
                    valid = False
            return valid, reasons
        except KeyError as e:
            reasons.append(f"Lỗi: Thiếu cột dữ liệu {str(e)}")
            return False, reasons
        except Exception as e:
            reasons.append(f"Lỗi không xác định: {str(e)}")
            return False, reasons

    def get_middle_candle_type(self, candle: pd.Series) -> str:
        """Xác định loại nến giữa cho Morning/Evening Star."""
        body = abs(candle['Close'] - candle['Open'])
        range_candle = candle['High'] - candle['Low']
        upper_shadow = candle['High'] - max(candle['Open'], candle['Close'])
        lower_shadow = min(candle['Open'], candle['Close']) - candle['Low']
        
        if range_candle == 0:
            return "Invalid"
        
        if body < range_candle * self.doji_threshold:
            return "Doji"
        elif (upper_shadow > body * self.shadow_ratio and lower_shadow < body * 0.5) or \
             (lower_shadow > body * self.shadow_ratio and upper_shadow < body * 0.5):
            return "Pinbar"
        elif body < range_candle * 0.5 and abs(upper_shadow - lower_shadow) / max(upper_shadow, lower_shadow, 0.0001) < 0.5:
            return "Spinning Top"
        elif body < range_candle * 0.5:
            return "Small Candle"
        return "Other"

    def calculate_pattern_probability(self, candle_1: pd.Series, candle_2: Optional[pd.Series] = None,
                                    candle_3: Optional[pd.Series] = None, pattern_type: Optional[str] = None,
                                    historical_data: Optional[pd.DataFrame] = None, 
                                    timeframe_minutes: int = 15, volume: Optional[float] = None, 
                                    avg_volume: Optional[float] = None) -> Tuple[float, List[str]]:
        """Tính xác suất xuất hiện mô hình nến đảo chiều tại nến hiện tại."""
        reasons = []
        prob = 0.0
        
        try:
            if candle_3 is not None:
                body_1 = abs(candle_1['Close'] - candle_1['Open'])
                body_2 = abs(candle_2['Close'] - candle_2['Open'])
                body_3 = abs(candle_3['Close'] - candle_3['Open'])
                range_3 = candle_3['High'] - candle_3['Low']
                if body_1 == 0 or body_3 == 0 or range_3 == 0:
                    reasons.append("Thân nến hoặc biên độ quá nhỏ")
                    return 0.0, reasons
                prob = min(body_3 / (body_1 + body_2) if (body_1 + body_2) > 0 else 0.0, 1.0)
                if "Morning Star" in pattern_type or "Evening Star" in pattern_type:
                    middle_type = self.get_middle_candle_type(candle_2)
                    if middle_type == "Doji":
                        prob *= 1.2
                    elif middle_type == "Pinbar":
                        prob *= 1.15
                    elif middle_type == "Spinning Top":
                        prob *= 1.1
                    elif middle_type == "Small Candle":
                        prob *= 1.05
                    gap_valid = (candle_2['Low'] > candle_1['High'] * (1 + 0.005) or 
                                 candle_3['Open'] > candle_2['High'] * (1 + 0.005)) if "Morning Star" in pattern_type else \
                                (candle_2['High'] < candle_1['Low'] * (1 - 0.005) or 
                                 candle_3['Open'] < candle_2['Low'] * (1 - 0.005))
                    if gap_valid:
                        prob *= 1.1
                        reasons.append("Có gap, tăng xác suất")
                elif pattern_type in ["Three White Soldiers", "Three Black Crows"]:
                    if body_1 > body_1 * 0.5 and body_2 > body_1 * 0.5 and body_3 > body_1 * 0.5:
                        prob *= 1.15
                elif pattern_type in ["Bullish Abandoned Baby", "Bearish Abandoned Baby"]:
                    gap_valid = (candle_2['Low'] > candle_1['High'] * (1 + 0.005) and 
                                 candle_2['Low'] > candle_3['High'] * (1 + 0.005)) if pattern_type == "Bullish Abandoned Baby" else \
                                (candle_2['High'] < candle_1['Low'] * (1 - 0.005) and 
                                 candle_2['High'] < candle_3['Low'] * (1 - 0.005))
                    if gap_valid:
                        prob *= 1.25
            elif candle_2 is not None:
                body_1 = abs(candle_1['Close'] - candle_1['Open'])
                body_2 = abs(candle_2['Close'] - candle_2['Open'])
                range_2 = candle_2['High'] - candle_2['Low']
                if body_1 == 0 or body_2 == 0 or range_2 == 0:
                    reasons.append("Thân nến hoặc biên độ quá nhỏ")
                    return 0.0, reasons
                prob = min(body_2 / body_1 if body_1 > 0 else 0.0, 1.0)
                if pattern_type in ["Bullish Engulfing", "Bearish Engulfing", "Kicker Bullish", "Kicker Bearish"]:
                    if body_2 > body_1 * self.min_body_percentage:
                        prob *= 1.2
                    upper_shadow = candle_2['High'] - max(candle_2['Open'], candle_2['Close'])
                    lower_shadow = min(candle_2['Open'], candle_2['Close']) - candle_2['Low']
                    shadow_ratio = (upper_shadow + lower_shadow) / body_2 if body_2 > 0 else float('inf')
                    if shadow_ratio < 0.3:
                        prob *= 1.1
                elif pattern_type in ["Bullish Harami", "Bearish Harami"]:
                    if body_2 < body_1 * 0.5:
                        prob *= 1.15
                elif pattern_type in ["Piercing Line", "Dark Cloud Cover"]:
                    if candle_2['Close'] > (candle_1['Open'] + candle_1['Close']) / 2 and candle_2['Close'] < candle_1['Open'] or \
                       candle_2['Close'] < (candle_1['Open'] + candle_1['Close']) / 2 and candle_2['Close'] > candle_1['Open']:
                        prob *= 1.1
                elif pattern_type in ["Tweezer Top", "Tweezer Bottom"]:
                    if abs(candle_2['High' if pattern_type == "Tweezer Top" else 'Low'] - 
                           candle_1['High' if pattern_type == "Tweezer Top" else 'Low']) / candle_1['High' if pattern_type == "Tweezer Top" else 'Low'] < 0.005:
                        prob *= 1.2
            else:
                body_1 = abs(candle_1['Close'] - candle_1['Open'])
                range_1 = candle_1['High'] - candle_1['Low']
                if range_1 == 0:
                    reasons.append("Biên độ nến quá nhỏ")
                    return 0.0, reasons
                prob = min(body_1 / range_1 if range_1 > 0 else 0.0, 1.0)
                if pattern_type == "Doji":
                    if body_1 < range_1 * self.doji_threshold:
                        prob *= 1.2
                elif pattern_type in ["Hammer", "Inverted Hammer", "Hanging Man", "Shooting Star"]:
                    upper_shadow = candle_1['High'] - max(candle_1['Open'], candle_1['Close'])
                    lower_shadow = min(candle_1['Open'], candle_1['Close']) - candle_1['Low']
                    if (upper_shadow > body_1 * self.shadow_ratio or lower_shadow > body_1 * self.shadow_ratio) and body_1 < range_1 * self.hammer_threshold:
                        prob *= 1.15
                elif pattern_type in ["Bullish Belt Hold", "Bearish Belt Hold"]:
                    if body_1 > range_1 * 0.8 and \
                       (candle_1['Open'] == candle_1['Low'] if pattern_type == "Bullish Belt Hold" else candle_1['Open'] == candle_1['High']):
                        prob *= 1.25

            if volume is not None and avg_volume is not None and avg_volume > 0:
                volume_factor = min(volume / avg_volume, 1.5)
                prob *= volume_factor
                if volume_factor > 1.2:
                    reasons.append("Volume cao, tăng xác suất")
            else:
                reasons.append("Thiếu dữ liệu volume")
                prob *= 0.9

            if historical_data is not None and len(historical_data) > 10:
                historical_data['TR'] = np.maximum(
                    historical_data['High'] - historical_data['Low'],
                    np.maximum(
                        abs(historical_data['High'] - historical_data['Close'].shift(1)),
                        abs(historical_data['Low'] - historical_data['Close'].shift(1))
                    )
                )
                avg_atr = historical_data['TR'].iloc[-10:].mean()
                current_range = (candle_3 if candle_3 is not None else candle_2 if candle_2 is not None else candle_1)['High'] - \
                               (candle_3 if candle_3 is not None else candle_2 if candle_2 is not None else candle_1)['Low']
                if avg_atr > 0 and current_range > avg_atr:
                    prob *= 1.1
                    reasons.append("Biên độ lớn hơn ATR, tăng xác suất")
                elif avg_atr > 0:
                    prob *= 0.9
                    reasons.append("Biên độ nhỏ hơn ATR, giảm xác suất")

            prob = min(max(prob, 0), 1) * 100
            return prob, reasons
        except Exception as e:
            reasons.append(f"Lỗi tính xác suất: {str(e)}")
            return 0.0, reasons

    def is_single_candle_reversal(self, candle: pd.Series) -> Tuple[Optional[str], Optional[str], bool, List[str]]:
        """Kiểm tra các mô hình 1 nến đảo chiều."""
        try:
            body = abs(candle['Close'] - candle['Open'])
            range_candle = candle['High'] - candle['Low']
            upper_shadow = candle['High'] - max(candle['Open'], candle['Close'])
            lower_shadow = min(candle['Open'], candle['Close']) - candle['Low']
            
            valid, reasons = self.is_valid_candle_pattern(candle)
            if not valid:
                return None, None, False, reasons
            
            is_doji = body < range_candle * self.doji_threshold if range_candle > 0 else False
            is_hammer = (body < range_candle * self.hammer_threshold and 
                        lower_shadow > body * self.shadow_ratio and 
                        upper_shadow < body * 0.5 and
                        candle['Close'] > candle['Open'])
            is_inverted_hammer = (body < range_candle * self.hammer_threshold and 
                                 upper_shadow > body * self.shadow_ratio and 
                                 lower_shadow < body * 0.5 and 
                                 candle['Close'] > candle['Open'])
            is_hanging_man = (body < range_candle * self.hammer_threshold and 
                             lower_shadow > body * self.shadow_ratio and 
                             upper_shadow < body * 0.5 and
                             candle['Close'] < candle['Open'])
            is_shooting_star = (body < range_candle * self.hammer_threshold and 
                               upper_shadow > body * self.shadow_ratio and 
                               lower_shadow < body * 0.5 and 
                               candle['Close'] < candle['Open'])
            is_bullish_belt = (candle['Close'] > candle['Open'] and 
                              body > range_candle * 0.8 and 
                              upper_shadow < body * 0.1 and 
                              candle['Open'] == candle['Low'])
            is_bearish_belt = (candle['Close'] < candle['Open'] and 
                              body > range_candle * 0.8 and 
                              lower_shadow < body * 0.1 and 
                              candle['Open'] == candle['High'])
            
            if is_doji:
                return "Doji", "Neutral", False, []
            elif is_hammer:
                return "Hammer", "Long", True, []
            elif is_inverted_hammer:
                return "Inverted Hammer", "Long", True, []
            elif is_hanging_man:
                return "Hanging Man", "Short", True, []
            elif is_shooting_star:
                return "Shooting Star", "Short", True, []
            elif is_bullish_belt:
                return "Bullish Belt Hold", "Long", True, []
            elif is_bearish_belt:
                return "Bearish Belt Hold", "Short", True, []
            return None, None, False, ["Không khớp mô hình 1 nến"]
        except Exception as e:
            return None, None, False, [f"Lỗi: {str(e)}"]

    def is_two_candle_reversal(self, candle_1: pd.Series, candle_2: pd.Series) -> Tuple[Optional[str], Optional[str], bool, List[str]]:
        """Kiểm tra các mô hình 2 nến đảo chiều."""
        try:
            body_1 = abs(candle_1['Close'] - candle_1['Open'])
            body_2 = abs(candle_2['Close'] - candle_2['Open'])
            range_1 = candle_1['High'] - candle_1['Low']
            range_2 = candle_2['High'] - candle_2['Low']
            
            valid, reasons = self.is_valid_candle_pattern(candle_1, candle_2)
            if not valid:
                return None, None, False, reasons
            
            bullish_engulfing = (candle_1['Close'] < candle_1['Open'] and 
                                candle_2['Close'] > candle_2['Open'] and 
                                candle_2['Close'] > candle_1['High'] and 
                                candle_2['Open'] < candle_1['Low'] and 
                                body_2 > body_1 * self.min_body_percentage)
            bearish_engulfing = (candle_1['Close'] > candle_1['Open'] and 
                                candle_2['Close'] < candle_2['Open'] and 
                                candle_2['Close'] < candle_1['Low'] and 
                                candle_2['Open'] > candle_1['High'] and 
                                body_2 > body_1 * self.min_body_percentage)
            bullish_harami = (candle_1['Close'] < candle_1['Open'] and 
                             candle_2['Close'] > candle_2['Open'] and 
                             candle_2['High'] < candle_1['High'] and 
                             candle_2['Low'] > candle_1['Low'] and 
                             body_2 < body_1 * 0.5)
            bearish_harami = (candle_1['Close'] > candle_1['Open'] and 
                             candle_2['Close'] < candle_2['Open'] and 
                             candle_2['High'] < candle_1['High'] and 
                             candle_2['Low'] > candle_1['Low'] and 
                             body_2 < body_1 * 0.5)
            piercing_line = (candle_1['Close'] < candle_1['Open'] and 
                            candle_2['Close'] > candle_2['Open'] and 
                            candle_2['Open'] < candle_1['Low'] and 
                            candle_2['Close'] > (candle_1['Open'] + candle_1['Close']) / 2 and 
                            candle_2['Close'] < candle_1['Open'])
            dark_cloud_cover = (candle_1['Close'] > candle_1['Open'] and 
                               candle_2['Close'] < candle_2['Open'] and 
                               candle_2['Open'] > candle_1['High'] and 
                               candle_2['Close'] < (candle_1['Open'] + candle_1['Close']) / 2 and 
                               candle_2['Close'] > candle_1['Open'])
            tweezer_top = (candle_1['Close'] > candle_1['Open'] and 
                          candle_2['Close'] < candle_2['Open'] and 
                          abs(candle_1['High'] - candle_2['High']) / candle_1['High'] < 0.005 and 
                          candle_2['High'] == max(candle_2['High'], candle_2['Open'], candle_2['Close']))
            tweezer_bottom = (candle_1['Close'] < candle_1['Open'] and 
                             candle_2['Close'] > candle_2['Open'] and 
                             abs(candle_1['Low'] - candle_2['Low']) / candle_1['Low'] < 0.005 and 
                             candle_2['Low'] == min(candle_2['Low'], candle_2['Open'], candle_2['Close']))
            kicker_bullish = (candle_1['Close'] < candle_1['Open'] and 
                             candle_2['Close'] > candle_2['Open'] and 
                             candle_2['Open'] > candle_1['Close'] and 
                             candle_2['Low'] > candle_1['High'])
            kicker_bearish = (candle_1['Close'] > candle_1['Open'] and 
                             candle_2['Close'] < candle_2['Open'] and 
                             candle_2['Open'] < candle_1['Close'] and 
                             candle_2['High'] < candle_1['Low'])
            
            if bullish_engulfing:
                return "Bullish Engulfing", "Long", True, []
            elif bearish_engulfing:
                return "Bearish Engulfing", "Short", True, []
            elif bullish_harami:
                return "Bullish Harami", "Long", True, []
            elif bearish_harami:
                return "Bearish Harami", "Short", True, []
            elif piercing_line:
                return "Piercing Line", "Long", True, []
            elif dark_cloud_cover:
                return "Dark Cloud Cover", "Short", True, []
            elif tweezer_top:
                return "Tweezer Top", "Short", True, []
            elif tweezer_bottom:
                return "Tweezer Bottom", "Long", True, []
            elif kicker_bullish:
                return "Kicker Bullish", "Long", True, []
            elif kicker_bearish:
                return "Kicker Bearish", "Short", True, []
            return None, None, False, ["Không khớp mô hình 2 nến"]
        except Exception as e:
            return None, None, False, [f"Lỗi: {str(e)}"]

    def is_three_candle_reversal(self, candle_1: pd.Series, candle_2: pd.Series, candle_3: pd.Series) -> Tuple[Optional[str], Optional[str], bool, List[str]]:
        """Kiểm tra các mô hình 3 nến đảo chiều."""
        try:
            body_1 = abs(candle_1['Close'] - candle_1['Open'])
            body_2 = abs(candle_2['Close'] - candle_2['Open'])
            body_3 = abs(candle_3['Close'] - candle_3['Open'])
            
            valid, reasons = self.is_valid_candle_pattern(candle_1, candle_2, candle_3)
            if not valid:
                return None, None, False, reasons
            
            three_white_soldiers = (candle_1['Close'] > candle_1['Open'] and 
                                  candle_2['Close'] > candle_2['Open'] and 
                                  candle_3['Close'] > candle_3['Open'] and 
                                  candle_2['Close'] > candle_1['Close'] and 
                                  candle_3['Close'] > candle_2['Close'])
            three_black_crows = (candle_1['Close'] < candle_1['Open'] and 
                                candle_2['Close'] < candle_2['Open'] and 
                                candle_3['Close'] < candle_3['Open'] and 
                                candle_2['Close'] < candle_1['Close'] and 
                                candle_3['Close'] < candle_2['Close'])
            bullish_abandoned_baby = (candle_1['Close'] < candle_1['Open'] and 
                                     body_2 < (candle_2['High'] - candle_2['Low']) * self.doji_threshold and 
                                     candle_3['Close'] > candle_3['Open'] and 
                                     candle_2['Low'] > candle_1['High'] and 
                                     candle_2['Low'] > candle_3['High'])
            bearish_abandoned_baby = (candle_1['Close'] > granules_1['Open'] and 
                                     body_2 < (candle_2['High'] - candle_2['Low']) * self.doji_threshold and 
                                     candle_3['Close'] < candle_3['Open'] and 
                                     candle_2['High'] < candle_1['Low'] and 
                                     candle_2['High'] < candle_3['Low'])
            three_inside_up = (candle_1['Close'] < candle_1['Open'] and 
                              candle_2['Close'] > candle_2['Open'] and 
                              candle_2['High'] < candle_1['High'] and 
                              candle_2['Low'] > candle_1['Low'] and 
                              candle_3['Close'] > candle_3['Open'] and 
                              candle_3['Close'] > candle_2['Close'])
            three_inside_down = (candle_1['Close'] > candle_1['Open'] and 
                                candle_2['Close'] < candle_2['Open'] and 
                                candle_2['High'] < candle_1['High'] and 
                                candle_2['Low'] > candle_1['Low'] and 
                                candle_3['Close'] < candle_3['Open'] and 
                                candle_3['Close'] < candle_2['Close'])
            three_outside_up = (candle_1['Close'] < candle_1['Open'] and 
                               candle_2['Close'] > candle_2['Open'] and 
                               candle_2['Close'] > candle_1['High'] and 
                               candle_2['Open'] < candle_1['Low'] and 
                               candle_3['Close'] > candle_3['Open'] and 
                               candle_3['Close'] > candle_2['Close'])
            three_outside_down = (candle_1['Close'] > candle_1['Open'] and 
                                 candle_2['Close'] < candle_2['Open'] and 
                                 candle_2['Close'] < candle_1['Low'] and 
                                 candle_2['Open'] > candle_1['High'] and 
                                 candle_3['Close'] < candle_3['Open'] and 
                                 candle_3['Close'] < candle_2['Close'])
            bullish_doji_star = (candle_1['Close'] < candle_1['Open'] and 
                                body_2 < (candle_2['High'] - candle_2['Low']) * self.doji_threshold and 
                                candle_3['Close'] > candle_3['Open'] and 
                                candle_2['Close'] < candle_1['Close'])
            bearish_doji_star = (candle_1['Close'] > candle_1['Open'] and 
                                body_2 < (candle_2['High'] - candle_2['Low']) * self.doji_threshold and 
                                candle_3['Close'] < candle_3['Open'] and 
                                candle_2['Close'] > candle_1['Close'])
            
            if three_white_soldiers:
                return "Three White Soldiers", "Long", True, []
            elif three_black_crows:
                return "Three Black Crows", "Short", True, []
            elif bullish_abandoned_baby:
                return "Bullish Abandoned Baby", "Long", True, []
            elif bearish_abandoned_baby:
                return "Bearish Abandoned Baby", "Short", True, []
            elif three_inside_up:
                return "Three Inside Up", "Long", True, []
            elif three_inside_down:
                return "Three Inside Down", "Short", True, []
            elif three_outside_up:
                return "Three Outside Up", "Long", True, []
            elif three_outside_down:
                return "Three Outside Down", "Short", True, []
            elif bullish_doji_star:
                return "Bullish Doji Star", "Long", False, []
            elif bearish_doji_star:
                return "Bearish Doji Star", "Short", False, []
            return None, None, False, ["Không khớp mô hình 3 nến"]
        except Exception as e:
            return None, None, False, [f"Lỗi: {str(e)}"]

    def detect_candle_patterns(self, data: pd.DataFrame, idx: int) -> List[str]:
        """Phát hiện tất cả mô hình nến đảo chiều tại chỉ số idx."""
        if idx < 2:
            return []
        
        candle_1 = data.iloc[idx-2]
        candle_2 = data.iloc[idx-1]
        candle_3 = data.iloc[idx]
        avg_volume = self.calculate_volume_average(data, idx)
        patterns = []

        # Kiểm tra mô hình 3 nến
        pattern_3, signal_3, is_strong_3, reasons_3 = self.is_three_candle_reversal(candle_1, candle_2, candle_3)
        if pattern_3:
            prob_3, _ = self.calculate_pattern_probability(
                candle_1, candle_2, candle_3, pattern_type=pattern_3,
                historical_data=data.iloc[max(0, idx-100):idx],
                timeframe_minutes=15, volume=candle_3['Volume'], avg_volume=avg_volume
            )
            if prob_3 >= self.prob_threshold:
                patterns.append(pattern_3)

        # Kiểm tra mô hình 2 nến
        pattern_2, signal_2, is_strong_2, reasons_2 = self.is_two_candle_reversal(candle_2, candle_3)
        if pattern_2:
            prob_2, _ = self.calculate_pattern_probability(
                candle_2, candle_3, None, pattern_type=pattern_2,
                historical_data=data.iloc[max(0, idx-100):idx],
                timeframe_minutes=15, volume=candle_3['Volume'], avg_volume=avg_volume
            )
            if prob_2 >= self.prob_threshold:
                patterns.append(pattern_2)

        # Kiểm tra mô hình 1 nến
        pattern_1, signal_1, is_strong_1, reasons_1 = self.is_single_candle_reversal(candle_3)
        if pattern_1 and signal_1 != "Neutral":
            prob_1, _ = self.calculate_pattern_probability(
                candle_3, None, None, pattern_type=pattern_1,
                historical_data=data.iloc[max(0, idx-100):idx],
                timeframe_minutes=15, volume=candle_3['Volume'], avg_volume=avg_volume
            )
            if prob_1 >= self.prob_threshold:
                patterns.append(pattern_1)

        return patterns

    def calculate_volume_profile_score(self, data: pd.DataFrame, idx: int, low_price: float, high_price: float) -> float:
        """Tính điểm Volume Profile dựa trên vị trí của FVG so với POC và Value Area."""
        start_idx = max(0, idx - self.lookback)
        try:
            # Gọi calculate_volume_profile để lấy bin_edges và volumes với cùng số lượng bins
            bin_edges, volumes, vah, val, poc = self.calculate_volume_profile(data, start_idx, idx)
            
            if len(volumes) == 0 or len(bin_edges) < 2:
                logger.warning(f"Không có dữ liệu Volume Profile tại chỉ số {idx}, trả về điểm 0")
                return 0.0
            
            # Tính tổng khối lượng trong vùng FVG
            fvg_volume = 0.0
            for i in range(len(bin_edges) - 1):
                bin_low = bin_edges[i]
                bin_high = bin_edges[i + 1]
                # Kiểm tra xem bin có nằm trong vùng FVG (low_price, high_price) không
                if bin_low <= high_price and bin_high >= low_price:
                    fvg_volume += volumes[i]
            
            # Tính tổng khối lượng của Volume Profile
            total_volume = sum(volumes)
            if total_volume == 0:
                logger.warning(f"Tổng khối lượng bằng 0 tại chỉ số {idx}, trả về điểm 0")
                return 0.0
            
            # Tính điểm dựa trên tỷ lệ khối lượng trong vùng FVG và vị trí so với POC/Value Area
            score = (fvg_volume / total_volume) * 100
            if low_price <= poc <= high_price:
                score *= 1.5  # Tăng điểm nếu FVG chứa POC
            if low_price >= val and high_price <= vah:
                score *= 1.2  # Tăng điểm nếu FVG nằm trong Value Area
            
            logger.debug(f"Volume Profile Score tại {idx}: {score:.2f}, FVG Volume: {fvg_volume:.2f}, Total Volume: {total_volume:.2f}")
            return score
        except Exception as e:
            logger.error(f"Lỗi khi tính Volume Profile Score tại chỉ số {idx}: {str(e)}")
            return 0.0
    def calculate_volume_average(self, data: pd.DataFrame, idx: int) -> float:
        """Tính khối lượng trung bình."""
        start = max(0, idx - self.lookback)
        return data['Volume'].iloc[start:idx].mean()

    def is_fvg_valid_and_mitigated(self, data: pd.DataFrame, fvg: FVGRegion, current_idx: int) -> Tuple[bool, bool]:
        """Kiểm tra FVG có hợp lệ và đã mitigated chưa."""
        is_valid = True
        is_mitigated = False
        for i in range(current_idx, len(data)):
            candle = data.iloc[i]
            if fvg.type.startswith('Bullish'):
                if candle['Low'] <= fvg.high_price and candle['High'] >= fvg.low_price:
                    is_valid = False
                    is_mitigated = True
                    logger.debug("FVG/IFVG tại %s không hợp lệ, đã mitigated", fvg.start_time)
                    break
            else:
                if candle['High'] >= fvg.low_price and candle['Low'] <= fvg.high_price:
                    is_valid = False
                    is_mitigated = True
                    logger.debug("FVG/IFVG tại %s không hợp lệ, đã mitigated", fvg.start_time)
                    break
        if is_valid:
            logger.debug("FVG/IFVG tại %s hợp lệ", fvg.start_time)
        return is_valid, is_mitigated

    def confirm_signal_in_fvg(self, signal: str, price: float, timestamp: pd.Timestamp, fvg_list: List[FVGRegion], timeframe: str) -> Tuple[bool, Optional[FVGRegion]]:
        """Xác nhận tín hiệu nằm trong vùng FVG/IFVG trên khung thời gian cụ thể."""
        for fvg in fvg_list:
            if fvg.timeframe == timeframe and fvg.start_time <= timestamp <= fvg.end_time and not fvg.is_mitigated:
                if fvg.is_valid:
                    if (signal == 'Long' and 'Bullish' in fvg.type and fvg.low_price <= price <= fvg.high_price) or \
                       (signal == 'Short' and 'Bearish' in fvg.type and fvg.low_price <= price <= fvg.high_price):
                        logger.debug(f"Tín hiệu {signal} được xác nhận trong {fvg.type} tại {timestamp}")
                        return True, fvg
        logger.debug(f"Không tìm thấy vùng FVG hợp lệ cho tín hiệu {signal} tại {timestamp}")
        return False, None

    def detect_fvg(self):
        """Phát hiện các vùng FVG và IFVG trên các khung thời gian."""
        fvg_list = []
        for tf in self.timeframes:
            data = self.data_dict[tf]
            if len(data) < 3:
                logger.warning(f"Dữ liệu khung {tf} không đủ ({len(data)} nến) để phát hiện FVG")
                continue
            # Tính trung bình khối lượng
            volume_avg = data['Volume'].rolling(window=self.lookback, min_periods=1).mean()
            for i in range(2, len(data)):
                candle_1 = data.iloc[i-2]
                candle_2 = data.iloc[i-1]
                candle_3 = data.iloc[i]
                atr = candle_2['atr'] if pd.notna(candle_2['atr']) else 1e-6
                rsi = candle_2['rsi'] if pd.notna(candle_2['rsi']) else 50.0
                macd = (candle_2['macd'] - candle_2['macd_signal']) if pd.notna(candle_2['macd']) and pd.notna(candle_2['macd_signal']) else 0.0

                # Kiểm tra Close để tránh chia cho 0
                if candle_2['Close'] <= 1e-6:
                    logger.warning(f"Giá Close quá nhỏ tại {candle_2['datetime']} khung {tf}, bỏ qua nến này")
                    continue

                # Phát hiện Bullish FVG
                if candle_1['High'] < candle_3['Low']:
                    gap_size = (candle_3['Low'] - candle_1['High']) / candle_2['Close']
                    dynamic_threshold = max(self.gap_size_threshold, atr / candle_2['Close'] if atr > 1e-6 else self.gap_size_threshold)
                    if np.isinf(gap_size) or np.isnan(gap_size) or np.isinf(dynamic_threshold) or np.isnan(dynamic_threshold):
                        logger.warning(f"Gap_size hoặc dynamic_threshold không hợp lệ tại {candle_2['datetime']} khung {tf}, bỏ qua")
                        continue
                    logger.debug(f"Bullish FVG tại {candle_2['datetime']}: gap_size={gap_size:.6f}, dynamic_threshold={dynamic_threshold:.6f}, volume={candle_2['Volume']:.2f}, volume_avg={volume_avg.iloc[i-1]:.2f}")
                    is_ifvg = gap_size > dynamic_threshold and candle_2['Volume'] > volume_avg.iloc[i-1] * self.volume_threshold

                    confluence = []
                    try:
                        fib_levels = self.calculate_fibonacci_levels(data, max(0, i-20), i)
                        if any(abs(level - candle_1['High']) / candle_1['High'] < self.fib_tolerance for level in fib_levels):
                            confluence.append("Fibonacci")
                    except AttributeError:
                        logger.warning(f"Hàm calculate_fibonacci_levels chưa được định nghĩa cho khung {tf}")
                    try:
                        ob = self.detect_order_block(data, i-1)
                        if ob and ob[0] <= candle_3['Low'] <= ob[1]:
                            confluence.append("Order Block")
                    except AttributeError:
                        logger.warning(f"Hàm detect_order_block chưa được định nghĩa cho khung {tf}")
                    try:
                        bb = self.detect_breaker_block(data, i-1)
                        if bb and bb[0] <= candle_3['Low'] <= bb[1]:
                            confluence.append("Breaker Block")
                    except AttributeError:
                        logger.warning(f"Hàm detect_breaker_block chưa được định nghĩa cho khung {tf}")
                    try:
                        liq = self.detect_liquidity_grab(data, i-1)
                        if liq and liq[0] <= candle_3['Low'] <= liq[1]:
                            confluence.append("Liquidity Grab")
                    except AttributeError:
                        logger.warning(f"Hàm detect_liquidity_grab chưa được định nghĩa cho khung {tf}")
                    try:
                        patterns = self.detect_candle_patterns(data, i)
                        confluence.extend(patterns)
                    except AttributeError:
                        logger.warning(f"Hàm detect_candle_patterns chưa được định nghĩa cho khung {tf}")

                    start_idx = max(0, i - self.lookback)
                    try:
                        bins, volumes, vah, val, poc = self.calculate_volume_profile(data, start_idx, i)
                        volume_profile_score = self.calculate_volume_profile_score(data, i-1, candle_1['High'], candle_3['Low'])
                    except AttributeError:
                        logger.warning(f"Hàm calculate_volume_profile hoặc calculate_volume_profile_score chưa được định nghĩa cho khung {tf}")
                        vah, val, poc, volume_profile_score = candle_2['High'], candle_2['Low'], candle_2['Close'], 0.0

                    timeframes_confluence = [tf]
                    for other_tf in [t for t in self.timeframes if t != tf]:
                        other_data = self.data_dict[other_tf]
                        time_diff = (candle_3['datetime'] - other_data['datetime']).abs()
                        closest_idx = time_diff.idxmin()
                        if time_diff[closest_idx].total_seconds() / 3600 < 1:
                            other_candle = other_data.iloc[max(0, closest_idx-2):closest_idx+1]
                            if len(other_candle) >= 3 and other_candle['High'].iloc[0] < other_candle['Low'].iloc[2]:
                                timeframes_confluence.append(other_tf)

                    try:
                        is_valid, is_mitigated = self.is_fvg_valid_and_mitigated(data, FVGRegion(
                            type="Bullish IFVG" if is_ifvg else "Bullish FVG",
                            start_time=candle_1['datetime'],
                            end_time=candle_3['datetime'],
                            low_price=candle_1['High'],
                            high_price=candle_3['Low'],
                            volume=candle_2['Volume'],
                            confluence=confluence,
                            size=candle_3['Low'] - candle_1['High'],
                            is_valid=True,
                            is_mitigated=False,
                            timeframe=tf,
                            atr=atr,
                            rsi=rsi,
                            macd=macd,
                            volume_profile_score=volume_profile_score,
                            value_area_high=vah,
                            value_area_low=val,
                            poc=poc,
                            timeframes_confluence=timeframes_confluence
                        ), i)
                    except AttributeError:
                        logger.warning(f"Hàm is_fvg_valid_and_mitigated chưa được định nghĩa cho khung {tf}")
                        is_valid, is_mitigated = True, False

                    fvg = FVGRegion(
                        type="Bullish IFVG" if is_ifvg else "Bullish FVG",
                        start_time=candle_1['datetime'],
                        end_time=candle_3['datetime'],
                        low_price=candle_1['High'],
                        high_price=candle_3['Low'],
                        volume=candle_2['Volume'],
                        confluence=confluence,
                        size=candle_3['Low'] - candle_1['High'],
                        is_valid=is_valid,
                        is_mitigated=is_mitigated,
                        timeframe=tf,
                        atr=atr,
                        rsi=rsi,
                        macd=macd,
                        volume_profile_score=volume_profile_score,
                        value_area_high=vah,
                        value_area_low=val,
                        poc=poc,
                        timeframes_confluence=timeframes_confluence
                    )
                    fvg_list.append(fvg)
                    logger.info("Phát hiện %s tại %s, giá: %.4f-%.4f, khung: %s, hợp lưu: %s", 
                                fvg.type, fvg.start_time, fvg.low_price, fvg.high_price, tf, confluence)

                # Phát hiện Bearish FVG
                if candle_1['Low'] > candle_3['High']:
                    gap_size = (candle_1['Low'] - candle_3['High']) / candle_2['Close']
                    dynamic_threshold = max(self.gap_size_threshold, atr / candle_2['Close'] if atr > 1e-6 else self.gap_size_threshold)
                    if np.isinf(gap_size) or np.isnan(gap_size) or np.isinf(dynamic_threshold) or np.isnan(dynamic_threshold):
                        logger.warning(f"Gap_size hoặc dynamic_threshold không hợp lệ tại {candle_2['datetime']} khung {tf}, bỏ qua")
                        continue
                    logger.debug(f"Bearish FVG tại {candle_2['datetime']}: gap_size={gap_size:.6f}, dynamic_threshold={dynamic_threshold:.6f}, volume={candle_2['Volume']:.2f}, volume_avg={volume_avg.iloc[i-1]:.2f}")
                    is_ifvg = gap_size > dynamic_threshold and candle_2['Volume'] > volume_avg.iloc[i-1] * self.volume_threshold

                    confluence = []
                    try:
                        fib_levels = self.calculate_fibonacci_levels(data, max(0, i-20), i)
                        if any(abs(level - candle_1['Low']) / candle_1['Low'] < self.fib_tolerance for level in fib_levels):
                            confluence.append("Fibonacci")
                    except AttributeError:
                        logger.warning(f"Hàm calculate_fibonacci_levels chưa được định nghĩa cho khung {tf}")
                    try:
                        ob = self.detect_order_block(data, i-1)
                        if ob and ob[0] <= candle_3['High'] <= ob[1]:
                            confluence.append("Order Block")
                    except AttributeError:
                        logger.warning(f"Hàm detect_order_block chưa được định nghĩa cho khung {tf}")
                    try:
                        bb = self.detect_breaker_block(data, i-1)
                        if bb and bb[0] <= candle_3['High'] <= bb[1]:
                            confluence.append("Breaker Block")
                    except AttributeError:
                        logger.warning(f"Hàm detect_breaker_block chưa được định nghĩa cho khung {tf}")
                    try:
                        liq = self.detect_liquidity_grab(data, i-1)
                        if liq and liq[0] <= candle_3['High'] <= liq[1]:
                            confluence.append("Liquidity Grab")
                    except AttributeError:
                        logger.warning(f"Hàm detect_liquidity_grab chưa được định nghĩa cho khung {tf}")
                    try:
                        patterns = self.detect_candle_patterns(data, i)
                        confluence.extend(patterns)
                    except AttributeError:
                        logger.warning(f"Hàm detect_candle_patterns chưa được định nghĩa cho khung {tf}")

                    start_idx = max(0, i - self.lookback)
                    try:
                        bins, volumes, vah, val, poc = self.calculate_volume_profile(data, start_idx, i)
                        volume_profile_score = self.calculate_volume_profile_score(data, i-1, candle_3['High'], candle_1['Low'])
                    except AttributeError:
                        logger.warning(f"Hàm calculate_volume_profile hoặc calculate_volume_profile_score chưa được định nghĩa cho khung {tf}")
                        vah, val, poc, volume_profile_score = candle_2['High'], candle_2['Low'], candle_2['Close'], 0.0

                    timeframes_confluence = [tf]
                    for other_tf in [t for t in self.timeframes if t != tf]:
                        other_data = self.data_dict[other_tf]
                        time_diff = (candle_3['datetime'] - other_data['datetime']).abs()
                        closest_idx = time_diff.idxmin()
                        if time_diff[closest_idx].total_seconds() / 3600 < 1:
                            other_candle = other_data.iloc[max(0, closest_idx-2):closest_idx+1]
                            if len(other_candle) >= 3 and other_candle['Low'].iloc[0] > other_candle['High'].iloc[2]:
                                timeframes_confluence.append(other_tf)

                    try:
                        is_valid, is_mitigated = self.is_fvg_valid_and_mitigated(data, FVGRegion(
                            type="Bearish IFVG" if is_ifvg else "Bearish FVG",
                            start_time=candle_1['datetime'],
                            end_time=candle_3['datetime'],
                            low_price=candle_3['High'],
                            high_price=candle_1['Low'],
                            volume=candle_2['Volume'],
                            confluence=confluence,
                            size=candle_1['Low'] - candle_3['High'],
                            is_valid=True,
                            is_mitigated=False,
                            timeframe=tf,
                            atr=atr,
                            rsi=rsi,
                            macd=macd,
                            volume_profile_score=volume_profile_score,
                            value_area_high=vah,
                            value_area_low=val,
                            poc=poc,
                            timeframes_confluence=timeframes_confluence
                        ), i)
                    except AttributeError:
                        logger.warning(f"Hàm is_fvg_valid_and_mitigated chưa được định nghĩa cho khung {tf}")
                        is_valid, is_mitigated = True, False

                    fvg = FVGRegion(
                        type="Bearish IFVG" if is_ifvg else "Bearish FVG",
                        start_time=candle_1['datetime'],
                        end_time=candle_3['datetime'],
                        low_price=candle_3['High'],
                        high_price=candle_1['Low'],
                        volume=candle_2['Volume'],
                        confluence=confluence,
                        size=candle_1['Low'] - candle_3['High'],
                        is_valid=is_valid,
                        is_mitigated=is_mitigated,
                        timeframe=tf,
                        atr=atr,
                        rsi=rsi,
                        macd=macd,
                        volume_profile_score=volume_profile_score,
                        value_area_high=vah,
                        value_area_low=val,
                        poc=poc,
                        timeframes_confluence=timeframes_confluence
                    )
                    fvg_list.append(fvg)
                    logger.info("Phát hiện %s tại %s, giá: %.4f-%.4f, khung: %s, hợp lưu: %s", 
                                fvg.type, fvg.start_time, fvg.low_price, fvg.high_price, tf, confluence)
        logger.info(f"Phát hiện {len(fvg_list)} vùng FVG trên các khung thời gian")
        return fvg_list

    def save_fvg_to_file(self, fvg_list: List[FVGRegion], filename: str = 'fvg_output'):
        """Lưu kết quả FVG/IFVG vào file Parquet."""
        output_data = [
            {
                'type': fvg.type,
                'start_time': fvg.start_time,
                'end_time': fvg.end_time,
                'low_price': fvg.low_price,
                'high_price': fvg.high_price,
                'volume': fvg.volume,
                'confluence': ', '.join(fvg.confluence),
                'size': fvg.size,
                'is_valid': fvg.is_valid,
                'is_mitigated': fvg.is_mitigated,
                'timeframe': fvg.timeframe,
                'atr': fvg.atr,
                'rsi': fvg.rsi,
                'macd': fvg.macd,
                'volume_profile_score': fvg.volume_profile_score,
                'value_area_high': fvg.value_area_high,
                'value_area_low': fvg.value_area_low,
                'poc': fvg.poc,
                'timeframes_confluence': ', '.join(fvg.timeframes_confluence)
            }
            for fvg in fvg_list
        ]
        df = pd.DataFrame(output_data)
        table = pa.Table.from_pandas(df)
        pq.write_table(table, f"{filename}.parquet")
        logger.info("Đã lưu kết quả vào %s.parquet", filename)

    def print_fvg_summary(self, fvg_list: List[FVGRegion]):
        """In tóm tắt các vùng FVG/IFVG/True Gap."""
        for fvg in fvg_list:
            print(f"Type: {fvg.type}")
            print(f"Timeframe: {fvg.timeframe}")
            print(f"Time: {fvg.start_time} to {fvg.end_time}")
            print(f"Price Range: {fvg.low_price:.4f} - {fvg.high_price:.4f}")
            print(f"Size: {fvg.size:.4f}")
            print(f"Volume: {fvg.volume:.2f}")
            print(f"Confluence: {', '.join(fvg.confluence) if fvg.confluence else 'None'}")
            print(f"Valid: {fvg.is_valid}")
            print(f"Mitigated: {fvg.is_mitigated}")
            print(f"ATR: {fvg.atr:.4f}")
            print(f"RSI: {fvg.rsi:.2f}" if fvg.rsi is not None else "RSI: N/A")
            print(f"MACD: {fvg.macd:.4f}" if fvg.macd is not None else "MACD: N/A")
            print(f"Volume Profile Score: {fvg.volume_profile_score:.4f}")
            print(f"Value Area: {fvg.value_area_low:.4f} - {fvg.value_area_high:.4f}")
            print(f"Point of Control: {fvg.poc:.4f}")
            print(f"Timeframes Confluence: {', '.join(fvg.timeframes_confluence)}")
            print("-" * 60)

if __name__ == "__main__":
    # Tạo dữ liệu mẫu
    def create_sample_data(timeframe='1H', periods=300):
        start_date = '2025-08-01'
        if timeframe == '15M':
            freq = '15min'
        elif timeframe == '4H':
            freq = '4H'
        elif timeframe == '1D':
            freq = 'D'
        else:
            freq = 'H'
        
        # Generate realistic price data
        close = np.random.uniform(50000, 51000, periods)
        open_prices = close * np.random.uniform(0.999, 1.001, periods)
        high = np.maximum(open_prices, close) * np.random.uniform(1.0001, 1.005, periods)
        low = np.minimum(open_prices, close) * np.random.uniform(0.995, 0.9999, periods)
        
        data = pd.DataFrame({
            'datetime': pd.date_range(start=start_date, periods=periods, freq=freq),
            'Open': open_prices,
            'High': high,
            'Low': low,
            'Close': close,
            'Volume': np.random.uniform(100, 5000, periods)
        })
        
        # Ensure Close is positive
        data['Close'] = data['Close'].clip(lower=1e-6)
        
        # Standardize column names
        data['open'] = data['Open']
        data['high'] = data['High']
        data['low'] = data['Low']
        data['close'] = data['Close']
        data['volume'] = data['Volume']
        
        return data

    data_dict = {
        '15M': create_sample_data('15M'),
        '1H': create_sample_data('1H'),
        '4H': create_sample_data('4H'),
        '1D': create_sample_data('1D')
    }

    # Khởi tạo và chạy FVG Detector
    detector = FVGDetectorAdvanced(data_dict)
    fvg_list = detector.detect_fvg()
    detector.print_fvg_summary(fvg_list)
    detector.save_fvg_to_file(fvg_list, 'fvg_output_sample')

    # Đảm bảo High và Low hợp lý
    for tf in data_dict:
        data_dict[tf]['high'] = data_dict[tf][['open', 'close', 'high']].max(axis=1)
        data_dict[tf]['low'] = data_dict[tf][['open', 'close', 'low']].min(axis=1)
        # Chuẩn hóa tên cột
        data_dict[tf].columns = [col.capitalize() if col in ['open', 'high', 'low', 'close', 'volume'] else col for col in data_dict[tf].columns]

    # Khởi tạo và chạy FVG Detector
    detector = FVGDetectorAdvanced(data_dict)
    fvg_list = detector.detect_fvg()
    detector.print_fvg_summary(fvg_list)
    detector.save_fvg_to_file(fvg_list, 'fvg_output_sample')
