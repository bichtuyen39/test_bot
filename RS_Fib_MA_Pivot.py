import pandas as pd
import numpy as np
import logging
from typing import Tuple, List, Dict

# Thiết lập logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()       
    ]
)
logger = logging.getLogger(__name__)

def calculate_confluence_zones(
    data: pd.DataFrame,
    end_idx: int,
    fib_levels: List[float] = [0.382, 0.5, 0.618],
    ma_periods: List[int] = [20, 50, 200],
    pivot_lookback: int = 5,
    confluence_threshold: float = 0.01,
    swing_lookback: int = 20,
    supply_demand_lookback: int = 20,
    price_action_threshold: float = 0.02,
    volume_threshold: float = 0.75,
    history_lookback: int = 50,
    doji_threshold: float = 0.1,
    hammer_threshold: float = 0.3,
    shadow_ratio: float = 2.0,
    min_body_percentage: float = 1.2
) -> pd.DataFrame:
    """Kiểm tra vùng hợp lưu tại một thời điểm cụ thể (end_idx) khi bot phát tín hiệu đảo chiều.

    Args:
        data (pd.DataFrame): DataFrame chứa các cột ['Date', 'High', 'Low', 'Close', 'Volume', 'Open'].
        end_idx (int): Chỉ số nến cần kiểm tra vùng hợp lưu.
        fib_levels (List[float]): Các mức Fibonacci Retracement (mặc định [0.382, 0.5, 0.618]).
        ma_periods (List[int]): Các chu kỳ MA (mặc định [20, 50, 200]).
        pivot_lookback (int): Số kỳ nhìn lại để tính điểm Pivot (mặc định 5).
        confluence_threshold (float): Ngưỡng tỷ lệ % để xác định các mức giá gần nhau (mặc định 0.01, tức 1%).
        swing_lookback (int): Số kỳ nhìn lại để tìm đỉnh/đáy cho Fibonacci (mặc định 20).
        supply_demand_lookback (int): Số kỳ nhìn lại để tìm vùng cung cầu (mặc định 20).
        price_action_threshold (float): Ngưỡng tỷ lệ biên độ nến để xác nhận hành động giá (mặc định 0.02, tức 2%).
        volume_threshold (float): Ngưỡng phần trăm khối lượng để xác định vùng cung cầu (mặc định 0.75).
        history_lookback (int): Số kỳ nhìn lại để đánh giá hiệu quả vùng hợp lưu (mặc định 50).
        doji_threshold (float): Ngưỡng tỷ lệ thân nến để xác định Doji (mặc định 0.1).
        hammer_threshold (float): Ngưỡng tỷ lệ thân nến để xác định Hammer (mặc định 0.3).
        shadow_ratio (float): Tỷ lệ bóng nến để xác định Pin Bar, Hammer, v.v. (mặc định 2.0).
        min_body_percentage (float): Tỷ lệ thân nến để xác định Engulfing, Harami, v.v. (mặc định 1.2).

    Returns:
        pd.DataFrame: DataFrame chứa các cột ['Date', 'Zone_Price', 'Zone_Type', 'Zone_Strength', 
                                             'Contributing_Factors', 'Factor_Details', 'Zone_Width', 
                                             'Price_Action_Confirmation', 'Volume_Confirmation', 
                                             'Historical_Bounces', 'Historical_Breakouts', 
                                             'Historical_Rejections']. Nếu không tìm thấy vùng hợp lưu, trả về DataFrame rỗng.
    """
    logger.info(f"Kiểm tra vùng hợp lưu tại chỉ số {end_idx}")

    # Kiểm tra dữ liệu đầu vào
    required_columns = ['Date', 'High', 'Low', 'Close', 'Volume', 'Open']
    if not all(col in data.columns for col in required_columns):
        logger.error(f"Dữ liệu thiếu cột: {', '.join(set(required_columns) - set(data.columns))}")
        return pd.DataFrame()
    if data[required_columns].isna().any().any():
        logger.warning("Dữ liệu chứa giá trị NaN")
        return pd.DataFrame()
    if not pd.api.types.is_datetime64_any_dtype(data['Date']):
        logger.error("Cột Date không phải định dạng datetime")
        return pd.DataFrame()
    if end_idx < 0 or end_idx >= len(data):
        logger.error(f"Chỉ số end_idx {end_idx} không hợp lệ")
        return pd.DataFrame()

    # Khởi tạo các danh sách để lưu kết quả
    zones = []
    zone_types = []
    zone_strengths = []
    contributing_factors = []
    factor_details = []
    zone_widths = []
    dates = []
    price_action_confirmations = []
    volume_confirmations = []
    historical_bounces = []
    historical_breakouts = []
    historical_rejections = []

    # Hàm phụ để xác định đỉnh/đáy
    def find_swings(high: pd.Series, low: pd.Series, lookback: int, end_idx: int) -> Tuple[float, float]:
        start_idx = max(0, end_idx - lookback + 1)
        high_idx = high.iloc[start_idx:end_idx + 1].idxmax()
        low_idx = low.iloc[start_idx:end_idx + 1].idxmin()
        return high[high_idx], low[low_idx]

    # Tính các mức Fibonacci
    def calculate_fibonacci_levels(swing_high: float, swing_low: float) -> List[float]:
        fib_range = swing_high - swing_low
        return [swing_low + level * fib_range for level in fib_levels]

    # Tính các điểm Pivot
    def calculate_pivot_levels(high: pd.Series, low: pd.Series, close: pd.Series, lookback: int, end_idx: int) -> List[float]:
        start_idx = max(0, end_idx - lookback + 1)
        recent_data = data.iloc[start_idx:end_idx + 1]
        pivot = (recent_data['High'].mean() + recent_data['Low'].mean() + recent_data['Close'].mean()) / 3
        r1 = 2 * pivot - recent_data['Low'].mean()
        s1 = 2 * pivot - recent_data['High'].mean()
        r2 = pivot + (recent_data['High'].mean() - recent_data['Low'].mean())
        s2 = pivot - (recent_data['High'].mean() - recent_data['Low'].mean())
        return [pivot, r1, r2, s1, s2]

    # Tính các đường MA
    def calculate_moving_averages(close: pd.Series, periods: List[int], end_idx: int) -> List[float]:
        ma_values = []
        for period in periods:
            if end_idx - period + 1 >= 0:
                ma = close.iloc[end_idx - period + 1:end_idx + 1].mean()
                if not pd.isna(ma):
                    ma_values.append(ma)
        return ma_values

    # Tìm vùng cung cầu
    def find_supply_demand_zones(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, 
                                lookback: int, end_idx: int, vol_threshold: float) -> List[float]:
        start_idx = max(0, end_idx - lookback + 1)
        recent_data = data.iloc[start_idx:end_idx + 1]
        price_changes = recent_data['Close'].pct_change().abs()
        vol_quantile = volume.iloc[start_idx:end_idx + 1].quantile(vol_threshold)
        significant_moves = price_changes[(price_changes > price_changes.quantile(0.75)) & 
                                        (volume.iloc[start_idx:end_idx + 1] > vol_quantile)]
        zones = []
        for idx in significant_moves.index:
            if idx <= end_idx:
                zones.append(recent_data.loc[idx, 'Close'])
        return zones[:2]

    # Xác nhận hành động giá (phiên bản gốc)
    def confirm_price_action(high: pd.Series, low: pd.Series, close: pd.Series, open: pd.Series, 
                            zone_price: float, end_idx: int) -> str:
        if end_idx < 1:
            return "None"
        curr_open, curr_close, curr_high, curr_low = open.iloc[end_idx], close.iloc[end_idx], high.iloc[end_idx], low.iloc[end_idx]
        prev_open, prev_close = open.iloc[end_idx - 1], close.iloc[end_idx - 1]
        candle_range = (curr_high - curr_low) / curr_close
        body = abs(curr_open - curr_close)
        upper_wick = curr_high - max(curr_open, curr_close)
        lower_wick = min(curr_open, curr_close) - curr_low

        # Pin Bar: thân nhỏ, một wick dài
        if (candle_range >= price_action_threshold and body <= 0.3 * candle_range and 
            (upper_wick >= 2 * body or lower_wick >= 2 * body) and 
            abs(curr_close - zone_price) / zone_price <= confluence_threshold):
            return "Pin Bar"
        
        # Bullish/Bearish Engulfing
        if (curr_open < curr_close and prev_open > prev_close and 
            curr_close > prev_open and curr_open < prev_close and 
            abs(curr_close - zone_price) / zone_price <= confluence_threshold):
            return "Bullish Engulfing"
        if (curr_open > curr_close and prev_open < prev_close and 
            curr_close < prev_open and curr_open > prev_close and 
            abs(curr_close - zone_price) / zone_price <= confluence_threshold):
            return "Bearish Engulfing"
        
        return "None"

    # Đánh giá lịch sử vùng với kiểm tra mô hình nến đảo chiều
    def evaluate_historical_performance(close: pd.Series, open: pd.Series, high: pd.Series, low: pd.Series, 
                                       zone_price: float, end_idx: int, lookback: int) -> Tuple[int, int, int]:
        start_idx = max(0, end_idx - lookback + 1)
        price_history = close.iloc[start_idx:end_idx + 1]
        bounces = 0
        breakouts = 0
        rejections = 0

        # Hàm kiểm tra tính hợp lệ của nến
        def is_valid_candle(candle: pd.Series, min_body_to_range: float = 0.15, max_shadow_ratio: float = 0.6) -> bool:
            body = abs(candle['Close'] - candle['Open'])
            range_candle = candle['High'] - candle['Low']
            if range_candle == 0 or body < range_candle * min_body_to_range:
                return False
            upper_shadow = candle['High'] - max(candle['Open'], candle['Close'])
            lower_shadow = min(candle['Open'], candle['Close']) - candle['Low']
            shadow_ratio = (upper_shadow + lower_shadow) / body if body > 0 else float('inf')
            return shadow_ratio <= max_shadow_ratio

        # Hàm kiểm tra mô hình nến đảo chiều
        def check_candle_pattern(i: int) -> str:
            if i < 2:
                return "None"
            candle_1 = pd.Series({
                'Open': open.iloc[i-2], 'Close': close.iloc[i-2], 
                'High': high.iloc[i-2], 'Low': low.iloc[i-2]
            })
            candle_2 = pd.Series({
                'Open': open.iloc[i-1], 'Close': close.iloc[i-1], 
                'High': high.iloc[i-1], 'Low': low.iloc[i-1]
            })
            candle_3 = pd.Series({
                'Open': open.iloc[i], 'Close': close.iloc[i], 
                'High': high.iloc[i], 'Low': low.iloc[i]
            })

            # Kiểm tra mô hình 1 nến
            body_3 = abs(candle_3['Close'] - candle_3['Open'])
            range_3 = candle_3['High'] - candle_3['Low']
            upper_shadow_3 = candle_3['High'] - max(candle_3['Open'], candle_3['Close'])
            lower_shadow_3 = min(candle_3['Open'], candle_3['Close']) - candle_3['Low']
            if range_3 > 0 and abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold:
                if body_3 < range_3 * doji_threshold:
                    return "Doji"
                if (body_3 < range_3 * hammer_threshold and lower_shadow_3 > body_3 * shadow_ratio and 
                    upper_shadow_3 < body_3 * 0.5 and candle_3['Close'] > candle_3['Open']):
                    return "Hammer"
                if (body_3 < range_3 * hammer_threshold and upper_shadow_3 > body_3 * shadow_ratio and 
                    lower_shadow_3 < body_3 * 0.5 and candle_3['Close'] > candle_3['Open']):
                    return "Inverted Hammer"
                if (body_3 < range_3 * hammer_threshold and lower_shadow_3 > body_3 * shadow_ratio and 
                    upper_shadow_3 < body_3 * 0.5 and candle_3['Close'] < candle_3['Open']):
                    return "Hanging Man"
                if (body_3 < range_3 * hammer_threshold and upper_shadow_3 > body_3 * shadow_ratio and 
                    lower_shadow_3 < body_3 * 0.5 and candle_3['Close'] < candle_3['Open']):
                    return "Shooting Star"
                if (body_3 > range_3 * 0.8 and candle_3['Open'] == candle_3['Low'] and 
                    candle_3['Close'] > candle_3['Open']):
                    return "Bullish Belt Hold"
                if (body_3 > range_3 * 0.8 and candle_3['Open'] == candle_3['High'] and 
                    candle_3['Close'] < candle_3['Open']):
                    return "Bearish Belt Hold"

            # Kiểm tra mô hình 2 nến
            if i >= 1 and is_valid_candle(candle_2) and is_valid_candle(candle_3):
                body_2 = abs(candle_2['Close'] - candle_2['Open'])
                if (candle_2['Close'] < candle_2['Open'] and candle_3['Close'] > candle_3['Open'] and 
                    candle_3['Close'] > candle_2['Open'] and candle_3['Open'] < candle_2['Close'] and 
                    body_3 > body_2 * min_body_percentage and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Bullish Engulfing"
                if (candle_2['Close'] > candle_2['Open'] and candle_3['Close'] < candle_3['Open'] and 
                    candle_3['Close'] < candle_2['Open'] and candle_3['Open'] > candle_2['Close'] and 
                    body_3 > body_2 * min_body_percentage and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Bearish Engulfing"
                if (candle_2['Close'] < candle_2['Open'] and candle_3['Close'] > candle_3['Open'] and 
                    candle_3['Close'] < candle_2['Open'] and candle_3['Open'] > candle_2['Close'] and 
                    body_3 < body_2 * 0.5 and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Bullish Harami"
                if (candle_2['Close'] > candle_2['Open'] and candle_3['Close'] < candle_3['Open'] and 
                    candle_3['Close'] > candle_2['Open'] and candle_3['Open'] < candle_2['Close'] and 
                    body_3 < body_2 * 0.5 and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Bearish Harami"
                if (candle_2['Close'] < candle_2['Open'] and candle_3['Close'] > candle_3['Open'] and 
                    candle_3['Open'] < candle_2['Close'] and 
                    candle_3['Close'] > (candle_2['Open'] + candle_2['Close']) / 2 and 
                    candle_3['Close'] < candle_2['Open'] and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Piercing Line"
                if (candle_2['Close'] > candle_2['Open'] and candle_3['Close'] < candle_3['Open'] and 
                    candle_3['Open'] > candle_2['Close'] and 
                    candle_3['Close'] < (candle_2['Open'] + candle_2['Close']) / 2 and 
                    candle_3['Close'] > candle_2['Open'] and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Dark Cloud Cover"
                if (candle_2['Close'] > candle_2['Open'] and candle_3['Close'] < candle_3['Open'] and 
                    abs(candle_3['High'] - candle_2['High']) / candle_2['High'] < 0.005 and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Tweezer Top"
                if (candle_2['Close'] < candle_2['Open'] and candle_3['Close'] > candle_3['Open'] and 
                    abs(candle_3['Low'] - candle_2['Low']) / candle_2['Low'] < 0.005 and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Tweezer Bottom"
                gap_threshold = 0.005
                if (candle_2['Close'] < candle_2['Open'] and candle_3['Close'] > candle_3['Open'] and 
                    candle_3['Open'] > candle_2['Close'] * (1 + gap_threshold) and 
                    body_3 > body_2 * min_body_percentage and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Kicker Bullish"
                if (candle_2['Close'] > candle_2['Open'] and candle_3['Close'] < candle_3['Open'] and 
                    candle_3['Open'] < candle_2['Close'] * (1 - gap_threshold) and 
                    body_3 > body_2 * min_body_percentage and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Kicker Bearish"

            # Kiểm tra mô hình 3 nến
            if i >= 2 and is_valid_candle(candle_1) and is_valid_candle(candle_2) and is_valid_candle(candle_3):
                body_2 = abs(candle_2['Close'] - candle_2['Open'])
                range_2 = candle_2['High'] - candle_2['Low']
                is_doji_2 = body_2 < range_2 * doji_threshold if range_2 > 0 else False
                if (candle_1['Close'] < candle_1['Open'] and candle_3['Close'] > candle_3['Open'] and 
                    body_2 < range_2 * 0.5 and candle_3['Close'] > candle_1['Close'] and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Morning Star"
                if (candle_1['Close'] > candle_1['Open'] and candle_3['Close'] < candle_3['Open'] and 
                    body_2 < range_2 * 0.5 and candle_3['Close'] < candle_1['Close'] and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Evening Star"
                body_1 = abs(candle_1['Close'] - candle_1['Open'])
                body_3 = abs(candle_3['Close'] - candle_3['Open'])
                if (candle_1['Close'] > candle_1['Open'] and candle_2['Close'] > candle_2['Open'] and 
                    candle_3['Close'] > candle_3['Open'] and body_2 > body_1 * 0.5 and 
                    body_3 > body_1 * 0.5 and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Three White Soldiers"
                if (candle_1['Close'] < candle_1['Open'] and candle_2['Close'] < candle_2['Open'] and 
                    candle_3['Close'] < candle_3['Open'] and body_2 > body_1 * 0.5 and 
                    body_3 > body_1 * 0.5 and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Three Black Crows"
                if (candle_1['Close'] < candle_1['Open'] and candle_2['Close'] > candle_2['Open'] and 
                    candle_2['Close'] < candle_1['Open'] and candle_2['Open'] > candle_1['Close'] and 
                    body_2 < body_1 * 0.5 and candle_3['Close'] > candle_2['High'] and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Three Inside Up"
                if (candle_1['Close'] > candle_1['Open'] and candle_2['Close'] < candle_2['Open'] and 
                    candle_2['Close'] > candle_1['Open'] and candle_2['Open'] < candle_1['Close'] and 
                    body_2 < body_1 * 0.5 and candle_3['Close'] < candle_2['Low'] and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Three Inside Down"
                if (candle_1['Close'] < candle_1['Open'] and candle_2['Close'] > candle_2['Open'] and 
                    candle_2['Close'] > candle_1['Open'] and candle_2['Open'] < candle_1['Close'] and 
                    body_2 > body_1 * min_body_percentage and candle_3['Close'] > candle_2['High'] and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Three Outside Up"
                if (candle_1['Close'] > candle_1['Open'] and candle_2['Close'] < candle_2['Open'] and 
                    candle_2['Close'] < candle_1['Open'] and candle_2['Open'] > candle_1['Close'] and 
                    body_2 > body_1 * min_body_percentage and candle_3['Close'] < candle_2['Low'] and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Three Outside Down"
                gap_threshold = 0.005
                if (candle_1['Close'] < candle_1['Open'] and is_doji_2 and 
                    candle_2['Low'] > candle_1['High'] * (1 + gap_threshold) and 
                    candle_2['Low'] > candle_3['High'] * (1 + gap_threshold) and 
                    candle_3['Close'] > candle_3['Open'] and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Bullish Abandoned Baby"
                if (candle_1['Close'] > candle_1['Open'] and is_doji_2 and 
                    candle_2['High'] < candle_1['Low'] * (1 - gap_threshold) and 
                    candle_2['High'] < candle_3['Low'] * (1 - gap_threshold) and 
                    candle_3['Close'] < candle_3['Open'] and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Bearish Abandoned Baby"
                if (candle_1['Close'] < candle_1['Open'] and is_doji_2 and 
                    candle_3['Close'] > candle_3['Open'] and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Bullish Doji Star"
                if (candle_1['Close'] > candle_1['Open'] and is_doji_2 and 
                    candle_3['Close'] < candle_3['Open'] and 
                    abs(candle_3['Close'] - zone_price) / zone_price <= confluence_threshold):
                    return "Bearish Doji Star"
            return "None"

        # Kiểm tra lịch sử
        for i in range(start_idx + 2, end_idx + 1):
            prev_price, curr_price = close.iloc[i - 1], close.iloc[i]
            if abs(prev_price - zone_price) / zone_price <= confluence_threshold:
                # Kiểm tra bật lại
                if ((prev_price < zone_price and curr_price > zone_price) or 
                    (prev_price > zone_price and curr_price < zone_price)):
                    bounces += 1
                # Kiểm tra phá vỡ
                elif abs(curr_price - zone_price) / zone_price > confluence_threshold:
                    breakouts += 1
                # Kiểm tra mô hình nến đảo chiều
                pattern = check_candle_pattern(i)
                if pattern != "None":
                    rejections += 1

        return bounces, breakouts, rejections

    # Xác định vùng hợp lưu
    def identify_confluence(levels: List[float], sources: List[str], threshold: float, current_price: float) -> Tuple[List[Dict], List[float]]:
        clusters = []
        used_levels = []
        for i, level in enumerate(levels):
            if level in used_levels:
                continue
            # Chỉ giữ các mức gần giá hiện tại
            if abs(level - current_price) / current_price > threshold:
                continue
            cluster = [level]
            cluster_factors = [sources[i]]
            for j, other_level in enumerate(levels):
                if i != j and abs(level - other_level) / level <= threshold and other_level not in used_levels:
                    cluster.append(other_level)
                    cluster_factors.append(sources[j])
                    used_levels.append(other_level)
            cluster_mean = np.mean(cluster)
            if len(cluster) >= 2 and abs(cluster_mean - current_price) / current_price <= threshold:
                cluster_width = max(cluster) - min(cluster)
                clusters.append({
                    'price': cluster_mean,
                    'width': cluster_width,
                    'factors': cluster_factors
                })
            used_levels.append(level)
        return clusters, used_levels

    # Xác định loại vùng
    def determine_zone_type(zone_price: float, current_price: float) -> str:
        return 'Support' if zone_price < current_price else 'Resistance'

    # Đánh giá độ mạnh của vùng
    def determine_zone_strength(
        num_factors: int,
        bounces: int,
        breakouts: int,
        rejections: int,
        price_action_confirmed: str,
        volume_confirmed: bool,
        zone_width: float,
        zone_price: float
    ) -> str:
        score = 0
        # Tiêu chí 1: Số lượng yếu tố hợp lưu
        if num_factors >= 4:
            score += 3
        elif num_factors >= 2:
            score += 2
        else:
            score += 1

        # Tiêu chí 2: Lịch sử phản ứng giá
        if bounces >= 3 and rejections >= 3 and breakouts <= 1:
            score += 3
        elif (bounces >= 1 or rejections >= 1) and breakouts <= 2:
            score += 2
        else:
            score += 1

        # Tiêu chí 3: Xác nhận hành động giá
        if price_action_confirmed != "None":
            score += 2
        elif abs(data['Close'].iloc[end_idx] - zone_price) / zone_price <= confluence_threshold:
            score += 1

        # Tiêu chí 4: Xác nhận khối lượng
        if volume_confirmed:
            score += 2
        elif data['Volume'].iloc[end_idx] >= data['Volume'].iloc[max(0, end_idx - supply_demand_lookback + 1):end_idx + 1].quantile(0.5):
            score += 1

        # Tiêu chí 5: Độ rộng vùng
        if zone_width <= confluence_threshold * zone_price:
            score += 2
        elif zone_width <= 2 * confluence_threshold * zone_price:
            score += 1

        # Phân loại độ mạnh
        if score >= 10:
            return "Strong"
        elif score >= 6:
            return "Moderate"
        else:
            return "Weak"

    # Kiểm tra tại end_idx
    min_data_points = max(swing_lookback, max(ma_periods, default=0), pivot_lookback, supply_demand_lookback, history_lookback)
    if end_idx < min_data_points:
        logger.warning(f"Chỉ số end_idx {end_idx} nhỏ hơn số điểm dữ liệu tối thiểu {min_data_points}")
        return pd.DataFrame()

    current_price = data['Close'].iloc[end_idx]
    current_date = data['Date'].iloc[end_idx]
    current_volume = data['Volume'].iloc[end_idx]

    # Tính toán các yếu tố
    swing_high, swing_low = find_swings(data['High'], data['Low'], swing_lookback, end_idx)
    fib_levels_values = calculate_fibonacci_levels(swing_high, swing_low)
    pivot_levels = calculate_pivot_levels(data['High'], data['Low'], data['Close'], pivot_lookback, end_idx)
    ma_values = calculate_moving_averages(data['Close'], ma_periods, end_idx)
    supply_demand_zones = find_supply_demand_zones(data['High'], data['Low'], data['Close'], data['Volume'], 
                                                  supply_demand_lookback, end_idx, volume_threshold)

    # Gộp tất cả các mức giá
    all_levels = fib_levels_values + ma_values + pivot_levels + supply_demand_zones
    level_sources = ([f'Fibonacci {level}' for level in fib_levels] +
                     [f'MA {period}' for period in ma_periods] +
                     ['Pivot', 'R1', 'R2', 'S1', 'S2'] +
                     [f'Supply/Demand {i+1}' for i in range(len(supply_demand_zones))])

    # Xác định vùng hợp lưu
    clusters, _ = identify_confluence(all_levels, level_sources, confluence_threshold, current_price)

    # Tạo kết quả cho từng vùng hợp lưu
    for cluster in clusters:
        zone_price = cluster['price']
        zone_width = cluster['width']
        zone_type = determine_zone_type(zone_price, current_price)
        num_factors = len(cluster['factors'])
        factors = cluster['factors']
        details = [f"{source}: {all_levels[i]:.2f}" for i, source in enumerate(level_sources) 
                  if abs(all_levels[i] - zone_price) / zone_price <= confluence_threshold]
        
        # Xác nhận hành động giá
        price_action_confirmed = confirm_price_action(data['High'], data['Low'], data['Close'], 
                                                    data['Open'], zone_price, end_idx)
        
        # Xác nhận khối lượng
        volume_quantile = data['Volume'].iloc[max(0, end_idx - supply_demand_lookback + 1):end_idx + 1].quantile(volume_threshold)
        volume_confirmed = current_volume > volume_quantile

        # Đánh giá lịch sử
        bounces, breakouts, rejections = evaluate_historical_performance(
            data['Close'], data['Open'], data['High'], data['Low'], zone_price, end_idx, history_lookback)

        # Đánh giá độ mạnh của vùng
        zone_strength = determine_zone_strength(
            num_factors, bounces, breakouts, rejections, price_action_confirmed, volume_confirmed, zone_width, zone_price)

        zones.append(zone_price)
        zone_types.append(zone_type)
        zone_strengths.append(zone_strength)
        contributing_factors.append(factors)
        factor_details.append(details)
        zone_widths.append(zone_width)
        dates.append(current_date)
        price_action_confirmations.append(price_action_confirmed)
        volume_confirmations.append(volume_confirmed)
        historical_bounces.append(bounces)
        historical_breakouts.append(breakouts)
        historical_rejections.append(rejections)

    # Tạo DataFrame kết quả
    result = pd.DataFrame({
        'Date': dates,
        'Zone_Price': zones,
        'Zone_Type': zone_types,
        'Zone_Strength': zone_strengths,
        'Contributing_Factors': contributing_factors,
        'Factor_Details': factor_details,
        'Zone_Width': zone_widths,
        'Price_Action_Confirmation': price_action_confirmations,
        'Volume_Confirmation': volume_confirmations,
        'Historical_Bounces': historical_bounces,
        'Historical_Breakouts': historical_breakouts,
        'Historical_Rejections': historical_rejections
    })

    logger.info(f"Hoàn tất kiểm tra tại end_idx {end_idx}. Tìm thấy {len(zones)} vùng hợp lưu")
    return result