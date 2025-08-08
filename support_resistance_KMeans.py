import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN, MeanShift
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, fcluster
import matplotlib.pyplot as plt
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange
import warnings
warnings.filterwarnings("ignore")

def remove_outliers_iqr(data: pd.DataFrame, column: str, iqr_multiplier: float = 1.5) -> pd.DataFrame:
    """
    Remove outliers from a DataFrame column using the Interquartile Range (IQR) method.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input DataFrame
    column : str
        Column to check for outliers
    iqr_multiplier : float, default 1.5
        Multiplier for IQR to determine outlier bounds
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with outliers removed
    """
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - iqr_multiplier * IQR
    upper_bound = Q3 + iqr_multiplier * IQR
    return data[(data[column] >= lower_bound) & (data[column] <= upper_bound)]

def smooth_volume_profile(volume_profile: np.ndarray, window: int = 3) -> np.ndarray:
    """
    Smooth Volume Profile using a moving average.
    
    Parameters:
    -----------
    volume_profile : np.ndarray
        Volume Profile array
    window : int, default 3
        Window size for moving average
    
    Returns:
    --------
    np.ndarray
        Smoothed Volume Profile
    """
    return np.convolve(volume_profile, np.ones(window) / window, mode='valid')

def calculate_volume_profile(
    data: pd.DataFrame,
    price_column: str,
    volume_column: str,
    n_bins: int,
    volume_threshold_hvn: float,
    volume_threshold_lvn: float,
    smooth_window: int = 3
) -> dict:
    """
    Calculate Volume Profile with detailed bin allocation and smoothing.
    
    Parameters:
    -----------
    data : pd.DataFrame
        DataFrame with OHLC and Volume
    price_column : str
        Column for price data
    volume_column : str
        Column for volume data
    n_bins : int
        Number of bins
    volume_threshold_hvn : float
        Threshold for High Volume Nodes
    volume_threshold_lvn : float
        Threshold for Low Volume Nodes
    smooth_window : int, default 3
        Window size for smoothing Volume Profile
    
    Returns:
    --------
    dict
        - bins: Price bin edges
        - volumes: Volume per bin
        - poc: Point of Control
        - hvn: High Volume Nodes
        - lvn: Low Volume Nodes
    """
    price_min = min(data['Low'].min(), data[price_column].min())
    price_max = max(data['High'].max(), data[price_column].max())
    bin_edges = np.linspace(price_min, price_max, n_bins + 1)
    bin_width = (price_max - price_min) / n_bins
    volume_profile = np.zeros(n_bins)
    
    for i in range(len(data)):
        high = data['High'].iloc[i]
        low = data['Low'].iloc[i]
        volume = data[volume_column].iloc[i]
        start_bin = np.searchsorted(bin_edges, low, side='right') - 1
        end_bin = np.searchsorted(bin_edges, high, side='right') - 1
        
        if start_bin == end_bin and 0 <= start_bin < n_bins:
            volume_profile[start_bin] += volume
        else:
            for bin_idx in range(max(0, start_bin), min(n_bins, end_bin + 1)):
                bin_start = bin_edges[bin_idx]
                bin_end = bin_edges[bin_idx + 1]
                overlap_start = max(bin_start, low)
                overlap_end = min(bin_end, high)
                overlap = (overlap_end - overlap_start) / (high - low) if high != low else 1.0
                volume_profile[bin_idx] += volume * overlap
    
    # Smooth Volume Profile
    smoothed_profile = smooth_volume_profile(volume_profile, smooth_window)
    padded_profile = np.pad(smoothed_profile, (0, n_bins - len(smoothed_profile)), mode='edge')
    
    # Calculate POC, HVN, LVN
    poc_idx = np.argmax(padded_profile)
    poc_price = (bin_edges[poc_idx] + bin_edges[poc_idx + 1]) / 2
    volume_mean = np.mean(padded_profile)
    volume_std = np.std(padded_profile)
    
    hvn_prices = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(n_bins)
                  if padded_profile[i] >= volume_mean + volume_std * volume_threshold_hvn]
    lvn_prices = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(n_bins)
                  if padded_profile[i] <= volume_mean * volume_threshold_lvn]
    
    return {
        'bins': bin_edges,
        'volumes': padded_profile,
        'poc': poc_price,
        'hvn': hvn_prices,
        'lvn': lvn_prices
    }

def optimize_kmeans_clusters(X_scaled: np.ndarray, max_clusters: int = 10) -> int:
    """
    Use Elbow Method to find optimal number of clusters for K-means.
    
    Parameters:
    -----------
    X_scaled : np.ndarray
        Scaled feature array
    max_clusters : int, default 10
        Maximum number of clusters to test
    
    Returns:
    --------
    int
        Optimal number of clusters
    """
    inertias = []
    for k in range(1, max_clusters + 1):
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
    
    # Calculate differences
    diffs = np.diff(inertias)
    elbow_point = np.argmax(np.abs(np.diff(diffs))) + 2
    return max(2, min(elbow_point, max_clusters))

def optimize_bin_size(data: pd.DataFrame, price_column: str, volume_column: str, bin_range: list = [20, 100]) -> int:
    """
    Use grid search to find optimal number of bins for Volume Profile.
    
    Parameters:
    -----------
    data : pd.DataFrame
        DataFrame with OHLC and Volume
    price_column : str
        Column for price data
    volume_column : str
        Column for volume data
    bin_range : list, default [20, 100]
        Range of bin sizes to test
    
    Returns:
    --------
    int
        Optimal number of bins
    """
    price_range = data[price_column].max() - data[price_column].min()
    scores = []
    for n_bins in range(bin_range[0], bin_range[1] + 1, 10):
        vp = calculate_volume_profile(data, price_column, volume_column, n_bins, 0.7, 0.3)
        variance = np.var(vp['volumes'])
        scores.append((n_bins, variance))
    
    # Choose bins with lowest variance (stable profile)
    optimal_bins = max(scores, key=lambda x: x[1])[0]
    return optimal_bins

def calculate_volume_profile_support_resistance(
    data_dict: dict,
    price_column: str = 'Close',
    volume_column: str = 'Volume',
    timeframes: list = ['15m', '1H', '4H', '1D'],
    n_clusters: int = 5,
    n_bins: int = 50,
    min_zone_width: float = 0.005,
    max_zone_width: float = 0.02,
    volume_threshold_hvn: float = 0.7,
    volume_threshold_lvn: float = 0.3,
    rsi_period: int = 14,
    atr_period: int = 14,
    algorithm: str = 'kmeans',
    use_rsi: bool = True,
    use_atr: bool = True,
    remove_outliers: bool = True,
    smooth_profile: bool = True,
    optimize_clusters: bool = True,
    optimize_bins: bool = True,
    plot: bool = True
) -> dict:
    """
    Calculate Volume Profile and detect support/resistance zones with multi-timeframe analysis.
    
    Parameters:
    -----------
    data_dict : dict
        Dictionary of DataFrames for each timeframe {'15m': df, '1H': df, ...}
        Each DataFrame contains OHLC and Volume
    price_column : str, default 'Close'
        Column for price data
    volume_column : str, default 'Volume'
        Column for volume data
    timeframes : list, default ['15m', '1H', '4H', '1D']
        List of timeframes to analyze
    n_clusters : int, default 5
        Number of clusters (ignored if optimize_clusters=True)
    n_bins : int, default 50
        Number of bins for Volume Profile (ignored if optimize_bins=True)
    min_zone_width : float, default 0.005
        Minimum zone width (% of price)
    max_zone_width : float, default 0.02
        Maximum zone width (% of price)
    volume_threshold_hvn : float, default 0.7
        Threshold for High Volume Nodes
    volume_threshold_lvn : float, default 0.3
        Threshold for Low Volume Nodes
    rsi_period : int, default 14
        RSI period
    atr_period : int, default 14
        ATR period
    algorithm : str, default 'kmeans'
        Clustering algorithm ('kmeans', 'dbscan', 'meanshift', 'hierarchical')
    use_rsi : bool, default True
        Use RSI for zone strength
    use_atr : bool, default True
        Use ATR for zone width
    remove_outliers : bool, default True
        Remove outliers from price and volume
    smooth_profile : bool, default True
        Smooth Volume Profile
    optimize_clusters : bool, default True
        Optimize number of clusters using Elbow Method
    optimize_bins : bool, default True
        Optimize number of bins using grid search
    plot : bool, default True
        Plot results
    
    Returns:
    --------
    dict
        - zones: Dict of zones per timeframe
        - volume_profiles: Dict of Volume Profiles per timeframe
        - multi_timeframe_zones: Merged zones across timeframes
        - figures: Dict of Matplotlib figures
    """
    # Input validation
    for tf in timeframes:
        if tf not in data_dict:
            raise ValueError(f"DataFrame for timeframe {tf} not provided")
        if not all(col in data_dict[tf].columns for col in ['High', 'Low', price_column, volume_column]):
            raise ValueError(f"DataFrame for {tf} must contain columns: ['High', 'Low', {price_column}, {volume_column}]")
        if len(data_dict[tf]) < 10:
            raise ValueError(f"DataFrame for {tf} must have at least 10 rows")
    
    # Initialize results
    zones_dict = {}
    volume_profiles_dict = {}
    figures_dict = {}
    
    for tf in timeframes:
        df = data_dict[tf].copy()
        
        # Remove outliers
        if remove_outliers:
            df = remove_outliers_iqr(df, price_column)
            df = remove_outliers_iqr(df, volume_column)
        
        # Calculate indicators
        if use_rsi:
            df['RSI'] = RSIIndicator(close=df[price_column], window=rsi_period).rsi()
            df['RSI'] = df['RSI'].fillna(df['RSI'].mean())
        if use_atr:
            df['ATR'] = AverageTrueRange(high=df['High'], low=df['Low'], close=df[price_column], window=atr_period).average_true_range()
            df['ATR'] = df['ATR'].fillna(df['ATR'].mean())
        
        # Optimize bin size
        n_bins_opt = optimize_bin_size(df, price_column, volume_column) if optimize_bins else n_bins
        
        # Calculate Volume Profile
        vp = calculate_volume_profile(
            data=df,
            price_column=price_column,
            volume_column=volume_column,
            n_bins=n_bins_opt,
            volume_threshold_hvn=volume_threshold_hvn,
            volume_threshold_lvn=volume_threshold_lvn,
            smooth_window=3 if smooth_profile else 1
        )
        
        # Prepare features for clustering
        features = [price_column]
        if volume_column in df.columns:
            features.append(volume_column)
        if use_rsi and 'RSI' in df.columns:
            features.append('RSI')
        
        X = df[features].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Optimize clusters
        n_clusters_opt = optimize_kmeans_clusters(X_scaled) if optimize_clusters and algorithm == 'kmeans' else n_clusters
        
        # Apply clustering
        if algorithm == 'kmeans':
            model = KMeans(n_clusters=n_clusters_opt, random_state=42)
            labels = model.fit_predict(X_scaled)
            centroids = scaler.inverse_transform(model.cluster_centers_)[:, 0]
        elif algorithm == 'dbscan':
            model = DBSCAN(eps=0.5, min_samples=5)
            labels = model.fit_predict(X_scaled)
            unique_labels = set(labels) - {-1}
            centroids = [np.mean(scaler.inverse_transform(X_scaled[labels == label]), axis=0)[0] for label in unique_labels]
            centroids = np.array(centroids)
        elif algorithm == 'meanshift':
            model = MeanShift()
            labels = model.fit_predict(X_scaled)
            centroids = scaler.inverse_transform(model.cluster_centers_)[:, 0]
        elif algorithm == 'hierarchical':
            Z = linkage(X_scaled, method='ward')
            labels = fcluster(Z, t=n_clusters, criterion='maxclust')
            centroids = [np.mean(df[price_column][labels == i]) for i in range(1, n_clusters + 1)]
            centroids = np.array([c for c in centroids if not np.isnan(c)])
        else:
            raise ValueError("Algorithm must be 'kmeans', 'dbscan', 'meanshift', or 'hierarchical'")
        
        centroids = np.sort(centroids)
        
        # Calculate zones
        zones = []
        for centroid in centroids:
            cluster_mask = labels == np.where(centroids == centroid)[0][0] if algorithm in ['kmeans', 'hierarchical'] else True
            cluster_points = df[cluster_mask]
            
            zone_width = max(min_zone_width * centroid, df['ATR'].mean() if use_atr else max_zone_width * centroid)
            zone_width = min(zone_width, max_zone_width * centroid)
            
            strength = 1.0
            cluster_volumes = cluster_points[volume_column] if volume_column in cluster_points.columns else pd.Series([0])
            strength *= cluster_volumes.mean() / df[volume_column].mean() if cluster_volumes.mean() > 0 else 1.0
            if use_rsi and 'RSI' in cluster_points.columns:
                cluster_rsi = cluster_points['RSI']
                if cluster_rsi.mean() < 30 or cluster_rsi.mean() > 70:
                    strength *= 1.5
            
            for hvn_price in vp['hvn']:
                if abs(centroid - hvn_price) < zone_width:
                    strength *= 1.5
                    break
            if abs(centroid - vp['poc']) < zone_width:
                strength *= 2.0
            for lvn_price in vp['lvn']:
                if abs(centroid - lvn_price) < zone_width:
                    strength *= 0.5
                    break
            
            zone_type = 'Support' if centroid < df[price_column].iloc[-1] else 'Resistance'
            
            zones.append({
                'price': centroid,
                'lower_bound': centroid - zone_width,
                'upper_bound': centroid + zone_width,
                'type': zone_type,
                'strength': min(max(strength, 0.5), 3.0),
                'volume': cluster_volumes.mean(),
                'timeframe': tf
            })
        
        # Merge overlapping zones
        merged_zones = []
        zones = sorted(zones, key=lambda x: x['price'])
        i = 0
        while i < len(zones):
            current_zone = zones[i]
            j = i + 1
            while j < len(zones) and zones[j]['lower_bound'] <= current_zone['upper_bound']:
                current_zone['upper_bound'] = max(current_zone['upper_bound'], zones[j]['upper_bound'])
                current_zone['price'] = (current_zone['price'] + zones[j]['price']) / 2
                current_zone['strength'] = max(current_zone['strength'], zones[j]['strength'])
                current_zone['volume'] = max(current_zone['volume'], zones[j]['volume'])
                current_zone['type'] = 'Support' if current_zone['price'] < df[price_column].iloc[-1] else 'Resistance'
                j += 1
            merged_zones.append(current_zone)
            i = j
        
        zones_dict[tf] = merged_zones
        volume_profiles_dict[tf] = vp
        
        # Plot results
        if plot:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={'width_ratios': [3, 1]})
            ax1.plot(df.index, df[price_column], label='Price', color='blue', linewidth=1)
            for zone in merged_zones:
                color = 'green' if zone['type'] == 'Support' else 'red'
                alpha = min(zone['strength'] * 0.3, 0.8)
                ax1.axhspan(zone['lower_bound'], zone['upper_bound'], color=color, alpha=alpha,
                           label=f"{zone['type']} ({zone['price']:.2f}, Strength: {zone['strength']:.2f})")
            ax1.axhline(vp['poc'], color='purple', linestyle='--', label=f'POC ({vp["poc"]:.2f})')
            for hvn_price in vp['hvn']:
                ax1.axhline(hvn_price, color='green', linestyle=':', alpha=0.5)
            for lvn_price in vp['lvn']:
                ax1.axhline(lvn_price, color='red', linestyle=':', alpha=0.5)
            ax1.set_title(f'Support/Resistance Zones ({tf})')
            ax1.set_xlabel('Time')
            ax1.set_ylabel('Price')
            ax1.legend(loc='best', fontsize=8)
            ax1.grid(True, alpha=0.3)
            
            ax2.barh(vp['bins'][:-1], vp['volumes'], height=(vp['bins'][1] - vp['bins'][0]), color='gray', alpha=0.5)
            ax2.axhline(vp['poc'], color='purple', linestyle='--', label='POC')
            for hvn_price in vp['hvn']:
                ax2.axhline(hvn_price, color='green', linestyle=':', alpha=0.5, label='HVN' if hvn_price == vp['hvn'][0] else '')
            for lvn_price in vp['lvn']:
                ax2.axhline(lvn_price, color='red', linestyle=':', alpha=0.5, label='LVN' if lvn_price == vp['lvn'][0] else '')
            ax2.set_title('Volume Profile')
            ax2.set_xlabel('Volume')
            ax2.legend(loc='best', fontsize=8)
            ax2.grid(True, alpha=0.3)
            plt.tight_layout()
            figures_dict[tf] = fig
    
    # Multi-timeframe analysis
    multi_timeframe_zones = []
    all_zones = [zone for tf in timeframes for zone in zones_dict[tf]]
    all_zones = sorted(all_zones, key=lambda x: x['price'])
    
    i = 0
    while i < len(all_zones):
        current_zone = all_zones[i]
        timeframes_present = [current_zone['timeframe']]
        j = i + 1
        while j < len(all_zones) and all_zones[j]['lower_bound'] <= current_zone['upper_bound']:
            current_zone['upper_bound'] = max(current_zone['upper_bound'], all_zones[j]['upper_bound'])
            current_zone['price'] = (current_zone['price'] + all_zones[j]['price']) / 2
            current_zone['strength'] += all_zones[j]['strength'] * 0.5
            current_zone['volume'] = max(current_zone['volume'], all_zones[j]['volume'])
            timeframes_present.append(all_zones[j]['timeframe'])
            j += 1
        current_zone['timeframes'] = timeframes_present
        current_zone['type'] = 'Support' if current_zone['price'] < data_dict[timeframes[-1]][price_column].iloc[-1] else 'Resistance'
        multi_timeframe_zones.append(current_zone)
        i = j
    
    return {
        'zones': zones_dict,
        'volume_profiles': volume_profiles_dict,
        'multi_timeframe_zones': multi_timeframe_zones,
        'figures': figures_dict
    }

# Example usage (commented out to keep function independent)
"""
data_dict = {
    '15m': pd.DataFrame({
        'Open': np.random.uniform(50000, 51000, 100),
        'High': np.random.uniform(50000, 51000, 100),
        'Low': np.random.uniform(50000, 51000, 100),
        'Close': np.random.uniform(50000, 51000, 100),
        'Volume': np.random.uniform(100, 5000, 100)
    }, index=pd.date_range('2025-08-01', periods=100, freq='15min')),
    '1H': pd.DataFrame({
        'Open': np.random.uniform(50000, 51000, 100),
        'High': np.random.uniform(50000, 51000, 100),
        'Low': np.random.uniform(50000, 51000, 100),
        'Close': np.random.uniform(50000, 51000, 100),
        'Volume': np.random.uniform(100, 5000, 100)
    }, index=pd.date_range('2025-08-01', periods=100, freq='H')),
    '4H': pd.DataFrame({
        'Open': np.random.uniform(50000, 51000, 100),
        'High': np.random.uniform(50000, 51000, 100),
        'Low': np.random.uniform(50000, 51000, 100),
        'Close': np.random.uniform(50000, 51000, 100),
        'Volume': np.random.uniform(100, 5000, 100)
    }, index=pd.date_range('2025-08-01', periods=100, freq='4H')),
    '1D': pd.DataFrame({
        'Open': np.random.uniform(50000, 51000, 100),
        'High': np.random.uniform(50000, 51000, 100),
        'Low': np.random.uniform(50000, 51000, 100),
        'Close': np.random.uniform(50000, 51000, 100),
        'Volume': np.random.uniform(100, 5000, 100)
    }, index=pd.date_range('2025-08-01', periods=100, freq='D'))
}

result = calculate_volume_profile_support_resistance(
    data_dict=data_dict,
    timeframes=['15m', '1H', '4H', '1D'],
    algorithm='kmeans',
    optimize_clusters=True,
    optimize_bins=True
)

for tf in result['zones']:
    print(f"\nTimeframe: {tf}")
    for zone in result['zones'][tf]:
        print(f"{zone['type']} at {zone['price']:.2f} (Strength: {zone['strength']:.2f}, Volume: {zone['volume']:.2f})")
print("\nMulti-timeframe Zones:")
for zone in result['multi_timeframe_zones']:
    print(f"{zone['type']} at {zone['price']:.2f} (Strength: {zone['strength']:.2f}, Timeframes: {zone['timeframes']})")
for tf in result['figures']:
    plt.figure(result['figures'][tf].number)
    plt.show()
"""