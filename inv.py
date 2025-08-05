import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.dates import num2date
from sklearn.linear_model import LinearRegression
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from yfinance.exceptions import YFRateLimitError
import time



def get_eps(ticker):
    stock = yf.Ticker(ticker)
    financial_data= stock.get_income_stmt(proxy=None, as_dict=True, pretty=False, freq='quarterly')
    # Calculate EPS
    eps_results = calculate_eps(financial_data)
    # for timestamp, result in eps_results.items():
    #     print(f"Quarter: {timestamp.strftime('%Y-%m-%d')}")
    #     print(f"  Basic EPS: {result['BasicEPS']}")
    #     print(f"  Diluted EPS: {result['DilutedEPS']}")
    #     if 'Error' in result:
    #         print(f"  Error: {result['Error']}")
    #     print()
    return eps_results



# Function to fetch stock data
def get_stock_data(ticker, c_mounts, max_retries=10):
    fetchmoun = c_mounts
    stock = yf.Ticker(ticker)
    for attempt in range(max_retries):
        try:
            hist = stock.history(period=str(fetchmoun) + "mo")
            return hist
        except YFRateLimitError:
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))  # Exponential backoff: 5s, 10s, 15s
                continue
            else:
                raise Exception("Max retries reached. Still hitting rate limit.")
    return None

# Updated plot_support_lines to return a figure
def plot_support_lines(ticker, months):
    stock = yf.Ticker(ticker)
    data = stock.history(period=f"{months}mo")
    halfM = months // 2
    dataHalf = stock.history(period=f"{halfM}mo")
    
    slope_up, intercept_up, support_up = get_yellow_line_support_up(data)
    slope_down, intercept_down, support_down, is_downward = get_yellow_line_support_down(data)
    slope_up1, intercept_up1, support_up1 = get_yellow_line_support_up(dataHalf)
    slope_down1, intercept_down1, support_down1, is_downward1 = get_yellow_line_support_down(dataHalf)
    
    fig = plt.Figure(figsize=(6, 4), dpi=100)
    ax = fig.add_subplot(111)
    ax.plot(data.index, data["Low"], label="Low Prices", color="blue")
    ax.plot(data.index, data["High"], label="High Prices", color="red")
    
    if support_up is not None:
        ax.plot(data.index, support_up, label="Yellow Support Up", color="yellow", linestyle="--")
        ax.text(data.index[-1], support_up[-1], f"Up Slope: {slope_up:.2f}", color="yellow")
    
    if support_down is not None:
        ax.plot(data.index, support_down, label="Yellow Support Down", color="orange", linestyle="--")
        ax.text(data.index[-1], support_down[-1], f"Down Slope: {slope_down:.2f}", color="orange")
    
    ax.set_title(f"Yellow Support Lines for {ticker}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    ax.grid()
    
    # Store data for hover functionality, ensuring timezone-naive dates
    dates_naive = data.index.tz_localize(None)  # Remove timezone if present
    fig.data = {
        'dates': dates_naive,
        'low_prices': data["Low"].values,
        'high_prices': data["High"].values
    }
    
    return fig

# Corrected on_motion function
def on_motion(event, canvas, fig, ax):
    """
    Display the price when hovering over the plot.
    Parameters:
    - event: Matplotlib motion event
    - canvas: FigureCanvasTkAgg instance
    - fig: Matplotlib figure
    - ax: Matplotlib axes
    """
    # Remove any existing annotations
    for txt in getattr(ax, '_hover_annotations', []):
        txt.remove()
    ax._hover_annotations = []

    # Check if event is valid and within axes
    if event.inaxes != ax or event.xdata is None or event.ydata is None:
        canvas.draw_idle()
        return

    # Get the data
    dates = fig.data['dates']
    low_prices = fig.data['low_prices']
    high_prices = fig.data['high_prices']
    
    # Convert event.xdata to a datetime
    try:
        # Convert Matplotlib date number to datetime and ensure timezone-naive
        xdata_datetime = num2date(event.xdata)
        xdata_datetime = xdata_datetime.replace(tzinfo=None)  # Always make naive
        # Ensure xdata_datetime is within the data range
        if xdata_datetime < dates[0] or xdata_datetime > dates[-1]:
            canvas.draw_idle()
            return
    except (ValueError, OverflowError) as e:
        # Handle invalid date conversions
        print(f"Date conversion error: {e}")
        canvas.draw_idle()
        return

    # Find the closest date
    closest_idx = min(range(len(dates)), key=lambda i: abs(dates[i] - xdata_datetime))
    
    # Get the corresponding prices
    low_price = low_prices[closest_idx]
    high_price = high_prices[closest_idx]
    date = dates[closest_idx]
    
    # Display the price as an annotation
    annotation_text = f"Date: {date.strftime('%Y-%m-%d')}\nLow: ${low_price:.2f}\nHigh: ${high_price:.2f}"
    annot = ax.annotate(annotation_text,
                        xy=(event.xdata, event.ydata),
                        xytext=(10, 10),
                        textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="w", alpha=0.8),
                        arrowprops=dict(arrowstyle="->"))
    ax._hover_annotations.append(annot)
    
    canvas.draw_idle()


def forecast_elliott_wavev2(history_months, data, forecast_days, max_depth=2):
    """
    Forecast stock prices using Elliott Wave analysis with Fibonacci retracement levels,
    setting 0% Fibonacci at the lowest stock price.
    
    Parameters:
    - history_months: Number of months of historical data to analyze.
    - data: DataFrame with 'Close' prices and datetime index.
    - forecast_days: Number of days to forecast.
    - max_depth: Depth of recursive wave structure analysis.
    
    Returns:
    - future_prices: Array of forecasted prices.
    - fig: Matplotlib figure object.
    """
    # Convert forecast days to trading days (approximate 20 per month)
    forecast_days = forecast_days * 20
    # Select recent data
    recent_data = data.tail(history_months * 20).copy()
    
    # Validate data sufficiency
    min_data_points = 90
    if len(recent_data) < min_data_points:
        print(f"Warning: Only {len(recent_data)} days available, expected at least {min_data_points}")
    
    # Placeholder for wave structure (since identify_wave_structure is unavailable)
    try:
        wave_structure = identify_wave_structure(recent_data, max_depth=max_depth)
        print("Wave Structure:", wave_structure)
    except NameError:
        print("Error: identify_wave_structure function not defined. Using placeholder.")
        # Mock wave structure for PLTK
        wave_structure = {
            "waves": {
                "1": 0,   # $7.50 (October 2024)
                "2": 20,  # $6.80 (December 2024)
                "3": 60,  # $4.66 (February 2025)
                "4": 80,  # $5.50 (March 2025)
                "5": 100  # $3.97 (March 2025)
            },
            "subwaves": {}
        }
    
    # Prepare data for linear regression
    prices = recent_data["Close"].values.reshape(-1, 1)
    days = np.arange(len(recent_data)).reshape(-1, 1)
    
    # Fit linear regression model
    model = LinearRegression()
    model.fit(days, prices)
    
    # Forecast future prices
    future_days = np.arange(len(recent_data), len(recent_data) + forecast_days).reshape(-1, 1)
    future_prices = model.predict(future_days)
    
    # Initialize plot
    fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
    ax.plot(recent_data.index, recent_data["Close"], label="Actual Prices", marker='o', color='green', alpha=0.7)
    
    def plot_waves(waves, level=0, color="black"):
        """Recursively plot wave points and labels."""
        if not isinstance(waves, dict) or "waves" not in waves:
            print(f"Invalid wave structure at level {level}: {waves}")
            return
        
        for key, index in waves["waves"].items():
            try:
                if 0 <= index < len(recent_data):
                    ax.scatter(recent_data.index[index], recent_data["Close"].iloc[index], 
                              color=color, marker='o', s=100)
                    ax.text(recent_data.index[index], recent_data["Close"].iloc[index], 
                            f"{key}", fontsize=10, color=color, verticalalignment='bottom')
                else:
                    print(f"Index {index} out of bounds for key {key}")
            except Exception as e:
                print(f"Error plotting wave {key}: {e}")
        
        if "subwaves" in waves and waves["subwaves"]:
            next_color = "red" if level == 0 else "blue"
            for key, subwave in waves["subwaves"].items():
                plot_waves(subwave, level + 1, color=next_color)
    
    # Plot wave structure
    plot_waves(wave_structure)
    
    # Generate future dates
    last_date = recent_data.index[-1]
    future_dates = [last_date + pd.Timedelta(days=i) for i in range(1, forecast_days + 1)]
    if len(future_dates) > len(future_prices):
        future_dates = future_dates[:len(future_prices)]
    
    # Plot forecasted prices
    ax.plot(future_dates, future_prices.flatten(), label="Forecasted Prices", 
            linestyle="dashed", marker="x", color="red")
    
    # Fibonacci retracement: 0% at lowest price, 100% at highest price
    fib_levels = [0.0, 0.236, 0.382, 0.5, 0.618, 1.0]
    start_price = recent_data["Close"].min()  # 0% at lowest price
    end_price = recent_data["Close"].max()   # 100% at highest price
    
    price_range = end_price - start_price
    fib_prices = [start_price + (level * price_range) for level in fib_levels]
    
    # Plot Fibonacci levels
    for level, price in zip(fib_levels, fib_prices):
        ax.axhline(y=price, color='purple', linestyle='--', alpha=0.5)
        ax.text(recent_data.index[0], price, f'{level*100:.1f}% ({price:.2f})', 
                color='purple', fontsize=8, verticalalignment='center')
    
    # Customize plot
    ax.set_title(f"PLTK Elliott Wave Forecast (Last {history_months} Months, Depth {max_depth})")
    ax.set_xlabel("Date")
    ax.set_ylabel("Stock Price ($)")
    ax.legend()
    ax.grid(True)
    
    # Rotate x-axis labels
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    return future_prices.flatten(), fig

# Function to calculate moving averages
def calculate_moving_averages(data):
    data["20MA"] = data["Close"].rolling(window=20).mean()
    data["50MA"] = data["Close"].rolling(window=50).mean()
    data["150MA"] = data["Close"].rolling(window=150).mean()
    data["200MA"] = data["Close"].rolling(window=200).mean()
    return data


def identify_wave_structure(prices, depth=1, max_depth=3):
    """
    Recursively identifies Elliott Waves within the given price data.
    - depth: Current recursion depth
    - max_depth: How deep to search for sub-waves
    Returns a dictionary with labeled wave points.
    """
    if depth > max_depth:
        return {"waves": {}, "subwaves": {}}  # Consistent return even at max depth

    wave_points = {}

    if prices.empty or len(prices) < 10:  # Minimum data points required
        return {"waves": {}, "subwaves": {}}

    highs = prices["High"].values
    lows = prices["Low"].values
    length = len(highs)

    try:
        wave_points["1"] = np.argmax(highs[:length // 2]) if length >= 2 else 0
        wave_points["2"] = wave_points["1"] + np.argmin(lows[wave_points["1"]:]) if length > wave_points["1"] else wave_points["1"]
        wave_points["3"] = wave_points["2"] + np.argmax(highs[wave_points["2"]:]) if length > wave_points["2"] else wave_points["2"]
        wave_points["4"] = wave_points["3"] + np.argmin(lows[wave_points["3"]:]) if length > wave_points["3"] else wave_points["3"]
        wave_points["5"] = wave_points["4"] + np.argmax(highs[wave_points["4"]:]) if length > wave_points["4"] else wave_points["4"]

        wave_points["A"] = wave_points["5"] + np.argmin(lows[wave_points["5"]:]) if length > wave_points["5"] else wave_points["5"]
        wave_points["B"] = wave_points["A"] + np.argmax(highs[wave_points["A"]:]) if length > wave_points["A"] else wave_points["A"]
        wave_points["C"] = wave_points["B"] + np.argmin(lows[wave_points["B"]:]) if length > wave_points["B"] else wave_points["B"]
    except ValueError:
        return {"waves": {}, "subwaves": {}}

    sub_waves = {}
    for key in ["1", "3", "5"]:
        if key in wave_points and str(int(key) + 1) in wave_points:
            idx_start = wave_points[key]
            idx_end = wave_points[str(int(key) + 1)]
            if idx_end > idx_start:
                sub_data = prices.iloc[idx_start:idx_end]
                sub_waves[key] = identify_wave_structure(sub_data, depth + 1, max_depth)

    for key in ["A", "B"]:
        if key in wave_points and chr(ord(key) + 1) in wave_points:
            idx_start = wave_points[key]
            idx_end = wave_points[chr(ord(key) + 1)]
            if idx_end > idx_start:
                sub_data = prices.iloc[idx_start:idx_end]
                sub_waves[key] = identify_wave_structure(sub_data, depth + 1, max_depth)

    return {"waves": wave_points, "subwaves": sub_waves}


# Function to determine trend (uptrend/downtrend)
def identify_trend(data, period=14):
    recent_data = data.tail(period)
    lows = recent_data["Low"].tolist()
    highs = recent_data["High"].tolist()
    
    if all(lows[i] > lows[i - 1] for i in range(1, len(lows))) and \
       all(highs[i] > highs[i - 1] for i in range(1, len(highs))):
        return "Uptrend"
    elif all(lows[i] < lows[i - 1] for i in range(1, len(lows))) and \
         all(highs[i] < highs[i - 1] for i in range(1, len(highs))):
        return "Downtrend"
    else:
        return "Sideways / No Clear Trend"
    
# Function to check RSI
def get_rsi(data, period):
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rs = rs.replace([float('inf'), -float('inf')], 100)  # Handle division by zero (RSI = 100)
    rs = rs.fillna(0)  # Handle NaN (e.g., if all changes are negative, RSI = 0)
    rsi = 100 - (100 / (1 + rs))
    return rsi.iloc[-1]

# Function to check bullish candlestick patterns
def check_bullish_candle(data):
    last_three = data.tail(3)
    two_weeks_before=data.iloc[-17:-3]
    rsi =get_rsi(two_weeks_before,14)
    patterns = []
    return detect_patterns(last_three,rsi)



# Consider a higher timeframe confirmation (weekly/monthly) → More reliable.
def detect_patterns(last_three,rsi):
    patterns = []
    increase_in_sec = get_volume(last_three,-3,-2)
    # Check volume increase on the second candle → Confirms stronger momentum.

    # Ensure we have at least 2 rows for Bullish Engulfing
    if len(last_three) >= 2:
        for i in range(len(last_three) - 1):
            # Bullish Engulfing check
            if i + 1 < len(last_three):  # Prevent out-of-bounds errors
                first_candle = last_three.iloc[i]
                second_candle = last_three.iloc[i + 1]

                if (first_candle["Close"] < first_candle["Open"] and  # Bearish first candle
                    second_candle["Close"] > second_candle["Open"] and  # Bullish second candle
                    second_candle["Open"] < first_candle["Close"] and  # Engulfing condition
                    second_candle["Close"] > first_candle["Open"]):  # Complete engulfing
                    print("RSI for 14 days before the 3 days:",rsi)
                    
                    # Verify RSI is below 30 before formation → Stronger reversal signal.
                    if rsi<=30 and increase_in_sec=='Uptrend Volume':
                        patterns.append("Bullish Engulfing,Stronger reversal signal. A stronger reversal signal means that a stock or asset is showing a high probability of changing direction from its current trend (either from uptrend to downtrend or vice versa). ")
                    else:
                        patterns.append("Bullish Engulfing with out Stronger reversal signal.")

    # Hammer check (single candle, typically last one)
    if len(last_three) >= 1:
        last_candle = last_three.iloc[-1]
        body = abs(last_candle["Close"] - last_candle["Open"])
        lower_wick = last_candle["Open"] - last_candle["Low"] if last_candle["Close"] > last_candle["Open"] else last_candle["Close"] - last_candle["Low"]
        upper_wick = last_candle["High"] - max(last_candle["Open"], last_candle["Close"])
        if lower_wick > 2 * body and upper_wick < body:  # Hammer criteria
            patterns.append("Hammer")
    
    return patterns if patterns else ["No Bullish Pattern"]


def get_volume(data,from_period=-3,to_period=-1):
    # Get the trading volume
    volume_days=data.iloc[from_period:to_period]


    volumes = volume_days["Volume"].tolist()
    if all(volumes[i] > volumes[i - 1] for i in range(1, len(volumes))):
        return "Uptrend Volume"
    else:
        if all(volumes[i] < volumes[i - 1] for i in range(1, len(volumes))):
            return "Down Volume"
        
# Function to check if stock price is above key moving averages
def check_price_moving_averages(data):
    latest = data.iloc[-1]
    above_200MA = latest["Close"] > latest["200MA"]
    above_150MA = latest["Close"] > latest["150MA"]
    above_20MA = latest["Close"] > latest["20MA"]
    return {"Above_200MA":above_200MA, "Above 150MA": above_150MA, "Above 20MA": above_20MA}

  
# The Yellow Support Up (Upward Sloping Support Line)
def get_yellow_line_support_up(data):
    """
    Calculate an upward sloping support line based on historical low prices.
    
    Parameters:
    - data: pandas DataFrame with 'Low' price column (e.g., from yfinance)
    
    Returns:
    - slope: Slope of the upward support line
    - intercept: Y-intercept of the support line
    - support_line: Array of support line values over the data index
    """
    # Use the 'Low' prices to identify support
    lows = data["Low"].dropna()
    if len(lows) < 2:
        return None, None, None  # Insufficient data
    
    # Convert index to numeric days for regression
    x = np.arange(len(lows)).reshape(-1, 1)
    y = lows.values.reshape(-1, 1)
    
    # Fit linear regression to the lows
    model = LinearRegression()
    model.fit(x, y)
    
    # Calculate the support line
    support_line = model.predict(x)
    
    # Check if the slope is positive (upward trend)
    slope = model.coef_[0][0]
    intercept = model.intercept_[0]
    
    if slope > 0:
        return slope, intercept, support_line
    else:
        return None, None, None  # Not an upward sloping support

def get_yellow_line_support_down(data):
    """
    Calculate a downward sloping support line based on historical low prices.
    
    Parameters:
    - data: pandas DataFrame with 'Low' price column (e.g., from yfinance)
    
    Returns:
    - slope: Slope of the downward support line
    - intercept: Y-intercept of the support line
    - support_line: Array of support line values over the data index
    - is_downward: Boolean indicating if the slope is negative
    """
    # Use the 'Low' prices to identify support
    lows = data["Low"].dropna()
    if len(lows) < 2:
        return None, None, None, False  # Insufficient data
    
    # Convert index to numeric days for regression
    x = np.arange(len(lows)).reshape(-1, 1)
    y = lows.values.reshape(-1, 1)
    
    # Fit linear regression to the lows
    model = LinearRegression()
    model.fit(x, y)
    
    # Calculate the support line
    support_line = model.predict(x)
    
    # Get slope and intercept
    slope = model.coef_[0][0]
    intercept = model.intercept_[0]
    
    # Check if the slope is negative (downward trend)
    is_downward = slope < 0
    
    return slope, intercept, support_line, is_downward

# Function to check Elliott Wave pattern
def check_elliott_wave(data,c_mounts):
    recent_data = data.tail(c_mounts*20)  # Analyze last 50 days
    highs = recent_data['High'].tolist()
    lows = recent_data['Low'].tolist()
    
    # Simplified detection of wave structure
    if len(highs) >= 5 and len(lows) >= 5:
        return "Possible Elliott Wave Pattern Detected"
    else:
        return "No Clear Elliott Wave Pattern"
    
# New function to detect Cup and Handle pattern
def analyze_stock(ticker, c_mounts):
    data = get_stock_data(ticker, c_mounts)
    data = calculate_moving_averages(data)
    lookback_period = c_mounts * 20
    
    forecast_prices, forecast_fig = forecast_elliott_wavev2(c_mounts // 2, data, 2, 2)
    cup_handle_result = detect_cup_and_handle(data, lookback_period)
    falling_knife_result = detect_falling_knife(data, lookback_period)
    highest_vol_price = high_vol_price(data, lookback_period)
    eps_details = get_eps(ticker)
    
    # Calculate ATR
    atr_value = calculate_atr(data, period=14)
    
    result = {
        "Stock Price": round(data.iloc[-1]["Close"], 2),
        "Trend (2 days)": identify_trend(data, 2),
        "Trend (3 days)": identify_trend(data, 3),
        "Trend (Last 1 Week)": identify_trend(data, 7),
        "Trend (Last 2 Weeks)": identify_trend(data, 14),
        "RSI": round(get_rsi(data, 30), 2),
        "ATR $ X1 or X2 is STOP LOSS(14-day)": atr_value,  # Add ATR to results
        "Bullish Candlestick Pattern": check_bullish_candle(data),
        "Moving Average Check": check_price_moving_averages(data),
        "plot_support_lines": plot_support_lines(ticker, c_mounts),
        "Elliott Wave Analysis": check_elliott_wave(data, c_mounts),
        "forecast_elliot": forecast_prices,
        "Cup and Handle Pattern": cup_handle_result,
        "Falling Knife Pattern": falling_knife_result,
        "highest_vol_price": highest_vol_price
    }
    
    analysis_df = pd.DataFrame(result.items(), columns=["Metric", "Value"])
    return analysis_df, result["plot_support_lines"], forecast_fig, result["Cup and Handle Pattern"], eps_details

# Updated create_ui_table to handle the dictionary correctly
def create_ui_table(analysis_df, support_fig, forecast_fig, cup_handle_result, eps_result, ticker):
    root = tk.Tk()
    root.title(f"Stock Analysis - {ticker}")

    main_frame = tk.Frame(root)
    main_frame.pack(fill="both", expand=True)

    main_frame_right = tk.Frame(main_frame)
    main_frame_right.pack(side="right",fill="both", expand=True)

    left_frame = tk.Frame(main_frame)
    left_frame.pack(side="left", fill="both", expand=True)

    right_frame = tk.Frame(main_frame_right)
    right_frame.pack(side="right", fill="both", expand=True)

    main_frame_right_right_frame = tk.Frame(main_frame_right)
    main_frame_right_right_frame.pack(side="left", fill="both", expand=True)

    tree = ttk.Treeview(left_frame, columns=("Metric", "Value"), show="headings")
    tree.heading("Metric", text="Metric")
    tree.heading("Value", text="Value")
    tree.pack(fill="both", expand=True)

    for index, row in analysis_df.iterrows():
        metric = row["Metric"]
        value = row["Value"]
        if metric in ["Cup and Handle Pattern", "Falling Knife Pattern"]:
            if isinstance(value, dict):
                display_value = f"Detected: {value['detected']}, {value['message']}"
                if metric == "Cup and Handle Pattern" and value["detected"]:
                    display_value += f", Breakout: {value['breakout_point']:.2f}, Stop Loss: {value['stop_loss']:.2f}"
            else:
                display_value = str(value)
        elif isinstance(value, dict):
            display_value = "; ".join([f"{k}: {v}" for k, v in value.items()])
        elif isinstance(value, list):
            if metric == "forecast_elliot":
                display_value = f"Forecasted Prices: {', '.join([str(round(v, 2)) for v in value[:5]])}..."
            else:
                display_value = ", ".join([str(v) for v in value])
        elif metric == "plot_support_lines":
            display_value = "Displayed on Right"
        else:
            display_value = str(value)
        tree.insert("", "end", values=(metric, display_value))

    # Embed support lines plot and connect hover event
    support_canvas = FigureCanvasTkAgg(support_fig, master=right_frame)
    support_canvas.draw()
    support_canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
    
    # Connect the motion_notify_event
    support_canvas.mpl_connect('motion_notify_event', 
                              lambda event: on_motion(event, support_canvas, support_fig, support_fig.gca()))

    # Embed EPS plot
    support_canvas_eps = FigureCanvasTkAgg(plot_eps(eps_result), master=left_frame)
    support_canvas_eps.draw()
    support_canvas_eps.get_tk_widget().pack(side="bottom", fill="both", expand=True)

    # Embed forecast plot
    forecast_canvas = FigureCanvasTkAgg(forecast_fig, master=right_frame)
    forecast_canvas.draw()
    forecast_canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    # Embed cup and handle plot
    cup_handle_fig = plot_cup_and_handle(ticker, c_mounts, cup_handle_result)
    cup_handle_canvas = FigureCanvasTkAgg(cup_handle_fig, master=main_frame_right_right_frame)
    cup_handle_canvas.draw()
    cup_handle_canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
   
    root.mainloop()


def detect_cup_and_handle(data, lookback_period=150):
    """
    Detects Cup and Handle pattern in stock price data.
    
    Parameters:
    - data: pandas DataFrame with 'High', 'Low', 'Close' columns (e.g., from yfinance)
    - lookback_period: Number of days to analyze (default: 120)
    
    Returns:
    - dict: Pattern details including detection status, breakout point, stop loss, and support line
    """
    recent_data = data.tail(lookback_period)
    if len(recent_data) < 60:
        return {"detected": False, "message": "Insufficient data", "breakout_point": None, "stop_loss": None, "support_line": None}
    
    closes = recent_data["Close"].values
    highs = recent_data["High"].values
    lows = recent_data["Low"].values
    
    # Step 1: Identify the cup
    left_peak_idx = np.argmax(highs[:len(highs)//2])
    left_peak = highs[left_peak_idx]
    cup_bottom_idx = left_peak_idx + np.argmin(lows[left_peak_idx:len(highs)//2 + len(highs)//4])
    cup_bottom = lows[cup_bottom_idx]
    right_peak_idx = cup_bottom_idx + np.argmax(highs[cup_bottom_idx:])
    right_peak = highs[right_peak_idx]
    
    if (right_peak < left_peak * 0.9 or right_peak > left_peak * 1.1 or 
        cup_bottom > left_peak * 0.7):
        return {"detected": False, "message": "No valid cup shape", "breakout_point": None, "stop_loss": None, "support_line": None}
    
    # Step 2: Identify the handle
    handle_data = recent_data.iloc[right_peak_idx:]
    if len(handle_data) < 10:
        return {"detected": False, "message": "Handle too short", "breakout_point": None, "stop_loss": None, "support_line": None}
    
    handle_highs = handle_data["High"].values
    handle_lows = handle_data["Low"].values
    
    handle_slope, handle_intercept, handle_line = get_handle_support(handle_data)
    if handle_slope > 0 or abs(handle_slope) > 0.5:
        return {"detected": False, "message": "Invalid handle slope", "breakout_point": None, "stop_loss": None, "support_line": None}
    
    # Step 3: Define breakout point and stop loss
    breakout_point = right_peak
    latest_close = closes[-1]
    breakout_detected = latest_close > breakout_point
    stop_loss = max(min(handle_lows), cup_bottom)  # Stop loss at the higher of handle low or cup bottom
    
    # Step 4: Check stretched low line (support)
    support_x = np.array([cup_bottom_idx, right_peak_idx + np.argmin(handle_lows)])
    support_y = np.array([cup_bottom, min(handle_lows)])
    support_model = LinearRegression()
    support_model.fit(support_x.reshape(-1, 1), support_y.reshape(-1, 1))
    support_line = support_model.predict(np.arange(len(recent_data)).reshape(-1, 1)).flatten()
    
    handle_period = lows[right_peak_idx:]
    support_period = support_line[right_peak_idx:]
    if any(handle_period[i] < support_period[i] * 0.98 for i in range(len(handle_period))):
        return {"detected": False, "message": "Price broke below stretched low line", "breakout_point": None, "stop_loss": None, "support_line": None}
    
    return {
        "detected": True,
        "message": "Cup and Handle detected" + (" with breakout" if breakout_detected else ""),
        "breakout_point": breakout_point,
        "stop_loss": stop_loss,
        "support_line": support_line,
        "cup_left_peak": left_peak,
        "cup_bottom": cup_bottom,
        "cup_right_peak": right_peak,
        "handle_slope": handle_slope
    }

# Add the helper function get_handle_support
def get_handle_support(handle_data):
    """Helper function to calculate the slope of the handle."""
    x = np.arange(len(handle_data)).reshape(-1, 1)
    y = handle_data["Low"].values.reshape(-1, 1)
    model = LinearRegression()
    model.fit(x, y)
    support_line = model.predict(x)
    return model.coef_[0][0], model.intercept_[0], support_line

# [Ensure plot_cup_and_handle is present]
def plot_cup_and_handle(ticker, months, cup_handle_result):
    data = get_stock_data(ticker, months)
    recent_data = data.tail(120)  # Match default lookback_period
    
    fig = plt.Figure(figsize=(6, 4), dpi=100)
    ax = fig.add_subplot(111)
    ax.plot(recent_data.index, recent_data["Close"], label="Close Prices", color="blue")
    
    if cup_handle_result["detected"]:
        ax.axhline(y=cup_handle_result["cup_left_peak"], color="green", linestyle="--", alpha=0.5, label="Left Peak")
        ax.axhline(y=cup_handle_result["cup_bottom"], color="red", linestyle="--", alpha=0.5, label="Cup Bottom")
        ax.axhline(y=cup_handle_result["cup_right_peak"], color="green", linestyle="--", alpha=0.5, label="Right Peak")
        ax.axhline(y=cup_handle_result["breakout_point"], color="purple", linestyle="-", label=f"Breakout: {cup_handle_result['breakout_point']:.2f}")
        ax.axhline(y=cup_handle_result["stop_loss"], color="orange", linestyle="-", label=f"Stop Loss: {cup_handle_result['stop_loss']:.2f}")
        ax.plot(recent_data.index, cup_handle_result["support_line"], color="black", linestyle="--", label="Stretched Low Line")
    
    ax.set_title(f"Cup and Handle Pattern for {ticker}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    ax.grid()
    
    return fig

#get the price that had the highest volume
def high_vol_price(data, lookback_period=360):
    # Ensure data has enough rows
    recent_data = data.tail(lookback_period)
    if len(recent_data) < 1:
        return {"detected": False, "message": "Insufficient data", "price": None, "volume": None}
    
    # Find the row with the highest volume
    max_volume_row = recent_data.loc[recent_data["Volume"].idxmax()]
    max_volume = max_volume_row["Volume"]
    price_at_max_volume = max_volume_row["Close"]
       # Get the date (index of the row)
    date_at_max_volume = max_volume_row.name  # Use .name to get the index (date if datetime index)
    
    return {
        "date": date_at_max_volume,
        "price": price_at_max_volume,
        "volume": max_volume
    
    }
    

# Add Falling Knife detection function
#detect_falling_knife(data, lookback_period=20, price_drop_threshold=-20, volume_increase_threshold=1.5, rsi_threshold=30)
def detect_falling_knife(data, lookback_period=60, price_drop_range =-5,price_drop_threshold=-10, volume_increase_threshold=0.5, rsi_threshold=40):
    """
    Detects a Falling Knife pattern in stock price data.
    
    Parameters:
    - data: pandas DataFrame with 'Close', 'Volume', 'High', 'Low' columns (e.g., from yfinance)
    - lookback_period: Number of days to analyze (default: 20)
    - price_drop_threshold: Minimum % price drop to qualify (default: -20%)
    - volume_increase_threshold: Minimum volume increase factor (default: 1.5x average)
    - rsi_threshold: Maximum RSI value for oversold condition (default: 30)
    
    Returns:
    - dict: Pattern details including detection status, price drop, volume change, and RSI
    """
    recent_data = data.tail(lookback_period)
    if len(recent_data) < lookback_period:
        return {"detected": False, "message": "Insufficient data", "price_drop": None, "volume_factor": None, "rsi": None}
    
    # Calculate price drop
    start_price = recent_data["Close"].iloc[0]
    end_price = recent_data["Close"].iloc[price_drop_range] # get the number of days to count the proce drop
    price_drop_percent = ((end_price - start_price) / start_price) * 100
    
    # Calculate volume change
    avg_volume = recent_data["Volume"].iloc[:-1].mean()  # Average volume before the last day
    latest_volume = recent_data["Volume"].iloc[-1]
    volume_factor = latest_volume / avg_volume if avg_volume > 0 else 1.0
    
    # Calculate RSI
    rsi = get_rsi(recent_data, 30)  # Use 14-day RSI as standard
    
    # Check conditions
    print ("Check conditions:",price_drop_percent,volume_factor,rsi)
    if (price_drop_percent <= price_drop_threshold and 
        volume_factor >= volume_increase_threshold and 
        rsi <= rsi_threshold):
        return {
            "detected": True,
            "message": f"Falling Knife detected: {price_drop_percent:.2f}% drop, {volume_factor:.2f}x volume, RSI {rsi:.2f}",
            "price_drop": price_drop_percent,
            "volume_factor": volume_factor,
            "rsi": rsi
        }
    else:
        reasons = []
        if price_drop_percent > price_drop_threshold:
            reasons.append(f"Price drop {price_drop_percent:.2f}% > {price_drop_threshold}%")
            print ("Case1")
        if volume_factor < volume_increase_threshold:
            reasons.append(f"Volume factor {volume_factor:.2f}x < {volume_increase_threshold}x")
            print ("Case2")
        if rsi > rsi_threshold:
            reasons.append(f"RSI {rsi:.2f} > {rsi_threshold}")
            print ("Case3")
        return {
            "detected": False,
            "message": "No Falling Knife: " + ", ".join(reasons),
            "price_drop": price_drop_percent,
            "volume_factor": volume_factor,
            "rsi": rsi
        }
def calculate_atr(data, period=14):
    """
    Calculate the Average True Range (ATR) for the given data.
    
    Parameters:
    - data: pandas DataFrame with 'High', 'Low', 'Close' columns
    - period: Number of periods for the moving average (default: 14)
    
    Returns:
    - float: Latest ATR value rounded to 2 decimal places
    """
    # Calculate True Range (TR)
    high_low = data['High'] - data['Low']
    high_close = abs(data['High'] - data['Close'].shift())
    low_close = abs(data['Low'] - data['Close'].shift())
    
    # True Range is the maximum of the three
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    
    # Calculate ATR as the moving average of TR
    atr = tr.rolling(window=period).mean()
    
    # Return the latest ATR value, rounded to 2 decimal places
    return round(atr.iloc[-1], 2) if not atr.empty else None
def calculate_eps(financial_data):
    """
    Calculate Basic and Diluted EPS for each quarter in the provided financial data.
    
    Args:
        financial_data (dict): Dictionary with timestamps as keys and financial metrics as values.
    
    Returns:
        dict: Dictionary with timestamps as keys and calculated EPS (Basic and Diluted) as values.
    """
    eps_results = {}
    
    for timestamp, data in financial_data.items():
        try:
            # Extract required fields
            net_income_common = data.get('NetIncomeCommonStockholders', None)
            basic_shares = data.get('BasicAverageShares', None)
            diluted_shares = data.get('DilutedAverageShares', None)
            
            # Initialize result for this quarter
            quarter_result = {
                'BasicEPS': None,
                'DilutedEPS': None
            }
            
            # Calculate Basic EPS: Net Income / Basic Average Shares
            if net_income_common is not None and basic_shares is not None and basic_shares > 0:
                quarter_result['BasicEPS'] = round(net_income_common / basic_shares, 2)


                #Diluted EPS (Earnings Per Share) is a financial metric that measures a company's net income available to common shareholders, 
                # divided by the total number of shares that would be outstanding if all possible dilutive securities 
                # (like stock options, convertible bonds, or warrants) were exercised or converted into common stock. 
                # It provides a "worst-case" scenario for earnings per share, assuming maximum dilution, 
                # and is often used by investors to assess a company's profitability on a per-share basis under these conditions.
                #Why It Matters:
                #Investors use Diluted EPS to evaluate a company’s earnings potential under full dilution, which is especially important for companies with significant stock-based compensation or convertible securities.

                #A large gap between Basic EPS and Diluted EPS indicates a higher potential dilution risk, which could affect shareholder value.
                #Difference from Basic EPS:
                #Basic EPS uses only the current number of shares outstanding (BasicAverageShares), ignoring potential dilution.
                #Diluted EPS assumes all dilutive securities are exercised, increasing the denominator (shares) and typically lowering the EPS value unless the company has no dilutive securities.
# For the quarter ending December 31, 2024:
# NetIncomeCommonStockholders = $79,009,000

# BasicAverageShares = 2,304,883,000

# DilutedAverageShares = 2,528,279,000

# Basic EPS = $79,009,000 / 2,304,883,000 ≈ $0.03

# Diluted EPS = $79,009,000 / 2,528,279,000 ≈ $0.03

# In this case, the Basic and Diluted EPS are the same ($0.03), suggesting minimal or no significant dilutive impact from additional securities.


            # Calculate Diluted EPS: Net Income / Diluted Average Shares
            if net_income_common is not None and diluted_shares is not None and diluted_shares > 0:
                quarter_result['DilutedEPS'] = round(net_income_common / diluted_shares, 2)
            
            # Store result with timestamp as key
            eps_results[timestamp] = quarter_result
            
        except Exception as e:
            eps_results[timestamp] = {
                'BasicEPS': None,
                'DilutedEPS': None,
                'Error': str(e)
            }
    
    return eps_results

def plot_eps(eps_results):
    # Extract timestamps and EPS values from the dictionary
    timestamps = list(eps_results.keys())
    eps_values = [result['BasicEPS'] for result in eps_results.values()]
    DilutedEPS = [result['DilutedEPS'] for result in eps_results.values()]

    print(timestamps)
    print(eps_values)

    # Check if data is valid
    if not timestamps or not eps_values:
        print("Error: No valid EPS data to plot")
        return

    # Create the figure and axis
    fig = plt.Figure(figsize=(6, 4), dpi=100)
    ax = fig.add_subplot(111)

    # Plot the data as a single line
    ax.plot(timestamps, eps_values, label="BasicEPS", color="blue")
    ax.plot(timestamps, DilutedEPS, label="DilutedEPS", color="red")

    # Customize the plot
    ax.set_title(f"EPS details {ticker}")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("EPS")
    ax.legend()
    ax.grid()
    return fig

    # Display the plot
    #plt.show()  # Use plt.show() instead of ax.show()

    # for timestamp, result in eps_results.items():
    #     print(f"Quarter: {timestamp.strftime('%Y-%m-%d')}")
    #     print(f"  Basic EPS: {result['BasicEPS']}")
    #     print(f"  Diluted EPS: {result['DilutedEPS']}")
    #         print(f"  Error: {result['Error']}")
    #     print()

# Example usage
ticker = 'ANET'
c_mounts = 18
analysis_df, support_fig, forecast_fig, cup_handle_result, eps_result = analyze_stock(ticker, c_mounts)
print(analysis_df)
create_ui_table(analysis_df, support_fig, forecast_fig, cup_handle_result, eps_result, ticker)