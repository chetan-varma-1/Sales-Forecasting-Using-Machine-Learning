import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import gradio as gr

# Core Forecasting Function
def forecast_sales(data_file, future_months):
    # Load dataset from uploaded file
    df = pd.read_csv(data_file.name)
    
    if "Month" not in df.columns or "Sales" not in df.columns:
        return "CSV must contain 'Month' and 'Sales' columns", None
    
    df['Month'] = pd.to_datetime(df['Month'])
    df['Month_Num'] = np.arange(len(df))
    
    X = df[['Month_Num']]
    y = df['Sales']
    
    model = LinearRegression()
    model.fit(X, y)
    
    future_nums = np.arange(len(df), len(df) + int(future_months)).reshape(-1, 1)
    future_preds = model.predict(future_nums)
    
    future_dates = pd.date_range(
        df['Month'].iloc[-1] + pd.offsets.MonthBegin(1),
        periods=int(future_months),
        freq='MS'
    )
    
    plt.figure(figsize=(10,5))
    plt.plot(df['Month'], y, label="Actual Sales", marker='o')
    plt.plot(future_dates, future_preds, label="Forecasted Sales", marker='x')
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.title(" Sales Forecasting")
    plt.legend()
    plt.grid(True)
    
    plt.savefig("forecast.png")
    plt.close()
    
    forecast_df = pd.DataFrame({
        "Month": future_dates,
        "Forecasted_Sales": future_preds.round(2)
    })
    
    return forecast_df, "forecast.png"

# Gradio Interface
iface = gr.Interface(
    fn=forecast_sales,
    inputs=[
        gr.File(label="Upload Sales CSV (Month, Sales)"),
        gr.Number(label="Months to Forecast", value=6)
    ],
    outputs=[
        gr.Dataframe(label="Forecasted Sales"),
        gr.Image(label="Forecast Plot")
    ],
    title="📊 Sales Forecasting with Machine Learning",
    description="Upload your sales CSV and forecast future sales."
)

# Launch the app
iface.launch()
