import plotly.graph_objects as go
import pandas as pd


def candlestick(df: pd.DataFrame, symbol: str):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df['time'], open=df['open'], high=df['high'], low=df['low'], close=df['close'], name='Giá'))
    for ma in ['ma20','ma50','ma200']:
        if ma in df.columns: fig.add_trace(go.Scatter(x=df['time'], y=df[ma], name=ma.upper()))
    fig.update_layout(title=f'Biểu đồ kỹ thuật {symbol}', height=620, xaxis_rangeslider_visible=False, template='plotly_white')
    return fig

def score_bar(row: dict):
    labels = ['Technical','Smart Money','Wyckoff','Fundamental','Minervini','CANSLIM']
    vals = [row.get(x,0) for x in labels]
    fig = go.Figure(go.Bar(x=labels, y=vals, text=vals, textposition='auto'))
    fig.update_layout(height=360, yaxis_range=[0,100], title='Bản đồ điểm 5 trụ cột', template='plotly_white')
    return fig

def heatmap(df):
    cols = ['Technical','Smart Money','Wyckoff','Fundamental','Minervini','CANSLIM','Composite']
    z = df[cols].head(20).values
    fig = go.Figure(data=go.Heatmap(z=z, x=cols, y=df['Mã'].head(20), colorscale='RdYlGn'))
    fig.update_layout(height=620, title='Heatmap điểm AI Top 20')
    return fig
