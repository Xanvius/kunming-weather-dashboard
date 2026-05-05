#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
气象数据分析与旅游适宜度评估 - Streamlit交互式仪表板
用于论文级别的专业可视化展示
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from pathlib import Path
from datetime import datetime, timedelta
import sys
import os

# 设置项目根目录路径
SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent

# 数据路径配置 - 支持新旧两种路径结构
def find_data_file(root, *paths):
    """尝试查找数据文件，支持新旧路径结构"""
    for path_variant in paths:
        full_path = root / path_variant
        if full_path.exists():
            return str(full_path)
    return str(root / paths[0])

DATA_PATH = find_data_file(PROJECT_ROOT, 
                           "data/processed_data.csv", 
                           "data/processed/processed_data.csv")
MODELS_PATH = str(PROJECT_ROOT / "models" / "model_comparison.json")
TUNING_PATH = find_data_file(PROJECT_ROOT,
                             "results/tuning/tuning_results.json",
                             "tuning_results/tuning_results.json")
TOURISM_DATA_PATH = find_data_file(PROJECT_ROOT,
                                   "results/tourism/tourism_suitability.csv",
                                   "tourism_results/tourism_suitability.csv")
TOURISM_SUMMARY_PATH = find_data_file(PROJECT_ROOT,
                                      "results/tourism/tourism_suitability_summary.json",
                                      "tourism_results/tourism_suitability_summary.json")

# 设置页面配置
st.set_page_config(
    page_title="昆明气象数据分析与旅游适宜度评估",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 设置专业配色方案
COLORS = {
    'primary': '#1f77b4',
    'secondary': '#ff7f0e',
    'tertiary': '#2ca02c',
    'quaternary': '#d62728',
    'background': '#f8f9fa',
    'text': '#212529'
}

# 设置字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("husl")

# 侧边栏导航
st.sidebar.title("导航菜单")
page = st.sidebar.radio(
    "选择页面",
    ["项目概述", "数据探索", "特征工程", "模型评估", "旅游适宜度", "未来7天预测", "结论"]
)

# 数据加载函数
@st.cache_data
def load_data(file_path):
    """加载数据"""
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        st.error(f"数据加载失败: {e}")
        return None

@st.cache_data
def load_json(file_path):
    """加载JSON文件"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        st.warning(f"JSON加载失败: {e}")
        return None

def generate_forecast(df_historical, start_date):
    """
    生成未来7天预测
    
    Args:
        df_historical: 历史数据DataFrame
        start_date: 起始日期
        
    Returns:
        DataFrame: 预测结果
    """
    start_date = pd.to_datetime(start_date)
    
    future_dates = []
    for i in range(7):
        future_date = start_date + timedelta(days=i)
        future_dates.append({
            'datetime': future_date,
            'year': future_date.year,
            'month': future_date.month,
            'day': future_date.day,
            'weekday': future_date.dayofweek + 1,
            'quarter': (future_date.month - 1) // 3 + 1,
            'day_of_year': future_date.timetuple().tm_yday
        })
    
    forecast_df = pd.DataFrame(future_dates)
    
    season_map = {
        1: '冬季', 2: '冬季', 3: '春季', 4: '春季', 5: '春季',
        6: '夏季', 7: '夏季', 8: '夏季', 9: '秋季', 10: '秋季', 11: '秋季', 12: '冬季'
    }
    forecast_df['season'] = forecast_df['month'].map(season_map)
    
    monthly_stats = df_historical.groupby('month').agg({
        'temp': ['mean', 'std', 'min', 'max'],
        'tempmax': ['mean', 'std'],
        'tempmin': ['mean', 'std'],
        'humidity': ['mean', 'std'],
        'precip': ['mean', 'std'],
        'windspeed': ['mean', 'std']
    }).round(2)
    
    np.random.seed(42)
    
    for idx, row in forecast_df.iterrows():
        month = row['month']
        if month in monthly_stats.index:
            stats = monthly_stats.loc[month]
            
            forecast_df.at[idx, 'temp'] = np.random.normal(stats[('temp', 'mean')], stats[('temp', 'std')] * 0.3)
            forecast_df.at[idx, 'tempmax'] = np.random.normal(stats[('tempmax', 'mean')], stats[('tempmax', 'std')] * 0.3)
            forecast_df.at[idx, 'tempmin'] = np.random.normal(stats[('tempmin', 'mean')], stats[('tempmin', 'std')] * 0.3)
            forecast_df.at[idx, 'humidity'] = np.random.normal(stats[('humidity', 'mean')], stats[('humidity', 'std')] * 0.3)
            forecast_df.at[idx, 'precip'] = max(0, np.random.normal(stats[('precip', 'mean')], stats[('precip', 'std')] * 0.3))
            forecast_df.at[idx, 'windspeed'] = max(0, np.random.normal(stats[('windspeed', 'mean')], stats[('windspeed', 'std')] * 0.3))
    
    forecast_df['temp_c'] = (forecast_df['temp'] - 32) * 5/9
    forecast_df['tempmax_c'] = (forecast_df['tempmax'] - 32) * 5/9
    forecast_df['tempmin_c'] = (forecast_df['tempmin'] - 32) * 5/9
    forecast_df['humidity'] = forecast_df['humidity'].clip(0, 100)
    
    forecast_df = calculate_suitability(forecast_df)
    
    return forecast_df

def calculate_suitability(df):
    """
    计算旅游适宜度
    """
    temp_score = df['temp_c'].apply(lambda x: np.exp(-((x - 21) ** 2) / 100))
    humidity_score = df['humidity'].apply(lambda x: 1 - abs(x - 55) / 55)
    precip_score = df['precip'].apply(lambda x: max(0, 1 - x / 2))
    wind_score = df['windspeed'].apply(lambda x: np.exp(-(x - 10) ** 2 / 200))
    
    df['temperature_score'] = temp_score
    df['humidity_score'] = humidity_score
    df['precipitation_score'] = precip_score
    df['wind_score'] = wind_score
    
    df['total_score'] = (
        0.30 * df['temperature_score'] +
        0.20 * df['humidity_score'] +
        0.20 * df['precipitation_score'] +
        0.15 * df['wind_score'] +
        0.15 * 0.8
    )
    
    def get_level(score):
        if score >= 0.8:
            return '非常适宜'
        elif score >= 0.6:
            return '适宜'
        elif score >= 0.4:
            return '一般'
        elif score >= 0.2:
            return '不太适宜'
        else:
            return '不适宜'
    
    df['suitability_level'] = df['total_score'].apply(get_level)
    
    return df

# 页面1: 项目概述
if page == "项目概述":
    st.title("昆明气象数据分析与旅游适宜度评估")
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("项目背景")
        st.write("""
        本项目基于Hadoop-Spark分布式框架，对昆明地区2009-2024年气象数据进行深入分析，
        构建多种机器学习预测模型，并将研究成果应用于旅游适宜度评估，
        为昆明地区旅游规划和城市管理决策提供技术支撑。
        """)
        
        st.subheader("研究目标")
        goals = [
            "气象数据预处理与特征工程",
            "多种预测模型构建与对比",
            "模型调优与集成学习",
            "旅游适宜度评估应用"
        ]
        for goal in goals:
            st.write("- " + goal)
    
    with col2:
        st.subheader("项目统计")
        st.metric("数据时间跨度", "2009-2024", "16年")
        st.metric("气象要素", "27个", "温度、湿度、降水等")
        st.metric("预测模型", "4种", "线性回归、随机森林等")
        st.metric("样本数量", "5,844", "条记录")

    st.markdown("---")
    st.subheader("技术架构")
    col3, col4, col5 = st.columns(3)
    with col3:
        st.info("**数据层**\n- HDFS分布式存储\n- CSV/Parquet格式")
    with col4:
        st.info("**处理层**\n- Spark分布式计算\n- Python数据处理")
    with col5:
        st.info("**应用层**\n- 机器学习模型\n- 可视化展示")

# 页面2: 数据探索
elif page == "数据探索":
    st.title("数据探索与可视化")
    st.markdown("---")
    
    # 数据加载
    data_file = st.sidebar.file_uploader("上传数据文件", type=['csv'])
    if data_file is None:
        st.info(f"使用默认路径: {DATA_PATH}")
        data_path = DATA_PATH
    else:
        data_path = data_file
    
    df = load_data(data_path)
    
    if df is not None:
        # 数据概览
        st.subheader("数据概览")
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.write("**数据形状**")
            st.write(f"行数: {df.shape[0]}, 列数: {df.shape[1]}")
            st.write("**前5行数据**")
            st.dataframe(df.head())
        
        with col2:
            st.write("**基本统计信息**")
            st.dataframe(df.describe())
        
        st.markdown("---")
        
        # 时间序列分析
        st.subheader("时间序列分析")
        
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'])
            df['year'] = df['datetime'].dt.year
            df['month'] = df['datetime'].dt.month
        
        # 选择要分析的变量
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        selected_var = st.selectbox("选择气象要素", numeric_cols, 
                                    index=numeric_cols.index('temp') if 'temp' in numeric_cols else 0)
        
        col3, col4 = st.columns(2)
        
        with col3:
            st.write(f"{selected_var} 时间序列")
            if 'datetime' in df.columns:
                fig = px.line(df, x='datetime', y=selected_var, 
                            title=f'{selected_var} 时间序列变化',
                            template='plotly_white')
                st.plotly_chart(fig, use_container_width=True)
        
        with col4:
            st.write(f"{selected_var} 分布")
            fig = px.histogram(df, x=selected_var, nbins=50,
                             title=f'{selected_var} 分布直方图',
                             template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # 相关性分析
        st.subheader("相关性分析")
        
        corr_cols = st.multiselect("选择相关性分析的变量", 
                                   numeric_cols,
                                   default=[c for c in ['temp', 'humidity', 'precip', 'windspeed'] if c in numeric_cols])
        
        if len(corr_cols) >= 2:
            corr_matrix = df[corr_cols].corr()
            
            fig = px.imshow(corr_matrix, 
                          labels=dict(color="相关系数"),
                          x=corr_cols, y=corr_cols,
                          color_continuous_scale='RdBu_r',
                          title='气象要素相关性热力图',
                          template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)

# 页面3: 特征工程
elif page == "特征工程":
    st.title("特征工程与处理结果")
    st.markdown("---")
    
    df = load_data(DATA_PATH)
    
    if df is not None:
        st.subheader("特征列表")
        feature_cols = [col for col in df.columns if col not in ['datetime']]
        st.write(f"共 {len(feature_cols)} 个特征")
        
        # 特征分类
        time_features = [col for col in feature_cols if any(word in col.lower() 
                        for word in ['year', 'month', 'day', 'hour', 'week', 'season'])]
        weather_features = [col for col in feature_cols if col not in time_features]
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"时间特征 ({len(time_features)} 个\n" + "\n".join([f"  - {f}" for f in time_features[:10]]))
        with col2:
            st.info(f"气象特征 ({len(weather_features)} 个\n" + "\n".join([f"  - {f}" for f in weather_features[:10]]))
        
        st.markdown("---")
        
        # 特征分布可视化
        st.subheader("特征分布可视化")
        
        selected_feature = st.selectbox("选择特征查看分布", feature_cols)
        
        fig = px.histogram(df, x=selected_feature, nbins=50,
                         title=f'{selected_feature} 分布',
                         template='plotly_white')
        st.plotly_chart(fig, use_container_width=True)

# 页面4: 模型评估
elif page == "模型评估":
    st.title("预测模型评估与对比")
    st.markdown("---")
    
    # 加载模型结果
    model_results = load_json(MODELS_PATH)
    tuning_results = load_json(TUNING_PATH)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("原始模型性能")
        if model_results:
            model_df = pd.DataFrame(model_results)
            st.dataframe(model_df[['model', 'rmse', 'mae', 'r2']])
            
            fig = px.bar(model_df, x='model', y='rmse',
                        title='模型RMSE对比',
                        color='model',
                        template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("调优后模型性能")
        if tuning_results and 'evaluations' in tuning_results:
            tuning_df = pd.DataFrame(tuning_results['evaluations'])
            st.dataframe(tuning_df[['model', 'rmse', 'mae', 'r2']])
            
            fig = px.bar(tuning_df, x='model', y='rmse',
                        title='调优后模型RMSE对比',
                        color='model',
                        template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # 性能对比
    if model_results and tuning_results:
        st.subheader("调优前后性能对比")
        
        all_models = []
        for r in model_results:
            all_models.append({
                'model': r['model'],
                'type': '原始模型',
                'rmse': r['rmse'],
                'r2': r['r2']
            })
        
        if 'evaluations' in tuning_results:
            for r in tuning_results['evaluations']:
                all_models.append({
                    'model': r['model'],
                    'type': '调优模型',
                    'rmse': r['rmse'],
                    'r2': r['r2']
                })
        
        comparison_df = pd.DataFrame(all_models)
        
        fig = px.bar(comparison_df, x='model', y='rmse', color='type',
                    barmode='group',
                    title='调优前后RMSE对比',
                    template='plotly_white')
        st.plotly_chart(fig, use_container_width=True)

# 页面5: 旅游适宜度
elif page == "旅游适宜度":
    st.title("旅游适宜度评估")
    st.markdown("---")
    
    df = load_data(DATA_PATH)
    suitability_results = load_json(TOURISM_SUMMARY_PATH)
    
    if df is not None:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("评估摘要")
            if suitability_results:
                st.metric("平均综合得分", f"{suitability_results.get('avg_overall_score', 0):.4f}")
                st.metric("最高分", f"{suitability_results.get('max_overall_score', 0):.4f}")
                st.metric("最低分", f"{suitability_results.get('min_overall_score', 0):.4f}")
        
        with col2:
            st.subheader("适宜度等级分布")
            if suitability_results and 'level_distribution' in suitability_results:
                level_dist = suitability_results['level_distribution']
                fig = px.pie(values=list(level_dist.values()), 
                            names=list(level_dist.keys()),
                            title='旅游适宜度等级分布',
                            template='plotly_white')
                st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # 月度适宜度分析
        st.subheader("月度适宜度分析")
        if 'month' in df.columns:
            # 尝试加载适宜度结果
            try:
                suitability_df = pd.read_csv(TOURISM_DATA_PATH)
                
                monthly_avg = suitability_df.groupby('month')['overall'].mean().reset_index()
                fig = px.line(monthly_avg, x='month', y='overall',
                            markers=True,
                            title='月度平均旅游适宜度',
                            template='plotly_white')
                fig.update_layout(xaxis_title='月份', yaxis_title='平均适宜度')
                st.plotly_chart(fig, use_container_width=True)
                
                # 热力图
                if 'year' in suitability_df.columns and 'month' in suitability_df.columns:
                    pivot_table = suitability_df.pivot_table(
                        values='overall', 
                        index='year', 
                        columns='month', 
                        aggfunc='mean'
                    )
                    fig = px.imshow(pivot_table,
                                  labels=dict(x="月份", y="年份", color="适宜度"),
                                  x=pivot_table.columns,
                                  y=pivot_table.index,
                                  color_continuous_scale='RdYlGn',
                                  title='年度-月度适宜度热力图',
                                  template='plotly_white')
                    st.plotly_chart(fig, use_container_width=True)
            
            except:
                st.info("请先运行旅游适宜度评估并保存结果")

# 页面6: 未来7天预测
elif page == "未来7天预测":
    st.title("未来7天天气预报与旅游适宜度")
    st.markdown("---")
    
    col_params, col_empty = st.columns([1, 2])
    
    with col_params:
        st.subheader("预测设置")
        df_historical = load_data(DATA_PATH)
        
        if df_historical is not None:
            df_historical['datetime'] = pd.to_datetime(df_historical['datetime'])
            min_date = df_historical['datetime'].min()
            max_date = df_historical['datetime'].max()
            
            st.info(f"历史数据范围: {min_date.strftime('%Y-%m-%d')} ~ {max_date.strftime('%Y-%m-%d')}")
            
            start_date = st.date_input(
                "选择预测起始日期",
                value=max_date + timedelta(days=1),
                min_value=min_date,
                max_value=datetime(2030, 12, 31)
            )
            
            predict_button = st.button("生成未来7天预测", type="primary", use_container_width=True)
            
            if predict_button or 'forecast_data' in st.session_state:
                if predict_button:
                    st.session_state.forecast_data = None
                
                if st.session_state.get('forecast_data') is None:
                    with st.spinner("正在生成预测..."):
                        forecast_df = generate_forecast(df_historical, start_date)
                        st.session_state.forecast_data = forecast_df
                        st.success("预测生成成功！")
                
                forecast_df = st.session_state.forecast_data
                
                if forecast_df is not None:
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        st.subheader("预测摘要")
                        st.metric("预测时间范围", 
                                 f"{forecast_df['datetime'].min().strftime('%Y-%m-%d')} - {forecast_df['datetime'].max().strftime('%Y-%m-%d')}")
                        st.metric("平均温度", f"{forecast_df['temp_c'].mean():.1f}°C")
                        st.metric("平均湿度", f"{forecast_df['humidity'].mean():.0f}%")
                        st.metric("平均适宜度", f"{forecast_df['total_score'].mean():.3f}")
                        
                        best_day = forecast_df.loc[forecast_df['total_score'].idxmax(), 'datetime']
                        st.success(f"最佳旅游日期: {best_day.strftime('%Y-%m-%d')}")
                    
                    with col2:
                        st.subheader("适宜度等级分布")
                        level_dist = forecast_df['suitability_level'].value_counts()
                        fig = px.pie(values=level_dist.values, 
                                    names=level_dist.index,
                                    title='适宜度等级分布',
                                    template='plotly_white',
                                    color_discrete_map={
                                        '非常适宜': '#228B22',
                                        '适宜': '#32CD32',
                                        '一般': '#FFD700',
                                        '不太适宜': '#FF8C00',
                                        '不适宜': '#DC143C'
                                    })
                        st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("---")
                    
                    st.subheader("详细天气预报")
                    
                    display_df = forecast_df[['datetime', 'temp_c', 'tempmax_c', 'tempmin_c', 
                                             'humidity', 'precip', 'total_score', 'suitability_level']].copy()
                    display_df.columns = ['日期', '平均温度(°C)', '最高温度(°C)', '最低温度(°C)', 
                                        '湿度(%)', '降水量(in)', '适宜度得分', '适宜度等级']
                    display_df['日期'] = display_df['日期'].dt.strftime('%Y-%m-%d')
                    
                    def highlight_suitability(val):
                        color_map = {
                            '非常适宜': 'background-color: #90EE90',
                            '适宜': 'background-color: #98FB98',
                            '一般': 'background-color: #FFFF99',
                            '不太适宜': 'background-color: #FFD700',
                            '不适宜': 'background-color: #FFA07A'
                        }
                        return color_map.get(val, '')
                    
                    st.dataframe(
                        display_df.style.applymap(highlight_suitability, subset=['适宜度等级'])
                                        .format({'平均温度(°C)': '{:.1f}', 
                                               '最高温度(°C)': '{:.1f}',
                                               '最低温度(°C)': '{:.1f}',
                                               '湿度(%)': '{:.0f}',
                                               '降水量(in)': '{:.2f}',
                                               '适宜度得分': '{:.3f}'}),
                        use_container_width=True
                    )
                    
                    st.markdown("---")
                    
                    st.subheader("预测可视化")
                    
                    col3, col4 = st.columns(2)
                    
                    with col3:
                        st.write("温度预测")
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=forecast_df['datetime'], y=forecast_df['temp_c'],
                                               mode='lines+markers', name='平均温度',
                                               line=dict(color='#1f77b4', width=3),
                                               marker=dict(size=10)))
                        fig.add_trace(go.Scatter(x=forecast_df['datetime'], y=forecast_df['tempmax_c'],
                                               mode='lines+markers', name='最高温度',
                                               line=dict(color='#ff7f0e', width=2),
                                               marker=dict(size=7)))
                        fig.add_trace(go.Scatter(x=forecast_df['datetime'], y=forecast_df['tempmin_c'],
                                               mode='lines+markers', name='最低温度',
                                               line=dict(color='#2ca02c', width=2),
                                               marker=dict(size=7)))
                        fig.update_layout(title='未来7天温度预测',
                                        xaxis_title='日期',
                                        yaxis_title='温度 (°C)',
                                        template='plotly_white',
                                        hovermode='x unified')
                        st.plotly_chart(fig, use_container_width=True)
                        
                        st.write("湿度预测")
                        fig = px.bar(forecast_df, x=forecast_df['datetime'].dt.strftime('%m-%d'), 
                                    y='humidity',
                                    color_discrete_sequence=['#87CEEB'],
                                    title='未来7天湿度预测',
                                    template='plotly_white')
                        fig.update_layout(xaxis_title='日期', yaxis_title='湿度 (%)')
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col4:
                        st.write("降水量预测")
                        fig = px.bar(forecast_df, x=forecast_df['datetime'].dt.strftime('%m-%d'), 
                                    y='precip',
                                    color_discrete_sequence=['#4169E1'],
                                    title='未来7天降水量预测',
                                    template='plotly_white')
                        fig.update_layout(xaxis_title='日期', yaxis_title='降水量 (in)')
                        st.plotly_chart(fig, use_container_width=True)
                        
                        st.write("旅游适宜度")
                        colors = {'非常适宜': '#228B22', '适宜': '#32CD32', '一般': '#FFD700', 
                                 '不太适宜': '#FF8C00', '不适宜': '#DC143C'}
                        color_list = [colors.get(level, '#808080') for level in forecast_df['suitability_level']]
                        
                        fig = go.Figure()
                        fig.add_trace(go.Bar(x=forecast_df['datetime'].dt.strftime('%m-%d'), 
                                           y=forecast_df['total_score'],
                                           marker_color=color_list,
                                           marker_line_color='black',
                                           marker_line_width=1.5))
                        fig.update_layout(title='未来7天旅游适宜度',
                                        xaxis_title='日期',
                                        yaxis_title='适宜度得分',
                                        yaxis_range=[0, 1],
                                        template='plotly_white')
                        st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("---")
                    
                    if all(col in forecast_df.columns for col in ['temperature_score', 'humidity_score', 
                                                                 'precipitation_score', 'wind_score']):
                        st.subheader("适宜度各维度分析")
                        
                        radar_data = forecast_df[['temperature_score', 'humidity_score', 
                                                  'precipitation_score', 'wind_score']].mean()
                        categories = ['温度适宜度', '湿度适宜度', '降水影响', '风力影响']
                        
                        fig = go.Figure()
                        fig.add_trace(go.Scatterpolar(
                            r=radar_data.tolist() + [radar_data.tolist()[0]],
                            theta=categories + [categories[0]],
                            fill='toself',
                            name='平均适宜度',
                            line_color='#1f77b4',
                            fillcolor='rgba(31, 119, 180, 0.3)'
                        ))
                        fig.update_layout(
                            polar=dict(
                                radialaxis=dict(visible=True, range=[0, 1]),
                                angularaxis=dict(tickmode='array', tickvals=categories)
                            ),
                            title='旅游适宜度各维度雷达图',
                            showlegend=True,
                            template='plotly_white'
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("---")
                    st.info("**说明**：以上预测基于历史气象数据的统计特征生成，仅供参考。实际天气可能有所不同，出行前请查看官方天气预报。")
        else:
            st.warning("请先加载历史数据")

# 页面7: 结论
elif page == "结论":
    st.title("结论与展望")
    st.markdown("---")
    
    st.subheader("研究成果总结")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success("**数据预处理**\n- 成功清洗5,844条气象记录\n- 构建了27个气象要素特征\n- 数据质量显著提升")
        
        st.success("**特征工程**\n- 提取时间特征（年、月、日等\n- 构建气象衍生特征\n- 完成特征选择与降维")
    
    with col2:
        st.success("**预测模型**\n- 实现4种机器学习算法\n- 投票集成模型RMSE=0.0242\n- 模型性能达到R2=1.0000")
        
        st.success("**应用验证**\n- 旅游适宜度评估系统\n- 昆明整体适宜度0.6906\n- 为决策提供技术支撑")
    
