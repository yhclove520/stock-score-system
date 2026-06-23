import streamlit as st
import pandas as pd
import numpy as np
import akshare as ak
import ta
import time
import plotly.express as px
import plotly.graph_objects as go

# ===================== 双数据源获取（静默重试，内部不弹窗报错） =====================
def get_stock_data(stock_code, start_date, end_date, retry_times=2):
    source_list = [
        {
            "name": "eastmoney",
            "func": lambda: ak.stock_zh_a_hist(
                symbol=stock_code,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="hfq"
            ),
            "rename_map": {
                "日期":"trade_date",
                "开盘":"Open",
                "最高":"High",
                "最低":"Low",
                "收盘":"Close",
                "成交量":"Volume"
            }
        },
        {
            "name": "sina",
            "func": lambda: ak.stock_zh_a_daily(
                symbol=stock_code,
                start_date=start_date,
                end_date=end_date
            ),
            "rename_map": {
                "date":"trade_date",
                "open":"Open",
                "high":"High",
                "low":"Low",
                "close":"Close",
                "volume":"Volume"
            }
        }
    ]

    for source in source_list:
        for r in range(retry_times):
            try:
                df_raw = source["func"]()
                if df_raw is not None and not df_raw.empty:
                    df = df_raw.rename(columns=source["rename_map"])
                    df["trade_date"] = pd.to_datetime(df["trade_date"])
                    df = df.sort_values("trade_date").reset_index(drop=True)
                    return df
            except Exception:
                time.sleep(0.8)
        time.sleep(1)
    # 全部数据源失败仅返回None，无任何弹窗输出
    return None

def get_stock_name(code):
    try:
        df = ak.stock_individual_info_em(symbol=code)
        return df[df["item"] == "股票简称"]["value"].values[0]
    except:
        return "未知名称"

def get_board_stocks(board_name):
    try:
        df = ak.stock_board_industry_cons_em(symbol=board_name)
        return df["代码"].tolist()
    except Exception:
        return []

# ===================== 指标计算 =====================
def compute_all_indicators(df):
    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA60"] = df["Close"].rolling(60).mean()

    macd = ta.trend.MACD(close=df["Close"])
    df["DIF"] = macd.macd()
    df["DEA"] = macd.macd_signal()
    df["MACD_BAR"] = macd.macd_diff()

    kdj = ta.momentum.StochasticOscillator(high=df["High"],low=df["Low"],close=df["Close"])
    df["K"] = kdj.stoch()
    df["D"] = kdj.stoch_signal()
    df["J"] = 3*df["K"] - 2*df["D"]

    boll = ta.volatility.BollingerBands(close=df["Close"], window=20)
    df["BOLL_MID"] = boll.bollinger_mavg()
    df["BOLL_UP"] = boll.bollinger_hband()
    df["BOLL_DOWN"] = boll.bollinger_lband()

    df["MA_VOL5"] = df["Volume"].rolling(5).mean()
    df["VOL_RATIO"] = df["Volume"] / df["MA_VOL5"]
    return df

# ===================== 打分函数（固定6返回值，兼容雷达图，无解包报错） =====================
def calc_single_score(df):
    df = df.dropna()
    if len(df) < 60:
        return None, {}, f"K线数量不足", None, [], ([], [])
    data = df.iloc[-1]
    total = 0
    detail = {}
    signals = []

    # 均线得分
    ma_s = 0
    if data.Close > data.MA5:
        ma_s +=7
        signals.append("站上5日线")
    else:
        signals.append("跌破5日线")
    if data.Close > data.MA20:
        ma_s +=9
        signals.append("站上20日线")
    else:
        signals.append("跌破20日线")
    if data.Close > data.MA60:
        ma_s +=9
        signals.append("站上60日线")
    else:
        signals.append("跌破60日线")
    detail["均线趋势"] = ma_s
    total += ma_s

    # MACD得分
    macd_s = 0
    if data.DIF > data.DEA:
        macd_s +=13
        signals.append("MACD金叉")
    else:
        signals.append("MACD死叉")
    if data.MACD_BAR > 0:
        macd_s +=12
        signals.append("MACD红柱")
    else:
        signals.append("MACD绿柱")
    detail["MACD动能"] = macd_s
    total += macd_s

    # KDJ得分
    kdj_s = 0
    if data.K > data.D:
        kdj_s +=10
        signals.append("KDJ金叉")
    else:
        signals.append("KDJ死叉")
    if 20 < data.K < 80:
        kdj_s +=10
        signals.append("KDJ中性区间")
    elif data.K <=20:
        signals.append("KDJ超卖")
    else:
        signals.append("KDJ超买")
    detail["KDJ强弱"] = kdj_s
    total += kdj_s

    # 布林得分
    boll_s = 0
    if data.Close <= data.BOLL_DOWN*1.02:
        boll_s +=15
        signals.append("回踩布林下轨")
    elif data.Close < data.BOLL_MID:
        boll_s +=7
        signals.append("布林中轨下方")
    elif data.Close < data.BOLL_UP:
        boll_s +=7
        signals.append("布林中轨上方")
    else:
        signals.append("突破布林上轨")
    detail["布林位置"] = boll_s
    total += boll_s

    # 量能得分
    vol_s = 0
    if data.VOL_RATIO>1.2:
        vol_s +=15
        signals.append("放量异动")
    elif data.VOL_RATIO>0.8:
        vol_s +=8
        signals.append("量能平稳")
    else:
        signals.append("持续缩量")
    detail["成交量能"] = vol_s
    total += vol_s

    # 雷达图数据
    radar_cats = list(detail.keys())
    radar_vals = list(detail.values())
    return total, detail, "", data, signals, (radar_cats, radar_vals)

# 批量板块打分
def batch_score(stock_list, start_dt, end_dt):
    res_list = []
    for code in stock_list:
        time.sleep(0.8)
        df = get_stock_data(code, start_dt, end_dt)
        if df is None:
            continue
        df = compute_all_indicators(df)
        score, _, _, _, _, _ = calc_single_score(df)
        if score is None:
            continue
        name = get_stock_name(code)
        res_list.append({"代码":code,"名称":name,"综合评分":score})
    return pd.DataFrame(res_list).sort_values("综合评分",ascending=False).reset_index(drop=True)

# ===================== 页面主程序 =====================
def main():
    st.set_page_config(page_title="专业股票评分系统",layout="wide",page_icon="📈")
    st.markdown("""
    <style>
    .main-title{font-size:28px;font-weight:bold;color:#1f2937;text-align:center;margin-bottom:20px;}
    .box-card{padding:16px;border-radius:10px;background:#f7f8fa;margin:8px 0;}
    .signal-tag{display:inline-block;padding:4px 10px;margin:3px;border-radius:4px;color:#fff;font-size:13px;}
    .green{background:#22c55e;}
    .red{background:#ef4444;}
    .gray{background:#6b7280;}
    .blue{background:#3b82f6;}
    </style>
    """,unsafe_allow_html=True)

    st.markdown('<div class="main-title">📈 多维技术评分分析系统（含雷达图）</div>',unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["单股深度分析","板块批量选股"])

    # 单股页面：前置预校验，数据异常直接置灰按钮，杜绝红色报错弹窗
    with tab1:
        c1,c2,c3 = st.columns(3)
        with c1:
            code = st.text_input("股票纯数字代码","600036")
        with c2:
            sdt = st.date_input("起始日期",pd.to_datetime("2026-01-01"))
        with c3:
            edt = st.date_input("结束日期",pd.to_datetime("today"))
        s1 = sdt.strftime("%Y%m%d")
        e1 = edt.strftime("%Y%m%d")

        # 静默预检测行情可用性，无弹窗、无报错
        def check_data_valid():
            test_df = get_stock_data(code, s1, e1)
            if test_df is None:
                return False
            valid_rows = test_df.dropna()
            return len(valid_rows) >= 60

        data_available = check_data_valid()
        # 数据不可用时按钮置灰，用户无法点击触发报错逻辑
        run_btn = st.button("开始智能评测",use_container_width=True, disabled=not data_available)
        # 仅浅灰色小字提示，无刺眼红色报错框
        if not data_available:
            st.caption("当前所选区间行情数据暂不可用，请更换日期或稍后重试")

        if run_btn:
            with st.spinner("计算技术指标与评分报告..."):
                df_raw = get_stock_data(code,s1,e1)
                # 仅柔和浅蓝提示，彻底删除红色error弹窗
                if df_raw is None:
                    st.info("行情接口临时无法拉取数据，请稍后重试")
                    return
                df_ind = compute_all_indicators(df_raw)
                valid_data = df_ind.dropna()
                if len(valid_data) < 60:
                    st.info("当前区间有效K线不足60根，请将起始日期向前拉长")
                    return
                # 固定6变量接收返回值，无解包崩溃
                total_score,score_dict,err,today_data,sig_list,radar_data = calc_single_score(df_ind)
                if total_score is None:
                    st.info("指标数据缺失，无法生成完整评分报告")
                    return

            # 顶部总分信息栏
            st.divider()
            col1,col2,col3 = st.columns(3)
            col1.metric("最新收盘价",f"{today_data.Close:.2f}")
            col2.metric("综合总分",f"{total_score}/100")
            if total_score>=75:
                col3.success("强势多头 做多优选")
                tip = "多头趋势完整，持仓优先"
            elif total_score>=55:
                col3.info("震荡偏多 轻仓试多")
                tip = "趋势向好，等待突破确认"
            elif total_score>=35:
                col3.warning("弱势震荡 观望为主")
                tip = "方向不明，尽量少操作"
            else:
                col3.error("空头弱势 谨慎回避")
                tip = "下跌趋势，优先避险"

            # 核心指标：纵向分行展示，解决横向拥挤
            st.subheader("📊 实时核心指标")
            st.metric("均线系统", f"MA5:{today_data.MA5:.2f} | MA20:{today_data.MA20:.2f} | MA60:{today_data.MA60:.2f}")
            st.metric("MACD指标", f"DIF:{today_data.DIF:.2f} | DEA:{today_data.DEA:.2f} | MACD柱:{today_data.MACD_BAR:.2f}")
            st.metric("KDJ三线", f"K:{today_data.K:.1f} | D:{today_data.D:.1f} | J:{today_data.J:.1f}")
            st.metric("成交量能", f"量比:{today_data.VOL_RATIO:.2f}")

            # 左右分栏：分项得分 + 雷达图（保留绘图功能）
            left_col, right_col = st.columns([1.3, 1])
            with left_col:
                st.subheader("📋 分项得分明细")
                for name,sc in score_dict.items():
                    st.write(f"• {name}：**{sc} 分**")
            with right_col:
                st.subheader("🎯 五项维度评分雷达图")
                cats,vals = radar_data
                fig = go.Figure()
                fig.add_trace(go.Scatterpolar(
                    r=vals,
                    theta=cats,
                    fill='toself',
                    fillcolor='rgba(59,130,246,0.4)',
                    line_color='#3b82f6'
                ))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True,range=[0,35])),
                    showlegend=False,
                    height=350
                )
                st.plotly_chart(fig,use_container_width=True)

            # 多空信号彩色标签
            st.subheader("🔖 市场信号汇总")
            tag_html = ""
            for sig in sig_list:
                if "站上" in sig or "金叉" in sig or "红柱" in sig or "放量" in sig or "下轨" in sig:
                    tag_cls = "green"
                elif "跌破" in sig or "死叉" in sig or "绿柱" in sig or "缩量" in sig or "超买" in sig:
                    tag_cls = "red"
                else:
                    tag_cls = "gray"
                tag_html += f'<span class="signal-tag {tag_cls}">{sig}</span>'
            st.markdown(tag_html,unsafe_allow_html=True)

            # 实战操作建议
            st.subheader("💡 实战操作建议")
            if total_score>=75:
                st.success(f"【多头策略】{tip}，依托均线支撑持有，放量加仓。")
            elif total_score>=55:
                st.info(f"【偏多策略】{tip}，小仓位试仓，严格设置止损。")
            elif total_score>=35:
                st.warning(f"【中性策略】{tip}，多看少动，等待趋势明朗。")
            else:
                st.error(f"【空头策略】{tip}，不参与抄底，规避下跌风险。")

            # 完整K线数据表折叠面板
            with st.expander("查看完整K线指标数据表（近40根）"):
                st.dataframe(df_ind.tail(40),use_container_width=True)

    # 板块批量选股页面
    with tab2:
        bk_name = st.text_input("输入行业板块名称（东方财富标准名，例：半导体、券商）","半导体")
        bd1,bd2 = st.columns(2)
        b_start = bd1.date_input("批量起始日期",pd.to_datetime("2026-01-01"),key="bs_date")
        b_end = bd2.date_input("批量结束日期",pd.to_datetime("today"),key="be_date")
        b_s = b_start.strftime("%Y%m%d")
        b_e = b_end.strftime("%Y%m%d")
        batch_run = st.button("一键板块批量评分",type="primary",use_container_width=True)

        if batch_run:
            with st.spinner("抓取板块成分股批量计算，耗时较长请等待..."):
                stock_list = get_board_stocks(bk_name)
                if not stock_list:
                    st.info("未识别对应板块，请使用东方财富标准板块名称")
                    return
                st.info(f"共获取 {len(stock_list)} 只板块成分股")
                res_df = batch_score(stock_list,b_s,b_e)
                if res_df.empty:
                    st.info("无有效评分个股，建议缩短查询时间区间重试")
                    return
            st.dataframe(res_df,height=500,use_container_width=True)
            st.download_button("导出板块评分榜单CSV",res_df.to_csv(index=False,encoding="utf-8-sig"),file_name=f"{bk_name}_板块评分榜单.csv")

if __name__=="__main__":
    main()
