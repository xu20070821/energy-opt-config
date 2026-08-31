import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from dataclasses import replace
from model import build_energy_opt_model, EnergyOptConfig, save_result

st.set_page_config(page_title="储能日前优化调度", page_icon="⚡", layout="wide")

# ===== 地区数据加载 =====
REGION_FILES = {
    "辽宁": "liaoning.csv",
    "山西": "shanxi.csv",
    "内蒙": "neimenggu.csv",
}

def load_region_data(filepath):
    df_raw = pd.read_csv(filepath, encoding='gbk')
    df_data = pd.DataFrame()
    df_data["spot_price"] = pd.to_numeric(df_raw["price_value"], errors="coerce")
    df_data["pv"] = pd.to_numeric(df_raw["pv"], errors="coerce").fillna(0)
    df_data["load"] = pd.to_numeric(df_raw["load_value"], errors="coerce")
    return df_data

# ===== 地区选择页面 =====
if "region" not in st.session_state:
    st.session_state.region = None

if st.session_state.region is None:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<h1 style='text-align:center;'>储能日前优化调度系统</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:gray;'>请选择所在地区</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    cols = st.columns(3)
    region_colors = {"辽宁": "#2196F3", "山西": "#FF9800", "内蒙": "#4CAF50"}

    for i, (region, color) in enumerate(region_colors.items()):
        with cols[i]:
            if st.button(
                region,
                key=f"region_{region}",
                use_container_width=True,
                type="primary",
            ):
                st.session_state.region = region
                st.rerun()
    st.stop()

# ===== 数据生成 =====
@st.cache_data
def get_data():
    return pd.DataFrame({
        "load": [max(100, round(300 + 200*np.sin((i-8)/12*np.pi) + 150*np.sin((i-18)/12*np.pi), 0)) for i in range(24)],
        "pv": [max(0, round(300*np.sin((i-6)/12*np.pi), 0)) for i in range(24)],
        "spot_price": [0.85 if i in range(8,12) or i in range(18,22) else 0.35 if i in range(0,8) or i in range(22,24) else 0.55 for i in range(24)]
    })

region_file = REGION_FILES[st.session_state.region]
df_base = load_region_data(region_file)

# ===== 侧边栏（简约版） =====
with st.sidebar:
    st.title("控制面板")
    st.caption(f"当前地区: {st.session_state.region}")
    if st.button("切换地区", use_container_width=True):
        st.session_state.region = None
        for key in list(st.session_state.keys()):
            if key != "region":
                del st.session_state[key]
        st.rerun()
    
    # ===== 场景快速选择 =====
    st.markdown("### 快速场景")
    
    # 定义4个场景预设
    scene_presets = {
        "基准场景": {
            "desc": "无储能 · 无绿电 · 无光伏",
            "params": {
                "cap": 0, "lq": 900, "gr": 0.0, "pv_scale": 0.0, "price_scale": 1.0,
                "init_soc": 0.5, "soc_min": 0.2, "soc_max": 0.95
            },
            "color": "#808080"
        },
        "储能场景": {
            "desc": "有储能 · 无绿电",
            "params": {
                "cap": 200, "lq": 900, "gr": 0.0, "pv_scale": 1.0, "price_scale": 1.0,
                "init_soc": 0.5, "soc_min": 0.2, "soc_max": 0.95
            },
            "color": "#2196F3"
        },
        "绿电协同": {
            "desc": "储能 + 绿电交易 + 光伏",
            "params": {
                "cap": 200, "lq": 900, "gr": 0.35, "pv_scale": 1.0, "price_scale": 1.0,
                "init_soc": 0.5, "soc_min": 0.2, "soc_max": 0.95
            },
            "color": "#4CAF50"
        },
        "极端天气": {
            "desc": "储能 + 绿电 + 光伏衰减",
            "params": {
                "cap": 200, "lq": 900, "gr": 0.35, "pv_scale": 0.3, "price_scale": 1.5,
                "init_soc": 0.5, "soc_min": 0.2, "soc_max": 0.95
            },
            "color": "#FF5722"
        }
    }
    
    # 场景选择按钮（2行2列）
    selected_scene = None
    scene_cols = st.columns(2)
    
    for i, (name, scene) in enumerate(scene_presets.items()):
        col_idx = i % 2
        with scene_cols[col_idx]:
            if st.button(
                name,
                key=f"scene_{name}",
                use_container_width=True,
                help=scene['desc']
            ):
                selected_scene = name
                params = scene['params']
                # 清除该场景相关的控件状态，让滑块/输入框使用新的默认值
                for k in ["cap", "pv_scale", "price_scale", "lq", "gr",
                          "init_soc", "soc_min", "soc_max", "cp",
                          "ms", "max_buy", "max_green", "lp", "gp"]:
                    if k in st.session_state:
                        del st.session_state[k]
                st.session_state.scene_params = params
                st.session_state.selected_scene = name
                st.rerun()
    
    # 显示当前选中的场景
    if "selected_scene" in st.session_state and st.session_state.selected_scene:
        current_scene = st.session_state.selected_scene
        scene_info = scene_presets[current_scene]
        st.info(f"当前场景: {current_scene}\n\n{scene_info['desc']}")
    
    st.divider()
    
    # ===== 参数配置（折叠） =====
    # 获取场景参数
    if "scene_params" in st.session_state:
        scene_params = st.session_state.scene_params
    else:
        scene_params = {
            "cap": 200, "lq": 900, "gr": 0.35, 
            "pv_scale": 1.0, "price_scale": 1.0,
            "init_soc": 0.5, "soc_min": 0.2, "soc_max": 0.95
        }
    
    with st.expander("参数设置", expanded=False):
        # 储能参数
        st.markdown("**储能**")
        cap = st.slider("容量 kWh", 0, 10000, int(scene_params.get("cap", 200)), 500, key="cap")
        
        cp = st.slider("充/放功率 kW", 0, 2000, 1000, 100, key="cp")
        ms = st.slider("卖电功率 kW", 0, 2000, 1000, 100, key="ms")
        max_buy = st.slider("最大购电 kW", 0, 5000, 1500, 100, key="max_buy")
        max_green = st.slider("最大绿电 kW", 0, 2000, 500, 100, key="max_green")
        
        st.markdown("**SOC**")
        init_soc = st.slider("初始SOC", 0.0, 1.0, float(scene_params.get("init_soc", 0.5)), 0.05, key="init_soc")
        soc_min = st.slider("SOC下限", 0.0, 0.5, float(scene_params.get("soc_min", 0.2)), 0.05, key="soc_min")
        soc_max = st.slider("SOC上限", 0.5, 1.0, float(scene_params.get("soc_max", 0.95)), 0.05, key="soc_max")
        
        eta_ch = st.slider("充电效率", 0.8, 1.0, 0.9, 0.01, key="eta_ch")
        eta_dis = st.slider("放电效率", 0.8, 1.0, 0.9, 0.01, key="eta_dis")
        
        st.markdown("**中长期**")
        lq = st.number_input("签约量 kWh", 0, 10000, int(scene_params.get("lq", 2000)), 500, key="lq")
        
        lp = st.number_input("中长期电价", 0.0, 1.0, 0.32, 0.01, key="lp")
        gp = st.number_input("绿电合约价", 0.0, 1.0, 0.48, 0.01, key="gp")
        
        st.markdown("**绿电**")
        gr = st.slider("绿电消纳比例", 0.0, 1.0, float(scene_params.get("gr", 0.35)), 0.05, key="gr")
        
        st.markdown("**经济**")
        ct = st.number_input("碳税", 0.0, 0.5, 0.05, 0.01, key="ct")
        cf = st.number_input("碳排放因子", 0.0, 1.0, 0.8, 0.05, key="cf")
        ps = st.number_input("光伏补贴", 0.0, 0.5, 0.02, 0.01, key="ps")
        curt_p = st.number_input("弃光惩罚", 0.0, 1.0, 0.3, 0.05, key="curt_p")
        bat_c = st.number_input("电池老化", 0.0, 1.0, 0.06, 0.01, key="bat_c")
        sell_ratio = st.slider("卖电折扣", 0.0, 1.0, 0.8, 0.05, key="sell_ratio")
        end_penalty = st.number_input("终值惩罚", 0.0, 20.0, 5.0, 1.0, key="end_penalty")
        
        st.markdown("**天气**")
        if "selected_scene" in st.session_state and st.session_state.selected_scene == "极端天气":
            pv_scale = float(scene_params.get("pv_scale", 0.3))
            price_scale = float(scene_params.get("price_scale", 1.5))
            st.caption(f"光伏 {pv_scale:.1f} 倍，电价 {price_scale:.1f} 倍")
        else:
            pv_scale = st.slider("光伏缩放", 0.0, 2.0, float(scene_params.get("pv_scale", 1.0)), 0.1, key="pv_scale")
            price_scale = st.slider("电价缩放", 0.5, 2.0, float(scene_params.get("price_scale", 1.0)), 0.1, key="price_scale")
    
    st.divider()
    
    # ===== 运行按钮 =====
    if st.button("运行优化", type="primary", use_container_width=True):
        # 选定场景（未选则用侧边栏第一项），再由主页面统一调用场景预设计算
        if "selected_scene" not in st.session_state or not st.session_state.selected_scene:
            st.session_state.selected_scene = "基准场景"
        st.rerun()
    
    # 下载按钮
    if "res" in st.session_state:
        st.download_button(
            "下载结果",
            st.session_state.res.to_csv(index=False).encode("utf-8-sig"),
            "result.csv", 
            "text/csv", 
            use_container_width=True
        )

# ===== 主页面 =====
st.title("储能日前优化调度")

# 使用与侧边栏一致的场景参数（定义在此处，供顶部总览与下方多场景对比共用）
scenarios = {
    "基准场景": {"cap": 0, "lq": 900, "gr": 0.0, "ps": 0.0, "price_scale": 1.0, "color": "#808080"},
    "储能场景": {"cap": 200, "lq": 900, "gr": 0.0, "ps": 1.0, "price_scale": 1.0, "color": "#2196F3"},
    "绿电协同": {"cap": 200, "lq": 900, "gr": 0.35, "ps": 1.0, "price_scale": 1.0, "color": "#4CAF50"},
    "极端天气": {"cap": 200, "lq": 900, "gr": 0.35, "ps": 0.3, "price_scale": 1.5, "color": "#FF5722"}
}

# 运行各场景优化（统一数据源：总览与下方对比共用同一份 results）
with st.spinner("正在运行各场景优化计算..."):
    results = {}
    result_cfg = {}
    result_df = {}
    for name, p in scenarios.items():
        df2 = df_base.copy()
        df2["pv"] *= p["ps"]
        df2["spot_price"] *= p["price_scale"]
        
        cfg_s = EnergyOptConfig(
            storage_cap=p["cap"], 
            max_charge_power=cp if p["cap"] > 0 else 0,
            max_discharge_power=cp if p["cap"] > 0 else 0,
            max_sell_power=ms if p["cap"] > 0 else 0,
            max_buy_power=max_buy, 
            max_green_power=max_green,
            eta_ch=eta_ch, 
            eta_dis=eta_dis,
            init_soc_ratio=init_soc if p["cap"] > 0 else 0.5,
            soc_min_ratio=soc_min if p["cap"] > 0 else 0.2,
            soc_max_ratio=soc_max if p["cap"] > 0 else 0.95,
            long_term_price=lp, 
            green_contract_price=gp, 
            long_term_quantity=p["lq"], 
            min_green_ratio=p["gr"],
            curtail_penalty=curt_p, 
            bat_cycle_cost=bat_c if p["cap"] > 0 else 0,
            sell_price_ratio=sell_ratio,
            end_soc_penalty=end_penalty if p["cap"] > 0 else 0,
            carbon_penalty=ct, 
            carbon_factor=cf, 
            pv_subsidy=ps
        )
        results[name] = build_energy_opt_model(df2, cfg_s, 1.0)
        result_cfg[name] = cfg_s
        result_df[name] = df2

# 当前场景 = 侧边栏选定/运行过的场景；兜底为基准场景
scn = st.session_state.get("selected_scene") or st.session_state.get("current_scene") or "基准场景"
if scn not in results:
    scn = "基准场景"
res = results.get(scn)
if res is None:
    st.error(f"当前场景「{scn}」无可行解，请调整参数")
    st.stop()
cfg = result_cfg[scn]
df = result_df[scn]

# 同步到 session，供侧边栏下载按钮等使用
st.session_state.res = res
st.session_state.cfg = cfg
st.session_state.df = df
st.session_state.current_scene = scn

# 基准成本 = 基准场景成本（与下方多场景对比同一来源）
if results.get("基准场景") is not None:
    base_cost = results["基准场景"].attrs["obj"]
else:
    base_cost = res.attrs["obj"]

st.caption(f"当前场景: {st.session_state.current_scene}")

st.divider()

# ===== 1. 总览 =====
st.header("总览")

current_cost = res.attrs['obj']

if st.session_state.get("current_scene") == "基准场景":
    # 基准场景本身是参照标准：节省/节省率恒为0
    saving, saving_pct = 0.0, 0.0
else:
    saving = base_cost - current_cost
    saving_pct = (saving / base_cost * 100) if base_cost > 0 else 0

cols = st.columns(6)
metrics = [
    ("总负荷", f"{(res['load']*1).sum():.0f} kWh"),
    ("光伏发电", f"{res.attrs['total_pv']:.0f} kWh"),
    ("弃光率", f"{res.attrs['curtail_rate']:.1f}%"),
    ("总成本", f"{current_cost:.2f} 元"),
    ("节省", f"{saving:.2f} 元"),
    ("节省率", f"{saving_pct:.1f}%")
]

for col, (label, value) in zip(cols, metrics):
    col.metric(label, value)

if saving > 0:
    st.success(f"相比无储能基准，节省 {saving:.2f}元 ({saving_pct:.1f}%)")

# 功率汇总
cols = st.columns(6)
for c, (l, v) in zip(cols, [
    ("中长期", f"{(res['P_long']*1).sum():.1f}"),
    ("现货", f"{(res['P_spot']*1).sum():.1f}"),
    ("绿电", f"{(res['P_green']*1).sum():.1f}"),
    ("卖电", f"{(res['P_sell']*1).sum():.1f}"),
    ("充电", f"{(res['P_ch']*1).sum():.1f}"),
    ("放电", f"{(res['P_dis']*1).sum():.1f}")
]):
    c.metric(l+" kWh", v)

st.divider()

# ===== 2. 功率曲线 =====
st.header("功率曲线")

fig = go.Figure()
for name, col, color in [
    ("负荷", "load", "black"), 
    ("光伏", "pv", "orange"),
    ("中长期", "P_long", "brown"), 
    ("现货", "P_spot", "red"),
    ("绿电", "P_green", "green"), 
    ("卖电", "P_sell", "purple"),
    ("充电", "P_ch", "blue"), 
    ("放电", "P_dis", "cyan"),
    ("弃光", "P_curt", "gray")
]:
    fig.add_trace(go.Scatter(
        x=res.index, 
        y=res[col], 
        mode="lines+markers", 
        name=name, 
        line=dict(color=color, width=2)
    ))
fig.update_layout(
    xaxis_title="时段", 
    yaxis_title="功率 kW", 
    height=450, 
    legend=dict(orientation="h", y=1.02, x=0.5)
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ===== 3. SOC分析 =====
st.header("SOC分析")

if cfg.storage_cap > 0:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=res.index, 
        y=res["soc"]/cfg.storage_cap*100, 
        mode="lines+markers", 
        name="SOC %", 
        line=dict(color="blue", width=2), 
        yaxis="y1"
    ))
    fig.add_trace(go.Scatter(
        x=res.index, 
        y=df["spot_price"], 
        mode="lines+markers", 
        name="电价", 
        line=dict(color="red", width=2, dash="dash"), 
        yaxis="y2"
    ))
    fig.update_layout(
        xaxis_title="时段", 
        yaxis=dict(title="SOC %", range=[0,100]), 
        yaxis2=dict(title="电价", overlaying="y", side="right"), 
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)
    
    cols = st.columns(3)
    for c, (l, v) in zip(cols, [
        ("最大SOC", f"{res['soc'].max()/cfg.storage_cap*100:.1f}%"),
        ("最小SOC", f"{res['soc'].min()/cfg.storage_cap*100:.1f}%"),
        ("终值SOC", f"{res['soc'].iloc[-1]/cfg.storage_cap*100:.1f}%")
    ]):
        c.metric(l, v)
else:
    st.info("当前场景无储能，SOC分析不可用")

st.divider()

# ===== 4. 成本分析 =====
st.header("成本分析")

costs = pd.DataFrame({
    "项目": ["中长期", "现货", "绿电", "碳税", "弃光", "电池老化", "卖电收入", "光伏补贴"],
    "金额": [
        (res["P_long"] * cfg.long_term_price).sum(),
        (res["P_spot"] * df["spot_price"]).sum(),
        (res["P_green"] * cfg.green_contract_price).sum(),
        (cfg.carbon_penalty * (res["P_long"] + res["P_spot"])).sum(),
        (res["P_curt"] * cfg.curtail_penalty).sum(),
        (res["P_dis"] * cfg.bat_cycle_cost).sum(),
        -(res["P_sell"] * df["spot_price"] * cfg.sell_price_ratio).sum(),
        -(cfg.pv_subsidy * (res["pv"] - res["P_curt"])).sum()
    ]
})
costs["类型"] = costs["金额"].apply(lambda x: "成本" if x > 0 else "收入")
fig = px.bar(
    costs, 
    x="项目", 
    y="金额", 
    color="类型", 
    title="成本构成", 
    text_auto=".2f",
    color_discrete_map={"成本": "#FF6B6B", "收入": "#51CF66"}
)
fig.update_layout(height=450)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ===== 5. 详细数据 =====
st.header("详细数据")
st.dataframe(
    res.style.format(
        {c:"{:.0f}" for c in ["load","pv","P_long","P_spot","P_green","P_sell","P_ch","P_dis","soc","P_curt"]} 
        | {"spot_price":"{:.2f}"}
    ), 
    use_container_width=True, 
    height=450
)

st.divider()

# ===== 6. 场景对比（多场景分析） =====
st.header("多场景对比")

# 显示场景说明卡片
sc_cols = st.columns(4)
for i, (name, params) in enumerate(scenarios.items()):
    with sc_cols[i]:
        st.markdown(f"""
        <div style="border:2px solid {params['color']}; border-radius:10px; padding:10px; text-align:center; background:rgba({int(params['color'][1:3],16)},{int(params['color'][3:5],16)},{int(params['color'][5:7],16)},0.05);">
            <h4 style="color:{params['color']}; margin:5px 0;">{name}</h4>
            <div style="font-size:11px; text-align:left; color:#555;">
            储能: {'有' if params['cap'] > 0 else '无'}<br>
            绿电: {'有' if params['gr'] > 0 else '无'}<br>
            光伏: {params['ps']*100:.0f}%<br>
            电价: {params['price_scale']*100:.0f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

st.divider()

# 提取结果（results 已在页面顶部统一计算）
data = []
for name, r in results.items():
    if r is None:
        data.append({"场景": name, "状态": "无可行解", "总成本": None, "碳排放": None})
    else:
        carbon = ((r["P_long"] + r["P_spot"]) * r.attrs["dt"] * cf).sum()
        data.append({
            "场景": name, 
            "状态": "成功",
            "总成本": round(r.attrs["obj"], 2), 
            "碳排放": round(carbon, 2)
        })
df_comp = pd.DataFrame(data)
valid_results = df_comp[df_comp["状态"] == "成功"].copy()

# 经济性对比
st.subheader("经济性对比")

base_row = valid_results[valid_results["场景"] == "基准场景"]
base_cost_comp = base_row["总成本"].values[0] if not base_row.empty else None

if base_cost_comp is not None:
    # 节省费用/节省率 = 相对基准场景
    valid_results["节省金额"] = valid_results.apply(
        lambda row: round(base_cost_comp - row["总成本"], 2) if pd.notna(row["总成本"]) else None, axis=1
    )
    valid_results["节省比例"] = valid_results.apply(
        lambda row: round(row["节省金额"] / base_cost_comp * 100, 1) if pd.notna(row["节省金额"]) and base_cost_comp > 0 else 0, axis=1
    )

col1, col2 = st.columns(2)

with col1:
    fig_cost = px.bar(
        valid_results,
        x="场景",
        y="总成本",
        title="各场景总成本对比",
        text=valid_results["总成本"].apply(lambda x: f"{x:.2f}元" if pd.notna(x) else "无解"),
        color="场景",
        color_discrete_map={
            "基准场景": "#808080",
            "储能场景": "#2196F3",
            "绿电协同": "#4CAF50",
            "极端天气": "#FF5722"
        }
    )
    fig_cost.update_traces(textposition="outside")
    fig_cost.update_layout(height=400, yaxis_title="总成本 (元)", xaxis_title="", showlegend=False)
    st.plotly_chart(fig_cost, use_container_width=True)

with col2:
    if "节省金额" in valid_results.columns:
        saving_data = valid_results[valid_results["场景"] != "基准场景"].copy()
        if not saving_data.empty:
            fig_saving = px.bar(
                saving_data,
                x="场景",
                y="节省金额",
                title="各场景相对基准的节省金额",
                text=saving_data["节省金额"].apply(lambda x: f"{x:.2f}元" if pd.notna(x) else "无解"),
                color="节省金额",
                color_continuous_scale="RdYlGn"
            )
            fig_saving.update_traces(textposition="outside")
            fig_saving.update_layout(height=400, yaxis_title="节省金额 (元)", xaxis_title="", coloraxis_showscale=False)
            st.plotly_chart(fig_saving, use_container_width=True)

# 相对基准场景的节省提示
saving_lines = []
for _, row in valid_results[valid_results["场景"] != "基准场景"].iterrows():
    if pd.notna(row.get("节省金额")):
        amt = row["节省金额"]
        pct = row["节省比例"]
        if amt >= 0:
            saving_lines.append(f"{row['场景']} 相比基准场景节省 **{amt:.2f}元** (节省率{pct:.1f}%)")
        else:
            saving_lines.append(f"{row['场景']} 相比基准场景多花 **{-amt:.2f}元** (节省率{pct:.1f}%)")
if saving_lines:
    st.write(" | ".join(saving_lines))

# 碳排放对比
st.subheader("碳排放对比")

col1, col2 = st.columns(2)

with col1:
    fig_carbon = px.bar(
        valid_results,
        x="场景",
        y="碳排放",
        title="各场景碳排放对比",
        text=valid_results["碳排放"].apply(lambda x: f"{x:.2f}kg" if pd.notna(x) else "无解"),
        color="场景",
        color_discrete_map={
            "基准场景": "#808080",
            "储能场景": "#2196F3",
            "绿电协同": "#4CAF50",
            "极端天气": "#FF5722"
        }
    )
    fig_carbon.update_traces(textposition="outside")
    fig_carbon.update_layout(height=400, yaxis_title="碳排放 (kgCO2)", xaxis_title="", showlegend=False)
    st.plotly_chart(fig_carbon, use_container_width=True)

with col2:
    if base_cost_comp is not None:
        base_carbon = valid_results[valid_results["场景"] == "基准场景"]["碳排放"].values[0] if not base_row.empty else None
        if base_carbon is not None:
            valid_results["碳减排量"] = valid_results["碳排放"].apply(
                lambda x: round(base_carbon - x, 2) if pd.notna(x) else None
            )
            reduction_data = valid_results[valid_results["场景"] != "基准场景"].copy()
            if not reduction_data.empty:
                fig_reduction = px.bar(
                    reduction_data,
                    x="场景",
                    y="碳减排量",
                    title="各场景相对基准的碳减排量",
                    text=reduction_data["碳减排量"].apply(lambda x: f"{x:.2f}kg" if pd.notna(x) else "无解"),
                    color="碳减排量",
                    color_continuous_scale="Blues"
                )
                fig_reduction.update_traces(textposition="outside")
                fig_reduction.update_layout(height=400, yaxis_title="碳减排量 (kgCO2)", xaxis_title="", coloraxis_showscale=False)
                st.plotly_chart(fig_reduction, use_container_width=True)

# 综合数据表
st.subheader("综合对比数据")
display_df = valid_results.copy()
for col in ["总成本", "碳排放", "节省金额", "节省比例", "碳减排量"]:
    if col in display_df.columns:
        display_df[col] = display_df[col].apply(
            lambda x: f"{x:.2f}" if pd.notna(x) else "-"
        )
display_df["节省比例"] = display_df["节省比例"].apply(
    lambda x: f"{x}%" if x != "-" else "-"
)

st.dataframe(display_df, use_container_width=True, hide_index=True)

# 最优场景推荐
valid_with_cost = valid_results[valid_results["总成本"].notna()]
if len(valid_with_cost) > 0:
    best_cost_idx = valid_with_cost["总成本"].idxmin()
    best_economic = valid_with_cost.loc[best_cost_idx, "场景"]
    best_cost = valid_with_cost.loc[best_cost_idx, "总成本"]
    
    best_carbon_idx = valid_with_cost["碳排放"].idxmin()
    best_env = valid_with_cost.loc[best_carbon_idx, "场景"]
    best_carbon = valid_with_cost.loc[best_carbon_idx, "碳排放"]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.success(f"最优经济性: {best_economic}\n\n总成本: {best_cost:.2f}元")
    
    with col2:
        st.success(f"最优低碳性: {best_env}\n\n碳排放: {best_carbon:.2f}kgCO2")
    
    with col3:
        if best_economic == best_env:
            st.info(f"综合推荐: {best_economic}\n\n经济与环保双重最优")
        else:
            st.info("根据实际需求选择\n经济优先或环保优先")

st.caption(f"更新时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")

