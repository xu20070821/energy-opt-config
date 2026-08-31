import pandas as pd
import numpy as np
import plotly.express as px
from model import build_energy_opt_model, EnergyOptConfig

def generate_data():
    return pd.DataFrame({
        "load": [max(100, round(300 + 200*np.sin((i-8)/12*np.pi) + 150*np.sin((i-18)/12*np.pi), 0)) for i in range(24)],
        "pv": [max(0, round(800*np.sin((i-6)/12*np.pi), 0)) for i in range(24)],
        "spot_price": [0.85 if i in range(8,12) or i in range(18,22) else 0.35 if i in range(0,8) or i in range(22,24) else 0.55 for i in range(24)]
    })

def run_scenario(df, cfg_params, name):
    df2 = df.copy()
    if name == "极端天气":
        df2["pv"] *= 0.3
        df2["spot_price"] *= 1.5

    cfg = EnergyOptConfig(
        storage_cap=cfg_params.get("storage_cap", 200),
        max_charge_power=cfg_params.get("max_charge_power", 1000),
        max_discharge_power=cfg_params.get("max_discharge_power", 1000),
        max_sell_power=cfg_params.get("max_sell_power", 1000),
        long_term_price=cfg_params.get("long_term_price", 0.32),
        green_contract_price=cfg_params.get("green_contract_price", 0.48),
        long_term_quantity=cfg_params.get("long_term_quantity", 2000),
        min_green_ratio=cfg_params.get("min_green_ratio", 0.35),
        curtail_penalty=cfg_params.get("curtail_penalty", 0.3),
        bat_cycle_cost=cfg_params.get("bat_cycle_cost", 0.08),
        sell_price_ratio=cfg_params.get("sell_price_ratio", 0.8),
        carbon_penalty=cfg_params.get("carbon_penalty", 0.05),
        carbon_factor=cfg_params.get("carbon_factor", 0.8),  # ✅ 已修复
        pv_subsidy=cfg_params.get("pv_subsidy", 0.02)
    )
    return build_energy_opt_model(df2, cfg, 1.0)

def run_all_scenarios():
    df = generate_data()
    scenarios = {
        "基准": {"storage_cap": 0, "long_term_quantity": 0, "min_green_ratio": 0, "pv_subsidy": 0},
        "储能": {"storage_cap": 200, "long_term_quantity": 0, "min_green_ratio": 0, "pv_subsidy": 0},
        "绿电协同": {"storage_cap": 200, "long_term_quantity": 2000, "min_green_ratio": 0.35},
        "极端天气": {"storage_cap": 200, "long_term_quantity": 2000, "min_green_ratio": 0.35}
    }

    results = {}
    for name, params in scenarios.items():
        print(f"运行场景：{name}...")
        results[name] = run_scenario(df, params, name)

    data = []
    for name, res in results.items():
        if res is None:
            data.append({"场景": name, "总成本": None, "碳排放": None, "弃光率": None, "状态": "无可行解"})
        else:
            carbon = ((res["P_long"] + res["P_spot"]) * res.attrs["dt"] * 0.8).sum()
            data.append({"场景": name, "总成本": round(res.attrs["obj"], 2), "碳排放": round(carbon, 2), "弃光率": res.attrs["curtail_rate"], "状态": "成功"})

    df_summary = pd.DataFrame(data)
    print("\n" + "=" * 50)
    print("📊 多场景对比结果")
    print(df_summary.to_string(index=False))

    base = df_summary[df_summary["场景"] == "基准"]["总成本"].values[0]
    if base and base > 0:
        df_summary["节省电费"] = df_summary["总成本"].apply(lambda x: round(base - x, 2) if x else None)
        df_summary["节省百分比"] = df_summary["节省电费"].apply(lambda x: round(x / base * 100, 1) if x else None)

    fig1 = px.bar(df_summary[df_summary["总成本"].notna()], x="场景", y="总成本", title="各场景总成本对比", text_auto=".2f", color="场景")
    fig1.show()
    fig2 = px.bar(df_summary[df_summary["碳排放"].notna()], x="场景", y="碳排放", title="各场景碳排放对比", text_auto=".2f", color="场景")
    fig2.show()

    df_summary.to_csv("scenario_comparison.csv", index=False, encoding="utf-8-sig")
    return df_summary, results

if __name__ == "__main__":
    run_all_scenarios()
