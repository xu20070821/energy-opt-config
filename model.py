import pandas as pd
import sqlite3
import pulp
import json
from dataclasses import dataclass
from pulp import LpProblem, LpVariable, LpMinimize, lpSum, LpStatus, value
from datetime import datetime

@dataclass
class EnergyOptConfig:
    # 储能
    storage_cap: float = 200
    max_charge_power: float = 1000
    max_discharge_power: float = 1000
    max_sell_power: float = 1000
    max_buy_power: float = 1500
    max_green_power: float = 500
    eta_ch: float = 0.9
    eta_dis: float = 0.9
    init_soc_ratio: float = 0.5
    soc_min_ratio: float = 0.2
    soc_max_ratio: float = 0.95
    # 经济参数
    curtail_penalty: float = 0.3
    bat_cycle_cost: float = 0.08
    sell_price_ratio: float = 0.8      # 卖电价格 = 现货价 × 折扣
    end_soc_penalty: float = 5.0
    carbon_penalty: float = 0.05
    carbon_factor: float = 0.8
    pv_subsidy: float = 0.02
    # 中长期合约
    long_term_price: float = 0.32
    green_contract_price: float = 0.48
    long_term_quantity: float = 1000
    # 分时电价比例（基于长期基准价）
    tou_valley_ratio: float = 0.5    # 谷时 0.14
    tou_flat_ratio: float = 1.0      # 平段 0.28
    tou_peak_ratio: float = 1.5      # 峰时 0.42
    # 绿电约束
    min_green_ratio: float = 0.35


def build_energy_opt_model(df, cfg, dt):
    if missing := {"load", "pv", "spot_price"} - set(df.columns):
        raise ValueError(f"缺少列：{missing}")
    T = len(df)
    load, pv, spot = df[["load", "pv", "spot_price"]].T.values
    prob = LpProblem("MILP_Opt", LpMinimize)

    # 变量 
    P_long = LpVariable.dicts("long", range(T), lowBound=0)
    P_spot = LpVariable.dicts("spot", range(T), lowBound=0)
    P_green = LpVariable.dicts("green", range(T), lowBound=0)
    P_sell = LpVariable.dicts("sell", range(T), lowBound=0, upBound=cfg.max_sell_power)
    P_ch = LpVariable.dicts("ch", range(T), lowBound=0, upBound=cfg.max_charge_power)
    P_dis = LpVariable.dicts("dis", range(T), lowBound=0, upBound=cfg.max_discharge_power)
    P_curt = LpVariable.dicts("curt", range(T), lowBound=0)
    SOC = LpVariable.dicts("soc", range(T+1), lowBound=0)
    bin_ch = LpVariable.dicts("bc", range(T), cat="Binary")
    bin_buy = LpVariable.dicts("bb", range(T), cat="Binary")
    dev = LpVariable("dev", lowBound=0)

    # 参数 
    s0 = cfg.init_soc_ratio * cfg.storage_cap
    smin = cfg.soc_min_ratio * cfg.storage_cap
    smax = cfg.soc_max_ratio * cfg.storage_cap
    M = 1e6

    # 分时电价数组（基于小时）
    tou_prices = []
    for t in range(T):
        h = t % 24
        if 23 <= h or h < 7:          # 谷时 23-7
            tou_prices.append(cfg.long_term_price * cfg.tou_valley_ratio)
        elif 10 <= h < 15 or 18 <= h < 21:  # 峰时 10-15, 18-21
            tou_prices.append(cfg.long_term_price * cfg.tou_peak_ratio)
        else:                           # 平段 7-10, 15-18, 21-23
            tou_prices.append(cfg.long_term_price * cfg.tou_flat_ratio)

    #  约束 
    prob.add(SOC[0] == s0)

    for t in range(T):
        total_buy = P_long[t] + P_spot[t] + P_green[t]

        # 功率平衡
        prob.add(total_buy + pv[t] + P_dis[t] == load[t] + P_ch[t] + P_sell[t] + P_curt[t])

        # 储能只充光伏余电（防火墙：禁止电网电套利）
        prob.add(P_ch[t] <= pv[t] - P_curt[t])

        # 弃光上限
        prob.add(P_curt[t] <= pv[t])

        # 卖电仅限光伏余电（企业非售电公司）
        prob.add(P_sell[t] <= pv[t] - P_curt[t])

        # 充放互斥
        prob.add(P_ch[t] <= cfg.max_charge_power * bin_ch[t])
        prob.add(P_dis[t] <= cfg.max_discharge_power * (1 - bin_ch[t]))

        # 中长期分时释放功率上限
        prob.add(P_long[t] <= cfg.max_buy_power)

        # 变压器容量约束
        prob.add(total_buy <= cfg.max_buy_power)

        # 外购绿电功率上限
        prob.add(P_green[t] <= cfg.max_green_power)

        # 买卖互斥
        prob.add(total_buy <= cfg.max_buy_power * bin_buy[t])
        prob.add(P_sell[t] <= cfg.max_sell_power * (1 - bin_buy[t]))

    # SOC递推
    for t in range(1, T+1):
        prob.add(SOC[t] == SOC[t-1] + (P_ch[t-1] * cfg.eta_ch - P_dis[t-1] / cfg.eta_dis) * dt)

    # SOC上下限
    for t in range(T+1):
        prob.add(SOC[t] >= smin)
        prob.add(SOC[t] <= smax)

    # 终值偏差（软约束）
    prob.add(SOC[T] - s0 <= dev)
    prob.add(s0 - SOC[T] <= dev)

    # 绿电消纳约束（本地光伏自用 + 外购绿电）
    prob.add(
        lpSum((pv[t] - P_curt[t] + P_green[t]) * dt for t in range(T))
        >= cfg.min_green_ratio * lpSum(load[t] * dt for t in range(T))
    )

    # 目标函数
    cost_long = lpSum(P_long[t] * tou_prices[t] * dt for t in range(T))
    cost_spot = lpSum(P_spot[t] * spot[t] * dt for t in range(T))
    cost_green = lpSum(P_green[t] * cfg.green_contract_price * dt for t in range(T))
    cost_carbon = cfg.carbon_penalty * lpSum(P_spot[t] * dt for t in range(T))
    # 卖电收入：按现货价 × 折扣
    income_sell = lpSum(P_sell[t] * spot[t] * cfg.sell_price_ratio * dt for t in range(T))
    cost_curt = lpSum(P_curt[t] * cfg.curtail_penalty * dt for t in range(T))
    cost_bat = lpSum(P_dis[t] * cfg.bat_cycle_cost * dt for t in range(T))
    cost_dev = dev * cfg.end_soc_penalty
    sub_pv = cfg.pv_subsidy * lpSum((pv[t] - P_curt[t]) * dt for t in range(T))

    prob.setObjective(
        cost_long + cost_spot + cost_green + cost_carbon
        - income_sell + cost_curt + cost_bat + cost_dev
        - sub_pv
    )

    # 求解 
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if LpStatus[prob.status] != "Optimal":
        return None

    # 结果 
    df_res = pd.DataFrame([{
        "load": load[t],
        "pv": pv[t],
        "spot_price": spot[t],
        "P_long": value(P_long[t]),
        "P_spot": value(P_spot[t]),
        "P_green": value(P_green[t]),
        "P_sell": value(P_sell[t]),
        "P_ch": value(P_ch[t]),
        "P_dis": value(P_dis[t]),
        "soc": value(SOC[t+1]),
        "P_curt": value(P_curt[t])
    } for t in range(T)])

    tp = (df_res["pv"] * dt).sum()
    tc = (df_res["P_curt"] * dt).sum()

    df_res.attrs.update({
        "dt": dt,
        "curtail_rate": round(tc / tp * 100 if tp > 1e-6 else 0, 2),
        "total_pv": round(tp, 2),
        "total_curt": round(tc, 2),
        "dev": value(dev),
        "obj": value(prob.objective)
    })
    return df_res


def save_result(df_res, cfg, path="energy_result.db"):
    if df_res is None:
        return
    with sqlite3.connect(path) as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time TEXT, storage_cap REAL, long_quantity REAL,
            green_ratio REAL, curtail_rate REAL, total_cost REAL,
            carbon REAL, result_json TEXT)''')

        dt = df_res.attrs["dt"]
        total_energy = ((df_res["P_long"] + df_res["P_spot"]) * dt).sum()
        carbon = total_energy * cfg.carbon_factor

        conn.execute(
            "INSERT INTO results VALUES (NULL,?,?,?,?,?,?,?,?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             cfg.storage_cap, cfg.long_term_quantity,
             cfg.min_green_ratio, df_res.attrs["curtail_rate"],
             round(df_res.attrs["obj"], 2), round(carbon, 2),
             json.dumps(df_res.to_dict(orient="records"), ensure_ascii=False))
        )
