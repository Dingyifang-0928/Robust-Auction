import numpy as np
import coptpy as cp

def generate_paper_data(n, seed, delta=1.0):
    """生成符合论文不确定性集定义的数据"""
    np.random.seed(seed)
    # 坐标与距离矩阵 (0是Depot)
    coords = np.random.uniform(0, 100, (n + 1, 2))
    dist = np.zeros((n + 1, n + 1))
    for i in range(n + 1):
        for j in range(n + 1):
            dist[i, j] = np.linalg.norm(coords[i] - coords[j])
            
    # 标称值与波动半径 (对应论文 bar 和 hat)
    v_bar = np.random.uniform(10, 30, n)
    q_bar = np.random.uniform(100, 500, n)
    q_hat = np.random.uniform(10, 50, n) # 波动半径
    d_bar = np.random.uniform(9, 12, n)
    d_hat = np.random.uniform(0, 2, n)  # 波动半径
    
    # 转换为模型直接使用的 xi_bar 和 xi_hat
    xi_bar = (v_bar + delta * d_bar) * q_bar
    # 根据全微分或最坏情况推导的 xi_hat (半径)
    xi_hat = (v_bar + delta * d_bar) * q_hat + (delta * d_hat) * q_bar + (delta * d_hat * q_hat)
    
    return dist, xi_bar, xi_hat, q_bar, q_hat

def solve_subproblem_21(n, l, Gamma, xi_sorted, idx_sorted, xi_bar, q_bar, q_hat, dist, H, C, exclude_idx=None):
    """求解论文中的子问题 (21)，直接使用 x_ij 的流出量作为中标判断"""
    env = cp.Envr()
    model = env.createModel(f"Sub21_l{l}")
    model.setParam(cp.COPT.Param.Logging, 0)

    # 包含 Depot(0) 和 有效货主
    active_shippers = [i for i in range(n) if i != exclude_idx]
    nodes = [0] + [i + 1 for i in active_shippers]
    
    # 变量 x_ij
    x = {}
    for i in nodes:
        for j in nodes:
            if i != j:
                x[i, j] = model.addVar(vtype=cp.COPT.BINARY, name=f"x_{i}_{j}")

    # MTZ 辅助变量 (用于破圈和容量约束)
    u = {i: model.addVar(lb=0, ub=C) for i in nodes if i != 0}

    # --- 约束条件 ---
    # 1. 每个货主节点最多被访问一次，且进出平衡
    for i in nodes:
        if i != 0:
            # 这里的 cp.quicksum(x[i, j]) 就是截图里的 sum_{j} x_ij
            model.addConstr(cp.quicksum(x[i, j] for j in nodes if i != j) <= 1)
            model.addConstr(cp.quicksum(x[i, j] for j in nodes if i != j) == 
                            cp.quicksum(x[j, i] for j in nodes if i != j))
    
    # 2. 车辆数约束
    model.addConstr(cp.quicksum(x[0, j] for j in nodes if j != 0) <= H)

    # 3. MTZ 容量约束 (使用 q_bar + q_hat 保证最坏情况下的可行性)
    for i in nodes:
        if i != 0:
            i_orig = i - 1
            q_worst_i = q_bar[i_orig] + q_hat[i_orig]
            model.addConstr(u[i] >= q_worst_i)
            for j in nodes:
                if j != 0 and i != j:
                    j_orig = j - 1
                    q_worst_j = q_bar[j_orig] + q_hat[j_orig]
                    model.addConstr(u[j] >= u[i] + q_worst_j - C * (1 - x[i, j]))

    # --- 目标函数 (严格对应截图 21) ---
    # (1) Gain: xi_bar * sum(x_ij)
    term_gain = cp.quicksum(xi_bar[i-1] * cp.quicksum(x[i, j] for j in nodes if i != j) 
                           for i in nodes if i != 0)
    
    # (2) Cost: dist * x_ij
    term_cost = cp.quicksum(dist[i, j] * x[i, j] for i in nodes for j in nodes if i != j)
    
    # (3) Robust Penalty
    penalty_const = Gamma * xi_sorted[l]
    penalty_var = 0
    for k in range(l):
        orig_node = idx_sorted[k] + 1
        # 对应截图里的 sum_{j} x_{(k)j}
        if orig_node in nodes: # 确保该节点没被 exclude
            penalty_var += (xi_sorted[k] - xi_sorted[l]) * cp.quicksum(x[orig_node, j] for j in nodes if orig_node != j)

    model.setObjective(term_gain - term_cost - (penalty_const + penalty_var), sense=cp.COPT.MAXIMIZE)
    model.solve()

    if model.status == cp.COPT.OPTIMAL:
        winners = [i-1 for i in nodes if i != 0 if sum(x[i, j].x for j in nodes if i != j) > 0.5]
        return model.objval, winners, term_cost.getValue()
    return -1e12, [], 0

def solve_robust_model_20(n, theta, dist, xi_bar, xi_hat, q_bar, q_hat, H, C, exclude_idx=None):
    """
    求解主模型 (20): 通过遍历 Corollary 1 中定义的 n+1 个子问题
    """
    Gamma = n * theta
    
    # 1. 排序: 按照 xi_hat 降序排列 (这是 Corollary 1 的前提)
    active_indices = [i for i in range(n) if i != exclude_idx]
    sorted_pairs = sorted([(xi_hat[i], i) for i in active_indices], key=lambda x: x[0], reverse=True)
    
    xi_sorted = [p[0] for p in sorted_pairs] + [0] # 补充第 n+1 个元素为 0
    idx_sorted = [p[1] for p in sorted_pairs]
    
    best_SW = -1e12
    best_winners = []
    final_cost = 0
    
    # 2. 核心循环: 对应 Corollary 1 的 max_{l}
    for l in range(len(active_indices) + 1):
        obj_l, winners_l, cost_l = solve_subproblem_21(
            n, l, Gamma, xi_sorted, idx_sorted, xi_bar, q_bar, q_hat, dist, H, C, exclude_idx
        )
        if obj_l > best_SW:
            best_SW = obj_l
            best_winners = winners_l
            final_cost = cost_l
            
    return best_SW, best_winners, final_cost

def run_rvcg_experiment(n, theta, seed):
    # 1. 参数设置
    H, C = 3, 1000 
    dist, xi_bar, xi_hat, q_bar, q_hat = generate_paper_data(n, seed)
    
    # 2. 求解主问题 W* (S)
    W_star, winners, cost_star = solve_robust_model_20(n, theta, dist, xi_bar, xi_hat, q_bar, q_hat, H, C)
    
    if not winners:
        return {"SW": 0, "Carrier_Profit": 0, "Avg_Shipper_Utility": 0}

    # 3. 计算 VCG 支付 (反事实计算)
    total_payments = 0
    shipper_utilities = []
    
    for k in winners:
        # 计算 W*(S \ {k})
        W_minus_k, _, _ = solve_robust_model_20(n, theta, dist, xi_bar, xi_hat, q_bar, q_hat, H, C, exclude_idx=k)
        
        # 支付公式: p_k = W*(S \ {k}) - (W*(S) - xi_bar_k)
        pk = max(0, W_minus_k - (W_star - xi_bar[k]))
        total_payments += pk
        shipper_utilities.append(xi_bar[k] - pk)
    
    carrier_profit = total_payments - cost_star
    
    return {
        "SW": W_star,
        "Carrier_Profit": carrier_profit,
        "Avg_Shipper_Utility": np.mean(shipper_utilities) if shipper_utilities else 0
    }