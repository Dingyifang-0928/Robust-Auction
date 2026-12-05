import coptpy as cp
import numpy as np
import numpy as np
from coptpy import COPT
from typing import Dict, List, Tuple
from multiprocessing import Pool, cpu_count
from functools import partial
import time,os,pickle,glob,functools
import matplotlib.pyplot as plt

def generate_actual_demand(q_bar, q_hat, N, seed=None):
    """
    生成一个包含 N 个数值的数组，数值均匀分布在 [q_bar - q_hat, q_bar + q_hat] 之间。
    
    参数:
    - q_bar: 中心值
    - q_hat: 半径/偏差值
    - N: 生成样本的数量
    - seed: 随机数种子，用于结果复现
    """
    if seed is not None:
        np.random.seed(seed)
    
    # 计算区间的上下界
    low = q_bar - q_hat
    high = q_bar + q_hat
    
    # 使用 numpy 生成均匀分布的随机数组
    # size=N 表示生成 N 个元素
    q_tilde = np.random.uniform(low, high, size=N)
    
    return q_tilde

def generate_full_instance_new(n: int, 
                          seed: int = None, 
                          # 新增参数
                          q_hat_range: Tuple[float, float] = (10, 50),      # q_hat的范围
                          d_bar_range: Tuple[float, float] = (9, 12),       # d_bar的范围
                          d_hat_range: Tuple[float, float] = (0, 2),        # d_hat的范围
                          v_range: Tuple[float, float] = (10, 30),          # v的范围
                          fleet_size: int = 10,                              # 车队规模
                          capacity: float = 100000,                         # 车辆容量
                          q_bar_min: float = 100,                           # q_bar最小值
                          q_bar_max: float = 500,                           # q_bar最大值
                          bid_ratio_min: float = 0.5,
                          bid_ratio_max: float = 0.9,
                          e: float = 0,
                          distance_range: Tuple[float, float] = (1, 100),   # 距离范围 (min, max)
                          actual_demand_seed: int = None) -> Dict:                  
    """
    生成完整实例
    
    Parameters:
    -----------
    n: shipper数量
    seed: 随机种子
    q_hat_range: 需求波动范围 (min, max)
    d_bar_range: 名义参考价格范围 (min, max)
    d_hat_range: 参考价格偏差范围 (min, max)
    v_range: 真实价值范围 (min, max)
    fleet_size: 车队规模（车辆数）
    capacity: 单车容量
    q_bar_min: 基础需求最小值
    q_bar_max: 基础需求最大值
    bid_ratio_min: 投标价值最小值
    bid_ratio_max: 投标价值最大值
    e: 投标价值调整系数
    distance_range: 距离矩阵范围 (min, max)
    
    Returns:
    --------
    instance: 实例字典
    """
    if seed:
        np.random.seed(seed)
        
    print(q_bar_min,q_bar_max)
    # ========== 生成需求相关参数 ==========
    # q_bar: 基础需求，在 [q_bar_min, q_bar_max] 范围内
    q_bar = np.random.uniform(q_bar_min, q_bar_max, n)
    q_bar = np.insert(q_bar, 0, 0)  # 索引0为depot
    
    # q_hat: 需求波动，在 q_hat_range 范围内
    q_hat = np.random.uniform(q_hat_range[0], q_hat_range[1], n)
    q_hat = np.insert(q_hat, 0, 0)  # 索引0为depot
    
    # ========== 生成真实需求 q_tilde ==========
    if actual_demand_seed is None:
        actual_demand_seed = 42
    
    # 使用与之前相同的逻辑生成实际需求
    q_tilde = generate_actual_demand(
        q_bar=q_bar[1:],  # 去掉depot的0值
        q_hat=q_hat[1:],
        N=n,
        seed=actual_demand_seed
    )
    q_tilde = np.insert(q_tilde, 0, 0)
    
    # ========== 生成价格相关参数 ==========
    # v: 真实价值
    vlist = np.random.uniform(v_range[0], v_range[1], n)
    vlist = np.insert(vlist, 0, 0)
    
    # d_bar: 名义参考价格
    dbar = np.random.uniform(d_bar_range[0], d_bar_range[1], n)
    dbar = np.insert(dbar, 0, 0)
    
    # d_hat: 参考价格偏差
    dhat = np.random.uniform(d_hat_range[0], d_hat_range[1], n)
    dhat = np.insert(dhat, 0, 0)
    
    # ========== 生成报价 b_i ==========
    np.random.seed(seed)
    bid_ratios = np.random.uniform(bid_ratio_min, bid_ratio_max, n + 1)
    b = vlist * bid_ratios
    
    # ========== 计算模拟价值 v'_i = b_i * (1 + e) ==========
    v_prime = b * (1 + e)
    
    # ========== 生成旅行成本矩阵 t (n+1) x (n+1) ==========
    t = np.zeros((n + 1, n + 1))
    
    # 生成随机距离，在 distance_range 范围内
    min_dist, max_dist = distance_range
    for i in range(n + 1):
        for j in range(i + 1, n + 1):
            # 生成对称的随机距离
            dist = np.random.uniform(min_dist, max_dist)
            t[i, j] = dist
            t[j, i] = dist
    # 对角线已经为0
    
    return {
        'n': n,
        't': t,
        'b': b,
        'e': e,
        'v': vlist,
        'v_prime': v_prime,
        'q_bar': q_bar,
        'q_hat': q_hat,
        'd_bar': dbar,
        'd_hat': dhat,
        'fleet_size': fleet_size,
        'capacity': capacity,
        'q_tilde': q_tilde,
        'bid_ratio_min': bid_ratio_min,
        'bid_ratio_max': bid_ratio_max
    }


def run_single_experiment(theta, c, N, base_params, time_limit):
    """
    运行单次实验（每个实验使用独立的随机实例）
    """
    # 为当前实验生成独立的实例（使用c和theta的组合作为种子，确保唯一性）
    instance_seed = c * 1000 + int(theta * 100)  # 组合种子确保每个实验唯一
    instance_params = base_params.copy()
    instance_params['seed'] = instance_seed
    
    single_instance = generate_full_instance_new(n=N, **instance_params)
    
    # 使用不同的随机种子用于需求生成
    actual_demand_seed = c if c != 0 else None
    
    result = solve_robust_rawcp(single_instance, theta, time_limit=time_limit, 
                                actual_demand_seed=actual_demand_seed)
    
    # 检查有几辆车出发
    starts = [j for j in range(1, N+1) if result['x_sol'].get((0, j), 0) > 0.5]
    num_vehicles = len(starts)
    
    b_list = result['b']
    v = result['v']
    winner_list = result['winners']
    q_tilde = result['q_tilde']
    
    # 计算实际支付和社会福利
    platform_revenue_actual = 0
    agent_surplus_actual = 0
    total_value_actual = 0
    total_load = 0
    loading_rate = 0
    
    for i in winner_list:
        total_load += q_tilde[i]
        payment = b_list[i] * q_tilde[i]
        value = v[i] * q_tilde[i]
        
        platform_revenue_actual += payment
        total_value_actual += value
        agent_surplus_actual += (value - payment)
    
    actual_welfare = total_value_actual
    loading_rate = total_load / (single_instance['capacity'] * num_vehicles)
    # agent_avg_surplus_actual = agent_surplus_actual / len(winner_list) if winner_list else 0
    
    return {
        'theta': theta,
        'c': c,
        'platform_revenue': platform_revenue_actual,
        'social_welfare': actual_welfare,
        'agent_surplus': agent_surplus_actual,
        'num_vehicles': num_vehicles,
        'winners_list': winner_list,
        'starts_list': starts,
        'winner_count': len(winner_list),
        'actual_demand_seed': actual_demand_seed,
        'loading_rate': loading_rate
    }

def run_single_experiment_EE_RP(theta, c, N, base_params, time_limit):
    """
    运行单次实验（每个实验使用独立的随机实例）
    """
    # 为当前实验生成独立的实例（使用c和theta的组合作为种子，确保唯一性）
    instance_seed = c * 1000 + int(theta * 100)  # 组合种子确保每个实验唯一
    instance_params = base_params.copy()
    instance_params['seed'] = instance_seed
    
    single_instance = generate_full_instance_new(n=N, **instance_params)
    
    # 使用不同的随机种子用于需求生成
    actual_demand_seed = c if c != 0 else None
    
    result = solve_robust_rawcp_EE_RP(single_instance, theta, time_limit=time_limit, 
                                actual_demand_seed=actual_demand_seed)
    
    # 检查有几辆车出发
    starts = [j for j in range(1, N+1) if result['x_sol'].get((0, j), 0) > 0.5]
    num_vehicles = len(starts)
    
    b_list = result['b']
    v = result['v']
    winner_list = result['winners']
    q_tilde = result['q_tilde']
    
    # 计算实际支付和社会福利
    platform_revenue_actual = 0
    agent_surplus_actual = 0
    total_value_actual = 0
    total_load = 0
    loading_rate = 0
    
    for i in winner_list:
        total_load += q_tilde[i]
        payment = b_list[i] * q_tilde[i]
        value = v[i] * q_tilde[i]
        
        platform_revenue_actual += payment
        total_value_actual += value
        agent_surplus_actual += (value - payment)
    
    actual_welfare = total_value_actual
    loading_rate = total_load / (single_instance['capacity'] * num_vehicles)
    # agent_avg_surplus_actual = agent_surplus_actual / len(winner_list) if winner_list else 0
    
    return {
        'theta': theta,
        'c': c,
        'platform_revenue': platform_revenue_actual,
        'social_welfare': actual_welfare,
        'agent_surplus': agent_surplus_actual,
        'num_vehicles': num_vehicles,
        'winners_list': winner_list,
        'starts_list': starts,
        'winner_count': len(winner_list),
        'actual_demand_seed': actual_demand_seed,
        'loading_rate': loading_rate
    }


def run_experiments_parallel(theta_list, N, base_params, cycle=50, time_limit=600, n_workers=None):
    """
    使用多进程并行运行所有实验
    
    Parameters:
    -----------
    theta_list: theta参数列表
    N: shipper数量
    base_params: 生成实例的基础参数
    cycle: 重复实验次数
    time_limit: 求解时间限制
    n_workers: 并行进程数
    """
    if n_workers is None:
        n_workers = os.cpu_count()
    
    total_experiments = len(theta_list) * cycle
    print(f"使用 {n_workers} 个进程并行处理 {total_experiments} 次实验")
    print(f"每个实验使用独立的随机实例")
    
    # 准备所有任务参数
    tasks = []
    for theta in theta_list:
        for c in range(1, cycle + 1):
            tasks.append((theta, c, N, base_params, time_limit))
    
    # 创建部分函数
    partial_func = functools.partial(run_single_experiment)
    
    # 使用进程池并行执行
    with Pool(processes=n_workers) as pool:
        results = pool.starmap(partial_func, tasks)
    
    # 整理结果：按theta组织
    all_results = {}
    for result in results:
        theta = result['theta']
        c = result['c']
        if theta not in all_results:
            all_results[theta] = {}
        all_results[theta][c] = result
    
    return all_results

def run_experiments_parallel_EE_RP(theta_list, N, base_params, cycle=50, time_limit=600, n_workers=None):
    """
    使用多进程并行运行所有实验
    
    Parameters:
    -----------
    theta_list: theta参数列表
    N: shipper数量
    base_params: 生成实例的基础参数
    cycle: 重复实验次数
    time_limit: 求解时间限制
    n_workers: 并行进程数
    """
    if n_workers is None:
        n_workers = os.cpu_count()
    
    total_experiments = len(theta_list) * cycle
    print(f"使用 {n_workers} 个进程并行处理 {total_experiments} 次实验")
    print(f"每个实验使用独立的随机实例")
    
    # 准备所有任务参数
    tasks = []
    for theta in theta_list:
        for c in range(1, cycle + 1):
            tasks.append((theta, c, N, base_params, time_limit))
    
    # 创建部分函数
    partial_func = functools.partial(run_single_experiment_EE_RP)
    
    # 使用进程池并行执行
    with Pool(processes=n_workers) as pool:
        results = pool.starmap(partial_func, tasks)
    
    # 整理结果：按theta组织
    all_results = {}
    for result in results:
        theta = result['theta']
        c = result['c']
        if theta not in all_results:
            all_results[theta] = {}
        all_results[theta][c] = result
    
    return all_results


def generate_filename(theta_list, cycle, N, prefix="experiment_results", suffix="", **kwargs):
    """
    根据参数生成文件名（不含时间戳）
    
    Parameters:
    -----------
    theta_list: theta参数列表
    cycle: 重复实验次数
    N: shipper数量
    prefix: 文件名前缀
    suffix: 自定义后缀（可选）
    **kwargs: 其他参数（如fleet_size, capacity等）
    """
    # 获取theta的范围和步长
    theta_min = min(theta_list)
    theta_max = max(theta_list)
    theta_step = theta_list[1] - theta_list[0] if len(theta_list) > 1 else 0
    
    # 构建基础文件名
    filename = f"{prefix}_N{N}_cycle{cycle}_theta{theta_min}-{theta_max}_step{theta_step}"
    
    # 添加其他参数
    if 'fleet_size' in kwargs:
        filename += f"_fleet{kwargs['fleet_size']}"
    if 'capacity' in kwargs:
        filename += f"_cap{kwargs['capacity']}"
    if 'q_hat_range' in kwargs:
        q_min, q_max = kwargs['q_hat_range']
        filename += f"_qhat{q_min}-{q_max}"
    if 'distance_range' in kwargs:
        d_min, d_max = kwargs['distance_range']
        filename += f"_dist{d_min}-{d_max}"
    
    # 添加后缀
    if suffix:
        filename += f"_{suffix}"
    
    filename += ".pkl"
    
    return filename


def save_results_to_pickle(results, theta_list, cycle, N, filename=None, prefix="experiment_results", suffix="", **kwargs):
    """
    保存实验结果到pickle文件，文件名包含参数信息
    
    Parameters:
    -----------
    results: 实验结果字典
    theta_list: theta参数列表
    cycle: 重复实验次数
    N: shipper数量
    filename: 自定义文件名（如果提供，则忽略其他参数）
    prefix: 文件名前缀
    suffix: 自定义后缀
    **kwargs: 其他参数（如fleet_size, capacity等）
    """
    # 创建result文件夹（如果不存在）
    result_dir = "result"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
        print(f"创建文件夹: {result_dir}/")
    
    if filename is None:
        filename = generate_filename(theta_list, cycle, N, prefix, suffix, **kwargs)
    
    if not filename.endswith('.pkl'):
        filename += '.pkl'
    
    # 添加result文件夹路径
    filename = os.path.join(result_dir, filename)
    
    # 如果文件已存在，询问是否覆盖
    if os.path.exists(filename):
        response = input(f"文件 {filename} 已存在，是否覆盖？(y/n): ")
        if response.lower() != 'y':
            print("保存取消")
            return None
    
    with open(filename, 'wb') as f:
        pickle.dump(results, f)
    
    # 获取文件大小
    file_size = os.path.getsize(filename) / 1024  # KB
    
    print(f"\n结果已保存到: {filename}")
    print(f"文件大小: {file_size:.2f} KB")
    print(f"参数信息: N={N}, cycle={cycle}, theta范围=[{min(theta_list)}, {max(theta_list)}], 步长={theta_list[1]-theta_list[0] if len(theta_list)>1 else 0}")
    if kwargs:
        print(f"额外参数: {kwargs}")
    
    return filename


def load_results_from_pickle(filename_or_params, **kwargs):
    """
    从pickle文件加载实验结果（支持直接传文件名或传参数自动查找）
    
    Parameters:
    -----------
    filename_or_params: 文件名 或 参数字典
    **kwargs: 参数（如果filename_or_params为None时使用）
    
    Returns:
    --------
    results: 实验结果字典
    """
    result_dir = "result"
    
    # 如果是字符串，直接作为文件名
    if isinstance(filename_or_params, str):
        filename = filename_or_params
        # 如果路径不包含result文件夹，自动添加
        if not os.path.dirname(filename) and not filename.startswith(result_dir):
            test_path = os.path.join(result_dir, filename)
            if os.path.exists(test_path):
                filename = test_path
        
        if not os.path.exists(filename):
            raise FileNotFoundError(f"文件 {filename} 不存在")
    
    # 如果是字典或None，根据参数生成文件名
    else:
        params = filename_or_params if filename_or_params else kwargs
        required_params = ['theta_list', 'cycle', 'N']
        for p in required_params:
            if p not in params:
                raise ValueError(f"缺少必要参数: {p}")
        
        filename = generate_filename(**params)
        filename = os.path.join(result_dir, filename)
        
        if not os.path.exists(filename):
            raise FileNotFoundError(f"文件 {filename} 不存在")
    
    with open(filename, 'rb') as f:
        results = pickle.load(f)
    
    print(f"从 {filename} 加载结果成功")
    
    # 解析文件名中的参数并打印
    try:
        basename = os.path.basename(filename)
        print(f"文件参数: {basename.replace('.pkl', '')}")
    except:
        pass
    
    return results



def compute_mean_results(filename):
    """
    从保存的文件中读取结果并计算均值
    
    Parameters:
    -----------
    filename: 保存的结果文件路径
    
    Returns:
    --------
    mean_results: 每个theta的均值结果字典
    """
    # 加载结果
    results = load_results_from_pickle(filename)
    
    # 计算每个theta的均值
    mean_results = {}
    
    for theta in results.keys():
        theta_data = results[theta]
        
        # 收集所有实验的指标
        revenues = []
        welfares = []
        surpluses = []
        vehicles = []
        winner_counts = []
        loading_ratio = []
        
        for c in theta_data.keys():
            revenues.append(theta_data[c]['platform_revenue'])
            welfares.append(theta_data[c]['social_welfare'])
            surpluses.append(theta_data[c]['agent_surplus'])
            vehicles.append(theta_data[c]['num_vehicles'])
            winner_counts.append(theta_data[c]['winner_count'])
            loading_ratio.append(theta_data[c]['loading_rate'])
        
        # 计算均值和标准差
        mean_results[theta] = {
            'platform_revenue_mean': np.mean(revenues),
            'platform_revenue_std': np.std(revenues),
            'social_welfare_mean': np.mean(welfares),
            'social_welfare_std': np.std(welfares),
            'agent_surplus_mean': np.mean(surpluses),
            'agent_surplus_std': np.std(surpluses),
            'num_vehicles_mean': np.mean(vehicles),
            'num_vehicles_std': np.std(vehicles),
            'winner_count_mean': np.mean(winner_counts),
            'winner_count_std': np.std(winner_counts),
            'loading_ratio_mean':np.mean(loading_ratio),
            'loading_ratio_std':np.std(loading_ratio),
            'repetitions': len(theta_data)
        }
    return mean_results

def compute_xi(instance):
    """
    计算式 (20) 中的 xi_bar_i 和 xi_hat_i。

    xi_bar_i = ((v_prime_i + d_bar_i) * q_bar_i) / 2

    xi_hat_i = (
        (v_prime_i + d_bar_i) * q_hat_i
        + d_hat_i * q_bar_i
        - d_hat_i * q_hat_i
    ) / 2
    """
    n = instance['n']
    v_prime = instance['v_prime']
    q_bar = instance['q_bar']
    q_hat = instance['q_hat']
    d_bar = instance['d_bar']
    d_hat = instance['d_hat']

    xi_bar = {}
    xi_hat = {}

    for i in range(1, n + 1):
        xi_bar[i] = ((v_prime[i] + d_bar[i]) * q_bar[i]) / 2

        xi_hat[i] = (
            (v_prime[i] + d_bar[i]) * q_hat[i]
            + d_hat[i] * q_bar[i]
            - d_hat[i] * q_hat[i]
        ) / 2

    return xi_bar, xi_hat

def solve_robust_rawcp_EE_RP(instance, theta=0.5,time_limit=600,actual_demand_seed=None):
    # ========== 初始化参数 ==========
    n = instance['n']
    t = instance['t']
    v = instance['v']
    e = instance['e']
    b = instance['b']
    v_prime = instance['v_prime']
    q_bar = instance['q_bar']
    q_hat = instance['q_hat']
    q_tilde = instance['q_tilde']
    fleet_size = instance['fleet_size']
    capacity = instance['capacity']
    bid_ratio_min = instance['bid_ratio_min']
    bid_ratio_max = instance['bid_ratio_max']
    
    gamma = int(np.ceil(theta * n))
    
    xi_bar, xi_hat = compute_xi(instance)
    
    # ========== 求解问题 ==========
    start_time = time.time()
    # 创建模型
    env = cp.Envr()
    model = env.createModel(f"rawcp_problem")
    model.setParam(COPT.Param.TimeLimit, time_limit)

    # 决策变量 x_ij, y_i, sigma
    x = {}
    for i in range(n + 1):
        for j in range(n + 1):
            x[i, j] = model.addVar(vtype=COPT.BINARY, name=f"x_{i}_{j}")
    y = {}
    for i in range(1, n + 1):
        y[i] = model.addVar(lb=0, vtype=COPT.CONTINUOUS, name=f"y_{i}")

    sigma = model.addVar(lb=0, vtype=COPT.CONTINUOUS, name=f"sigma")
    
    c = {}
    for i in range(n + 1):
        c[i] = model.addVar(lb=0, ub=capacity, vtype=COPT.CONTINUOUS, name=f"c_{i}")

    # ========== 约束条件 ==========
    # for i in range(n + 1):
    #     model.addConstr(x[i, i] == 0)
    
    # 目标函数(20)的对偶约束
    for i in range(1, n + 1):  #i\in N
        s_i = sum(x[i, j] for j in range(n + 1))   #j \in N_0
        model.addConstr(
            y[i] + sigma >= xi_hat[i] * s_i,
            f"budget_uncertainty_{i}"
        )
        
    # 约束 (2): 每个shipper最多被服务一次
    for i in range(1,n + 1):
        sum_x = 0
        for j in range(n + 1):
            # if j != i:
            sum_x += x[i, j]
        model.addConstr(sum_x <= 1, f"serve_at_most_once_{i}")
    
    # 约束 (3): 流量守恒
    for i in range(n + 1):
        inflow = 0
        outflow = 0
        for j in range(n + 1):
            # if j != i:
            outflow += x[i, j]
            inflow += x[j, i]
        model.addConstr(outflow - inflow == 0, f"flow_conservation_{i}")

    # 约束 (10): 容量约束
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            # if i != j:
            model.addConstr(
                q_bar[j] + q_hat[j] * x[i, j] <= c[j] - c[i] + capacity * (1 - x[i, j]),
                f"capacity_route_{i}_{j}"
            )

    # 约束 (11): 起点约束
    for i in range(1, n + 1):  # i 是 shipper 索引 0..n-1
        model.addConstr(q_bar[i] + q_hat[i] * x[0, i] <= c[i],f"capacity_start_{i}")
        model.addConstr(c[i] <= capacity, f"capacity_ub_{i}")
    
    # 约束 (6): 车队规模约束
    sum_start = 0
    for i in range(1, n + 1):
        sum_start += x[0, i]
    model.addConstr(sum_start <= fleet_size, "fleet_size")
    
    # c_0 = 0
    model.addConstr(c[0] == 0, "c0")

    # 构建目标函数  (20)
    obj = 0

    # sum t_ij x_ij
    for i in range(n + 1):
        for j in range(n + 1):
            obj += t[i, j] * x[i, j]
    
    # - sum xi_bar_i s_i
    for i in range(1, n + 1):
        s_i = sum(x[i, j] for j in range(n + 1))
        obj -= xi_bar[i] * s_i
    
    # + Gamma sigma + sum y_i
    obj += gamma * sigma
    for i in range(1, n + 1):
        obj += y[i]
    
    model.setObjective(obj, sense=COPT.MINIMIZE)


    # 求解
    model.setParam(COPT.Param.Logging,0)   #取消显示求解中间过程
    model.write("debug_model.lp")
    model.solve()

    if model.Status==COPT.OPTIMAL or model.Status in [COPT.TIMEOUT, COPT.NODELIMIT, COPT.INTERRUPTED]:
        print("--- 路线详情 ---")
        for (i, j), var in x.items():
            if var.x > 0.5:
                print(f"车辆行驶: {i} -> {j}")
        for i in range(n + 1):
            print(f"点 {i} 的累计载重变量 c[{i}]: {c[i].x}")
            
        obj_val = model.objval
        x_sol = {}
        for i in range(n + 1):
            for j in range(n + 1):
                # if i != j:
                x_sol[i, j] = x[i, j].x
                    
        winners = []
        
        for i in range(1, n + 1):
            # 只要节点 i 有出边到任何节点（0 到 n），说明 i 被访问了
            is_served = False
            for j in range(n + 1):
                if i != j and x_sol.get((i, j), 0) > 0.5:
                    is_served = True
                    break
            if is_served:
                winners.append(i)
        print(f'winners:{winners}')
        
        return {
            'obj_val': obj_val,
            'winners': winners,
            'b': b,
            'v': v,
            'q_tilde': q_tilde,
            'x_sol': x_sol,
            'status': model.status
        }
    else:
        return {
            'obj_val': np.inf,
            'winners': [],
            'x_sol': None,
            'status': model.status
        }



def print_mean_results(mean_results):
    """
    打印均值结果表格
    """
    print("\n" + "="*100)
    print("实验结果均值汇总")
    print("="*100)
    print(f"{'Theta':<8} {'平台收益':<20} {'社会福利':<20} {'代理剩余':<20} {'车辆数':<15} {'中标数':<10}")
    print(f"{'':<8} {'均值±标准差':<20} {'均值±标准差':<20} {'均值±标准差':<20} {'均值±标准差':<15} {'均值±标准差':<10}")
    print("-"*100)
    
    for theta in sorted(mean_results.keys()):
        r = mean_results[theta]
        print(f"{theta:<8.1f} "
              f"{r['platform_revenue_mean']:>10.2f}±{r['platform_revenue_std']:<8.2f} "
              f"{r['social_welfare_mean']:>10.2f}±{r['social_welfare_std']:<8.2f} "
              f"{r['agent_surplus_mean']:>10.2f}±{r['agent_surplus_std']:<8.2f} "
              f"{r['num_vehicles_mean']:>6.2f}±{r['num_vehicles_std']:<6.2f}   "
              f"{r['winner_count_mean']:>6.2f}±{r['winner_count_std']:<6.2f}")
    
    print("="*100)


def solve_robust_rawcp(instance, theta=0.5,time_limit=600,actual_demand_seed=None):
    # ========== 初始化参数 ==========
    n = instance['n']
    t = instance['t']
    v = instance['v']
    e = instance['e']
    b = instance['b']
    v_prime = instance['v_prime']
    q_bar = instance['q_bar']
    q_hat = instance['q_hat']
    q_tilde = instance['q_tilde']
    fleet_size = instance['fleet_size']
    capacity = instance['capacity']
    bid_ratio_min = instance['bid_ratio_min']
    bid_ratio_max = instance['bid_ratio_max']
    
    gamma = int(np.ceil(theta * n))

    # ========== 求解问题 ==========
    start_time = time.time()
    # 创建模型
    env = cp.Envr()
    model = env.createModel(f"rawcp_problem")
    model.setParam(COPT.Param.TimeLimit, time_limit)

    # 决策变量 x_ij, y_i, sigma
    x = {}
    for i in range(n + 1):
        for j in range(n + 1):
            x[i, j] = model.addVar(vtype=COPT.BINARY, name=f"x_{i}_{j}")
    y = {}
    for i in range(1, n + 1):
        y[i] = model.addVar(lb=0, vtype=COPT.CONTINUOUS, name=f"y_{i}")

    sigma = model.addVar(lb=0, vtype=COPT.CONTINUOUS, name=f"sigma")
    
    c = {}
    for i in range(n + 1):
        c[i] = model.addVar(lb=0, ub=capacity, vtype=COPT.CONTINUOUS, name=f"c_{i}")

    # ========== 约束条件 ==========
    # for i in range(n + 1):
    #     model.addConstr(x[i, i] == 0)
    
    # 目标函数(14)下面的第一个约束
    for i in range(1, n + 1):
        sum_x = 0
        for j in range(n + 1):
            sum_x += x[i,j]
        model.addConstr(y[i] + sigma >= v_prime[i] * q_hat[i] * sum_x, f"y_constraint_{i}")
        
    # 约束 (2): 每个shipper最多被服务一次
    for i in range(1,n + 1):
        sum_x = 0
        for j in range(n + 1):
            # if j != i:
            sum_x += x[i, j]
        model.addConstr(sum_x <= 1, f"serve_at_most_once_{i}")
    
    # 约束 (3): 流量守恒
    for i in range(n + 1):
        inflow = 0
        outflow = 0
        for j in range(n + 1):
            # if j != i:
            outflow += x[i, j]
            inflow += x[j, i]
        model.addConstr(outflow - inflow == 0, f"flow_conservation_{i}")

    # 约束 (10): 容量约束
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            # if i != j:
            model.addConstr(
                q_bar[j] + q_hat[j] * x[i, j] <= c[j] - c[i] + capacity * (1 - x[i, j]),
                f"capacity_route_{i}_{j}"
            )

    # 约束 (11): 起点约束
    for i in range(1, n + 1):  # i 是 shipper 索引 0..n-1
        model.addConstr(q_bar[i] + q_hat[i] * x[0, i] <= c[i],f"capacity_start_{i}")
        model.addConstr(c[i] <= capacity, f"capacity_ub_{i}")
    
    # 约束 (6): 车队规模约束
    sum_start = 0
    for i in range(1, n + 1):
        sum_start += x[0, i]
    model.addConstr(sum_start <= fleet_size, "fleet_size")
    
    # c_0 = 0
    model.addConstr(c[0] == 0, "c0")

    # 构建目标函数  (14)
    # 第一部分: sum(t_ij * x_ij)
    obj = 0
    for i in range(0, n + 1):
        for j in range(0, n + 1):
            obj += t[i, j] * x[i, j]
                
    # 第二部分：- sum(v'_i * q_bar_i * (是否被服务))
    for i in range(1, n + 1):
        is_served = sum(x[i, j] for j in range(n + 1))
        obj -= v_prime[i] * q_bar[i] * is_served
    
    # 第三部分
    obj += gamma * sigma

    # 第四部分
    for i in range(1, n + 1):
        obj += y[i]
    model.setObjective(obj, sense=COPT.MINIMIZE)

    # 求解
    model.setParam(COPT.Param.Logging,0)   #取消显示求解中间过程
    model.write("debug_model.lp")
    model.solve()

    if model.Status==COPT.OPTIMAL or model.Status in [COPT.TIMEOUT, COPT.NODELIMIT, COPT.INTERRUPTED]:
        print("--- 路线详情 ---")
        for (i, j), var in x.items():
            if var.x > 0.5:
                print(f"车辆行驶: {i} -> {j}")
        for i in range(n + 1):
            print(f"点 {i} 的累计载重变量 c[{i}]: {c[i].x}")
            
        obj_val = model.objval
        x_sol = {}
        for i in range(n + 1):
            for j in range(n + 1):
                # if i != j:
                x_sol[i, j] = x[i, j].x
                    
        winners = []
        
        for i in range(1, n + 1):
            # 只要节点 i 有出边到任何节点（0 到 n），说明 i 被访问了
            is_served = False
            for j in range(n + 1):
                if i != j and x_sol.get((i, j), 0) > 0.5:
                    is_served = True
                    break
            if is_served:
                winners.append(i)
        print(f'winners:{winners}')
        
        return {
            'obj_val': obj_val,
            'winners': winners,
            'b': b,
            'v': v,
            'q_tilde': q_tilde,
            'x_sol': x_sol,
            'status': model.status
        }
    else:
        return {
            'obj_val': np.inf,
            'winners': [],
            'x_sol': None,
            'status': model.status
        }

def plot_comparison_by_fleet_size(all_results_dict, save_path=None):
    """
    比较不同车队规模下的实验结果
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    markers = ['o', 's', '^', 'd', 'v']

    # 用来收集统一图例
    handles = []
    labels = []
    
    for idx, (fleet_size, mean_results) in enumerate(sorted(all_results_dict.items())):
        thetas = sorted(mean_results.keys())
        welfare_means = [mean_results[t]['social_welfare_mean'] for t in thetas]
        revenue_means = [mean_results[t]['platform_revenue_mean'] for t in thetas]
        surplus_means = [mean_results[t]['agent_surplus_mean'] for t in thetas]
        loadrate_means = [mean_results[t]['loading_ratio_mean'] for t in thetas]
        
        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]
        label = f'Fleet={fleet_size}'
        
        line, = axes[0].plot(thetas, welfare_means, marker=marker, color=color, 
                    linewidth=2, markersize=6, label=label)
        axes[0].set_xlabel('Theta', fontsize=12)
        axes[0].set_ylabel('Social Welfare', fontsize=12)
        axes[0].grid(True, alpha=0.3)
        
        # 只从第一个子图收集图例元素
        handles.append(line)
        labels.append(label)
        
        axes[1].plot(thetas, revenue_means, marker=marker, color=color, 
                    linewidth=2, markersize=6, label=label)
        axes[1].set_xlabel('Theta', fontsize=12)
        axes[1].set_ylabel('Platform Revenue', fontsize=12)
        axes[1].grid(True, alpha=0.3)
        
        axes[2].plot(thetas, surplus_means, marker=marker, color=color, 
                    linewidth=2, markersize=6, label=label)
        axes[2].set_xlabel('Theta', fontsize=12)
        axes[2].set_ylabel('Agent Profit', fontsize=12)
        axes[2].grid(True, alpha=0.3)

        # axes[3].plot(thetas, loadrate_means, marker=marker, color=color, 
        #             linewidth=2, markersize=6, label=label)
        # axes[3].set_xlabel('Theta', fontsize=12)
        # axes[3].set_ylabel('Loading Rate', fontsize=12)
        # axes[3].grid(True, alpha=0.3)

    # 整张图的大标题
    fig.suptitle(
        'Comparison of EE-Auction Results by Fleet Size',
        fontsize=14,
        y=0.98
    )

    # 整张图共用一个图例，放在总标题和子图之间
    fig.legend(
        handles,
        labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.91),
        ncol=len(labels),
        fontsize=11,
        frameon=False
    )

    # 给总标题和图例留空间
    plt.tight_layout(rect=[0, 0, 1, 0.84])
    # plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图片已保存到: {save_path}")
    else:
        plt.show()
    
    return fig, axes

#===============================================================列生成==================================

def get_sigma_candidates(instance):
    """
    生成列生成外层枚举的 sigma 候选值。

    对于预算不确定集：
        min Gamma * sigma + sum_i y_i
        s.t. y_i + sigma >= v'_i q_hat_i s_i
             y_i >= 0, sigma >= 0

    sigma 的最优值只需要在 breakpoints:
        0 或 v'_i q_hat_i
    中枚举。
    """

    n = instance['n']
    v_prime = instance['v_prime']
    q_hat = instance['q_hat']

    sigma_candidates = [0.0]

    for i in range(1, n + 1):
        sigma_candidates.append(float(v_prime[i] * q_hat[i]))

    # 去重并排序
    sigma_candidates = sorted(set(sigma_candidates))

    return sigma_candidates

def compute_route_cost(route, t):
    """
    计算一条 route 的运输成本。
    
    route 例如:
        [0, 3, 5, 0]
    
    返回:
        t[0,3] + t[3,5] + t[5,0]
    """
    cost = 0.0

    for k in range(len(route) - 1):
        i = route[k]
        j = route[k + 1]
        cost += t[i, j]

    return cost


def route_to_cycle(route, instance):
    """
    把 route 转成 RMP 里使用的 cycle/column 格式。

    返回的 cycle 包含：
        route: 原始路径
        omega: omega[i] = 1 表示该 cycle 访问 shipper i
        cost: T_o，该 route 的运输成本
        arcs: 路径上的 arc，用于最后还原 x_sol
    """
    n = instance['n']
    t = instance['t']

    omega = {}

    for i in range(1, n + 1):
        omega[i] = 0

    for node in route:
        if 1 <= node <= n:
            omega[node] = 1

    arcs = []

    for k in range(len(route) - 1):
        arcs.append((route[k], route[k + 1]))

    cycle = {
        'route': route,
        'omega': omega,
        'cost': compute_route_cost(route, t),
        'arcs': arcs
    }

    return cycle


def generate_initial_cycles(instance):
    """
    生成列生成初始 cycles O。
    初始列采用单客户 route:
        0 -> i -> 0

    如果 shipper i 的 worst-case demand:
        q_bar[i] + q_hat[i]
    不超过车辆容量 capacity，则这条 route 可行。

    返回:
        cycles: list[dict]
    """
    n = instance['n']
    q_bar = instance['q_bar']
    q_hat = instance['q_hat']
    capacity = instance['capacity']

    cycles = []

    for i in range(1, n + 1):
        worst_case_load = q_bar[i] + q_hat[i]

        if worst_case_load <= capacity:
            route = [0, i, 0]
            cycle = route_to_cycle(route, instance)
            cycles.append(cycle)

    return cycles

def get_constr_pi(constr):
    """
    读取约束的对偶价格 Pi。

    COPT 里一般是 constr.Pi。
    这里写成函数，是为了兼容不同版本。
    """
    
    try:
        return constr.Pi
    except Exception:
        try:
            return constr.getInfo("Pi")
        except Exception:
            return 0.0

def compute_node_reward(instance, sigma_value):
    """
    计算 master problem 目标函数中每个 shipper i 的收益系数。

    对应公式 (23) 里面的：

        v'_i q_bar_i - max{v'_i q_hat_i - sigma, 0}

    返回:
        reward[i]
    """
    n = instance['n']
    v_prime = instance['v_prime']
    q_bar = instance['q_bar']
    q_hat = instance['q_hat']

    reward = {}

    for i in range(1, n + 1):
        reward[i] = (
            v_prime[i] * q_bar[i]
            - max(v_prime[i] * q_hat[i] - sigma_value, 0)
        )

    return reward

def compute_reduced_node_profit(instance, sigma_value, mu):
    """
    计算 pricing subproblem 中的 reduced node profit:

        r_i = v'_i q_bar_i - max{v'_i q_hat_i - sigma, 0} - mu_i

    对 depot 0，令 r_0 = 0。
    """
    n = instance['n']

    reward = compute_node_reward(instance, sigma_value)

    reduced_node_profit = {0: 0.0}

    for i in range(1, n + 1):
        reduced_node_profit[i] = reward[i] - mu[i]

    return reduced_node_profit

def solve_RMP(cycles, instance, sigma_value, gamma, time_limit=600, binary=False):
    """
    解 Restricted Master Problem，对应论文里的 (23)-(25)。

    Parameters
    ----------
    cycles:
        当前已有的 route/cycle 列表。
        每个 cycle 形如：
            {
                'route': [0, i, j, 0],
                'omega': {1:0/1, ..., n:0/1},
                'cost': T_o,
                'arcs': [(0,i), (i,j), (j,0)]
            }

    instance:
        原始 instance 字典。

    sigma_value:
        当前固定的 sigma 值。

    gamma:
        Gamma = ceil(theta * n)

    time_limit:
        COPT 求解时间限制。

    binary:
        False: 解 LP relaxation，用来读对偶价格。
        True: 解整数 master，用来得到最终选中的 cycles。

    Returns
    -------
    {
        'obj_val': obj_val,
        'chi_sol': chi_sol,
        'mu': mu,
        'mu_fleet': mu_fleet,
        'status': status
    }
    """

    n = instance['n']
    fleet_size = instance['fleet_size']

    reward = compute_node_reward(instance, sigma_value)

    # ========== 创建模型 ==========
    env = cp.Envr()
    model = env.createModel("RMP")
    model.setParam(COPT.Param.TimeLimit, time_limit)
    model.setParam(COPT.Param.Logging, 0)

    # ========== 决策变量 chi_o ==========
    chi = {}

    for o in range(len(cycles)):
        if binary:
            # 最终 master 用 0-1 变量
            chi[o] = model.addVar(vtype=COPT.BINARY, name=f"chi_{o}")
        else:
            # RMP 用 LP relaxation，才能读取对偶价格
            chi[o] = model.addVar(lb=0, vtype=COPT.CONTINUOUS, name=f"chi_{o}")

    # ========== 目标函数 (23) ==========
    # max sum_o chi_o * (
    #       sum_i omega_io * [v'_i q_bar_i - max{v'_i q_hat_i - sigma, 0}]
    #       - T_o
    #     )
    #     - gamma * sigma
    obj = 0

    for o, cycle in enumerate(cycles):
        cycle_value = 0

        for i in range(1, n + 1):
            cycle_value += cycle['omega'][i] * reward[i]

        cycle_profit = cycle_value - cycle['cost']

        obj += chi[o] * cycle_profit

    # 这是固定 sigma 下的常数项。
    # 对当前 RMP 的列选择没有影响，但影响 obj_val。
    obj -= gamma * sigma_value

    model.setObjective(obj, sense=COPT.MAXIMIZE)

    # ========== 约束 (24): 每个 shipper 最多被访问一次 ==========
    cover_constraints = {}

    for i in range(1, n + 1):
        cover_constraints[i] = model.addConstr(
            sum(chi[o] * cycles[o]['omega'][i] for o in range(len(cycles))) <= 1,
            name=f"cover_{i}"
        )

    # ========== 约束 (25): 车队规模约束 ==========
    fleet_constraint = model.addConstr(
        sum(chi[o] for o in range(len(cycles))) <= fleet_size,
        name="fleet_size"
    )

    # ========== 求解 ==========
    model.solve()

    status = model.status

    good_status = [
        COPT.OPTIMAL,
        COPT.TIMEOUT,
        COPT.NODELIMIT,
        COPT.INTERRUPTED
    ]

    # ========== 读取 chi 解 ==========
    chi_sol = {}

    if model.Status in good_status:
        obj_val = model.objval

        for o in range(len(cycles)):
            chi_sol[o] = chi[o].x
    else:
        obj_val = -np.inf

        for o in range(len(cycles)):
            chi_sol[o] = 0.0

    # ========== 读取对偶价格 ==========
    # 只有 LP relaxation 才有 dual prices。
    # binary=True 时不读取 dual。
    mu = {}
    mu_fleet = 0.0

    if not binary and model.Status in good_status:
        for i in range(1, n + 1):
            mu[i] = get_constr_pi(cover_constraints[i])

        mu_fleet = get_constr_pi(fleet_constraint)
    else:
        for i in range(1, n + 1):
            mu[i] = 0.0

        mu_fleet = 0.0

    return {
        'obj_val': obj_val,
        'chi_sol': chi_sol,
        'mu': mu,
        'mu_fleet': mu_fleet,
        'status': status
    }

def extract_route_from_x_sol(x_sol, n):
    """
    从 pricing subproblem 的 x_sol 中恢复 route。

    x_sol:
        dict, key=(i,j), value=0/1

    返回:
        route，例如 [0, 3, 5, 2, 0]
        如果没有找到合法 route，则返回 None。
    """

    successor = {}

    for (i, j), value in x_sol.items():
        if value > 0.5:
            successor[i] = j

    # 必须从 depot 0 出发
    if 0 not in successor:
        return None

    route = [0]
    current = 0
    visited = set([0])

    while True:
        next_node = successor.get(current, None)

        if next_node is None:
            return None

        route.append(next_node)

        # 回到 depot，route 完成
        if next_node == 0:
            break

        # 防止子环
        if next_node in visited:
            return None

        visited.add(next_node)
        current = next_node

        if len(route) > n + 2:
            return None

    # route 至少要是 0 -> i -> 0
    if len(route) <= 2:
        return None

    return route

def solve_pricing_subproblem(instance, sigma_value, mu, mu_fleet, time_limit=600):
    """
    解 pricing subproblem，对应公式 (27)。

    Parameters
    ----------
    instance:
        原始数据 instance。

    sigma_value:
        当前固定的 sigma。

    mu:
        RMP 中覆盖约束的对偶价格:
            mu[i], i=1,...,n

    mu_fleet:
        RMP 中车辆数量约束的对偶价格。

    time_limit:
        COPT 时间限制。

    Returns
    -------
    {
        'cycle': cycle,
        'reduced_profit': reduced_profit,
        'status': status
    }

    如果 reduced_profit > 0:
        cycle 是新生成的列。

    如果 reduced_profit <= 0:
        没有 improving column。
    """

    n = instance['n']
    t = instance['t']
    q_bar = instance['q_bar']
    q_hat = instance['q_hat']
    capacity = instance['capacity']

    # reward = compute_node_reward(instance, sigma_value)
    reduced_node_profit = compute_reduced_node_profit(
    instance=instance,
    sigma_value=sigma_value,
    mu=mu
)

    # ========== 创建模型 ==========
    env = cp.Envr()
    model = env.createModel("pricing_subproblem")
    model.setParam(COPT.Param.TimeLimit, time_limit)
    model.setParam(COPT.Param.Logging, 0)

    # ========== 决策变量 x_ij ==========
    x = {}

    for i in range(n + 1):
        for j in range(n + 1):
            x[i, j] = model.addVar(vtype=COPT.BINARY, name=f"x_{i}_{j}")

    # ========== 容量辅助变量 c_i ==========
    c = {}

    for i in range(n + 1):
        c[i] = model.addVar(lb=0, ub=capacity, vtype=COPT.CONTINUOUS, name=f"c_{i}")

    # ========== 禁止自环 ==========
    for i in range(n + 1):
        model.addConstr(x[i, i] == 0, name=f"no_self_loop_{i}")

    # ========== pricing route 从 depot 出发一次 ==========
    model.addConstr(
        sum(x[0, j] for j in range(1, n + 1)) == 1,
        name="start_from_depot"
    )

    # ========== pricing route 回 depot 一次 ==========
    model.addConstr(
        sum(x[i, 0] for i in range(1, n + 1)) == 1,
        name="return_to_depot"
    )

    # ========== 每个 shipper 最多访问一次 ==========
    for i in range(1, n + 1):
        model.addConstr(
            sum(x[i, j] for j in range(n + 1)) <= 1,
            name=f"serve_at_most_once_{i}"
        )

    # ========== 流量守恒 ==========
    for i in range(1, n + 1):
        outflow = sum(x[i, j] for j in range(n + 1))
        inflow = sum(x[j, i] for j in range(n + 1))

        model.addConstr(
            outflow - inflow == 0,
            name=f"flow_conservation_{i}"
        )

    # ========== 容量约束 ==========
    # 和你原 solve_robust_rawcp 中的容量约束保持一致：
    # q_bar[j] + q_hat[j] * x[i,j]
    #     <= c[j] - c[i] + capacity * (1 - x[i,j])
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            model.addConstr(
                q_bar[j] + q_hat[j] * x[i, j]
                <= c[j] - c[i] + capacity * (1 - x[i, j]),
                name=f"capacity_route_{i}_{j}"
            )

    # depot 出发时的容量
    for i in range(1, n + 1):
        model.addConstr(
            q_bar[i] + q_hat[i] * x[0, i] <= c[i],
            name=f"capacity_start_{i}"
        )

    model.addConstr(c[0] == 0, name="c0")

    # ========== 目标函数：reduced profit ==========
    #
    # pricing 要找：
    #
    # max [
    #     sum_i omega_i * reward_i
    #     - sum_ij t_ij x_ij
    #     - sum_i mu_i omega_i
    #     - mu_fleet
    # ]
    #
    # 其中 omega_i = sum_j x[i,j]
    #
    # 如果 reduced_profit > 0，说明找到了 improving column。
    obj = 0

    # 化简后的 reduced cost:
    # max sum_{i,j} (r_i - t_ij) x_ij - mu_fleet
    for i in range(n + 1):
        for j in range(n + 1):
            obj += (reduced_node_profit[i] - t[i, j]) * x[i, j]
    
    # fleet size 约束对应的对偶价格
    obj -= mu_fleet
    
    model.setObjective(obj, sense=COPT.MAXIMIZE)

    
    # obj = 0

    # # 节点收益 - cover dual price
    # for i in range(1, n + 1):
    #     omega_i = sum(x[i, j] for j in range(n + 1))
    #     obj += (reward[i] - mu[i]) * omega_i

    # # 运输成本
    # for i in range(n + 1):
    #     for j in range(n + 1):
    #         obj -= t[i, j] * x[i, j]

    # # fleet size 约束的 dual price
    # obj -= mu_fleet

    # model.setObjective(obj, sense=COPT.MAXIMIZE)

    # ========== 求解 ==========
    model.solve()

    status = model.status

    good_status = [
        COPT.OPTIMAL,
        COPT.TIMEOUT,
        COPT.NODELIMIT,
        COPT.INTERRUPTED
    ]

    if model.Status not in good_status:
        return {
            'cycle': None,
            'reduced_profit': -np.inf,
            'status': status
        }

    # ========== 读取 x 解 ==========
    x_sol = {}

    for i in range(n + 1):
        for j in range(n + 1):
            x_sol[i, j] = x[i, j].x

    # ========== 从 x_sol 恢复 route ==========
    route = extract_route_from_x_sol(x_sol, n)

    if route is None:
        return {
            'cycle': None,
            'reduced_profit': -np.inf,
            'status': status
        }

    # ========== route 转成 RMP 需要的 cycle 格式 ==========
    cycle = route_to_cycle(route, instance)

    return {
        'cycle': cycle,
        'reduced_profit': model.objval,
        'status': status
    }

# def solve_robust_rawcp_CG(instance, theta=0.5, time_limit=600, actual_demand_seed=None):
#     # 总函数，输入输出和原 solve_robust_rawcp 一样
#     """
#     对外总函数：
#     输入输出保持和 solve_robust_rawcp 一致。
#     """

#     n = instance['n']
#     b = instance['b']
#     v = instance['v']
#     q_tilde = instance['q_tilde']

#     gamma = int(np.ceil(theta * n))

#     best_obj = np.inf
#     best_result = None

#     sigma_candidates = get_sigma_candidates(instance)
#     sigma_candidates = sigma_candidates[:5]

#     for sigma_value in sigma_candidates:

#         cycles = generate_initial_cycles(instance)

#         while True:
#             # 1. 解 RMP，得到当前 master 的解和对偶价格
#             rmp_result = solve_RMP(
#                 cycles=cycles,
#                 instance=instance,
#                 sigma_value=sigma_value,
#                 gamma=gamma,
#                 binary=False
#             )

#             mu = rmp_result['mu']
#             mu_fleet = rmp_result['mu_fleet']

#             # 2. 用对偶价格解 pricing subproblem
#             pricing_result = solve_pricing_subproblem(
#                 instance=instance,
#                 sigma_value=sigma_value,
#                 mu=mu,
#                 mu_fleet=mu_fleet
#             )

#             # 3. 如果没有正 reduced profit，停止列生成
#             if pricing_result['reduced_profit'] <= 1e-6:
#                 break

#             # 4. 否则加入新 cycle
#             cycles.append(pricing_result['cycle'])

#         # 5. 当前 sigma 下，用最终 cycles 解整数 master
#         final_result = solve_RMP(
#             cycles=cycles,
#             instance=instance,
#             sigma_value=sigma_value,
#             gamma=gamma,
#             binary=True
#         )

#         # master 是 max profit，原 compact 是 min cost - value
#         obj_val = -final_result['obj_val']

#         if obj_val < best_obj:
#             best_obj = obj_val
#             best_result = {
#                 'cycles': cycles,
#                 'final_result': final_result,
#                 'sigma_value': sigma_value
#             }

#     # 6. 把列生成结果转回原函数的 x_sol 和 winners
#     x_sol = build_x_sol_from_cycles(
#         cycles=best_result['cycles'],
#         chi_sol=best_result['final_result']['chi_sol'],
#         n=n
#     )

#     winners = extract_winners_from_x_sol(x_sol, n)

#     return {
#         'obj_val': best_obj,
#         'winners': winners,
#         'b': b,
#         'v': v,
#         'q_tilde': q_tilde,
#         'x_sol': x_sol,
#         'status': best_result['final_result']['status']
#     }

def solve_robust_rawcp_CG(
    instance,
    theta=0.5,
    time_limit=600,
    actual_demand_seed=None,
    max_iter=20,
    pricing_time_limit=10,
    sigma_mode="single",
    verbose=False
):
    """
    列生成总函数：
    输入输出和原 solve_robust_rawcp 一致。

    加速参数：
        max_iter: 每个 sigma 最多 column generation 迭代次数
        pricing_time_limit: 每次 pricing subproblem 的时间限制
        sigma_mode:
            "single"  只跑 sigma=0，最快，适合调试和小规模
            "middle"  只跑中间一个 sigma
            "first5"  跑前 5 个 sigma
            "all"     跑所有 sigma，最完整但最慢
        verbose: 是否打印中间过程
    """

    n = instance['n']
    b = instance['b']
    v = instance['v']
    q_tilde = instance['q_tilde']

    gamma = int(np.ceil(theta * n))

    best_obj = np.inf
    best_result = None

    start_time = time.perf_counter()

    # ========== 1. 选择 sigma candidates ==========
    sigma_candidates_all = get_sigma_candidates(instance)

    if sigma_mode == "all":
        sigma_candidates = sigma_candidates_all
    elif sigma_mode == "first5":
        sigma_candidates = sigma_candidates_all[:5]
    elif sigma_mode == "middle":
        sigma_candidates = [sigma_candidates_all[len(sigma_candidates_all) // 2]]
    else:
        sigma_candidates = [0.0]

    # ========== 2. 外层枚举 sigma ==========
    for sigma_value in sigma_candidates:

        elapsed = time.perf_counter() - start_time
        if elapsed >= time_limit:
            break

        cycles = generate_initial_cycles(instance)

        # 防止重复加入同一个 route
        route_set = set(tuple(cycle['route']) for cycle in cycles)

        if verbose:
            print(f"\nSigma = {sigma_value}, initial columns = {len(cycles)}")

        # ========== 3. Column generation loop ==========
        for iteration in range(max_iter):

            elapsed = time.perf_counter() - start_time
            remaining_time = max(time_limit - elapsed, 1)

            if remaining_time <= 1:
                break

            # 3.1 解 RMP，得到 dual prices
            rmp_result = solve_RMP(
                cycles=cycles,
                instance=instance,
                sigma_value=sigma_value,
                gamma=gamma,
                time_limit=remaining_time,
                binary=False
            )

            mu = rmp_result['mu']
            mu_fleet = rmp_result['mu_fleet']

            # 3.2 解 pricing subproblem
            current_pricing_time = min(pricing_time_limit, remaining_time)

            pricing_result = solve_pricing_subproblem(
                instance=instance,
                sigma_value=sigma_value,
                mu=mu,
                mu_fleet=mu_fleet,
                time_limit=current_pricing_time
            )

            reduced_profit = pricing_result['reduced_profit']
            new_cycle = pricing_result['cycle']

            if verbose:
                print(
                    f"iter={iteration}, "
                    f"RMP obj={rmp_result['obj_val']:.4f}, "
                    f"pricing RP={reduced_profit:.4f}, "
                    f"columns={len(cycles)}"
                )

            # 3.3 如果没有正 reduced profit，停止列生成
            if new_cycle is None or reduced_profit <= 1e-6:
                break

            # 3.4 防止重复 route
            route_key = tuple(new_cycle['route'])

            if route_key in route_set:
                if verbose:
                    print("Duplicate route found, stop current sigma.")
                break

            # 3.5 加入新 column
            cycles.append(new_cycle)
            route_set.add(route_key)

        # ========== 4. 当前 sigma 下，用最终 cycles 解整数 master ==========
        elapsed = time.perf_counter() - start_time
        remaining_time = max(time_limit - elapsed, 1)

        final_result = solve_RMP(
            cycles=cycles,
            instance=instance,
            sigma_value=sigma_value,
            gamma=gamma,
            time_limit=remaining_time,
            binary=True
        )

        # master 是 max profit，原 compact 是 min cost - value
        obj_val = -final_result['obj_val']

        if verbose:
            print(
                f"Final sigma={sigma_value}, "
                f"profit={final_result['obj_val']:.4f}, "
                f"obj_val={obj_val:.4f}"
            )

        if obj_val < best_obj:
            best_obj = obj_val
            best_result = {
                'cycles': cycles,
                'final_result': final_result,
                'sigma_value': sigma_value
            }

    # ========== 5. 如果没有结果，返回空解 ==========
    if best_result is None:
        x_sol = {}
        for i in range(n + 1):
            for j in range(n + 1):
                x_sol[i, j] = 0.0

        return {
            'obj_val': np.inf,
            'winners': [],
            'b': b,
            'v': v,
            'q_tilde': q_tilde,
            'x_sol': x_sol,
            'status': None
        }

    # ========== 6. 把列生成结果转回原函数的 x_sol 和 winners ==========
    x_sol = build_x_sol_from_cycles(
        cycles=best_result['cycles'],
        chi_sol=best_result['final_result']['chi_sol'],
        n=n
    )

    winners = extract_winners_from_x_sol(x_sol, n)

    return {
        'obj_val': best_obj,
        'winners': winners,
        'b': b,
        'v': v,
        'q_tilde': q_tilde,
        'x_sol': x_sol,
        'status': best_result['final_result']['status']
    }



def build_x_sol_from_cycles(cycles, chi_sol, n):
    """
    把列生成最终选中的 cycles 还原成原 compact formulation 的 x_sol。

    Parameters
    ----------
    cycles:
        cycle 列表，每个 cycle 形如：
        {
            'route': [0, 3, 5, 0],
            'omega': {1:0, 2:0, 3:1, 4:0, 5:1},
            'cost': ...,
            'arcs': [(0,3), (3,5), (5,0)]
        }

    chi_sol:
        final master 的解，dict:
            chi_sol[o] = 0/1 或接近 0/1

    n:
        shipper 数量，不含 depot。

    Returns
    -------
    x_sol:
        dict, key=(i,j), value=0/1
        格式和原 solve_robust_rawcp 返回的 x_sol 一致。
    """

    # 先把所有 arc 初始化为 0
    x_sol = {}

    for i in range(n + 1):
        for j in range(n + 1):
            x_sol[i, j] = 0.0

    # 把被选中的 cycle 里的 arcs 设为 1
    for o, chi_value in chi_sol.items():
        if chi_value > 0.5:
            cycle = cycles[o]

            for i, j in cycle['arcs']:
                x_sol[i, j] = 1.0

    return x_sol

def extract_winners_from_x_sol(x_sol, n):
    """
    从 x_sol 中提取被服务的 shipper。

    逻辑和原 solve_robust_rawcp 里 winners 的提取方式保持一致：
    只要 shipper i 有一条出边 i -> j，并且 j != i，
    就认为 i 被服务。

    Parameters
    ----------
    x_sol:
        dict, key=(i,j), value=0/1

    n:
        shipper 数量，不含 depot。

    Returns
    -------
    winners:
        list[int]
    """

    winners = []

    for i in range(1, n + 1):
        is_served = False

        for j in range(n + 1):
            if i != j and x_sol.get((i, j), 0) > 0.5:
                is_served = True
                break

        if is_served:
            winners.append(i)

    return winners