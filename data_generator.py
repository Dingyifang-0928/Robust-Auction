import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import pickle

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """计算球面距离（公里）"""
    R = 6371
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * \
        np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def get_hk_transfer_stations() -> Dict:
    """
    香港7个废物转运站的实际数据
    """
    stations = {
        'NWNTTS': {
            'name': '新界西北废物转运站',
            'lon': 114.01,
            'lat': 22.43,
            'capacity': 1260,      # 日处理量（公吨）
            'region': '新界'
        },
        'STTS': {
            'name': '沙田废物转运站',
            'lon': 114.22,
            'lat': 22.39,
            'capacity': 1800,
            'region': '新界'
        },
        'OITF': {
            'name': '离岛废物转运设施',
            'lon': 113.94,
            'lat': 22.43,
            'capacity': 90,
            'region': '离岛'
        },
        'WKTS': {
            'name': '西九龙废物转运站',
            'lon': 114.15,
            'lat': 22.33,
            'capacity': 500,
            'region': '九龙'
        },
        'IWTS': {
            'name': '港岛西废物转运站',
            'lon': 114.13,
            'lat': 22.28,
            'capacity': 1100,
            'region': '港岛西'
        },
        'IETS': {
            'name': '港岛东废物转运站',
            'lon': 114.26,
            'lat': 22.27,
            'capacity': 1250,
            'region': '港岛东'
        },
        'NLTS': {
            'name': '北大屿山废物转运站',
            'lon': 114.01,
            'lat': 22.32,
            'capacity': 660,
            'region': '离岛'
        }
    }
    return stations

def get_depot() -> Dict:
    """新界西堆填区 (depot)"""
    return {
        'name': '新界西堆填区',
        'lon': 114.00,
        'lat': 22.45,
        'region': '新界西'
    }

def allocate_shippers_by_capacity(n: int, stations: Dict, seed: int = None) -> Dict:
    """根据处理量比例分配shipper数量"""
    if seed:
        np.random.seed(seed)
    
    capacities = {sid: s['capacity'] for sid, s in stations.items()}
    total_capacity = sum(capacities.values())
    
    allocations = {}
    remaining = n
    
    for sid, cap in capacities.items():
        proportion = cap / total_capacity
        allocated = int(np.floor(proportion * n))
        allocations[sid] = allocated
        remaining -= allocated
    
    # 分配剩余
    if remaining > 0:
        sorted_stations = sorted(capacities.items(), key=lambda x: x[1], reverse=True)
        for i in range(remaining):
            sid = sorted_stations[i % len(sorted_stations)][0]
            allocations[sid] += 1
    
    return allocations

def generate_shipper_q_bar(station_capacity: float, n_shippers: int, 
                           min_q: float = 100, max_q: float = 500) -> List[float]:
    """
    生成shipper需求，总和等于转运站处理量
    每个shipper需求控制在[min_q, max_q]范围内
    """
    if n_shippers == 0:
        return []
    
    if n_shippers == 1:
        return [station_capacity]
    
    # 如果容量太小，无法分配多个shipper
    if station_capacity < min_q * n_shippers:
        # 降低min_q或合并处理
        return [station_capacity / n_shippers] * n_shippers
    
    # 生成n-1个随机需求
    q_bars = []
    remaining = station_capacity
    
    for i in range(n_shippers - 1):
        # 剩余shipper的最小可能值
        min_possible = min_q
        # 剩余shipper的最大可能值
        max_possible = min(max_q, remaining - min_q * (n_shippers - i - 1))
        
        if max_possible < min_possible:
            # 调整分配
            q = min_q
        else:
            q = np.random.uniform(min_possible, max_possible)
        
        q_bars.append(q)
        remaining -= q
    
    q_bars.append(remaining)
    
    # 打乱顺序
    np.random.shuffle(q_bars)
    return q_bars

def generate_shipper_location(base_lat: float, base_lon: float, region: str,
                              offset_range: float = 0.02) -> Tuple[float, float]:
    """在转运站周围随机偏移生成shipper位置"""
    lat = base_lat + np.random.uniform(-offset_range, offset_range)
    lon = base_lon + np.random.uniform(-offset_range, offset_range)
    return lat, lon

def calculate_travel_cost(lat1: float, lon1: float, lat2: float, lon2: float,
                          region1: str, region2: str) -> float:
    """计算旅行成本（考虑香港实际交通）"""
    distance = haversine_distance(lat1, lon1, lat2, lon2)
    
    # 过海成本（港岛到九龙/新界）
    island_regions = ['港岛东', '港岛西']
    kowloon_regions = ['九龙']
    
    if (region1 in island_regions and region2 not in island_regions) or \
       (region2 in island_regions and region1 not in island_regions):
        distance *= 1.5
    # 离岛成本
    elif region1 == '离岛' or region2 == '离岛':
        distance *= 1.8
    
    return distance

def generate_full_instance(n: int, 
                          seed: int = None, 
                          offset_range: float = 0.02,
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
                          actual_demand_seed: int = None) -> Dict:                  
    """
    生成完整实例
    
    Parameters:
    -----------
    n: shipper数量
    seed: 随机种子
    offset_range: 位置偏移范围
    q_hat_range: 需求偏差范围 (min, max)
    d_bar_range: 名义参考价格范围 (min, max)
    d_hat_range: 参考价格偏差范围 (min, max)
    v_range: 真实价值范围 (min, max)
    fleet_size: 车队规模（车辆数）
    capacity: 单车容量
    q_bar_min: 基础需求最小值
    q_bar_max: 基础需求最大值
    bid_ratio_min:投标价值最小值
    bid_ratio_max:投标价值最大值
    e：投标价值调整系数
    Returns:
    --------
    instance: 实例字典
    """
    if seed:
        np.random.seed(seed)
    
    depot = get_depot()
    stations = get_hk_transfer_stations()
    
    # 分配shipper数量
    allocations = allocate_shippers_by_capacity(n, stations, seed)
    shippers = []
    
    for station_id, n_shippers in allocations.items():
        if n_shippers == 0:
            continue
        
        station = stations[station_id]
        
        # 生成需求
        q_bars = generate_shipper_q_bar(station['capacity'], n_shippers)
        
        
        for i in range(n_shippers):
            # 位置
            lat, lon = generate_shipper_location(
                station['lat'], station['lon'], station['region'], offset_range
            )
            
            shippers.append({
                'lat': lat,
                'lon': lon,
                'region': station['region'],
                'station_id': station_id,
                'q_bar': q_bars[i],
                'q_hat': np.random.uniform(q_hat_range[0], q_hat_range[1]),  # 需求偏差
                'v': np.random.uniform(v_range[0], v_range[1]),               # 真实价值
                'd_bar': np.random.uniform(d_bar_range[0], d_bar_range[1]),   # 名义参考价格
                'd_hat': np.random.uniform(d_hat_range[0], d_hat_range[1]),    # 参考价格偏差      
            })

    if actual_demand_seed is None:
        actual_demand_seed = 42
    
    q_tilde = generate_actual_demand(
        q_bar=np.array([s['q_bar'] for s in shippers]),
        q_hat=np.array([s['q_hat'] for s in shippers]),
        N = n,
        seed=actual_demand_seed
    )
    
    for idx, s in enumerate(shippers):
        s['q_tilde'] = q_tilde[idx]
    q_tilde = np.insert(q_tilde,0,0)
    # 验证数量
    assert len(shippers) == n, f"生成数量{len(shippers)} != {n}"
    
    # 计算旅行成本矩阵 (n+1) x (n+1)
    t = np.zeros((n + 1, n + 1))
    
    # depot坐标
    depot_lat, depot_lon = depot['lat'], depot['lon']
    depot_region = depot['region']
    
    for i in range(n + 1):
        for j in range(n + 1):
            if i == j:
                t[i, j] = 0
            elif i == 0:  # depot到shipper
                s = shippers[j-1]
                t[i, j] = calculate_travel_cost(
                    depot_lat, depot_lon,
                    s['lat'], s['lon'],
                    depot_region, s['region']
                )
                t[j, i] = t[i, j]
            else:  # shipper到shipper
                s_i = shippers[i-1]
                s_j = shippers[j-1]
                t[i, j] = calculate_travel_cost(
                    s_i['lat'], s_i['lon'],
                    s_j['lat'], s_j['lon'],
                    s_i['region'], s_j['region']
                )

    # t = np.ones((n + 1, n + 1))
    #将实际数据生成与模型符合的结构
    qbar = np.array([s['q_bar'] for s in shippers])
    qbar = np.insert(qbar,0,0)
    qhat = np.array([s['q_hat'] for s in shippers])
    qhat = np.insert(qhat,0,0)
    vlist = np.array([s['v'] for s in shippers])
    vlist = np.insert(vlist,0,0)
    dbar = np.array([s['d_bar'] for s in shippers])
    dbar = np.insert(dbar,0,0)
    dhat = np.array([s['d_hat'] for s in shippers])
    dhat = np.insert(dhat,0,0)
    
    # ========== 生成报价 b_i ==========
    # 报价通常低于真实估值，在 [bid_ratio_min * v_i, bid_ratio_max * v_i] 范围内
    np.random.seed(seed)
    bid_ratios = np.random.uniform(bid_ratio_min, bid_ratio_max, n + 1)
    # vlist = [0, 50, 36]
    b = vlist * bid_ratios
    
    # ========== 计算模拟价值 v'_i = b_i * (1 + e) ==========
    v_prime = b * (1 + e)
    print(f'v_prime:{v_prime}')

    return {
        'n': n,
        't': t,
        'b': b,
        'e': e,
        'v': vlist,
        'v_prime':v_prime,
        'q_bar': qbar,
        'q_hat': qhat,
        'd_bar': dbar,
        'd_hat': dhat,
        'fleet_size': fleet_size,
        'capacity': capacity,
        'shippers_info': shippers,      # 保留详细信息用于调试
        'allocations': allocations,     # 分配信息
        'q_tilde': q_tilde,              # 真实需求
        'bid_ratio_min': bid_ratio_min,
        'bid_ratio_max': bid_ratio_max
    }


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

def generate_multiple_instances(n_values: List[int], 
                                num_instances_per_n: int = 10,
                                seed_base: int = 42,
                                # 新增参数
                                q_hat_range: Tuple[float, float] = (10, 50),
                                d_bar_range: Tuple[float, float] = (9, 12),
                                d_hat_range: Tuple[float, float] = (0, 2),
                                v_range: Tuple[float, float] = (10, 30),
                                fleet_size: int = 10,
                                capacity: float = 100000,
                                q_bar_min: float = 100,
                                q_bar_max: float = 500) -> Dict:
    """生成多个实例"""
    all_instances = {}
    
    for n in n_values:
        instances = []
        print(f"\n生成 n={n} 的实例...")
        
        for inst_id in range(num_instances_per_n):
            seed = seed_base + n * 100 + inst_id
            instance = generate_full_instance(
                n, 
                seed=seed,
                q_hat_range=q_hat_range,
                d_bar_range=d_bar_range,
                d_hat_range=d_hat_range,
                v_range=v_range,
                fleet_size=fleet_size,
                capacity=capacity,
                q_bar_min=q_bar_min,
                q_bar_max=q_bar_max
            )
            instances.append(instance)
            
            print(f"  实例{inst_id+1}: 总需求={sum(instance['q_bar']):.0f}公吨, "
                  f"depot平均距离={np.mean(instance['t'][0, 1:]):.2f}km")
        
        all_instances[n] = instances
    
    return all_instances


def print_instance_summary(instance: Dict):
    """打印实例摘要（适配新的简化instance结构）"""
    print("\n" + "=" * 80)
    print("实例摘要")
    print("=" * 80)
    
    print(f"\nShipper数量: {instance['n']}")
    print(f"车队规模: {instance['fleet_size']}")
    print(f"车辆容量: {instance['capacity']:,.0f} 公吨")
    
    # 需求统计（排除索引0的depot）
    q_tilde_shippers = instance['q_tilde'][1:]  # 排除depot
    q_bar_shippers = instance['q_bar'][1:]
    q_hat_shippers = instance['q_hat'][1:]
    
    print(f"\n需求统计:")
    print(f"  总真实需求: {np.sum(q_tilde_shippers):,.0f} 公吨")
    print(f"  平均真实需求: {np.mean(q_tilde_shippers):.2f} 公吨")
    print(f"  真实需求范围: [{np.min(q_tilde_shippers):.2f}, {np.max(q_tilde_shippers):.2f}] 公吨")
    print(f"  平均基础需求(q̄): {np.mean(q_bar_shippers):.2f} 公吨")
    print(f"  平均需求波动(q̂): {np.mean(q_hat_shippers):.2f} 公吨")
    
    # 价值统计
    v_shippers = instance['v'][1:]  # 排除depot
    print(f"\n价值统计:")
    print(f"  真实价值v范围: [{np.min(v_shippers):.2f}, {np.max(v_shippers):.2f}] 元/公吨")
    print(f"  平均真实价值: {np.mean(v_shippers):.2f} 元/公吨")
    
    # 报价统计
    b_shippers = instance['b'][1:]  # 排除depot
    print(f"\n报价统计:")
    print(f"  报价b范围: [{np.min(b_shippers):.2f}, {np.max(b_shippers):.2f}] 元/公吨")
    print(f"  平均报价: {np.mean(b_shippers):.2f} 元/公吨")
    print(f"  平均报价/价值比: {np.mean(b_shippers / v_shippers):.2%}")
    
    # 参考价格统计
    d_bar_shippers = instance['d_bar'][1:]
    d_hat_shippers = instance['d_hat'][1:]
    print(f"\n参考价格统计:")
    print(f"  名义参考价格d̄范围: [{np.min(d_bar_shippers):.2f}, {np.max(d_bar_shippers):.2f}] 元/公吨")
    print(f"  平均名义参考价格: {np.mean(d_bar_shippers):.2f} 元/公吨")
    print(f"  参考价格偏差d̂范围: [{np.min(d_hat_shippers):.2f}, {np.max(d_hat_shippers):.2f}] 元/公吨")
    
    # 旅行成本统计
    t = instance['t']
    print(f"\n旅行成本统计:")
    print(f"  矩阵形状: {t.shape}")
    
    # Depot到shippers的距离
    depot_to_shippers = t[0, 1:]
    print(f"  Depot到Shipper距离:")
    print(f"    平均: {np.mean(depot_to_shippers):.2f} km")
    print(f"    范围: [{np.min(depot_to_shippers):.2f}, {np.max(depot_to_shippers):.2f}] km")
    print(f"    标准差: {np.std(depot_to_shippers):.2f} km")
    
    # Shipper到shipper的距离（非对角线，非depot）
    shipper_to_shipper = t[1:, 1:][~np.eye(instance['n'], dtype=bool)]
    if len(shipper_to_shipper) > 0:
        print(f"  Shipper到Shipper距离:")
        print(f"    平均: {np.mean(shipper_to_shipper):.2f} km")
        print(f"    范围: [{np.min(shipper_to_shipper):.2f}, {np.max(shipper_to_shipper):.2f}] km")
        print(f"    标准差: {np.std(shipper_to_shipper):.2f} km")
    
    # 模拟价值统计
    v_prime_shippers = instance['v_prime'][1:]  # 排除depot
    print(f"\n模拟价值统计:")
    print(f"  v'范围: [{np.min(v_prime_shippers):.2f}, {np.max(v_prime_shippers):.2f}] 元/公吨")
    print(f"  平均v': {np.mean(v_prime_shippers):.2f} 元/公吨")
    print(f"  平均v'/v比: {np.mean(v_prime_shippers / v_shippers):.2%}")
    print(f"  平均v'/b比: {np.mean(v_prime_shippers / b_shippers):.2%}")
    
    # 参数设置
    print(f"\n参数设置:")
    print(f"  报价比例范围: [{instance['bid_ratio_min']:.2f}, {instance['bid_ratio_max']:.2f}]")
    print(f"  e (调整系数): {instance['e']}")
    
    print("\n" + "=" * 80)


def generate_bid_values(v, e=0, seed=None):
    """
    生成shipper的报价 b_i
    
    通常 b_i < v_i，这里生成在 [0.5*v_i, 0.9*v_i] 范围内
    """
    if seed:
        np.random.seed(seed)
    
    # 报价通常低于真实估值，在50%-90%之间
    ratio = np.random.uniform(0.5, 0.9, len(v))
    b = v * ratio
    
    return b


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

def gen_single_instance(custom_params, N, Seed = 42):
    instance_custom = generate_full_instance(
        n=N, 
        seed=Seed,
        **custom_params
    )
    return instance_custom


def gen_multi_instances(n_values,num_instances,experiment_config):
    all_instances = generate_multiple_instances(
        n_values, 
        num_instances_per_n=5,
        **experiment_config
    )
    return multi_instances