"""
改进的红嘴蓝鹊算法求解vrp问题
第三篇小论文
"""
import math
import matplotlib.pyplot as plt         # 图像绘图模块  别名plt
import numpy as np                      # 科学计算核心库  别名np
import pandas as pd
import random
import time
from typing import List, Tuple, Optional, Dict, Union      # 导入类型注解
from dataclasses import dataclass, field            # 导入dataclass定义数据结构

# =============================
# 数据模型与个体定义（恢复）
# =============================
@dataclass
class Customer:  # 客户数据结构
    idx: int                        # 编号
    x: float                        # x坐标
    y: float                        # y坐标
    demand_A: float                 # 物资A的需求
    demand_B: float                 # 物资B的需求
    pDemand_C: float                # 物资C的收集
    pDemand_D: float                # 物资D的收集
    ltime: float                    # 左时间窗
    rtime: float                    # 右时间窗
    stime: float                    # 服务时长

@dataclass
class ProblemData:                  # 问题数据结构
    depot: Customer                 # 配送中心
    customers: List[Customer]       # 客户列表
    distance_matrix: np.ndarray     # 距离矩阵
    roadConFac_matrix: np.ndarray   # 道路拥挤矩阵
    speed_cv_matrix: np.ndarray     # 冷链车辆行驶速度矩阵
    speed_ov_matrix: np.ndarray     # 普通车辆行驶速度矩阵
    time_cv_matrix: np.ndarray      # 冷链车辆行驶时间矩阵
    time_ov_matrix: np.ndarray      # 普通车辆行驶时间矩阵
    # 车辆参数
    cap_cv: float = 0.0
    cap_ov: float = 0.0
    speed_cv: float = 0.0
    speed_ov: float = 0.0
    OT_cv: float = 0.0
    OT_ov: float = 0.0
    weight_cv: float = 0.0
    weight_ov: float = 0.0
    cv_num: int = 0
    ov_num: int = 0
    # 成本参数
    Cf_cv: float = 0.0
    Cf_ov: float = 0.0
    Cr: float = 0.0
    Ch: float = 0.0
    Ct: float = 0.0
    Cw: float = 0.0
    Cp: float = 0.0
    Cb: float = 0.0
    gamma: float = 1000.0

@dataclass
class Individual:  # 个体（保持整数序列编码）
    chromosome: List[int]  # 染色体
    role: str  # 角色
    fitness: float  # 适应度
    num_vehicles: int  # 使用车辆数
    feasible: bool  # 可行性
    routes: List[Tuple[str, List[int]]] = field(default_factory=list)  # 切分后的路线
    improvement_history: List[Tuple[int, float]] = field(default_factory=list)  # 改进历史
    stagnation_rounds: int = 0  # 停滞计数

# =============================
# 数据处理
# =============================
def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """ # 计算两点间距离（欧式距离） # """
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def build_distance_matrix(depot: Customer, customer: List[Customer]) -> np.ndarray :
    """ # 构建距离矩阵 # """
    nodes = [depot] + customer                                      # 将配送中心放置在索引0的位置
    n = len(nodes)                                                  # 节点总数
    dist_matrix = np.zeros((n, n), dtype=float)               # 初始化距离矩阵
    for i in range(n):                                              # 遍历起点
        for j in range(n):                                          # 遍历终点
            if i == j:                                              # 若遍历到同一节点
                dist_matrix[i, j] = 0                               # 自身到自身的距离为0
            else:
                d = euclidean_distance((nodes[i].x, nodes[i].y), (nodes[j].x, nodes[j].y), )        # 计算两点间距离
                dist_matrix[i, j] = d
    return dist_matrix

def build_real_speed_matrix(speed: float, roadConFac: np.ndarray) -> np.ndarray :
    """ # 计算实际行驶速度矩阵 # """
    b_v = np.multiply(roadConFac, speed) + (1 - np.exp(roadConFac)) / 8.14 * roadConFac * speed
    real_speed = b_v - np.diag(np.diag(b_v))
    return real_speed

def build_speed_time_matrix(depot: Customer, customer: List[Customer], distance_matrix: np.ndarray, real_speed_matrix: np.ndarray) -> np.ndarray :
    """ # 计算车辆行驶时间矩阵 # """
    nodes = [depot] + customer                                              # 将配送中心放置在索引0的位置
    n = len(nodes)                                                          # 节点总数
    speed_time_matrix = np.zeros((n, n), dtype=float)                 # 初始化车辆行驶时间矩阵
    for i in range(n):                                                      # 遍历起点
        for j in range(n):                                                  # 遍历终点
            if i == j:                                                      # 若遍历到同一节点
                speed_time_matrix[i, j] = 0                                 # 车辆行驶时间为0
            else:                                                           # 否则
                time = distance_matrix[i, j] / real_speed_matrix[i, j]      # 计算两点间的车辆行驶时间
                speed_time_matrix[i, j] = time
    return speed_time_matrix
# =============================
# 适应度值的相关计算
# =============================
def calculate_weight(problem: ProblemData, route: List[int]) -> Tuple[List[float],List[float], List[float]]: #各节点的需求量、收集量、车辆载重
    """ # 计算路径中的车辆载重 # """
    # 初始化
    route_cus_num = len(route)                                  # 车辆路径中所服务的顾客数
    demand = []                                                 # 初始化路径中各节点的需求量
    pDemand = []                                                # 初始化路径中各节点的收集量
    weight_list = []                                            # 初始化路径中各节点的车辆载重
    # 查找各节点的需求量和收集量
    for cus_idx in route:                                       # 遍历路径中所有的客户
        if cus_idx > 0:                                         # 若cus编号为正，即对应物资A、物资C   普通车辆
            c = problem.customers[cus_idx - 1]                  # 取客户
            demand.append(c.demand_A)                           # 将cus对应的物资A需求量添加至demand
            pDemand.append(c.pDemand_C)                         # 将cus对应的物资C收集量添加至pDemand
        else:                                                   # 否则，对应物资B、物资D              冷链车辆
            c = problem.customers[-cus_idx - 1]                 # 取客户
            demand.append(c.demand_B)                           # 将cus对应的物资B需求量添加至demand
            pDemand.append(c.pDemand_D)                         # 将cus对应的物资D收集量添加至pDemand
    # 计算从配送中心出发时的车辆载重
    init_load = np.sum(demand)                              # 计算从配送中心出发时的车辆载重
    weight_list.append(init_load)                           # 将初始车辆载重添加至weight_list
    # 计算离开各客户节点时的车辆载重
    for j in range(route_cus_num):                          # 遍历路径中的所有客户
        cus_load = weight_list[j] -demand[j] + pDemand[j]   # 计算每个客户节点处的车辆载重
        weight_list.append(cus_load)                        # 将客户处的车辆载重添加至weight_list
    return demand, pDemand, weight_list                     # 路径中各节点的需求量、收集量、车辆载重

def calculate_wt(problem: ProblemData, route: List[int], car: str) -> Tuple[List[float], float, float]:# 到达时间列表、等待时间总和、迟到时间总和
    """ # 时间窗计算 # """
    # 初始化
    cus_num = len(problem.customers)                        # 客户总数
    times = []                                              # 到达各节点时间列表
    current_time = 0.0                                      # 当前时间
    wait_time_total = 0.0                                   # 总等待时间
    lateness_total = 0.0                                    # 总迟到时间
    last = 0                                                # 上一个节点索引（0表示配送中心）
    # 查找时间矩阵
    if car == '普通':                                        # 若车辆为普通车辆
        time_matrix = problem.time_ov_matrix                # 获取普通车辆行驶时间矩阵
    if car == '冷链':                                        # 否则，车辆为冷链车辆
        time_matrix = problem.time_cv_matrix                # 获取冷链车辆行驶时间矩阵
    # 时间窗计算
    for cus_index in route:                                 # 遍历顾客
        if cus_index > 0:                                   # 若cus_index大于0，普通车
            cus_index = cus_index - 1                       # 更新客户编号
        else:                                               # 否则，冷链车
            cus_index = -cus_index - 1                      # 更新客户编号
        node = cus_index + 1                                # 转换为矩阵索引
        c = problem.customers[cus_index]                    # 获取客户
        speed_time = time_matrix[last, node]                # 计算两节点间的行驶时间
        current_time = current_time + speed_time            # 更新当前时间（到达时间）
        if current_time < c.ltime:                          # 提前到达
            waiting = c.ltime - current_time                # 计算该节点处的等待时长
            wait_time_total += waiting                      # 累计等待时长
            current_time = c.ltime                          # 更新当前时间（开始服务时间）
        if current_time > c.rtime:                          # 延迟到达
            late = current_time - c.rtime                   # 计算该节点处的迟到时长
            lateness_total += late                          # 累计迟到时长
        times.append(current_time)                          # 记录到达时间
        current_time = current_time + c.stime               # 更新当前时间（完成服务时间）
        last = node                                         # 更新上一个节点索引
    # 返回配送中心
    back_time = time_matrix[last, 0]                        # 最后一个客户返回配送中心所用时间
    current_time = current_time + back_time                 # 更新当前时间（到达配送中心时间）
    times.append(current_time)                              # 记录到达时间
    return times, wait_time_total, lateness_total

def calculate_speed(problem: ProblemData, route: List[int], car: str) -> List[float]:
    """ # 计算路程中各行程的行驶速度 # """
    # 初始化
    speed_list = []                                         # 各行程速度列表
    last = 0                                                # 上一个节点索引
    # 查找速度矩阵
    if car == '普通':                                        # 若车辆为普通车辆
        speed_matrix = problem.speed_ov_matrix              # 获取普通车辆行驶时间矩阵
    if car == '冷链':                                        # 否则，车辆为冷链车辆
        speed_matrix = problem.speed_cv_matrix              # 获取冷链车辆行驶时间矩阵
    # 速度列表计算
    for cus_index in route:                                 # 遍历顾客
        if cus_index > 0:                                   # 若cus_index大于0，普通车
            cus_index = cus_index - 1                       # 更新客户编号
        else:                                               # 否则，冷链车
            cus_index = -cus_index - 1                      # 更新客户编号
        node = cus_index + 1                                # 转换为矩阵索引
        speed = speed_matrix[last, node]                    # 查找两节点间的速度
        speed_list.append(speed)                            # 记录速度
        last = node                                         # 更新上一个节点
    # 返回配送中心
    speed_back = speed_matrix[last, 0]                      # 返回配送中心时的速度
    speed_list.append(speed_back)                           # 记录速度
    return speed_list

def calculate_fuel(problem: ProblemData, route: List[int], car: str) -> Tuple[List[float], float]:    # 计算路线总油耗
    """ # 油耗计算 # """
    # 油耗计算相关参数
    a = 0                                                                               # 加速度
    g = 9.8                                                                             # 重力加速度
    alpha = 0                                                                           # 坡度
    Cd = 0.7                                                                            # 空气阻力系数
    A = 3.912                                                                           # 车辆迎风面积
    ru = 1.2041                                                                         # 空气密度
    Cr = 0.01  # 车辆转动阻力系数
    theta = 0.4                                                                         # 车辆传动效率
    Pacc = 0                                                                            # 车辆其他功率需求
    omega = 1                                                                           # 燃料与空气的质量比
    mu = 0.2                                                                            # 汽车发动机摩擦系数
    N = 35                                                                              # 发动机转速
    E = 6                                                                               # 发动机排量
    eta = 0.9                                                                           # 汽油发动机的效率参数
    lamda = 42.7                                                                        # 汽油的热量值
    epsi = 737                                                                          # 单位转换参数
    # 初始化
    FC = []                                                                             # 初始化油耗列表
    demand, pDemand, weight_list = calculate_weight(problem, route)                     # 计算路径中各节点的载重
    speed_list = calculate_speed(problem, route, car)                                   # 计算路径中各路程的速度
    if car == '普通':                                                                    # 若车辆为普通车辆
        weight = problem.weight_ov                                                      # 获取普通车辆自重
    if car == '冷链':                                                                    # 否则，车辆为冷链车辆
        weight = problem.weight_cv                                                      # 获取冷链车辆自重
    # 分段计算油耗
    for i in range(len(route) + 1):                                                     # 遍历路径中各节点
        # 计算有效功率
        weight_total = weight_list[i] + weight                                          # 查找第[i]段行程的车辆总重
        v = speed_list[i]                                                               # 查找第[i]段行程的车辆速度
        Pt = (weight_total * a + weight_total * g * np.sin(alpha) + 0.5 * Cd * A *      # 计算第[i]段行程的有效功率
        ru * v ** 2 + weight_total * g * Cr * np.cos(alpha)) * v / 1000
        # 总牵引功率
        P = Pt / theta + Pacc                                                           # 计算第[i]段行程的总牵引功率
        # 燃油消耗率
        FR = omega * ( mu * N * E + P / eta ) / lamda                                   # 计算第[i]段行程的燃油消耗率
        # 油耗量
        fc = FR * 1 / epsi                                                              # 计算第[i]段行程的油耗量
        FC.append(fc)                                                                   # 记录该油耗量
    # 计算总油耗
    FC_total = sum(FC)                                                                  # 总油耗计算
    return FC, FC_total

def cw_saving(problem: ProblemData, i, j, car: str) -> float:
    """ # 计算节约值 油耗成本 + 等待成本 + 工作时间成本 # """
    customer_i = problem.customers[i]                                                     # 找出客户i
    customer_j = problem.customers[j]                                                     # 找出客户j
    # 计算配送中心至i的成本
    route_i = [customer_i.idx]
    # 油耗成本
    fc, _ = calculate_fuel(problem, route_i, car)                                         # 计算油耗
    fc_i = fc[0]                                                                          # 查找配送中心至i的油耗
    cost_fuel_i = problem.Cr * fc_i                                                       # 计算配送中心至i的油耗成本
    # 等待成本 和 工作时间成本
    times_i, wait_time_total_i, lastness_total_i = calculate_wt(problem, route_i, car)    # 计算到达时间列表、总等待时间、总迟到时间
    work_time_i = times_i[0]                                                              # 工作时间
    cost_work_i = problem.Ct * work_time_i                                                # 计算工作时间成本
    if work_time_i < customer_i.ltime:                                                    # 若车辆到达时不到左时间窗
        wait_time_i = customer_i.ltime - work_time_i                                      # 计算等待时间
    else:                                                                                 # 否则
        wait_time_i = 0                                                                   # 等待时间为0
    cost_wait_i = wait_time_i * problem.Cw                                                # 等待时间成本
    cost_i = cost_fuel_i + cost_wait_i + cost_work_i                                      # 计算配送中心至i的总成本

    # 计算配送中心至j的成本
    route_j = [customer_j.idx]
    # 油耗成本
    fc, fc_total_j = calculate_fuel(problem, route_j, car)                              # 计算油耗
    fc_j = fc[0]                                                                        # 查找配送中心至j的油耗
    cost_fuel_j = problem.Cr * fc_j                                                     # 计算配送中心至j的油耗成本
    # 等待成本 和 工作时间成本
    times_j, wait_time_total_j, lastness_total_j = calculate_wt(problem, route_j, car)  # 计算到达时间列表、总等待时间、总迟到时间
    work_time_j = times_j[0]                                                            # 工作时间
    cost_work_j = problem.Ct * work_time_j                                              # 计算工作时间成本
    if work_time_j < customer_j.ltime:                                                  # 若车辆到达时不到左时间窗
        wait_time_j = customer_j.ltime - work_time_j                                    # 计算等待时间
    else:                                                                               # 否则
        wait_time_j = 0                                                                 # 等待时间为0
    cost_wait_j = wait_time_j * problem.Cw                                              # 等待时间成本
    cost_j = cost_fuel_j + cost_wait_j + cost_work_j                                    # 计算配送中心至j的总成本

    # 计算i和j之间的成本
    route_ij = [customer_i.idx,customer_j.idx]
    # 计算油耗成本
    fc, fc_total_ij = calculate_fuel(problem, route_ij, car)                                    # 计算油耗
    fc_ij = fc[1]                                                                               # 查找i至j之间的油耗
    cost_fuel_ij = problem.Cr * fc_ij                                                           # 计算i至j之间的油耗成本
    # 计算工作时长成本和等待成本
    times_ij, wait_time_total_ij, lastness_total_ij = calculate_wt(problem, route_ij, car)      # 计算到达时间列表、总等待时间、总迟到时间
    work_time_ij = times_ij[1]                                                                  # 计算到达j点的时间
    cost_work_ij = problem.Ct * work_time_ij                                                    # 计算工作时间成本
    if work_time_ij < customer_j.ltime:                                                         # 若车辆到达时不到左时间窗
        wait_time_ij = customer_j.ltime - work_time_ij                                          # 计算等待时间
    else:                                                                                       # 否则
        wait_time_ij = 0                                                                        # 等待时间为0
    cost_wait_ij = wait_time_ij * problem.Cw                                                    # 等待时间成本
    cost_ij = cost_fuel_ij + cost_wait_ij + cost_work_ij                                        # 计算i至j之间的总成本
    # 计算节约值
    saving = cost_i + cost_j - cost_ij                                                          # 计算节约值
    return saving
# =============================
# 约束 + 修复 + 适应度值
# =============================
def judge_constraint(problem: ProblemData, route, car: str) -> Tuple[float, float, float, bool]:
    """ # 约束判断 # """
    # 初始化
    time_excess_total = 0                                                           # 时间窗迟到总量
    capacity_excess_total = 0                                                       # 容量超载总量
    fuel_excess_total = 0                                                           # 油耗超出总量
    feasible = True                                                                 # 可行性标记
    # 计算相关值
    _, _, weight_list = calculate_weight(problem, route)                            # 计算车辆载重列表
    times_list, _, lateness_total = calculate_wt(problem, route, car)               # 计算车辆时间窗列表、迟到总量
    fc_list, fc_total = calculate_fuel(problem, route, car)                         # 计算车辆油耗列表、总油耗
    if car == '普通':
        tank = problem.OT_ov                                                        # 普通车油箱容量
        weight_limit = problem.weight_ov                                            # 普通车最大载重
    else:
        tank = problem.OT_cv                                                        # 冷链车油箱容量
        weight_limit = problem.weight_cv                                            # 冷链车最大载重
    # 时间窗约束
    if lateness_total != 0:                                                         # 若迟到总量不等于0
        time_excess_total = time_excess_total + lateness_total                      # 更新时间窗迟到总量
    # 油耗约束
    if fc_total > tank:                                                             # 若总油耗超过车辆油箱容量
        feasible = False                                                            # 不可行
        fuel_excess_total = fuel_excess_total + fc_total - tank                     # 更新油耗超出总量
    # 载重约束
    for i, weight in enumerate(weight_list):
        if weight > weight_limit:                                                   # 若第i段行程载重大于车辆最大载重
            feasible = False                                                        # 不可行
            capacity_excess_total = capacity_excess_total + weight                  # 更新容量超载总量
    return capacity_excess_total, fuel_excess_total, time_excess_total, feasible

def repair_individual(problem: ProblemData, indiv: Individual):
    """ # 修复个体 # """
    # 由于split保证了每条路线的可行性，这里主要用于简单的多样性维护：若车辆数过多则做小范围扰动
    if indiv.num_vehicles > max(1, len(indiv.chromosome) // 5):                                     # 粗略阈值判断车辆数是否偏多
        i = random.randrange(len(indiv.chromosome))                                                 # 随机位置i
        j = random.randrange(len(indiv.chromosome))                                                 # 随机位置j
        if i != j:                                                                                  # 不同位置
            indiv.chromosome[i], indiv.chromosome[j] = indiv.chromosome[j], indiv.chromosome[i]     # 交换促使split不同

def unfair_sense(problem: ProblemData, routes) -> Tuple[List[float], float]:
    """ # 计算工作时间、工作量的马氏距离（不公平感） # """
    # 初始化
    carnum = len(routes)                                        # 计算所有路径中的车辆使用数量
    time_v = []                                                 # 初始化车辆工作时长
    cus_v = []                                                  # 初始化车辆访问客户数量
    # 计算车辆工作时长、访问客户数量
    for route_index in range(carnum):                           # 遍历所有配送方案
        car = routes[route_index][0]                            # route_index对应的车辆种类
        route = routes[route_index][1]                          # route_index对应的路线
        cusnum_route = len(route)                               # 路径中访问客户数量
        times, _, _ = calculate_wt(problem, route, car)         # 计算时间窗列表
        time_route = times[-1]                                  # 车辆工作时长
        time_v.append(time_route)                               # 更新统计车辆工作时长
        cus_v.append(cusnum_route)                              # 更新统计车辆访问客户数量
    # 计算马氏距离
    distance_ma = []                                            # 初始化马氏距离
    X = np.vstack([time_v, cus_v])                              # 整合车辆工作时长及访问客户数量
    XT = X.T                                                    # X的转置
    S = np.cov(X)                                               # X的协方差矩阵
    S = np.where(np.isinf(S), 0, S)                             # 替换无效值inf
    S = np.where(np.isnan(S), 0, S)                             # 替换无效值nan
    SI = np.linalg.pinv(S)                                      # 协方差矩阵的逆
    # 计算平均值
    time_ave = np.average(time_v)                               # 计算车辆工作时长的平均值
    cus_ave = np.average(cus_v)                                 # 计算车辆访问客户数量的平均值
    XT_ave = [time_ave, cus_ave]                                # 整合车辆工作时长平均值及访问客户数量平均值
    for i in range(carnum):                                     # 遍历所有配送方案
        poor = []                                               # 初始化差值
        XX = XT[i]                                              # 转置矩阵的第i行
        for j in range(len(XX)):                                # 逐个遍历转置矩阵
            poor1 = np.abs(XX[j] - XT_ave[j])                   # 计算差值
            poor = np.append(poor, poor1)                       # 更新差值
        dis_ma = np.sqrt(np.dot(np.dot(poor.T, SI), poor))      # 计算每辆车的马氏距离
        distance_ma.append(dis_ma)                              # 更新每辆车的马氏距离
    # 生成不公平感知线
    perception_line = 0.4 * np.max(distance_ma)                 # 不公平感知线
    return distance_ma, perception_line

def get_fitness(problem: ProblemData, indiv: Individual):
    """ # 计算个体适应度值 # """
    routes = decode(problem, indiv.chromosome)                                  # 将序列分割为路线
    indiv.routes = routes                                                       # 缓存路线
    # 初始化
    used_cv = 0                                                                 # 冷链车使用数
    used_ov = 0                                                                 # 普通车使用数
    Cost_fixed = []                                                             # 初始化固定成本
    Cost_fuel = []                                                              # 初始化油耗成本
    Cost_dock = []                                                              # 初始化对接成本
    Cost_work = []                                                              # 初始化工作时间成本
    Cost_wait = []                                                              # 初始化等待成本
    Cost_unfair = []                                                            # 初始化不公平成本
    Cost_punishment = []                                                        # 初始化惩罚成本
    for route_idx in routes:                                                    # 遍历每条路线
        if not route_idx:                                                       # 跳过空路线
            continue                                                            # 继续
        car = route_idx[0]                                                      # 查找车辆种类
        route = route_idx[1]                                                    # 查找对应的车辆路径
        if car == '普通':                                                        # 若车辆种类为普通车辆
            used_ov += 1                                                        # 普通车辆使用数+1
            # 油耗成本
            fc, fc_total = calculate_fuel(problem, route, car)                  # 计算油耗
            cost_fuel = fc_total * problem.Cr                                   # 计算该路径的油耗成本
            Cost_fuel.append(cost_fuel)                                         # 记录该路径的油耗成本
            # 对接成本
            cusnum = len(route)                                                 # 该路径中所服务的客户数
            cost_dock = cusnum * problem.Ch                                     # 计算该路径的对接成本
            Cost_dock.append(cost_dock)                                         # 记录该路径的对接成本
            # 驾驶员工资成本
            times, wait_time_total, _ =calculate_wt(problem, route, car)        # 计算时间窗列表，等待时间
            work_time = times[-1]                                               # 该路径中驾驶员的工作时长
            cost_work = work_time * problem.Ct                                  # 计算该路径中驾驶员的工作时长成本
            Cost_work.append(cost_work)                                         # 记录该路径的工作时长成本
            # 等待成本
            cost_wait = wait_time_total * problem.Cw                            # 计算该路径中的等待成本
            Cost_wait.append(cost_wait)                                         # 记录该路径中的等待成本
            # 惩罚成本
            capacity_excess_total, fuel_excess_total, time_excess_total, _ = judge_constraint(problem, route, car)      # 计算超出约束的量
            excess_total = capacity_excess_total + fuel_excess_total + time_excess_total            # 计算总的超出约束的量
            cost_punishment = excess_total * problem.gamma                      # 计算该路径中的惩罚成本
            Cost_punishment.append(cost_punishment)                             # 记录该路径中的惩罚成本
        else:
            used_cv += 1                                                        # 冷链车辆使用数加1
            # 油耗成本
            fc, fc_total = calculate_fuel(problem, route, car)                  # 计算油耗
            cost_fuel = fc_total * problem.Cr                                   # 计算该路径的油耗成本
            Cost_fuel.append(cost_fuel)                                         # 记录该路径的油耗成本
            # 对接成本
            cusnum = len(route)                                                 # 该路径中所服务的客户数
            cost_dock = cusnum * problem.Ch                                     # 计算该路径的对接成本
            Cost_dock.append(cost_dock)                                         # 记录该路径的对接成本
            # 驾驶员工资成本
            times, wait_time_total, _ = calculate_wt(problem, route, car)       # 计算时间窗列表，等待时间
            work_time = times[-1]                                               # 该路径中驾驶员的工作时长
            cost_work = work_time * problem.Ct                                  # 计算该路径中驾驶员的工作时长成本
            Cost_work.append(cost_work)                                         # 记录该路径的工作时长成本
            # 等待成本
            cost_wait = wait_time_total * problem.Cw                            # 计算该路径中的等待成本
            Cost_wait.append(cost_wait)                                         # 记录该路径中的等待成本
            # 惩罚成本
            capacity_excess_total, fuel_excess_total, time_excess_total, _ = judge_constraint(problem, route, car)  # 计算超出约束的量
            excess_total = capacity_excess_total + fuel_excess_total + time_excess_total  # 计算总的超出约束的量
            cost_punishment = excess_total * problem.gamma  # 计算该路径中的惩罚成本
            Cost_punishment.append(cost_punishment)  # 记录该路径中的惩罚成本
    # 计算不公平成本
    dif_unfair = []                                                             # 初始化不公平感
    distance_ma, perception_line = unfair_sense(problem, routes)                # 计算马氏距离
    for unfair_index in range(len(routes)):
        difunfair = np.max(np.abs([perception_line - distance_ma[unfair_index], 0]))        # 计算不公平感
        dif_unfair.append(difunfair)                                            # 更新记录不公平感
    Cost_unfair = problem.Cp * np.sum(dif_unfair)                               # 计算不公平惩罚成本
    # 固定成本
    Cost_fixed = problem.Cf_ov * used_ov + problem.Cf_cv * used_cv              # 计算固定成本
    # 总成本
    Cost = (np.sum(Cost_fixed) + np.sum(Cost_fuel) + np.sum(Cost_dock) + np.sum(Cost_work) +
            np.sum(Cost_wait) + np.sum(Cost_punishment) + np.sum(Cost_unfair))
    # 更新indiv
    indiv.num_vehicles = used_ov + used_cv
    indiv.fitness = Cost
    # 定义可行性（车辆数量）
    feas_vehicle_limits = (used_cv <= problem.cv_num or problem.cv_num == 0) and (used_ov <= problem.ov_num or problem.ov_num == 0)
    indiv.feasible = feas_vehicle_limits

def repair_seq(problem: ProblemData, seq):
    """ # 修复序列 # """
    # 初始化
    cus_size = len(problem.customers)                       # 客户数量
    vacancy = []                                            # 记录seq中缺失元素
    chromosome_1 = list(range(cus_size))                    # 创建一个从0到cus_num的连续数字序列，普通车辆
    chromosome_2 = [(x + 1) for x in chromosome_1]          # 做元素+1，普通车辆
    chromosome_3 = list(range(cus_size))                    # 创建一个从0到cus_num的连续数字序列
    chromosome_4 = [-(x + 1) for x in chromosome_3]         # 做元素+1的相反数，冷链车辆
    crit = chromosome_2 + chromosome_4                      # 组合标准序列
    # 查找seq中所缺失的值
    for va in crit:                                         # 逐个查找缺失元素
        if va not in seq:                                   # 若va不在seq中
            vacancy.append(va)                              # 记录seq中所缺失的元素va
    # 查找seq中重复的值
    duplicate = []                                          # 初始化重复值
    dup_index = []                                          # 初始化重复值所在位置的索引
    not_repeated = []                                       # 初始化未重复值
    for dup in range(len(seq)):                             # 对seq逐个位置进行检查
        if seq[dup] in not_repeated:                        # 若seq中第dup个氧元素在not_repeated中，即元素重复
            duplicate.append(seq[dup])                      # 更新重复值
            dup_index.append(dup)                           # 更新重复值所对应位置索引
        else:
            not_repeated.append(seq[dup])                   # 更新未重复值
    # 更换重复元素
    for ch in range(len(vacancy)):                          # 逐个对重复元素进行更换
        seq[dup_index[ch]] = vacancy[ch]                    # 将第ch个缺失值赋值给第ch个重复值的位置
    return seq

# =============================
# 初始化：节约算法与随机解结合 + 解码
# =============================
def clarke_wright_part(problem: ProblemData, car) -> List[List[int]]:
    """ # 基于Clerke-Wright节约算法的初始解生成 # """
    # 初始化
    n = len(problem.customers)                              # 获取客户数量
    routes = [[i] for i in range(n)]                        # 每个客户单独一条路线，如3个客户——>[1],[2],[3]。表示初始状态需要n辆车，每辆车只服务一个客户

    # 节约值 = 油耗成本 + 等待成本 + 工作时间成本
    # ================== 节约值计算阶段 ==================
    saving = []                                             # 存储所有客户对的节约值，格式为（节约值，客户i，客户j）
    # 遍历所有客户对组合(i,j)，避免重复
    for i in range(n):                                      # 外层循环遍历
        for j in range(i + 1, n):                           # 内层循环遍历，j>i，避免重复
            s = cw_saving(problem, i, j, car)               # 计算节约值
            saving.append((s, i, j))                        # 记录节约三元值
    saving.sort(reverse=True)                               # 按节约值从高到低排序
    # 合并规则(简单可行性检测)
    parent: Dict[int, int] = {i: i for i in range(n)}       # 用于查找route所在集合，创建字典，生成的字典中键值对为相同数字，初始化数据结构
    def find(x: int) -> int:                                # 并查集查找
        while parent[x] != x:                               # 路径压缩
            parent[x] = parent[parent[x]]                   # 压缩
            x = parent[x]                                   # 上移
        return x                                            # 返回根

    for s, i, j in saving:                                  # 遍历节约表
        ri, rj = find(i), find(j)                           # 找到各自路线根
        if ri == rj:                                        # 若已经在同一条路线则跳过
            continue                                        # 继续
        # 尝试拼接ri尾部到rj头部，或反之
        route_i = routes[ri]                                # 获取路线i
        route_j = routes[rj]                                # 获取路线j
        candidiates = []                                    # 初始化候选合并结果
        candidiates.append(route_i + route_j)               # i接j
        candidiates.append(route_j + route_i)               # j接i
        merged = None                                       # 记录成果合并结果
        for cand in candidiates:
            _, _, _, feas = judge_constraint(problem, cand, car)     # 检查可行性
            if feas:                                        # 可行则接受
                merged = cand                               # 记录合并
                break                                       # 跳出
        if merged is not None:                              # 若合并成功
            routes[ri] = merged                             # 更新路线ri
            routes[rj] = []                                 # 清空rj
            parent[rj] = ri                                 # 并查集合并
    # 清理空路线
    routes = [r for r in routes if len(r) >0]               # 移除空路线
    return routes                                           # 返回初始路线集

def clarke_wright_sequence(problem: ProblemData) -> List[int]:
     """ # 通过cw节约算法生成个体 # """
     # 普通车辆
     car = '普通'                                                            # 运输车辆类型
     routes_ov = clarke_wright_part(problem, car)                           # 生成普通车辆路线集合
     seq_temp_ov = [c for r in routes_ov for c in r]                        # 将多条路线串联为整数序列
     seq_ov = [(x+1) for x in seq_temp_ov]                                  # 将临时整数序列+1
     # 冷链车辆
     car = '冷链'                                                            # 运输车辆类型
     routes_cv = clarke_wright_part(problem, car)                           # 生成冷链车辆路线集合
     seq_temp_cv = [c for r in routes_cv for c in r]                        # 将多条路线串联为临时整数序列
     seq_cv = [-(x+1) for x in seq_temp_cv]                                 # 将临时整数序列先+1后做相反数
     seq = seq_cv + seq_ov                                                  # 整合序列
     return seq

def random_sequence(problem: ProblemData) -> List[int]:
    cus_size = len(problem.customers)                               # 客户数量
    chromosome_1 = list(range(cus_size))                            # 创建一个从0到cus_num的连续数字序列，普通车辆
    chromosome_2 = [(x+1) for x in chromosome_1]                    # 做元素+1，普通车辆
    chromosome_3 = list(range(cus_size))                            # 创建一个从0到cus_num的连续数字序列
    chromosome_4 = [-(x+1) for x in chromosome_3]                   # 做元素+1的相反数，冷链车辆
    chromosome = chromosome_2 + chromosome_4                        # 组合
    random.shuffle(chromosome)                                      # 随机打乱序列
    return chromosome

def initialize_population(problem: ProblemData, pop_size: int, explorer_rate: float) -> List[Individual]:
    population: List[Individual] = []                                                                                   # 初始化种群列表
    for i in range(pop_size):                                                                                           # 生成每个个体
        if i < 0.7 * pop_size:                                                                                          # 以70%的概率随机生成序列
            seq = random_sequence(problem)                                                                              # 生成随机序列
        else:                                                                                                           # 否则以30%的概率使用节约算法生成序列
            seq = clarke_wright_sequence(problem)                                                                       # 使用节约算法生成序列
        role = 'explorer' if random.random() < explorer_rate else random.choice(['follower', 'guard'])                  # 初始角色分配
        indiv = Individual(chromosome = seq, role = role, fitness = math.inf, num_vehicles = 0, feasible = False)       # 创建个体
        repair_individual(problem, indiv)                                                                               # 简单修复/扰动
        get_fitness(problem, indiv)
        population.append(indiv)
    return population

def split_sequence(problem: ProblemData, seq: List[int], car: str) -> List[Tuple[str, List[int]]]:
    """ # 将整数序列切分为可行路线 # """
    routes: List[Tuple[str, List[int]]] = []                        # 初始化结果
    current: List[int] = []                                         # 构建当前的路线
    for cust in seq:                                                # 依次遍历客户
        trial = current + [cust]                                    # cust尝试加入当前路线
        _, _, _, feas = judge_constraint(problem, trial, car)       # 判断是否符合约束
        if feas:                                                    # 若可行
            current = trial                                         # 保持在同一条路线
        else:                                                       # 若不可行
            if current:                                             # 先提交已构建路线
                route = (car, current)                              # 记录车辆种类
                routes.append(route)                                # 保存当前路线
            current = [cust]                                        # 以客户cust开启新路线
    if current:                                                     # 处理尾部
        route = (car, current)                                      # 记录车辆种类
        routes.append(route)                                        # 保存最后路线
    return routes                                                   # 返回切分后的路线

def decode(problem: ProblemData, seq: List[int]) -> List[Tuple[str, List[int]]]:
    """ # 解码 # """
    # 分离普通车冷链车对应客户
    route_ov = []
    route_cv = []
    for i in seq:
        if i > 0:
            route_ov.append(i)
        else:
            route_cv.append(-i)
    # 普通车部分
    car = '普通'                                                 # 车辆种类
    routes_ov = split_sequence(problem, route_ov, car)          # 切分序列
    # 冷链车部分
    car = '冷链'                                                 # 车辆种类
    routes_cv = split_sequence(problem, route_cv, car)          # 切分序列
    routes = routes_ov + routes_cv                              # 整合路线
    return routes

# =============================
# 角色算子：探索/开发/看守
# =============================
def search_food_group(problem: ProblemData, population: List[Individual], archive: List[Individual], indiv: Individual) -> Individual:
    """ # IRBMO的寻找食物行为（小组） # """
    """ # 从精英档案中选择 # """
    # 初始设置
    seq = indiv.chromosome[:]                                       # 复制序列
    fitness = indiv.fitness                                         # 复制适应度值
    # 随机抽取
    # 从精英档案中随机抽取2~5个个体
    p = random.randint(2, 5)                                   # 从区间[2, 5]随机抽取一个数
    archive_p = random.choices(archive, k = p)                      # 从精英档案中抽取p个个体
    choice_indiv = random.choice(population)                        # 从种群中随机选择一个个体
    choice_fitness = choice_indiv.fitness                           # 复制代理个体的适应度值
    # 计算小组个体与代理个体之间的距离（适应度值）
    fit_list = []                                                   # 建立空列表，记录小组个体适应度值
    for p_index in range(p):                                        # 逐个计算小组中的个体
        fit = archive_p[p_index].fitness                            # 查找对应适应度值
        fit_list.append(fit)                                        # 记录对应适应度值
    fit_mean = np.sum(fit_list)/p                                   # 计算平均适应度值
    dis_penal_temp = fit_mean - choice_fitness                      # 平均适应度值与代理个体适应度值之间的距离
    dis_penal = dis_penal_temp * np.random.rand()                   # 距离乘（0,1）任意值
    fit_target = fitness + dis_penal                                # 目标适应度值
    # 查找离目标适应度值最近的个体
    min_dif = math.inf                                              # 初始化最小距离
    for ind_inx in population:
        current_dif = abs(ind_inx.fitness - fit_target)             # 计算当前距离
        if current_dif < min_dif:                                   # 若当前距离小于最小距离
            min_dif = current_dif                                   # 更新最小距离
            min_ind = ind_inx                                       # 记录最小距离的个体
    indiv_target = min_ind                                          # 找到离目标适应度值最近的个体
    seq_target = indiv_target.chromosome[:]                         # 目标个体的序列
    fitness_target = indiv_target.fitness                           # 目标个体的适应度值
    n = len(seq)                                                    # 序列长度
    a1 = random.randint(1, n//2-1)                               # 片段的起点
    a2 = random.randint(a1+1, n//2)                                 # 片段的终点
    seg_target = seq_target[a1:a2]                                  # 提取seq_target的片段
    new_seq = seq[:a1] + seg_target + seq[a2:]                      # 交换片段构造新序列
    # 修复新序列
    new_seq = repair_seq(problem, new_seq)                          # 修复新序列
    child = Individual(chromosome = new_seq, role = indiv.role, fitness = math.inf, num_vehicles = 0, feasible = False,
                       improvement_history = indiv.improvement_history[:], stagnation_rounds = 0)
    repair_individual(problem, child)                               # 修复子代（轻微扰动）
    get_fitness(problem, child)                                     # 计算子代适应度值
    return child                                                    # 返回子代

def search_food_cluster(problem: ProblemData, population: List[Individual], archive: List[Individual], indiv: Individual) -> Individual:
    """ # RBMO的寻找食物行为（小组） # """
    """ # 从精英档案中选择 # """
    # 初始设置
    seq = indiv.chromosome[:]                                       # 复制序列
    fitness = indiv.fitness                                         # 复制适应度值
    archive_size = len(archive)                                     # 精英档案大小
    # 随机抽取
    # 从精英档案中随机抽取10~archive_size个个体
    p = random.randint(10, archive_size)                         # 从区间[2, 5]随机抽取一个数
    archive_p = random.choices(archive, k = p)                      # 从精英档案中抽取p个个体
    choice_indiv = random.choice(population)                        # 从种群中随机选择一个个体
    choice_fitness = choice_indiv.fitness                           # 复制代理个体的适应度值
    # 计算小组个体与代理个体之间的距离（适应度值）
    fit_list = []                                                   # 建立空列表，记录小组个体适应度值
    for p_index in range(p):                                        # 逐个计算小组中的个体
        fit = archive_p[p_index].fitness                            # 查找对应适应度值
        fit_list.append(fit)                                        # 记录对应适应度值
    fit_mean = np.sum(fit_list)/p                                   # 计算平均适应度值
    dis_penal_temp = fit_mean - choice_fitness                      # 平均适应度值与代理个体适应度值之间的距离
    dis_penal = dis_penal_temp * np.random.rand()                   # 距离乘（0,1）任意值
    fit_target = fitness + dis_penal                                # 目标适应度值
    # 查找离目标适应度值最近的个体
    min_dif = math.inf                                              # 初始化最小距离
    for ind_inx in population:
        current_dif = abs(ind_inx.fitness - fit_target)             # 计算当前距离
        if current_dif < min_dif:                                   # 若当前距离小于最小距离
            min_dif = current_dif                                   # 更新最小距离
            min_ind = ind_inx                                       # 记录最小距离的个体
    indiv_target = min_ind                                          # 找到离目标适应度值最近的个体
    seq_target = indiv_target.chromosome[:]                         # 目标个体的序列
    fitness_target = indiv_target.fitness                           # 目标个体的适应度值
    n = len(seq)                                                    # 序列长度
    a1 = random.randint(1, n//2-1)                               # 片段的起点
    a2 = random.randint(a1+1, n//2)                                 # 片段的终点
    seg_target = seq_target[a1:a2]                                  # 提取seq_target的片段
    new_seq = seq[:a1] + seg_target + seq[a2:]                      # 交换片段构造新序列
    # 修复新序列
    new_seq = repair_seq(problem, new_seq)                          # 修复新序列
    child = Individual(chromosome = new_seq, role = indiv.role, fitness = math.inf, num_vehicles = 0, feasible = False,
                       improvement_history = indiv.improvement_history[:], stagnation_rounds = 0)
    repair_individual(problem, child)                               # 修复子代（轻微扰动）
    get_fitness(problem, child)                                     # 计算子代适应度值
    return child                                                    # 返回子代

def attack_prey_group(problem: ProblemData, population: List[Individual],archive: List[Individual], indiv: Individual, cf) -> Individual:
    """ # IRBMO的攻击猎物行为（小组） # """
    # 初始设置
    seq = indiv.chromosome[:]  # 复制序列
    fitness = indiv.fitness  # 复制适应度值
    # 抽取小组
    p = random.randint(2, 5)                                           # 在2~5中随机选择一个数
    archive_p = random.choices(population, k = p)                           # 在种群中抽取p个个体
    # 查找最优个体
    archive_list = sorted(archive, key = lambda x: x.fitness)               # 对精英档案进行排序
    best_indiv = archive_list[0]                                            # 查找最优个体
    best_seq = best_indiv.chromosome                                        # 最优个体的编码
    best_fitness = best_indiv.fitness                                       # 最优个体的适应度值
    # 计算小组个体与个体之间的距离（适应度值）
    fit_list = []                                                           # 建立空列表，记录小组个体适应度值
    for p_index in range(p):                                                # 逐个计算小组中的个体
        fit = archive_p[p_index].fitness                                    # 查找对应适应度值
        fit_list.append(fit)                                                # 记录对应适应度值
    fit_mean = np.sum(fit_list) / p                                         # 计算平均适应度值
    dis_penal_temp = fit_mean - fitness                                     # 平均适应度值与个体适应度值之间的距离
    dis_penal = cf * dis_penal_temp * np.random.randn()                     # 距离乘randn
    fit_target = best_fitness + dis_penal                                   # 目标适应度值
    # 查找离目标适应度值最近的个体
    min_dif = math.inf                                                      # 初始化最小距离
    for ind_inx in population:
        current_dif = abs(ind_inx.fitness - fit_target)                     # 计算当前距离
        if current_dif < min_dif:                                           # 若当前距离小于最小距离
            min_dif = current_dif                                           # 更新最小距离
            min_ind = ind_inx                                               # 记录最小距离的个体
    indiv_target = min_ind                                                  # 找到离目标适应度值最近的个体
    seq_target = indiv_target.chromosome[:]                                 # 目标个体的序列
    fitness_target = indiv_target.fitness                                   # 目标个体的适应度值
    n = len(best_seq)                                                       # 序列长度
    a1 = random.randint(1, n // 2 - 1)                                    # 片段的起点
    a2 = random.randint(a1 + 1, n // 2)                                      # 片段的终点
    seg_target = seq_target[a1:a2]                                           # 提取seq_target的片段
    new_seq = best_seq[:a1] + seg_target + best_seq[a2:]                     # 交换片段构造新序列
    # 修复新序列
    new_seq = repair_seq(problem, new_seq)  # 修复新序列
    child = Individual(chromosome=new_seq, role=indiv.role, fitness=math.inf, num_vehicles=0, feasible=False,
                       improvement_history=indiv.improvement_history[:], stagnation_rounds=0)
    repair_individual(problem, child)  # 修复子代（轻微扰动）
    get_fitness(problem, child)  # 计算子代适应度值
    return child  # 返回子代

def attack_prey_cluster(problem: ProblemData, population: List[Individual],archive: List[Individual], indiv: Individual, cf) -> Individual:
    """ # RBMO的攻击猎物行为（小组） # """
    # 初始设置
    seq = indiv.chromosome[:]  # 复制序列
    fitness = indiv.fitness  # 复制适应度值
    archive_size = len(archive)  # 精英档案大小
    # 抽取小组
    p = random.randint(10, archive_size)                                 # 在2~5中随机选择一个数
    archive_p = random.choices(population, k = p)                           # 在种群中抽取p个个体
    # 查找次优个体
    archive_list = sorted(archive, key=lambda x: x.fitness)                 # 对精英档案进行排序
    best_indiv = archive_list[1]                                            # 查找次优个体
    best_seq = best_indiv.chromosome                                        # 次优个体的编码
    best_fitness = best_indiv.fitness                                       # 次优个体的适应度值
    # 计算小组个体与个体之间的距离（适应度值）
    fit_list = []                                                           # 建立空列表，记录小组个体适应度值
    for p_index in range(p):                                                # 逐个计算小组中的个体
        fit = archive_p[p_index].fitness                                    # 查找对应适应度值
        fit_list.append(fit)                                                # 记录对应适应度值
    fit_mean = np.sum(fit_list) / p                                         # 计算平均适应度值
    dis_penal_temp = fit_mean - fitness                                     # 平均适应度值与个体适应度值之间的距离
    dis_penal = cf * dis_penal_temp * np.random.randn()                     # 距离乘randn
    fit_target = best_fitness + dis_penal                                   # 目标适应度值
    # 查找离目标适应度值最近的个体
    min_dif = math.inf                                                      # 初始化最小距离
    for ind_inx in population:
        current_dif = abs(ind_inx.fitness - fit_target)                     # 计算当前距离
        if current_dif < min_dif:                                           # 若当前距离小于最小距离
            min_dif = current_dif                                           # 更新最小距离
            min_ind = ind_inx                                               # 记录最小距离的个体
    indiv_target = min_ind                                                  # 找到离目标适应度值最近的个体
    seq_target = indiv_target.chromosome[:]                                 # 目标个体的序列
    fitness_target = indiv_target.fitness                                   # 目标个体的适应度值
    n = len(best_seq)                                                       # 序列长度
    a1 = random.randint(1, n // 2 - 1)                                    # 片段的起点
    a2 = random.randint(a1 + 1, n // 2)                                      # 片段的终点
    seg_target = seq_target[a1:a2]                                           # 提取seq_target的片段
    new_seq = best_seq[:a1] + seg_target + best_seq[a2:]                     # 交换片段构造新序列
    # 修复新序列
    new_seq = repair_seq(problem, new_seq)  # 修复新序列
    child = Individual(chromosome=new_seq, role=indiv.role, fitness=math.inf, num_vehicles=0, feasible=False,
                       improvement_history=indiv.improvement_history[:], stagnation_rounds=0)
    repair_individual(problem, child)  # 修复子代（轻微扰动）
    get_fitness(problem, child)  # 计算子代适应度值
    return child  # 返回子代

def guard_perturbation(problem: ProblemData, indiv: Individual) -> Individual:  # 看守者扰动（数据类）
    seq = indiv.chromosome[:]  # 复制序列
    n = len(seq)  # 长度
    if indiv.stagnation_rounds >= 5 and n >= 4:  # 强扰动条件
        # 强扰动：随机选择半段进行洗牌，并执行一次跨段交换
        i = random.randint(0, n // 2 - 1)  # 前半起点
        j = random.randint(n // 2, n - 1)  # 后半起点
        block_a = seq[:n // 2]  # 前半段
        block_b = seq[n // 2:]  # 后半段
        random.shuffle(block_a)  # 洗牌前半
        random.shuffle(block_b)  # 洗牌后半
        seq = block_b + block_a  # 交换拼接
        # 再进行一次随机两点交换
        a, b = random.sample(range(n), 2)  # 选两个位置
        seq[a], seq[b] = seq[b], seq[a]  # 交换
    else:  # 轻扰动
        if n >= 2:  # 至少两个点
            a, b = random.sample(range(n), 2)  # 选两个位置
            seq[a], seq[b] = seq[b], seq[a]  # 执行交换
    child = Individual(chromosome=seq, role=indiv.role, fitness=math.inf, num_vehicles=0, feasible=False,
                       improvement_history=indiv.improvement_history[:], stagnation_rounds=0)  # 构造子代
    repair_individual(problem, child)  # 修复
    get_fitness(problem, child)  # 评估
    return child  # 返回

def local_exploitation(problem: ProblemData, indiv: Individual) -> Individual:
    """ # 局部开发 # """
    seq = indiv.chromosome[:]  # 复制序列
    n = len(seq)  # 长度
    if n < 2:  # 太短则直接返回自身副本
        child = Individual(chromosome=seq, role=indiv.role, fitness=math.inf, num_vehicles=0, feasible=False,
                           improvement_history=indiv.improvement_history[:], stagnation_rounds=0)  # 构造
        get_fitness(problem, child)  # 评估
        return child  # 返回
    choice = random.random()  # 随机选择邻域
    if choice < 0.5:  # Relocate（单点重新插入）
        i = random.randrange(n)  # 选择位置i
        node = seq.pop(i)  # 弹出该点
        j = random.randrange(n - 1)  # 新插入位置（弹出后长度n-1）
        seq.insert(j, node)  # 插入
    else:  # 2-opt-like（子序列反转）
        i = random.randint(0, n - 2)  # 起点
        j = random.randint(i + 1, n - 1)  # 终点
        seq[i:j] = reversed(seq[i:j])  # 反转中间片段
    child = Individual(chromosome=seq, role=indiv.role, fitness=math.inf, num_vehicles=0, feasible=False,
                       improvement_history=indiv.improvement_history[:], stagnation_rounds=0)  # 构造子代
    repair_individual(problem, child)  # 简修
    get_fitness(problem, child)  # 评估
    return child  # 返回

def local_search_boost(problem: ProblemData, archive: List[Individual]):
    k = 5
    top_k = min(k, len(archive))                        # 选择精英档案的前k个
    for i in range(top_k):                              # 遍历前k个
        best = archive[i]                               # 获取当前个体
        improved = False                                # 标记是否改进
        for _ in range(20):                             # 进行20次尝试
            child = local_exploitation(problem, best)   # 执行局部开发
            if child.fitness < best.fitness:            # 若有改进
                archive[i] = child                      # 更新精英
                improved = True                         # 标记
                break                                   # 跳出循环
        if not improved:                                # 若未改进
            break                                       # 保持原样

# =============================
# 自适应更新 + 精英档案
# =============================
def update_elite_archive(population: List[Individual], archive: List[Individual], archive_size: int) -> List[Individual]:
    """ # 更新精英档案 # """
    pool = archive + population                             # 合并候选集合
    pool_sorted = sorted(pool, key = lambda x: x.fitness)   # 根据适应度值进行排序
    new_archive: List[Individual] = []                      # 初始化新的精英档案
    seen = set()                                            # 防止重复的简单集合
    for indiv in pool_sorted:                               # 遍历所有候选
        key = tuple(indiv.chromosome)                       # 将整数序列转换为元组
        if key in seen:                                     # 若重复则跳过
            continue                                        # 继续
        new_archive.append(indiv)                           # 将indiv加入新的精英档案
        seen.add(key)                                       # 将indiv记录到防止重复的简单集合
        if len(new_archive) >= archive_size:                # 若达到上限，停止
            break                                           # 跳出
    return new_archive                                      # 返回新档案

def update_roles(population: List[Individual], explorer_rate: float):
    """ # 自适应角色转换 # """
    # 将一部分最差或长时间停滞的个体转为探索者，其余个体在跟随者和看守者之间调整
    pop_sorted = sorted(range(len(population)), key = lambda i: population[i].fitness)          # 按适应度排序索引
    num_explorers = max(1, int(len(population) * explorer_rate))                                # 计算应有探索者数量
    for rank, idx in enumerate(pop_sorted):                                                     # 遍历排名
        indiv = population[idx]                                                                 # 获取个体
        if rank < num_explorers:                                                                # 前段设置为探索者
            indiv_role = 'explorer'                                                             # 标记为探索者
        else:                                                                                   # 其余个体
            indiv_role = 'follower' if indiv.stagnation_rounds < 3 else 'guard'                 # 根据停滞设定标记为跟随者和看守者

# =============================
# 主算法流程：改进的RBMO算法
# =============================
def improved_RBMO(problem: ProblemData, pop_size: int, max_gen: int,
                  archive_size: int , init_explorer_rate: float, Epsilon: float, start_time) :
    """ # 改进的红嘴蓝鹊算法 # """
    # 初始化
    # 种群初始化
    population = initialize_population(problem, pop_size, init_explorer_rate)                               # 生成初始种群
    # 初始化精英档案
    archive: List[Individual] = update_elite_archive(population, [], archive_size)                   # 构建精英档案
    global_best = min(archive, key=lambda x: x.fitness)                                                     # 查找当前全局最优解
    # 初始化记录列表
    fitness_history: List[float] = []               # 初始化列表，用于记录每代最优适应度值
    time_history: List[float] = []                  # 初始化列表，用于记录每代的运行时长
    best_gen = 0                                    # 记录发现最优的代数

    # 主循环迭代
    for gen in range(1, max_gen + 1):               # 从1到max_gen(包含max_gen)进行迭代
        # 动态探索率，探索率随迭代代数线性迭代
        explorer_rate = max(0.2, init_explorer_rate * (1 - gen / max_gen))              # 探索率线性递减至0.2
        # 并行对个体执行角色操作（顺序执行简化实现）
        new_population: List[Individual] = []                                           # 初始化，用于存储新一代种群
        for indiv in population:                                                        # 遍历所有个体
            if indiv.role == 'explorer':                                                # 若个体为“探索者”
                if np.random.rand() < Epsilon:                                          # 若小于判断系数（小组）
                    child = search_food_group(problem, population, archive, indiv)      # 通过小组寻找食物
                else:                                                                   # 否则（集群）
                    child = search_food_cluster(problem, population, archive, indiv)    # 通过集群寻找食物
            elif indiv.role == 'follower':                                              # 若个体为“跟随者”
                cf = (1 - (gen / max_gen)) ** (2 * gen / max_gen)                       # 计算cf系数
                if np.random.rand() < Epsilon:                                          # 若小于判断系数（小组）
                    child = attack_prey_group(problem, population, archive, indiv, cf)  # 通过小组攻击猎物
                else:                                                                   # 否则（集群）
                    child = attack_prey_cluster(problem, population, archive, indiv, cf) # 通过集群攻击猎物
            else:                                                                       # 否则，个体为“看守者”
                child = guard_perturbation(problem, indiv)                              # 扰动
            # 判断子代个体是否更优
            if child.fitness < indiv.fitness:                                           # 若子代更优
                improvement = indiv.fitness - child.fitness                             # 计算改进量
                child.improvement_history = indiv.improvement_history + [(gen, improvement)]    # 记录改进历史
                child.stagnation_rounds = 0                                             # 清零停滞
                new_population.append(child)                                            # 接受子代
            else:                                                                       # 否则，保留父代并增加停滞
                indiv.stagnation_rounds = indiv.stagnation_rounds + 1                   # 增加停滞计数
                new_population.append(indiv)                                            # 保留父代

        # 更新种群
        population = new_population                                                     # 更新种群
        # 自适应角色更新
        update_roles(population, explorer_rate)                                         # 基于探索率挑战角色
        # 精英档案更新
        archive = update_elite_archive(population, archive, archive_size)               # 维护精英档案
        current_best = min(archive, key=lambda x: x.fitness)                            # 当前代数最优个体
        fitness_history.append(current_best.fitness)                                    # 记录当前代的最优适应度值
        if current_best.fitness < global_best.fitness:                                  # 若当前代最优适应度值优于全局最优适应度值
            global_best = current_best                                                  # 更新全局最优适应度值
            best_gen = gen                                                              # 记录获取全局最优适应度值的代数

        # 每5代做一次精英局部搜索增强
        if gen % 5 ==0:                                                                 # 判断是否触发
            local_search_boost(problem, archive)                                        # 强化局部搜索
            # 增强后刷新全局最优
            current_best = min(archive, key=lambda x: x.fitness)                        # 重新获取最优
            if current_best.fitness < global_best.fitness:                              # 如果更优
                global_best = current_best                                              # 更新最优
                best_gen = gen                                                          # 记录获取最优代数

        node_time = time.time() - start_time
        time_history.append(node_time)
        print('第%s代的'%gen,'最优解为：', global_best.fitness)
    return global_best, fitness_history, best_gen, archive, time_history

# =============================
# 结果输出：配送方案、绘制迭代图、绘制配送方案
# =============================
def line_chart(max_gen, fitness_history: List[float]):
    """ # 绘制折线图 # """
    x = list(range(max_gen))                                # x轴
    y = fitness_history                                     # y轴
    plt.figure()
    plt.plot(x, y)                                    # 绘制折线图
    plt.xlabel('generation')                                # 标记横坐标名称
    plt.ylabel('fitness')                                   # 标记纵坐标名称
    plt.title('Algorithm iteration process')                # 设置折线图名称
    # plt.show()

def route_draw(problem: ProblemData, individual: Individual):
    """ # 绘制路线图 # """
    # 整合节点
    position_x = []                                                         # 初始化节点x坐标序列
    position_y = []                                                         # 初始化节点y坐标序列
    center_x = problem.depot.x                                              # 配送中心的x轴
    center_y = problem.depot.y                                              # 配送中心的y轴
    position_x.append(center_x)                                             # 更新x坐标序列
    position_y.append(center_y)                                             # 更新y坐标序列
    # 获取路径
    routes = decode(problem, individual.chromosome)                         # 个体路径
    # 开始绘制
    plt.figure()
    # 绘制节点
    plt.scatter(center_x, center_y, s = 40, c = 'red', marker = 'p')        # 绘制配送中心
    for custom in problem.customers:                                        # 遍历所有客户
        custom_x = custom.x                                                 # 客户的x轴
        custom_y = custom.y                                                 # 客户的y轴
        position_x.append(custom_x)                                         # 更新x坐标序列
        position_y.append(custom_y)                                         # 更新y坐标序列
        plt.scatter(custom_x, custom_y, s = 30, c = 'blue', marker = '.')   # 绘制各个客户
    # 绘制有向路线
    colors = ['green', 'purple', 'orange', 'cyan',
              'magenta', 'brown', 'pink', 'grey', 'olive']                  # 设置颜色库
    for j in range(len(routes)):                                            # 遍历所有的配送方案
        scheme = routes[j]                                                  # 第j个配送方案
        car = scheme[0]                                                     # 车辆类型
        route = scheme[1]                                                   # 配送方案对应路径
        color = colors[j % len(colors)]                                     # 循环使用颜色库
        # 在路径中添加配送中心
        route = np.insert(route, 0, 0)                           # 在路径中添加配送中心
        route = np.insert(route, len(route), 0)                       # 在路径中添加配送中心

        for k in range(len(route) - 1):                                     # 遍历路径节点
            x1 = position_x[route[k]]                                       # 第k个节点的x坐标
            y1 = position_y[route[k]]                                       # 第k个节点的y坐标
            x2 = position_x[route[k + 1]]                                   # 第k+1个节点的x坐标
            y2 = position_y[route[k + 1]]                                   # 第k+1个节点的y坐标
            # 计算箭头方向
            dx = x2 - x1                                                    # x轴方向
            dy = y2 - y1                                                    # y轴方向
            # 绘制箭头线
            plt.annotate('', xy = (x2, y2), xytext = (x1, y1), arrowprops = dict(arrowstyle = '->', color = color))
    plt.show()

def output_route(problem:ProblemData, individual: Individual):
    """ # 输出配送方案 # """
    routes = decode(problem, individual.chromosome)
    car_num = len(routes)
    cv_num = 0
    ov_num = 0
    for i in range(len(routes)):
        scheme = routes[i]
        car = scheme[0]
        route = scheme[1]
        if car == '普通':
            ov_num += 1
        else:
            cv_num += 1
        print(car,'车辆的配送路径为：', route)
    print('总车辆数：', car_num, '；普通车量数：', ov_num, '；冷链车辆数：', cv_num)

# =============================
# 问题数据
# =============================
def load_problem() -> Optional[ProblemData]:
    # 读取Excel数据
    data2 = pd.read_excel('算例.xlsx', sheet_name='rc125', header=0, usecols="B:J")                  # 读取节点信息
    roadConFac2 = pd.read_excel('道路拥挤系数.xlsx', sheet_name='25', header=None, usecols="A:Z")          # 读取道路拥挤系数
    # 25 :  A:Z
    # 50:   A:AY
    # 100:  A:CW
    data = data2.values                                 # 转换格式，dataframe转为array
    roadConFac = roadConFac2.values                     # 转换格式，dataframe转为array
    # 解析节点信息
    city_position = data[:,0:2]                         # 含配送中心和客户的坐标
    lTime = data[:,6]                                   # 左时间窗
    rTime = data[:,7]                                   # 右时间窗
    sTime = data[:,8]                                   # 服务时长
    # 需求
    demand_A = data[:,2]                                # 物资A的需求
    demand_B = data[:,3]                                # 物资B的需求
    pDemand_C = data[:,4]                               # 物资C的收集
    pDemand_D = data[:,5]                               # 物资D的收集
    # 冷链车辆
    cap_cv = 250  # 冷链车辆最大装载量
    speed_cv = 40 / 60  # 冷链车辆行驶速度
    OT_cv = 18  # 冷链车辆油箱容量
    weight_cv = 250  # 冷链车辆自重
    cv_num = 5  # 冷链车辆数量
    # 普通车辆
    cap_ov = 280  # 普通车辆最大装载量
    speed_ov = 60 / 60  # 普通车辆行驶速度
    OT_ov = 20  # 普通车辆油箱容量
    weight_ov = 280  # 普通车辆自重
    ov_num = 5  # 普通车辆数量
    # 成本信息
    Cf_cv = 150  # 冷链车辆固定使用成本
    Cf_ov = 100  # 普通车辆固定使用成本
    Cr = 9  # 单位油耗成本
    Ch = 5  # 在成员医院处进行医疗资源交接成本
    Ct = 0.5  # 单位时间驾驶员的工资成本
    Cw = 0.5  # 早到单位时间的等待成本
    Cp = 30  # 驾驶员不公平感产生惩罚成本
    Cb = 10  # 保温箱使用价格
    gamma = 1000  # 违反约束惩罚成本
    # 构建节点对象
    depot = Customer(idx = 0, x = float(city_position[0,0]), y = float(city_position[0,1]),
                     demand_A = float(demand_A[0]), demand_B = float(demand_B[0]),
                     pDemand_C = float(pDemand_C[0]), pDemand_D = float(pDemand_D[0]),
                     ltime = float(lTime[0]), rtime = float(rTime[0]), stime = float(sTime[0]))         # 配送中心
    customers: List[Customer] = []                      # 初始化客户列表
    n_cus = city_position.shape[0] - 1                  # 客户数
    for i in range(n_cus):                              # 遍历所有客户
        j = i + 1                                       # 对应data中的索引
        customers.append(Customer(idx = j, x = float(city_position[j,0]), y = float(city_position[j,1]),
                                  demand_A = float(demand_A[j]), demand_B = float(demand_B[j]),
                                  pDemand_C = float(pDemand_C[j]), pDemand_D = float(pDemand_D[j]),
                                  ltime = float(lTime[j]), rtime = float(rTime[j]), stime=float(sTime[j])))
    # 构建矩阵
    distance_matrix = build_distance_matrix(depot, customers)                                          # 构建距离矩阵
    speed_cv_matrix = build_real_speed_matrix(speed_cv, roadConFac)                                    # 构建冷链车辆实际行驶速度矩阵
    speed_ov_matrix = build_real_speed_matrix(speed_ov, roadConFac)                                    # 构建普通车辆实际行驶速度矩阵
    time_cv_matrix = build_speed_time_matrix(depot, customers, distance_matrix, speed_cv_matrix)       # 构建冷链车辆行驶时间矩阵
    time_ov_matrix = build_speed_time_matrix(depot, customers, distance_matrix, speed_ov_matrix)       # 构建普通车辆行驶时间矩阵


    # 使用全局参数创建问题
    return ProblemData(
        depot = depot, customers = customers,
        distance_matrix = distance_matrix, roadConFac_matrix = roadConFac,
        speed_cv_matrix = speed_cv_matrix, speed_ov_matrix = speed_ov_matrix,
        time_cv_matrix = time_cv_matrix, time_ov_matrix = time_ov_matrix,
        cap_cv = cap_cv, cap_ov = cap_ov, speed_cv = speed_cv, speed_ov = speed_ov,
        OT_cv = OT_cv,OT_ov = OT_ov, weight_cv = weight_cv, weight_ov = weight_ov,
        cv_num = cv_num, ov_num = ov_num,
        Cf_cv = Cf_cv, Cf_ov = Cf_ov, Cr = Cr, Ch = Ch, Ct = Ct, Cw = Cw, Cp = Cp, Cb = Cb, gamma = gamma
    )

# =============================
# 主函数
# =============================
def main():
    """ # 主程序入口 # """
    pop_size = 200
    max_gen = 200
    archive_size = 20
    init_explorer_rate = 0.7
    Epsilon = 0.5
    # 加载数据
    problem = load_problem()
    # population = initialize_population(problem, pop_size = pop_size, explorer_rate = init_explorer_rate
    tic = time.time()                   # 开始计时

    # 运行改进的RBMO算法
    global_best, fitness_history, best_gen, archive, time_history = improved_RBMO(problem, pop_size = pop_size, max_gen = max_gen,
                                                                    archive_size = archive_size, init_explorer_rate = init_explorer_rate,
                                                                    Epsilon = Epsilon, start_time = tic)

    toc = time.time()                   # 结束计时

    # 输出全局最优解、运行时间、最优解的代数
    speed_time = toc - tic               # 计算算法运行时间
    print('最优解为：', global_best.fitness, '运行时间为：', speed_time)
    print('获取最优解的代数为', best_gen)

    # 输出配送方案、绘制迭代图、绘制配送方案
    output_route(problem,global_best)
    line_chart(max_gen= max_gen, fitness_history = fitness_history)
    route_draw(problem, global_best)

    # 输出fitness_history
    df = pd.DataFrame(fitness_history)                      # 创建DataFrame
    df.to_excel("临.xlsx", sheet_name = "sheet1", index = False)

    # 输出time_history
    df = pd.DataFrame(time_history)                         # 创建DataFrame
    df.to_excel("时间临.xlsx", sheet_name="sheet1", index=False)


if __name__ == '__main__':              # 脚本入口
    main()
