from __future__ import division
from pathlib import Path as _PortablePath  # repository-relative execution
import os
import numpy as np
from math import fsum
from numpy import (
    arccosh,
    arcsinh,
    arctanh,
    cos,
    cosh,
    exp,
    log,
    pi,
    sin,
    sinh,
    sqrt,
    sum,
    tan,
    tanh,
)
from scipy.special import logsumexp


def h(j, beta):
    return beta * j


def h_star(j, beta):
    return arctanh(exp(-2 * beta * j))


def gamma(n, j, beta, r):
    return arccosh(
        cosh(2 * h_star(j, beta)) * cosh(2 * h(j, beta)) -
        sinh(2 * h_star(j, beta)) * sinh(2 * h(j, beta)) * cos(r * pi / n))




def log_z(n, j, beta):
    # 临界 beta 值 (约 0.44068)
    beta_c = 0.5 * log(1 + sqrt(2))
    
    # 判定 Kaufman 解第四项的符号
    # T > Tc (beta < beta_c) 时为 -1，T < Tc 时为 +1
    s = 1 if beta > beta_c else -1
    
    # 计算四个扇区的贡献 (注意项的顺序，确保符号加载到 Even-Sinh 项上)
    # Z_odd: 2*r + 1, Z_even: 2*r
    z_even_cosh = fsum([log(2 * cosh(n / 2 * gamma(n, j, beta, 2 * r))) for r in range(n)])
    z_even_sinh = fsum([log(2 * sinh(n / 2 * gamma(n, j, beta, 2 * r))) for r in range(n)]) # 这一项需要符号
    z_odd_cosh  = fsum([log(2 * cosh(n / 2 * gamma(n, j, beta, 2 * r + 1))) for r in range(n)])
    z_odd_sinh  = fsum([log(2 * sinh(n / 2 * gamma(n, j, beta, 2 * r + 1))) for r in range(n)])

    # 使用 logsumexp 的 b 参数处理减法
    # Z = 1/2 * factor * (Z_odd_cosh + Z_odd_sinh + Z_even_cosh + s * Z_even_sinh)
    log_sum_part = logsumexp(
        [z_odd_cosh, z_odd_sinh, z_even_cosh, z_even_sinh],
        b=[1, 1, 1, s]
    )

    return -log(2) + 0.5 * n**2 * log(2 * sinh(2 * h(j, beta))) + log_sum_part

def free_energy(n, j, beta):
    return -1 / n**2 / beta * log_z(n, j, beta)


if __name__ == '__main__':

    output_dir = str(_PortablePath(__file__).resolve().parents[3] / "experiments" / 'multitemp/output')
    file_path = os.path.join(output_dir, 'pbc_ising_kaufman.txt')
    
    # 确保文件夹存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 2. 设定参数
    n_size = 16 
    beta_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    # 3. 计算并保存
    with open(file_path, 'w') as f:
        for b in beta_list:
            fe = free_energy(n=n_size, j=1, beta=b)
            # 格式：beta值 [空格] 自由能值 [换行]
            line = f"{b:.1f} {fe:.12f}\n"
            f.write(line)
            print(line, end="") # 屏幕也输出一份，方便调试

    print(f"\n数据已保存至: {file_path}")