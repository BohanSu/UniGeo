#!/usr/bin/env python
# encoding: utf-8
"""
训练日志分析工具：基于曲线变化判断最佳训练轮数
"""
import re
import argparse
import os
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def parse_log_file(log_path: str) -> Dict:
    """解析训练日志文件，提取评估指标"""
    results = {
        'epochs': [],
        'datasets': defaultdict(lambda: {'mAP': [], 'rank1': [], 'rank5': [], 'rank10': []}),
        'ag_cross_domain': defaultdict(lambda: defaultdict(lambda: {'mAP': [], 'rank1': []})),
        'loss': [],
        'acc': [],
    }
    
    with open(log_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 解析常规数据集评估结果
    # 修改正则表达式以正确处理包含嵌套括号的跨域描述
    eval_blocks = re.finditer(
        r'Validation Results for (\w+)\s*(?:\(([^\n]+?)\))?\s*- Epoch: (\d+)',
        content
    )
    
    for match in eval_blocks:
        dataset_name = match.group(1)
        cross_domain_desc = match.group(2)
        epoch = int(match.group(3))
        start_pos = match.end()
        
        block_content = content[start_pos:start_pos+500]
        
        mAP_match = re.search(r'mAP:\s*([\d.]+)%', block_content)
        rank1_match = re.search(r'Rank-1\s*:([\d.]+)%', block_content)
        rank5_match = re.search(r'Rank-5\s*:([\d.]+)%', block_content)
        rank10_match = re.search(r'Rank-10\s*:([\d.]+)%', block_content)
        
        if not mAP_match or not rank1_match:
            continue
        
        mAP = float(mAP_match.group(1))
        rank1 = float(rank1_match.group(1))
        rank5 = float(rank5_match.group(1)) if rank5_match else None
        rank10 = float(rank10_match.group(1)) if rank10_match else None
        
        if epoch not in results['epochs']:
            results['epochs'].append(epoch)
        
        if cross_domain_desc and dataset_name == 'ag_reidv2':
            results['ag_cross_domain'][epoch][cross_domain_desc] = {
                'mAP': mAP,
                'rank1': rank1
            }
        else:
            results['datasets'][dataset_name]['mAP'].append((epoch, mAP))
            results['datasets'][dataset_name]['rank1'].append((epoch, rank1))
            if rank5 is not None:
                results['datasets'][dataset_name]['rank5'].append((epoch, rank5))
            if rank10 is not None:
                results['datasets'][dataset_name]['rank10'].append((epoch, rank10))
    
    # 解析训练损失和准确率
    loss_pattern = re.compile(r'Epoch\[(\d+)\].*?Reid Loss: ([\d.]+),.*?Reid Acc: ([\d.]+)', re.DOTALL)
    for match in loss_pattern.finditer(content):
        epoch = int(match.group(1))
        loss = float(match.group(2))
        acc = float(match.group(3))
        results['loss'].append((epoch, loss))
        results['acc'].append((epoch, acc))
    
    return results


def compute_average_metrics(results: Dict, metric: str = 'mAP') -> List[Tuple[int, float]]:
    """计算所有数据集的平均指标（平等对待）"""
    all_metrics = defaultdict(list)
    
    # 收集所有数据集的指标
    for dataset_name, data in results['datasets'].items():
        for epoch, value in data[metric]:
            all_metrics[epoch].append(value)
    
    # 如果有AG-ReID.v2跨域测试，也加入平均（将跨域平均作为一个数据集）
    if results['ag_cross_domain']:
        for epoch, epoch_data in results['ag_cross_domain'].items():
            avg_value = sum(d[metric] for d in epoch_data.values()) / len(epoch_data)
            all_metrics[epoch].append(avg_value)
    
    # 计算每个epoch的平均值
    metrics = [(epoch, sum(values) / len(values)) 
               for epoch, values in sorted(all_metrics.items())]
    metrics.sort(key=lambda x: x[0])
    
    return metrics


def analyze_curve_trend(metrics: List[Tuple[int, float]], window: int = 3) -> Dict:
    """分析曲线变化趋势"""
    if len(metrics) < window:
        return {'trend': 'insufficient_data', 'slope': 0, 'acceleration': 0}
    
    epochs = [e for e, _ in metrics]
    values = [v for _, v in metrics]
    
    # 计算最近window个点的平均斜率（变化率）
    recent_epochs = epochs[-window:]
    recent_values = values[-window:]
    
    # 线性拟合计算斜率
    if HAS_NUMPY and len(recent_epochs) >= 2:
        slope = np.polyfit(recent_epochs, recent_values, 1)[0]
    elif len(recent_epochs) >= 2:
        # 简单线性回归（最小二乘法）
        n = len(recent_epochs)
        sum_x = sum(recent_epochs)
        sum_y = sum(recent_values)
        sum_xy = sum(x * y for x, y in zip(recent_epochs, recent_values))
        sum_x2 = sum(x * x for x in recent_epochs)
        slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x) if (n * sum_x2 - sum_x * sum_x) != 0 else 0
    else:
        slope = 0
    
    # 计算加速度（二阶导数近似：最近斜率 - 之前斜率）
    if len(metrics) >= window * 2:
        prev_epochs = epochs[-window*2:-window]
        prev_values = values[-window*2:-window]
        if HAS_NUMPY and len(prev_epochs) >= 2:
            prev_slope = np.polyfit(prev_epochs, prev_values, 1)[0]
        elif len(prev_epochs) >= 2:
            n = len(prev_epochs)
            sum_x = sum(prev_epochs)
            sum_y = sum(prev_values)
            sum_xy = sum(x * y for x, y in zip(prev_epochs, prev_values))
            sum_x2 = sum(x * x for x in prev_epochs)
            prev_slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x) if (n * sum_x2 - sum_x * sum_x) != 0 else 0
        else:
            prev_slope = 0
        acceleration = slope - prev_slope
    else:
        acceleration = 0
    
    # 判断趋势
    if slope > 0.3:
        trend = 'increasing_fast'
    elif slope > 0.1:
        trend = 'increasing_slow'
    elif slope > -0.1:
        trend = 'plateau'
    else:
        trend = 'decreasing'
    
    # 计算变化幅度（最近一次相对于最佳值的改进）
    best_value = max(values)
    latest_value = values[-1]
    improvement = latest_value - best_value
    
    return {
        'trend': trend,
        'slope': slope,
        'acceleration': acceleration,
        'best_value': best_value,
        'latest_value': latest_value,
        'improvement': improvement,
        'best_epoch': epochs[values.index(best_value)],
        'latest_epoch': epochs[-1],
    }


def plot_training_curves(results: Dict, output_path: str):
    """绘制训练曲线图"""
    if not HAS_MATPLOTLIB:
        print("无法生成曲线图：未安装 matplotlib")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Training Curves Analysis', fontsize=16, fontweight='bold')
    
    # 1. 所有数据集的平均 mAP 曲线
    ax1 = axes[0, 0]
    avg_mAP = compute_average_metrics(results, 'mAP')
    if avg_mAP:
        epochs, values = zip(*avg_mAP)
        ax1.plot(epochs, values, 'b-o', linewidth=2, markersize=6, label='Average mAP (All Datasets)')
        
        # 标注最佳点
        if HAS_NUMPY:
            best_idx = np.argmax(values)
        else:
            best_idx = max(range(len(values)), key=lambda i: values[i])
        best_epoch = epochs[best_idx]
        best_value = values[best_idx]
        ax1.plot(best_epoch, best_value, 'r*', markersize=15, label=f'Best: Epoch {best_epoch}')
        ax1.annotate(f'Best: {best_value:.2f}%', 
                    xy=(best_epoch, best_value),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('mAP (%)', fontsize=12)
    ax1.set_title('Average mAP Across All Datasets', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. 所有数据集的平均 Rank-1 曲线
    ax2 = axes[0, 1]
    avg_rank1 = compute_average_metrics(results, 'rank1')
    if avg_rank1:
        epochs, values = zip(*avg_rank1)
        ax2.plot(epochs, values, 'g-o', linewidth=2, markersize=6, label='Average Rank-1 (All Datasets)')
        
        if HAS_NUMPY:
            best_idx = np.argmax(values)
        else:
            best_idx = max(range(len(values)), key=lambda i: values[i])
        best_epoch = epochs[best_idx]
        best_value = values[best_idx]
        ax2.plot(best_epoch, best_value, 'r*', markersize=15, label=f'Best: Epoch {best_epoch}')
    
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Rank-1 (%)', fontsize=12)
    ax2.set_title('Average Rank-1 Across All Datasets', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 3. 各数据集 mAP 曲线对比
    ax3 = axes[1, 0]
    if HAS_NUMPY:
        colors = plt.cm.tab10(np.linspace(0, 1, len(results['datasets'])))
    else:
        # 使用固定颜色列表
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                 '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        colors = colors[:len(results['datasets'])]
    for idx, (dataset_name, data) in enumerate(sorted(results['datasets'].items())):
        if data['mAP']:
            metrics = sorted(data['mAP'], key=lambda x: x[0])
            epochs, values = zip(*metrics)
            ax3.plot(epochs, values, 'o-', linewidth=1.5, markersize=4, 
                    color=colors[idx], label=dataset_name, alpha=0.7)
    
    # 如果有AG-ReID.v2跨域测试，也绘制
    if results['ag_cross_domain']:
        ag_avg = []
        for epoch in sorted(results['ag_cross_domain'].keys()):
            epoch_data = results['ag_cross_domain'][epoch]
            avg_mAP = sum(d['mAP'] for d in epoch_data.values()) / len(epoch_data)
            ag_avg.append((epoch, avg_mAP))
        if ag_avg:
            epochs, values = zip(*ag_avg)
            ax3.plot(epochs, values, 's-', linewidth=2, markersize=6, 
                    color='red', label='AG-ReID.v2 (Cross-domain Avg)', alpha=0.8)
    
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('mAP (%)', fontsize=12)
    ax3.set_title('mAP Curves for Each Dataset', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    
    # 4. 训练损失曲线（如果有）
    ax4 = axes[1, 1]
    if results['loss']:
        loss_data = sorted(results['loss'], key=lambda x: x[0])
        epochs, losses = zip(*loss_data)
        ax4.plot(epochs, losses, 'r-o', linewidth=2, markersize=4, label='Training Loss')
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('Loss', fontsize=12)
        ax4.set_title('Training Loss', fontsize=13, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        ax4.legend()
    else:
        ax4.text(0.5, 0.5, 'No Loss Data', ha='center', va='center', fontsize=14)
        ax4.set_title('Training Loss (No Data)', fontsize=13)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ 训练曲线图已保存至: {output_path}")


def print_analysis(log_path: str, save_plot: bool = True):
    """打印分析结果并生成曲线图"""
    print(f"\n{'='*80}")
    print(f"训练曲线分析: {log_path}")
    print(f"{'='*80}\n")
    
    results = parse_log_file(log_path)
    
    if not results['epochs']:
        print("❌ 未找到评估结果，请检查日志文件格式")
        return
    
    epochs = sorted(results['epochs'])
    print(f"📊 训练轮数范围: {epochs[0]} - {epochs[-1]} (共 {len(epochs)} 次评估)\n")
    
    # 计算所有数据集的平均指标（平等对待）
    avg_mAP = compute_average_metrics(results, 'mAP')
    avg_rank1 = compute_average_metrics(results, 'rank1')
    
    if not avg_mAP:
        print("❌ 无法计算平均指标")
        return
    
    # 分析曲线趋势
    trend_info = analyze_curve_trend(avg_mAP)
    
    print("📈 所有数据集平均指标（平等对待）:")
    print("-" * 80)
    print(f"最佳 mAP: {trend_info['best_value']:.2f}% (Epoch {trend_info['best_epoch']})")
    print(f"最新 mAP: {trend_info['latest_value']:.2f}% (Epoch {trend_info['latest_epoch']})")
    print(f"相对最佳改进: {trend_info['improvement']:+.2f}%")
    print()
    
    # 曲线变化分析
    print("📉 曲线变化趋势分析:")
    print("-" * 80)
    trend_desc = {
        'increasing_fast': '快速上升 ⬆️⬆️',
        'increasing_slow': '缓慢上升 ⬆️',
        'plateau': '平台期 ➡️',
        'decreasing': '下降 ⬇️',
        'insufficient_data': '数据不足'
    }
    print(f"趋势: {trend_desc.get(trend_info['trend'], trend_info['trend'])}")
    print(f"最近变化率（斜率）: {trend_info['slope']:+.3f} %/epoch")
    print(f"加速度: {trend_info['acceleration']:+.3f} %/epoch²")
    print()
    
    # 各数据集详情
    print("📊 各数据集详情:")
    print("-" * 80)
    for dataset_name in sorted(results['datasets'].keys()):
        data = results['datasets'][dataset_name]
        if not data['mAP']:
            continue
        
        metrics = sorted(data['mAP'], key=lambda x: x[0])
        best_epoch, best_mAP = max(metrics, key=lambda x: x[1])
        latest_epoch, latest_mAP = metrics[-1]
        
        # 计算该数据集的趋势
        ds_trend = analyze_curve_trend(metrics)
        
        print(f"\n{dataset_name}:")
        print(f"  最佳: Epoch {best_epoch:3d} - mAP: {best_mAP:6.2f}%")
        print(f"  最新: Epoch {latest_epoch:3d} - mAP: {latest_mAP:6.2f}%")
        print(f"  趋势: {trend_desc.get(ds_trend['trend'], ds_trend['trend'])} "
              f"(斜率: {ds_trend['slope']:+.3f})")
        
        if latest_mAP < best_mAP - 2.0:
            print(f"  ⚠️  可能过拟合: 比最佳低 {best_mAP - latest_mAP:.2f}%")
    
    # AG-ReID.v2跨域测试（作为信息展示，不影响判断）
    if results['ag_cross_domain']:
        print(f"\n🎯 AG-ReID.v2 跨域测试（参考信息）:")
        print("-" * 80)
        ag_epochs = sorted(results['ag_cross_domain'].keys())
        for epoch in ag_epochs[-3:]:  # 只显示最近3次
            epoch_data = results['ag_cross_domain'][epoch]
            avg_mAP = sum(d['mAP'] for d in epoch_data.values()) / len(epoch_data)
            avg_rank1 = sum(d['rank1'] for d in epoch_data.values()) / len(epoch_data)
            print(f"Epoch {epoch:3d}: 平均 mAP: {avg_mAP:6.2f}% | 平均 Rank-1: {avg_rank1:6.2f}%")
    
    # 基于曲线变化给出建议
    print(f"\n{'='*80}")
    print("💡 训练建议（基于曲线变化幅度）:")
    print("-" * 80)
    
    slope = trend_info['slope']
    improvement = trend_info['improvement']
    
    if slope > 0.3:
        print("✅ 曲线快速上升，建议继续训练")
        print(f"   最近变化率: {slope:.3f} %/epoch，仍有明显改进空间")
    elif slope > 0.1:
        print("✅ 曲线缓慢上升，可以继续训练观察")
        print(f"   最近变化率: {slope:.3f} %/epoch，改进较慢但稳定")
    elif slope > -0.1:
        print("⚠️  曲线进入平台期，建议考虑停止训练")
        print(f"   最近变化率: {slope:.3f} %/epoch，改进已停滞")
        if improvement < -1.0:
            print(f"   ⚠️  最新结果比最佳低 {abs(improvement):.2f}%，可能已过拟合")
    else:
        print("🛑 曲线下降，建议立即停止训练")
        print(f"   最近变化率: {slope:.3f} %/epoch，模型性能在下降")
        print(f"   ✅ 建议使用 Epoch {trend_info['best_epoch']} 的模型（最佳 mAP: {trend_info['best_value']:.2f}%）")
    
    if improvement < -2.0:
        print(f"\n⚠️  严重过拟合警告: 最新结果比最佳低 {abs(improvement):.2f}%")
        print(f"   强烈建议使用 Epoch {trend_info['best_epoch']} 的模型")
    
    print(f"\n{'='*80}\n")
    
    # 生成曲线图
    if save_plot and HAS_MATPLOTLIB:
        plot_dir = os.path.dirname(log_path) or '.'
        plot_name = os.path.basename(log_path).replace('.txt', '_curves.png')
        plot_path = os.path.join(plot_dir, plot_name)
        plot_training_curves(results, plot_path)


def main():
    parser = argparse.ArgumentParser(description="分析训练日志，基于曲线变化判断最佳训练轮数")
    parser.add_argument("log_file", help="训练日志文件路径")
    parser.add_argument("--no-plot", action="store_true", help="不生成曲线图")
    args = parser.parse_args()
    
    print_analysis(args.log_file, save_plot=not args.no_plot)


if __name__ == "__main__":
    main()
