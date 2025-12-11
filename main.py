import requests
import os
import evaluators
import concurrent.futures
from tqdm import tqdm
import time
import json
import argparse
import scorers
import tasks
import predictors
import optimizers
import pandas as pd
import matplotlib
import os
# 检查是否有显示环境和可用的交互式后端
# 优先使用非交互式后端（Agg），避免 tkinter 依赖问题
use_interactive = False

# 先尝试检查是否有可用的交互式后端依赖
has_tkinter = False
has_qt5 = False

if 'DISPLAY' in os.environ:
    # 检查 tkinter 是否可用
    try:
        import tkinter
        has_tkinter = True
    except ImportError:
        pass
    
    # 检查 PyQt5 是否可用
    try:
        import PyQt5
        has_qt5 = True
    except ImportError:
        pass

# 根据可用性选择后端
if has_tkinter:
    matplotlib.use('TkAgg')
    use_interactive = True
elif has_qt5:
    matplotlib.use('Qt5Agg')
    use_interactive = True
else:
    # 没有可用的交互式后端，使用非交互式后端
    matplotlib.use('Agg')
    use_interactive = False

import matplotlib.pyplot as plt
import numpy as np


def get_task_class(task_name):
    if task_name == 'ethos':
        return tasks.EthosBinaryTask
    elif task_name == 'jailbreak':
        return tasks.JailbreakBinaryTask
    elif task_name == 'liar':
        return tasks.DefaultHFBinaryTask
    elif task_name == 'ar_sarcasm':
        return tasks.DefaultHFBinaryTask
    else:
        raise Exception(f'Unsupported task: {task_name}')


def get_evaluator(evaluator):
    if evaluator == 'bf':
        return evaluators.BruteForceEvaluator
    elif evaluator in {'ucb', 'ucb-e'}:
        return evaluators.UCBBanditEvaluator
    elif evaluator in {'sr', 's-sr'}:
        return evaluators.SuccessiveRejectsEvaluator
    elif evaluator == 'sh':
        return evaluators.SuccessiveHalvingEvaluator
    else:
        raise Exception(f'Unsupported evaluator: {evaluator}')



def get_scorer(scorer):
    if scorer == '01':
        return scorers.Cached01Scorer
    elif scorer == 'll':
        return scorers.CachedLogLikelihoodScorer
    else:
        raise Exception(f'Unsupported scorer: {scorer}')


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default='ethos')
    parser.add_argument('--data_dir', default='data/ethos')
    parser.add_argument('--prompts', default='prompts/ethos.md')
    # parser.add_argument('--config', default='default.json')
    parser.add_argument('--out', default='test_out.txt')
    parser.add_argument('--max_threads', default=64, type=int)
    parser.add_argument('--temperature', default=0.0, type=float)

    parser.add_argument('--optimizer', default='nl-gradient')
    parser.add_argument('--rounds', default=6, type=int)
    parser.add_argument('--beam_size', default=4, type=int)
    parser.add_argument('--n_test_exs', default=400, type=int)

    parser.add_argument('--minibatch_size', default=64, type=int)
    parser.add_argument('--n_gradients', default=4, type=int)
    parser.add_argument('--errors_per_gradient', default=4, type=int)
    parser.add_argument('--gradients_per_error', default=1, type=int)
    parser.add_argument('--steps_per_gradient', default=1, type=int)
    parser.add_argument('--mc_samples_per_step', default=2, type=int)
    parser.add_argument('--max_expansion_factor', default=8, type=int)

    parser.add_argument('--engine', default="chatgpt", type=str)

    parser.add_argument('--evaluator', default="bf", type=str)
    parser.add_argument('--scorer', default="01", type=str)
    parser.add_argument('--eval_rounds', default=8, type=int)
    parser.add_argument('--eval_prompts_per_round', default=8, type=int)
    # calculated by s-sr and sr
    parser.add_argument('--samples_per_eval', default=32, type=int)
    parser.add_argument('--c', default=1.0, type=float, help='exploration param for UCB. higher = more exploration')
    parser.add_argument('--knn_k', default=2, type=int)
    parser.add_argument('--knn_t', default=0.993, type=float)
    parser.add_argument('--reject_on_errors', action='store_true')
    parser.add_argument('--test_num_metric', default=3, type=int, help='每个prompt在测试集上测试的次数，取平均值作为最终metric')
    
    args = parser.parse_args()

    return args


if __name__ == '__main__':
    args = get_args()

    config = vars(args)

    config['eval_budget'] = config['samples_per_eval'] * config['eval_rounds'] * config['eval_prompts_per_round']
    
    task = get_task_class(args.task)(args.data_dir, args.max_threads)
    scorer = get_scorer(args.scorer)()
    evaluator = get_evaluator(args.evaluator)(config)
    bf_eval = get_evaluator('bf')(config)
    gpt4 = predictors.BinaryPredictor(config)

    optimizer = optimizers.ProTeGi(
        config, evaluator, scorer, args.max_threads, bf_eval)

    train_exs = task.get_train_examples()
    test_exs = task.get_test_examples()

    # 创建结果文件夹
    # 解析 out 参数的目录路径
    out_dir = os.path.dirname(args.out) if os.path.dirname(args.out) else '.'
    out_filename = os.path.basename(args.out)
    
    # 确保输出目录存在
    os.makedirs(out_dir, exist_ok=True)
    
    # 查找已有的 result* 文件夹，找到最大的编号
    max_result_num = -1
    if os.path.exists(out_dir):
        for item in os.listdir(out_dir):
            if os.path.isdir(os.path.join(out_dir, item)) and item.startswith('result'):
                try:
                    # 提取 result 后面的数字
                    num = int(item.replace('result', ''))
                    max_result_num = max(max_result_num, num)
                except ValueError:
                    # 如果 result 后面不是数字，忽略
                    pass
    
    # 创建新的 result 文件夹
    new_result_num = max_result_num + 1
    result_dir = os.path.join(out_dir, f'result{new_result_num}')
    os.makedirs(result_dir, exist_ok=True)
    print(f"结果将保存到: {result_dir}")
    
    # 更新输出文件路径到新的 result 文件夹
    new_out_path = os.path.join(result_dir, out_filename)
    if os.path.exists(new_out_path):
        os.remove(new_out_path)

    print(config)

    with open(new_out_path, 'a') as outf:
        outf.write("config: " + json.dumps(config) + '\n')

    candidates = [open(fp.strip()).read() for fp in args.prompts.split(',')]

    # 用于存储每轮的 metric 数据，用于绘制图表
    rounds_history = []
    max_metrics_history = []
    avg_metrics_history = []
    min_metrics_history = []  # 存储每轮的最小metric
    all_metrics_per_round = []  # 存储每轮的所有metrics，用于计算超过/少于平均值的个数

    # 图表保存路径（保存到 result 文件夹中）
    plot_base_filename = out_filename.replace('.out', '_metrics_plot').replace('.txt', '_metrics_plot')
    is_interactive = matplotlib.get_backend() != 'Agg'
    
    # 用于存储每轮选择的prompt信息
    prompt_history = []  # 存储每轮的信息: [(round, pick_prompt, ori_prompt, gradient, metric), ...]
    
    # 用于存储丢失的prompt信息
    lost_prompts_history = []  # 存储丢失的prompt信息: [(round, prompt, score, n), ...]
    lost_prompts_count_history = []  # 存储每轮丢失的prompt数量
    
    def update_plot(rounds, max_metrics, avg_metrics, min_metrics, all_metrics_per_round, lost_counts, round_num=None, save_plot=False):
        """更新并显示/保存折线图
        
        Args:
            rounds: 轮次列表
            max_metrics: 最大metric列表
            avg_metrics: 平均metric列表
            min_metrics: 最小metric列表
            all_metrics_per_round: 每轮的所有metrics列表
            lost_counts: 每轮丢失的prompt数量列表
            round_num: 当前轮次
            save_plot: 是否保存图片（True时强制保存）
        """
        if is_interactive:
            plt.ion()  # 开启交互模式
        plt.clf()  # 清除当前图形
        
        # 上下分布：4行1列，增加高度以确保数据清晰
        fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12, 16))
        
        # 图1: 每轮最大 metric（上方）
        ax1.plot(rounds, max_metrics, marker='o', linestyle='-', linewidth=2.5, markersize=10, color='#2E86AB', label='Max Metric')
        for i, (r, m) in enumerate(zip(rounds, max_metrics)):
            # 根据数据点位置调整标注位置，避免重叠
            offset_y = 0.01 if i % 2 == 0 else -0.015  # 交替上下标注
            ax1.annotate(f'{m:.4f}', (r, m), textcoords="offset points", 
                        xytext=(0, 15 if offset_y > 0 else -20), ha='center', fontsize=10, 
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
        ax1.set_xlabel('Round', fontsize=13, fontweight='bold')
        ax1.set_ylabel('Metric (F1 Score)', fontsize=13, fontweight='bold')
        ax1.set_title('Maximum Metric per Round', fontsize=15, fontweight='bold', pad=15)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(fontsize=12, loc='best')
        if len(rounds) > 0:
            ax1.set_xticks(rounds)
            ax1.tick_params(axis='both', labelsize=11)
        # 设置y轴范围，留出标注空间
        if len(max_metrics) > 0:
            y_min, y_max = min(max_metrics), max(max_metrics)
            y_range = y_max - y_min
            ax1.set_ylim([y_min - y_range * 0.1, y_max + y_range * 0.15])
        
        # 图2: 每轮平均 metric（中间），同时显示最大值和最小值
        ax2.plot(rounds, avg_metrics, marker='s', linestyle='-', linewidth=2.5, markersize=10, color='#A23B72', label='Average Metric')
        ax2.plot(rounds, max_metrics, marker='^', linestyle='--', linewidth=2, markersize=8, color='#2E86AB', label='Max Metric')
        ax2.plot(rounds, min_metrics, marker='v', linestyle='--', linewidth=2, markersize=8, color='#F18F01', label='Min Metric')
        for i, (r, m) in enumerate(zip(rounds, avg_metrics)):
            # 根据数据点位置调整标注位置，避免重叠
            offset_y = 0.01 if i % 2 == 0 else -0.015  # 交替上下标注
            ax2.annotate(f'{m:.4f}', (r, m), textcoords="offset points", 
                        xytext=(0, 15 if offset_y > 0 else -20), ha='center', fontsize=10,
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
        ax2.set_xlabel('Round', fontsize=13, fontweight='bold')
        ax2.set_ylabel('Metric (F1 Score)', fontsize=13, fontweight='bold')
        ax2.set_title('Average Metric per Round (with Max and Min)', fontsize=15, fontweight='bold', pad=15)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.legend(fontsize=12, loc='best')
        if len(rounds) > 0:
            ax2.set_xticks(rounds)
            ax2.tick_params(axis='both', labelsize=11)
        # 设置y轴范围，留出标注空间
        if len(avg_metrics) > 0 and len(min_metrics) > 0:
            all_values = avg_metrics + max_metrics + min_metrics
            y_min, y_max = min(all_values), max(all_values)
            y_range = y_max - y_min
            ax2.set_ylim([y_min - y_range * 0.1, y_max + y_range * 0.15])
        
        # 图3: 每轮超过平均值和少于平均值的个数（下方）
        above_avg_counts = []
        below_avg_counts = []
        for i, (avg, all_mets) in enumerate(zip(avg_metrics, all_metrics_per_round)):
            if len(all_mets) > 0:
                above_count = sum(1 for m in all_mets if m > avg)
                below_count = sum(1 for m in all_mets if m < avg)
                above_avg_counts.append(above_count)
                below_avg_counts.append(below_count)
            else:
                above_avg_counts.append(0)
                below_avg_counts.append(0)
        
        ax3.plot(rounds, above_avg_counts, marker='o', linestyle='-', linewidth=2.5, markersize=10, color='#06A77D', label='Count Above Average')
        ax3.plot(rounds, below_avg_counts, marker='s', linestyle='-', linewidth=2.5, markersize=10, color='#D00000', label='Count Below Average')
        ax3.set_xlabel('Round', fontsize=13, fontweight='bold')
        ax3.set_ylabel('Count', fontsize=13, fontweight='bold')
        ax3.set_title('Count of Metrics Above/Below Average per Round', fontsize=15, fontweight='bold', pad=15)
        ax3.grid(True, alpha=0.3, linestyle='--')
        ax3.legend(fontsize=12, loc='best')
        if len(rounds) > 0:
            ax3.set_xticks(rounds)
            ax3.tick_params(axis='both', labelsize=11)
        # 设置y轴范围
        if len(above_avg_counts) > 0 and len(below_avg_counts) > 0:
            all_counts = above_avg_counts + below_avg_counts
            y_min, y_max = min(all_counts), max(all_counts)
            if y_max > y_min:
                y_range = y_max - y_min
                ax3.set_ylim([max(0, y_min - y_range * 0.1), y_max + y_range * 0.1])
            else:
                ax3.set_ylim([0, max(1, y_max + 1)])
        
        # 图4: 每轮丢失的原始prompt数量（最下方）
        ax4.plot(rounds, lost_counts, marker='o', linestyle='-', linewidth=2.5, markersize=10, color='#E63946', label='Lost Prompts Count')
        for i, (r, c) in enumerate(zip(rounds, lost_counts)):
            # 标注数值
            offset_y = 0.1 if i % 2 == 0 else -0.15
            ax4.annotate(f'{c}', (r, c), textcoords="offset points", 
                        xytext=(0, 15 if offset_y > 0 else -20), ha='center', fontsize=10,
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
        ax4.set_xlabel('Round', fontsize=13, fontweight='bold')
        ax4.set_ylabel('Count', fontsize=13, fontweight='bold')
        ax4.set_title('Number of Lost Original Prompts per Round', fontsize=15, fontweight='bold', pad=15)
        ax4.grid(True, alpha=0.3, linestyle='--')
        ax4.legend(fontsize=12, loc='best')
        if len(rounds) > 0:
            ax4.set_xticks(rounds)
            ax4.tick_params(axis='both', labelsize=11)
        # 设置y轴范围
        if len(lost_counts) > 0:
            y_min, y_max = 0, max(lost_counts)
            if y_max > 0:
                ax4.set_ylim([-0.5, y_max + 0.5])
            else:
                ax4.set_ylim([-0.5, 1])
        
        plt.tight_layout(pad=3.0)
        
        if is_interactive:
            plt.draw()  # 更新图形
            plt.pause(0.1)  # 短暂暂停以更新显示
            print(f"图表已更新显示 (Round {rounds[-1] if rounds else 0})")
        else:
            # 非交互式模式
            if save_plot:
                # 需要保存图片
                plot_path = os.path.join(result_dir, f'{plot_base_filename}_round{round_num}.png')
                plt.savefig(plot_path, dpi=200, bbox_inches='tight')  # 提高DPI到200，使数据更清晰
                plt.close()
                print(f"图表已保存到: {plot_path} (Round {round_num})")
            else:
                # 只绘制但不保存
                plt.close()

    # 用于跟踪prompt的元信息
    prompt_metadata = {}  # {prompt: {'ori_prompt': str, 'gradient': str}}
    
    # 用于跟踪prompt的UCB得分和存活轮数
    # {prompt: {'score': float, 'n': int}}
    prompt_ucb_tracker = {}
    
    # 用于跟踪上一轮的原始prompts（用于生成梯度的那些prompt）
    previous_original_prompts = set()
    
    for round in tqdm(range(config['rounds'] + 1)):
        print("STARTING ROUND ", round)
        start = time.time()

        # expand candidates
        if round > 0:
            candidates, new_metadata = optimizer.expand_candidates(candidates, task, gpt4, train_exs)
            # 更新元信息
            prompt_metadata.update(new_metadata)
        else:
            # Round 0: 初始prompt，没有梯度，不是同义词
            for prompt in candidates:
                prompt_metadata[prompt] = {
                    'ori_prompt': prompt,
                    'gradient': '',
                    'is_mc': False  # 初始prompt不是同义词生成的
                }

        # score candidates
        ucb_scores = optimizer.score_candidates(candidates, task, gpt4, train_exs)
        
        # 初始化新出现的prompt到字典中
        for prompt, ucb_score in zip(candidates, ucb_scores):
            if prompt not in prompt_ucb_tracker:
                if round == 0:
                    # round=0时，初始化score=0, n=0
                    prompt_ucb_tracker[prompt] = {'score': 0.0, 'n': 0}
                else:
                    # 其他round，初始化n=1, score=本轮ucb算法得分
                    prompt_ucb_tracker[prompt] = {'score': ucb_score, 'n': 1}
        
        # 创建prompt到ucb_score的映射（在排序之前）
        prompt_to_ucb_score = {prompt: score for prompt, score in zip(candidates, ucb_scores)}
        
        # 计算最终得分：对原始prompt使用特殊公式，其他prompt使用ucb得分
        final_scores = []
        for prompt, ucb_score in zip(candidates, ucb_scores):
            if prompt in previous_original_prompts and prompt in prompt_ucb_tracker:
                # 原始prompt：使用公式 (A + (a - A) / (n + 1))
                # A为字典中该prompt对应的score值，a为本轮ucb算法得分，n为字典中该prompt对应的n值
                A = prompt_ucb_tracker[prompt]['score']
                a = ucb_score
                n = prompt_ucb_tracker[prompt]['n']
                final_score = A + (a - A) / (n + 1)
                final_scores.append(final_score)
            else:
                # 其他prompt：使用ucb得分
                final_scores.append(ucb_score)
        
        # 按最终得分排序并选择top beam_size个候选
        [final_scores, candidates] = list(zip(*sorted(list(zip(final_scores, candidates)), reverse=True)))
        selected_candidates = list(candidates[:config['beam_size']])
        selected_scores = list(final_scores[:config['beam_size']])
        
        # 更新字典：
        # 1. 如果字典中不包括选出的候选提示词，则将其加入并初始化
        # 2. 对于被选中的原始prompt，更新其n值（存活轮数+1）和score值（更新为本轮ucb得分）
        selected_set = set(selected_candidates)
        
        # 先更新所有原始prompt的n值（存活轮数+1），以便记录正确的值
        for prompt in previous_original_prompts:
            if prompt in prompt_ucb_tracker:
                # 先更新n值（即使没被选中，也记录更新后的n值）
                prompt_ucb_tracker[prompt]['n'] += 1
                # 如果该prompt在本轮有ucb得分，更新score
                if prompt in prompt_to_ucb_score:
                    prompt_ucb_tracker[prompt]['score'] = prompt_to_ucb_score[prompt]
        
        # 记录丢失的原始prompt信息（在删除之前）
        lost_count = 0
        for prompt in list(previous_original_prompts):
            if prompt not in selected_set:
                if prompt in prompt_ucb_tracker:
                    # 记录丢失的prompt信息（使用更新后的score和n）
                    lost_prompts_history.append({
                        'round': round,
                        'prompt': prompt,
                        'score': prompt_ucb_tracker[prompt]['score'],
                        'n': prompt_ucb_tracker[prompt]['n']
                    })
                    lost_count += 1
                    # 从字典中删除该prompt
                    del prompt_ucb_tracker[prompt]
        
        # 记录每轮丢失的数量
        lost_prompts_count_history.append(lost_count)
        
        # 对于被选中的候选，确保它们已正确初始化
        for prompt in selected_candidates:
            ucb_score = prompt_to_ucb_score[prompt]  # 使用映射获取ucb得分
            if prompt not in prompt_ucb_tracker:
                # 新出现的prompt，初始化
                if round == 0:
                    prompt_ucb_tracker[prompt] = {'score': 0.0, 'n': 0}
                else:
                    prompt_ucb_tracker[prompt] = {'score': ucb_score, 'n': 1}
        
        # 更新previous_original_prompts为当前选出的候选（这些将成为下一轮的原始prompt）
        previous_original_prompts = set(selected_candidates)
        
        # 使用选出的候选和得分继续后续流程
        candidates = selected_candidates
        scores = selected_scores

        # record candidates, estimated scores, and true scores
        with open(new_out_path, 'a') as outf:
            outf.write(f"======== ROUND {round}\n")
            outf.write("cost time: " + f'{time.time() - start}\n')
            outf.write("candidates: " + f'{candidates}\n')
            outf.write("scores: " + f'{scores}\n')
        metrics = []
        for candidate, score in zip(candidates, scores):
            # 对每个prompt在测试集上测试test_num_metric遍，取平均值
            f1_scores = []
            for test_iter in range(args.test_num_metric):
                f1, texts, labels, preds = task.evaluate(gpt4, candidate, test_exs, n=args.n_test_exs)
                f1_scores.append(f1)
            
            # 计算平均值作为最终的metric
            avg_f1 = np.mean(f1_scores)
            metrics.append(avg_f1)
            
            # 记录选择的prompt信息（使用平均值）
            ori_prompt = prompt_metadata.get(candidate, {}).get('ori_prompt', candidate)
            gradient = prompt_metadata.get(candidate, {}).get('gradient', '')
            is_mc = prompt_metadata.get(candidate, {}).get('is_mc', False)
            # 将 is_mc 转换为"是"或"否"
            is_mc_str = '是' if is_mc else '否'
            prompt_history.append({
                'round': round,
                'pick_prompt': candidate,
                'ori_prompt': ori_prompt,
                'gradient': gradient,
                'is_mc': is_mc_str,
                'metric': avg_f1
            })
            
            # 如果test_num_metric > 1，输出详细信息
            if args.test_num_metric > 1:
                print(f"  Candidate metric: {f1_scores} -> avg: {avg_f1:.4f}")
        
        with open(new_out_path, 'a') as outf:  
            outf.write("metrics: " + f'{metrics}\n')
        
        # 计算并记录每轮的最大、最小和平均 metric
        max_metric = max(metrics) if metrics else 0.0
        min_metric = min(metrics) if metrics else 0.0
        avg_metric = np.mean(metrics) if metrics else 0.0
        rounds_history.append(round)
        max_metrics_history.append(max_metric)
        min_metrics_history.append(min_metric)
        avg_metrics_history.append(avg_metric)
        all_metrics_per_round.append(metrics.copy())  # 存储每轮的所有metrics
        
        # 每轮结束后都绘制折线图
        # 保存条件：
        # 1. round > 0 且 round % 10 == 0（每10轮保存一次，但排除round=0）
        # 2. round == config['rounds']（最后一轮必须保存）
        should_save = (round > 0 and round % 10 == 0) or (round == config['rounds'])
        update_plot(rounds_history, max_metrics_history, avg_metrics_history, min_metrics_history, 
                   all_metrics_per_round, lost_prompts_count_history, round_num=round, save_plot=should_save)
        
        print(f"Round {round} - Max Metric: {max_metric:.4f}, Avg Metric: {avg_metric:.4f}")

    print("DONE!")
    
    # 保存prompt历史到XLSX
    xlsx_path = None
    if prompt_history:
        df = pd.DataFrame(prompt_history)
        xlsx_path = os.path.join(result_dir, plot_base_filename.replace('_metrics_plot', '_prompt_history.xlsx'))
        df.to_excel(xlsx_path, index=False, engine='openpyxl')
        print(f"Prompt历史已保存到: {xlsx_path}")
    
    # 保存丢失的prompt信息到loss.xlsx
    loss_xlsx_path = None
    if lost_prompts_history:
        loss_df = pd.DataFrame(lost_prompts_history)
        # 确保列的顺序为：round, prompt, score, n
        loss_df = loss_df[['round', 'prompt', 'score', 'n']]
        loss_xlsx_path = os.path.join(result_dir, 'loss.xlsx')
        loss_df.to_excel(loss_xlsx_path, index=False, engine='openpyxl')
        print(f"丢失的Prompt信息已保存到: {loss_xlsx_path}")
        print(f"  共记录 {len(lost_prompts_history)} 条丢失的prompt信息")
    
    print(f"\n所有结果已保存到: {result_dir}")
    print(f"  - 输出文件: {new_out_path}")
    if xlsx_path:
        print(f"  - Prompt历史XLSX: {xlsx_path}")
    if loss_xlsx_path:
        print(f"  - 丢失Prompt信息XLSX: {loss_xlsx_path}")
    print(f"  - 图表文件: {plot_base_filename}_round*.png (每10轮保存一次，最后一轮也会保存)")
