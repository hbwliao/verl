# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import numpy as np
import warnings
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sacrebleu.metrics import CHRF
# from bert_score import score as bert_score
# from bert_score import BERTScorer
import torch

_SOLUTION_CLIP_CHARS = 300


# _bert_scorer = None
# def _get_bert_scorer():
#     global _bert_scorer
#     device = 'cuda' if torch.cuda.is_available() else 'cpu'
#     if _bert_scorer is None:
#         _bert_scorer = BERTScorer(
#             model_type='bert-base-multilingual-cased',
#             lang='en',
#             device=device,  # 强制 CPU，避免和训练抢 GPU 显存
#             rescale_with_baseline=False,
#         )
#     return _bert_scorer

    

def compare_tow_str(guess_str,chosen):
    length_guess = len(guess_str.split(' '))
    length_reference = len(chosen.split(' '))

    if length_guess>= length_reference*(1-0.15) and length_guess<= length_reference*(1+0.15):
        return 2.0
    if length_guess>= length_reference*(1-0.3) and length_guess<= length_reference*(1+0.3):
        return 0.5
    if length_guess>= length_reference*(1-0.5) and length_guess<= length_reference*(1+0.5):
        return -1
    return -1.5

#不要的字符
def no_need_str(guess_str,chosen):

    if 'Sila terjemahkan teks sumber daripada Bahasa Inggeris ke Bahasa Melayu'.lower() in guess_str.lower():
        return -3
    if 'Please translate the source text from Malay to English'.lower() in guess_str.lower():
        return -3
    if len(guess_str.split(' '))>=5 and 'Sila'==guess_str[-4:]:
        return -3
    return 0

def translation_reward(pred, answer, lang_type='English', temperature=1.0, return_details=False):
    """
    基于多种翻译评估指标的综合奖励函数。
    
    参数:
        pred (str): 预测翻译
        answer (str): 参考翻译（正确答案）
        lang_type (str): 语种，支持 'English' 或 'Malay'
        temperature (float): 温度参数，>1 使得分差异更平缓，<1 使差异更尖锐。
                             默认1.0表示不额外平滑。
        return_details (bool): 是否返回各指标详细得分
    
    返回:
        float: 综合奖励得分（0~1之间）。若 return_details=True，则返回包含详细得分的字典。
    """

    # 输入预处理
    pred = str(pred).strip() if pred else ''
    answer = str(answer).strip() if answer else ''
    
    if not pred or not answer:
        # 空输入得分为0
        if return_details:
            return {'combined': 0.0, 'bleu': 0.0, 'chrf': 0.0, 'rouge': 0.0, 'bertscore': 0.0}
        return 0.0
    
    # 定义指标权重（针对弱奖励，BERTScore和chrF++权重较高，因为它们语义/字符级互补）
    base_weights = {
        'bleu': 0.15,
        'chrf': 0.30,
        'rouge': 0.15,
        'bertscore': 0.40
    }
    
    scores = {}
    used_weights = {}
    
    # 1. BLEU (基于n-gram，语言无关)
    try:
        ref_tokens = [answer.split()]
        cand_tokens = pred.split()
        smooth_fn = SmoothingFunction().method4
        bleu = sentence_bleu(ref_tokens, cand_tokens,
                             weights=(0.25, 0.25, 0.25, 0.25),
                             smoothing_function=smooth_fn)
        scores['bleu'] = float(bleu)
        used_weights['bleu'] = base_weights['bleu']
    except Exception as e:
        print(f"BLEU计算失败: {e}")
    
    # 2. chrF++ (字符级n-gram，语言无关，适合低资源语言)
    try:
        chrf_metric = CHRF(word_order=2)  # chrF++ (字符级4-gram + 词级2-gram)
        chrf_score = chrf_metric.sentence_score(pred, [answer])
        scores['chrf'] = chrf_score.score / 100.0  # chrF原始分数是0-100，归一化到0-1
        used_weights['chrf'] = base_weights['chrf']
    except Exception as e:
        print(f"chrF++计算失败: {e}")
    
    # 3. ROUGE-L (最长公共子序列，语言无关)
    try:
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        rouge_scores = scorer.score(answer, pred)
        scores['rouge'] = rouge_scores['rougeL'].fmeasure
        used_weights['rouge'] = base_weights['rouge']
    except Exception as e:
        print(f"ROUGE计算失败: {e}")
        
    
    # 4. BERTScore (基于上下文的语义相似度，使用多语言模型)
    # try:
    #     # 对于英语和马来语，统一使用多语言BERT模型
    #     model_type = 'bert-base-multilingual-cased'
    #     # 根据语言设置设备，若GPU可用则用cuda，否则cpu
        
    #     device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
    #     P, R, F1 = bert_score([pred], [answer], lang='en',  # lang参数对多语言模型影响不大
    #                           model_type=model_type,
    #                           device=device,
    #                           verbose=False)
    #     scores['bertscore'] = float(F1[0])
    #     used_weights['bertscore'] = base_weights['bertscore']
    # except Exception as e:
    #     print(f"BERTScore计算失败: {e}")


    # try:
    #     scorer = _get_bert_scorer()
    #     P, R, F1 = scorer.score([pred], [answer])
    #     scores['bertscore'] = float(F1[0])
    #     used_weights['bertscore'] = base_weights['bertscore']
    # except Exception as e:
    #     print(f"BERTScore计算失败: {e}")


    
    # 检查是否有可用指标
    if not scores:
        # 所有指标均失败，返回0
        if return_details:
            return {'combined': 0.0}
        return 0.0
    
    # 重新归一化权重（排除失败的指标）
    total_weight = sum(used_weights.values())
    if total_weight > 0:
        normalized_weights = {k: v / total_weight for k, v in used_weights.items()}
    else:
        # 不应该发生，但以防万一
        return 0.0
    
    # 计算加权综合得分
    combined = sum(scores[metric] * normalized_weights[metric] for metric in scores.keys())
    
    # 应用温度参数进行平滑变换（可选）
    if temperature != 1.0:
        # 使用sigmoid变换：将得分从[0,1]映射到更平滑的分布
        # 先logit变换：x = log(p/(1-p))，然后用温度缩放后sigmoid
        # 为避免除零，限制范围
        p = np.clip(combined, 1e-7, 1 - 1e-7)
        logit = np.log(p / (1 - p))
        scaled_logit = logit / temperature
        combined = 1 / (1 + np.exp(-scaled_logit))
    
    if return_details:
        scores['combined'] = combined
        return scores
    else:
        return combined



def compute_score(data_source, solution_str, ground_truth, extra_info, method="strict", format_score=0.0, score=1.0):
    # print('调用compute_score')

    """The scoring function for GSM8k.

    Reference: Trung, Luong, et al. "Reft: Reasoning with reinforced fine-tuning." Proceedings of the 62nd Annual
    Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 2024.

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    
    source_lang_type = extra_info['source_lang_type']
    rejected_str = extra_info['rejected']

    #和reference 长度对比
    score1 = compare_tow_str(solution_str,ground_truth)
    #bleu和相似度
    score2 = translation_reward(solution_str, ground_truth, source_lang_type)

    score3 = no_need_str(solution_str,ground_truth)
    if score3!=0:
        print('\n\n\n*********捕获*********{}\n\n\n'.format(score3))

    return score1*0.3 + score2*0.7 + score3




