#通过bleu来进行比较；
import numpy as np
import warnings
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sacrebleu.metrics import CHRF
from bert_score import score as bert_score
import time

# 忽略不必要的警告
warnings.filterwarnings('ignore')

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
    try:
        # 对于英语和马来语，统一使用多语言BERT模型
        model_type = 'bert-base-multilingual-cased'
        # 根据语言设置设备，若GPU可用则用cuda，否则cpu
        import torch
        # device = 'cuda' if torch.cuda.is_available() else 'cpu'
        device = 'cpu'
        
        P, R, F1 = bert_score([pred], [answer], lang='en',  # lang参数对多语言模型影响不大
                              model_type=model_type,
                              device=device,
                              verbose=False)
        scores['bertscore'] = float(F1[0])
        used_weights['bertscore'] = base_weights['bertscore']
    except Exception as e:
        print(f"BERTScore计算失败: {e}")
    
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

# 英语例子
starttime = time.time()
pred_en = "I like cats very much"
ans_en = "I love cats a lot"
print("英语示例:")
score_en = translation_reward(pred_en, ans_en, lang_type='English', return_details=True)
for k, v in score_en.items():
    print(f"  {k}: {v:.4f}")
print('耗时：',time.time()-starttime)

# 英语例子2
starttime = time.time()
pred_en = "I like cats very much"
ans_en = "I like cats so much"
print("英语示例:")
score_en = translation_reward(pred_en, ans_en, lang_type='English', return_details=True)
for k, v in score_en.items():
    print(f"  {k}: {v:.4f}")
print('耗时：',time.time()-starttime)

# 马来语例子
starttime = time.time()
pred_ms = "Saya suka kucing"
ans_ms = "Saya sangat suka kucing"
print("\n马来语示例:")
score_ms = translation_reward(pred_ms, ans_ms, lang_type='Malay', return_details=True)
for k, v in score_ms.items():
    print(f"  {k}: {v:.4f}")
print('耗时：',time.time()-starttime)

# 仅返回综合得分
simple_score = translation_reward(pred_en, ans_en, lang_type='English')
print(f"\n仅综合得分: {simple_score:.4f}")