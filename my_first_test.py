"""
我的第一个 DeepEval 测试（使用火山方舟 ARK · ark-code-latest）
=============================================================
运行方式：
    deepeval test run my_first_test.py

这个文件演示了 4 种最常见的评测场景，使用火山方舟（Volcengine ARK）的
ark-code-latest 路由模型作为评测模型：
    1. G-Eval     — 用 LLM 当裁判，按自定义标准打分
    2. Answer Relevancy — 回答是否切题
    3. Faithfulness — 回答是否忠实于参考资料（防幻觉）
    4. Hallucination — 是否产生幻觉
"""

import os
import sys

from dotenv import load_dotenv

# 修复 Windows 中文编码问题
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 从项目根目录的 .env 读取 ARK_API_KEY / ARK_BASE_URL / ARK_MODEL_NAME
load_dotenv()

ARK_API_KEY = os.environ["ARK_API_KEY"]
ARK_BASE_URL = os.environ.get(
    "ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3"
)
ARK_MODEL_NAME = os.environ.get("ARK_MODEL_NAME", "ark-code-latest")

from deepeval import assert_test, evaluate
from deepeval.metrics import (
    GEval,
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import LiteLLMModel

# 初始化火山方舟模型（走 OpenAI 兼容协议，litellm 用 openai/ 前缀打自定义 base_url）
ark = LiteLLMModel(
    model=f"openai/{ARK_MODEL_NAME}",
    api_key=ARK_API_KEY,
    base_url=ARK_BASE_URL,
)


# ============================================================
# 场景 1：G-Eval — 自定义标准的通用评测
# ============================================================
def test_correctness():
    """
    用 LLM-as-a-Judge 判断 actual_output 是否正确。
    适合：有"标准答案"的场景。
    """
    metric = GEval(
        name="Correctness",
        criteria="判断 actual_output 是否与 expected_output 表达的意思一致。",
        evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
        threshold=0.5,
        model=ark,
    )
    test_case = LLMTestCase(
        input="如果鞋子不合脚怎么办？",
        actual_output="您可以在 30 天内全额退款，无需额外费用。",
        expected_output="我们提供 30 天全额退款，无额外费用。",
    )
    assert_test(test_case, [metric])


# ============================================================
# 场景 2：Answer Relevancy — 回答是否切题
# ============================================================
def test_answer_relevancy():
    """
    评测 LLM 的回答是否切题，是否没有跑题/废话。
    适合：客服、问答系统等。
    """
    metric = AnswerRelevancyMetric(threshold=0.7, model=ark)
    test_case = LLMTestCase(
        input="Python 怎么读取 CSV 文件？",
        actual_output="你可以用 pandas 库的 read_csv() 函数，例如：pd.read_csv('data.csv')。",
    )
    assert_test(test_case, [metric])


# ============================================================
# 场景 3：Faithfulness — 回答是否忠实于参考资料（防幻觉）
# ============================================================
def test_faithfulness():
    """
    评测 LLM 的回答是否基于给定的参考资料，有没有编造信息。
    适合：RAG 系统、知识库问答。
    """
    metric = FaithfulnessMetric(threshold=0.8, model=ark)
    test_case = LLMTestCase(
        input="美国的总统任职要求是什么？",
        actual_output="必须是美国本土出生公民，至少 35 岁，并在美国居住满 14 年。",
        retrieval_context=[
            "必须是美国本土出生公民。",
            "至少 35 岁。",
            "在美国居住满 14 年。",
        ],
    )
    assert_test(test_case, [metric])


# ============================================================
# 场景 4：Hallucination — 是否产生幻觉
# ============================================================
def test_hallucination():
    """
    评测 LLM 的回答是否与给定上下文矛盾（产生幻觉）。
    注意：这里的 context 是参考资料，不是 expected_output。
    """
    metric = HallucinationMetric(threshold=0.5, model=ark)
    test_case = LLMTestCase(
        input="谁发明了电灯？",
        actual_output="托马斯·爱迪生发明了实用的白炽灯泡。",
        context=[
            "托马斯·爱迪生在 1879 年发明了实用的白炽灯泡。",
            "爱迪生拥有超过 1000 项专利。",
        ],
    )
    assert_test(test_case, [metric])


# ============================================================
# 场景 5：批量评测（用 evaluate 而不是 assert_test）
# ============================================================
def test_batch_evaluate():
    """
    evaluate() 不会抛异常，而是返回详细评分报告。
    适合：在 CI/CD 中收集指标、做回归对比。
    """
    metric = GEval(
        name="Helpfulness",
        criteria="判断 actual_output 对用户是否有帮助、是否完整。",
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.5,
        model=ark,
    )
    test_cases = [
        LLMTestCase(
            input="推荐一本 Python 入门书",
            actual_output="《Python 编程：从入门到实践》非常适合初学者，有大量练习。",
        ),
        LLMTestCase(
            input="推荐一本 Python 入门书",
            actual_output="Python 是一种编程语言。",  # 故意给一个差的回答
        ),
    ]
    # evaluate 返回结果但不抛异常，适合收集指标
    results = evaluate(test_cases, [metric])
    print("\n批量评测结果：")
    for i, result in enumerate(results.test_results, 1):
        for metric_data in result.metrics_data:
            status = "通过" if metric_data.success else "未通过"
            print(f"  用例 {i}: {metric_data.name} = {metric_data.score:.2f} - {status}")


if __name__ == "__main__":
    print("运行批量评测示例：\n")
    test_batch_evaluate()
