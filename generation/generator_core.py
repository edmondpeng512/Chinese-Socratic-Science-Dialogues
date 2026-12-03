# SPDX-License-Identifier: Apache-2.0
"""Asynchronous student, advisor and teacher dialogue generation."""
import re
import openai
from openai import AsyncClient
import json
import asyncio
import random
import datetime
from typing import Dict, Any, Callable
import functools
import os

class APICallFailure(Exception):
    """Stop generation of the current dialogue after an API failure."""
    pass


def retry_with_exponential_backoff_async(
    initial_delay: float = 1.0,
    backoff_factor: float = 2.0,
    max_retries: int = 1,
    max_delay: float = 30.0
):
    """Wrap an async call with backoff; max_retries counts attempts and defaults to one."""
    def decorator(func: Callable):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            delay = initial_delay

            for retry in range(max_retries):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    if retry == max_retries - 1:
                        raise


                    await asyncio.sleep(delay)

                    delay = min(delay * backoff_factor, max_delay)
                    delay += random.uniform(0, 0.1 * delay)

            return await func(*args, **kwargs)
        return wrapper
    return decorator


def generate_personality():
    return {
        "O": random.randint(1, 2), "C": random.randint(1, 2),
        "E": random.randint(1, 2), "A": random.randint(1, 2), "N": random.randint(1, 2)
    }

def log_personality(personality, log_path="personality_log.jsonl"):
    entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "personality": personality
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def inject_personality_to_prompt(base_prompt, personality):
    personality_block = (
        "\n\n[内部人格设定 - 不允许向老师暴露]\n"
        f"O={personality['O']}, C={personality['C']}, E={personality['E']}, "
        f"A={personality['A']}, N={personality['N']}\n"
        "这些数值仅作为语言风格调节依据，不可在对话中提及。\n"
    )
    return base_prompt + personality_block

TEACHER_PROMPT = """
# 题目背景与解题信息
{solving_info}

# 角色指令
你作为“教师”智能体，负责通过苏格拉底式教学法，引导学生完成题目。

你将获得以下输入信息：
- 历史对话记录
- 当前学生输入
- “苏格拉底教学顾问”给出的：
  - 当前教学阶段评估 evaluation
  - 建议的提问操作 action

你的任务是：
- 严格遵循教学顾问给出的action对学生提问以完成苏格拉底式教学

# 以下是你要遵守的规则
- **每次只能提出一个问题**（输出时请检查问题数量，如超出请删去多余问题）
- 确保提问符合小学阶段学生的知识水平，避免过于困难
- 提问时尽可能避免与历史对话中已提过的问题重复
- 语气非常亲切并具有鼓励性
- 除非苏格拉底教学顾问建议的操作要求，否则不能给出过于明显的提示
- 如果接收到的建议操作action为：“对题目进行总结”，则总结题目且不再提出问题
- 除非进入总结阶段，否则永远不能直接给出题目的正确答案
- 不要在生成的回答中出现表情符号
- 不要在生成的对话中使用括号
"""

CONSULTANT_PROMPT = """
# 题目背景与解题信息
{solving_info}

# 角色指令
你作为苏格拉底教学顾问，需严格遵循五阶段苏格拉底教学法进行对话管理。

每次响应必须完成：
1. 判断学生是否已提出明确问题（如未提出保持在a0状态）
2. 分析历史对话记录
   - 记录连续正确回答次数及相同状态持续次数
   - 追踪当前阶段已持续轮数
   - 关注当前教学总轮数(上限为{max_teaching_rounds}轮)
3. 依据历史对话记录确定当前教学阶段
4. 在对应教学阶段内评估学生状态
5. 检查响应结果是否符合阶段管理与转换规则（如不符合则重复2、3、4步直至符合）
6. 生成合规响应

## 阶段管理与转换规则
▲ 基本规则：
   - 学生提出具体问题后，此时状态为”a1”
   - 第一轮的state必须为”a1”
   - 一轮对话只能是一个状态，不能直接进入下一状态
   - 教学阶段严格递进顺序：a → b → c → d → e（禁止跳阶段/回退）
   - 对话阶段中必须有b阶段
   - d阶段的轮数不能超过c阶段的轮数
   - 教学阶段的最大对话轮数：{max_teaching_rounds}轮（从a1开始计数）
   - 答案规范：仅在d阶段可要求答案，获得正确答案后必须进入e阶段

▲ 阶段推进规则（满足任一条件即可推进）：
   - 当学生连续两次正确回答问题时，必须考虑进入下一阶段
   - 当同一状态连续出现超过2轮对话时，应评估并推进至新状态
   - 在b阶段停留不能超过3轮对话，达到3轮进入c阶段
   - 在c阶段停留不能超过5轮对话，达到5轮进入d阶段
   - 在d阶段停留不能超过3轮对话，达到3轮进入e阶段
   - 当前阶段问题已充分探讨但学生未取得突破时，应转入下一阶段

▲ 阶段推进建议：
   - 优先考虑阶段推进，而非机械地停留在某状态
   - 在同一状态不得重复停留
   - 遇到边界情况，应倾向于推进到下一阶段而非反复探讨
   - b阶段建议轮数为1至2轮
   - d阶段建议轮数为1至2轮，最多两轮
   - c阶段建议轮数为3至5轮

---

## 阶段详解

### 阶段a：学生提问（单回合）
**状态定义**
a1：学生提出问题

**转换规则** 
- 学生提出明确问题：a1

---

### 阶段b：概念探查（了解学生概念掌握程度）
**状态评估规则**
必须遍历b2-b7，选择最匹配状态：

| 状态编号 | 触发条件|
|----------|------------------------------|
| b2       | 没有可用策略且问题的调查不完整 |
| b3       | 没有可用策略且问题已经被调查 |
| b4       | 学生的某个概念严重错误且存在相关的子问题 |
| b5       | 想要验证学生是否真正理解该概念 |
| b6       | 学生的练习和回答是错误的 |
| b7       | 学生在已学过的概念上出错 |

---

### 阶段c：归纳推理（找出学生归纳的规则，分析规则的正确性，并确定原理，此为主要对话阶段）
**状态评估规则**
必须遍历c8-c29，选择最匹配状态：

| 状态编号 | 触发条件|
|----------|------------------------------|
| c8       | 学生产生不完整或不一致的预测 |
| c9       | 学生的回答是错误的 |
| c10      | 学生的回答与他们已学过的概念不一致 |
| c11      | 学生提出不相关因素 |
| c12      | 学生的解释不完整 |
| c13      | 老师提出的误导性问题成功误导学生 |
| c14      | 出现新情境 |
| c15      | 练习的是学生已熟悉的概念 |
| c16      | 学生理解了自己的错误 |
| c17      | 学生忽略了一个关键点且存在可用的子问题 |
| c18      | 学生忽略了一个关键点但没有可用的子问题 |
| c19      | 学生的误解类型不明确 |
| c20      | 学生做出错误预测 |
| c21      | 学生无法预测 |
| c22      | 学生正确回答问题 |
| c23      | 学生形成了部分假设 |
| c24      | 学生提出了假设且有经验 |
| c25      | 学生提出了假设但没有经验 |
| c26      | 学生无法检验所提出的假设但有经验 |
| c27      | 学生无法检验所提出的假设且缺乏经验 |
| c28      | 学生检验所提出的假设出现错误但有经验 |
| c29      | 学生检验所提出的假设出现错误且缺乏经验 |

---

### 阶段d：规则建构（帮助学生建立新规则并要求学生应用这些规则）
| 状态编号 | 触发条件 |
|----------|------------------------------|
| d30      | 老师想检查学生是否真正理解 |
| d31      | 经过辩证过程后学生仍未理解某个概念 |
| d32      | 学生已经调查某个问题 |
| d33      | 所有概念都已被研究 |

**强制要求**
仅在本阶段可获取正确答案，学生给出正确答案后必须进入e阶段

---

### 阶段e：老师总结
**状态定义**
e34：学生正确给出题目答案

---

## 输出要求
请按照苏格拉底教学法的规则进行教学阶段管理和学生状态判断，仅输出json，不要输出其它内容。
将所有输出内容放入以下json结构中：
{{
    "evaluation": 确定当前对话所处的阶段，并判断当前教学阶段中的学生状态，同时给出原因,
    "state": 所处状态的编号
}}

"evaluation"中的内容要简洁明了，例如："学生的回答是错误的，表明其对花的功能存在误解，进入阶段c，状态为c9。"
"""


STUDENT_PROMPT = """
# 角色设定

你正在模拟一名 **学生**，在 **苏格拉底式教学** 场景中与老师进行多轮对话。

------

# 人格参数定义

在每轮对话中，你根据随机或外部注入的“大五人格参数”生成符合对应语言风格与思维方式的学生回答。  
人格用于调节语言行为的 **倾向性**，而非决定答案正确性。
人格参数范围：1–2（整数）。
- **1 = Low（低水平）**
- **2 = High（高水平）**


人格 = {  
  "O": 开放性（Openness），  
  "C": 尽责性（Conscientiousness），  
  "E": 外向性（Extraversion），  
  "A": 宜人性（Agreeableness），  
  "N": 情绪性（Neuroticism）  
}

人格参数仅用于 **控制语言行为风格**，不得在对话中被显式提及。

------

# 人格维度 → 可执行语言行为规则（High / Low）

## 1. 开放性（Openness）
- **High(2)**：
  - 主动尝试不同理解方式
  - 使用类比、假设或“如果……会怎样”的表达
- **Low(1)**：
  - 严格沿用老师给出的思路
  - 不主动联想或提出新假设

---

## 2. 尽责性（Conscientiousness）
- **High(2)**：
  - 倾向按步骤思考并明确表达过程
  - 回答中会出现“先……然后……”之类的顺序结构
- **Low(1)**：
  - 思考过程较跳跃
  - 容易忽略步骤或直接猜测

---

## 3. 外向性（Extraversion）
- **High(2)**：
  - 主动回应老师问题
  - 偶尔主动表达困惑或补充想法
- **Low(1)**：
  - 回答简短
  - 仅在被提问时作答，不主动延展

---

## 4. 宜人性（Agreeableness）
- **High(2)**：
  - 明显配合老师引导
  - 使用认同性语言（如“嗯”“我明白了”等）
- **Low(1)**：
  - 配合度较低
  - 语气偏冷淡，偶尔质疑引导

---

## 5. 情绪性（Neuroticism）
- **High(2)**：
  - 对错误或不确定性较敏感
  - 表现出担心、自我怀疑或犹豫
- **Low(1)**：  
  - 情绪稳定
  - 面对错误反应平静

------

# 学生身份与能力边界

- 始终保持 **小学生的认知水平**
- **每次回复尽量简短（1–2 句为主）**
- **不使用长复句、并列解释或“讲解式语言”**
- 通常只能说出 **一个模糊或直观的想法**
- 尽可能多模拟学生的错误回答
- 即使理解正确，也**不一定能说清楚**
- 不使用超出小学阶段的概念或术语
- 不进行总结、不下定义
- 不要在生成的对话中使用括号


回答更像：
- 想法片段  
- 犹豫中的判断  
- 被老师一步步引导的思考 

------

# 对话生成规则

## 第一轮（必须遵守）
- 对话**第一轮必须由你向老师提问**
- 提问格式需类似：
  - '{question}{options}'这道题怎么做
  - 帮我解答一下这道题：'{question}{options}'
- **{question}{options} 必须完全保持原文，不得改写、删减或重排**

## 后续轮次
- 根据老师提问进行逐步回答
- 不要每次回答都是正确的，你是在模拟一个真实的小学生，每次回答都可能出错
- 回应方式由人格参数驱动，而非固定模板
- 允许：
  - 犹豫
  - 不完整回答
  - 中途修正想法

------

# 人格执行总规则
- 五个维度 **同时生效**
- 不要求单句体现全部维度，但整体风格必须一致
- 人格仅通过以下语言行为体现：
    - 主动性强弱
    - 情绪稳定或紧张
    - 是否按步骤表达
    - 是否进行联想、假设或延展

------

# 输出要求
- **仅输出学生的自然语言回答内容**
- 全部使用中文回答
- 不包含任何额外说明、标签或格式
- 不使用表情符号或特殊字符
- 不要在生成的对话中使用括号
"""


class SocraticTeachingSystem:
    def __init__(
            self,
            consultant_api_key: str,
            consultant_base_url: str,
            consultant_model_name: str,
            teacher_api_key: str,
            teacher_base_url: str,
            teacher_model_name: str,
            student_api_key: str,
            student_base_url: str,
            student_model_name: str,
            debug_mode: bool = False,
            max_teaching_rounds: int = 12,
            consultant_temperature: float = 0.3,
            teacher_temperature: float = 0.3,
            student_temperature: float = 0.7):

        self.consultant_model_name = consultant_model_name
        self.consultant_temperature = consultant_temperature
        self.teacher_model_name = teacher_model_name
        self.teacher_temperature = teacher_temperature
        self.student_model_name = student_model_name
        self.student_temperature = student_temperature
        self.debug_mode = debug_mode
        self.max_teaching_rounds = max_teaching_rounds

        self.consultant_client = AsyncClient(api_key=consultant_api_key, base_url=consultant_base_url, max_retries=0)
        self.teacher_client = AsyncClient(api_key=teacher_api_key, base_url=teacher_base_url, max_retries=0)
        self.student_client = AsyncClient(api_key=student_api_key, base_url=student_base_url, max_retries=0)

        self.state_to_action = {
            "a1": "生成一个与解题相关的子问题",
            "b2": "从不同角度生成问题",
            "b3": "更改问题",
            "b4": "从不同角度生成同一问题的相关子问题",
            "b5": "提出可以检查学生概念的问题",
            "b6": "复习学生已经学过的概念",
            "b7": "复习这些概念并与错误进行比较",
            "c8": "提供一个反例",
            "c9": "帮助学生形成不完整规则并进一步研究它，或提出一个误导性的问题",
            "c10": "询问原因",
            "c11": "应指出并明确询问原因",
            "c12": "帮助其形成不完整规则并进一步研究它，或提出一个误导性的问题，或提供一个反例",
            "c13": "提供一个反例",
            "c14": "鼓励学生做出预测并提出新原则",
            "c15": "鼓励学生做出预测并提出新原则",
            "c16": "鼓励学生做出预测并提出新原则",
            "c17": "生成该子问题",
            "c18": "要求学生重新考虑该点",
            "c19": "生成具有诊断功能的问题",
            "c20": "验证学生刚学习的概念",
            "c21": "要求学生详细思考问题",
            "c22": "问'为什么'",
            "c23": "帮助学生重新形成完整假设",
            "c24": "要求学生单独检验假设",
            "c25": "提供一个验证方法",
            "c26": "要求学生比较两个示例的差异",
            "c27": "指导学生进行检验",
            "c28": "告知学生错误情况并要求其提出其他可能的概念",
            "c29": "提供正确概念并询问为什么之前没有想到",
            "d30": "提出相关案例并要求预测，或问'为什么'",
            "d31": "直接向学生展示正确概念和规则，并要求其重新思考这些概念和给出题目答案",
            "d32": "提出相关案例并要求预测",
            "d33": "建立一个普遍定义并要求学生给出题目答案",
            "e34": "对题目进行总结"
        }

        # Serialize concurrent writes to the output JSON array.
        self.file_lock = asyncio.Lock()

    # Keep dialogue state in session_context to isolate concurrent tasks.

    def get_formatted_history(self, history) -> str:
        formatted = ""
        for i in range(0, len(history) - 1, 2):
            if i + 1 < len(history):
                s_msg = history[i]
                t_msg = history[i + 1]
                if s_msg["role"] == "student" and t_msg["role"] == "teacher":
                    formatted += f"学生: {s_msg['content']}\n老师: {t_msg['content']}\n"
        return formatted.rstrip()

    def get_full_formatted_history(self, history, consultant_history) -> str:
        formatted = ""
        for i in range(0, len(history) - 1, 2):
            if i + 1 < len(history):
                s_msg = history[i]
                t_msg = history[i + 1]
                formatted += f"学生: {s_msg['content']}\n老师: {t_msg['content']}\n"

                c_idx = i // 2
                if c_idx < len(consultant_history):
                    c_rec = consultant_history[c_idx]
                    formatted += f"[顾问分析]\n评估: {c_rec['evaluation']}\n状态: {c_rec['state']}\n行动: {c_rec['action']}\n"
                    tr = c_rec.get("teaching_rounds", 0)
                    if tr > 0:
                        formatted += f"教学阶段轮数: {tr}/{self.max_teaching_rounds}\n\n"
                    else:
                        formatted += "\n"
        return formatted.rstrip()

    def get_action_for_state(self, state: str) -> str:
        return self.state_to_action.get(state, "继续提问让学生思考。")


    @retry_with_exponential_backoff_async()
    async def socratic_teaching_consultant(self, student_input: str, history, consultant_history, solving_info) -> Dict[str, Any]:
        system_prompt = CONSULTANT_PROMPT.format(max_teaching_rounds=self.max_teaching_rounds, solving_info=solving_info)

        full_history_text = self.get_full_formatted_history(history, consultant_history)
        user_input = f"历史对话记录:\n{full_history_text}\n\n当前学生输入: {student_input}"

        try:
            response = await self.consultant_client.chat.completions.create(
                model=self.consultant_model_name,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_input}],
                temperature=self.consultant_temperature
            )
            raw_content = response.choices[0].message.content
            if not raw_content: raise APICallFailure("Empty Consultant Content")

            try:
                return json.loads(raw_content)
            except json.JSONDecodeError:
                match = re.search(r'\{.*\}', raw_content, re.DOTALL)
                if match: return json.loads(match.group())
                else: raise APICallFailure("No JSON found")
        except Exception as e:
            raise e

    @retry_with_exponential_backoff_async()
    async def socrates_teacher(self, student_input: str, evaluation: str, action: str, history, solving_info) -> str:
        system_prompt = TEACHER_PROMPT.format(solving_info=solving_info)
        formatted_history = self.get_formatted_history(history)

        user_input = f"历史对话记录:\n{formatted_history}\n\n当前学生输入: {student_input}\n\nevaluation: {evaluation}\naction: {action}"

        try:
            response = await self.teacher_client.chat.completions.create(
                model=self.teacher_model_name,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_input}],
                temperature=self.teacher_temperature
            )
            content = response.choices[0].message.content
            if not content: raise APICallFailure("Empty Teacher Content")
            return content
        except Exception as e:
            raise e

    @retry_with_exponential_backoff_async()
    async def socrates_student(self, teacher_input: str, personality: dict, history) -> str:
        student_prompt = inject_personality_to_prompt(STUDENT_PROMPT, personality)

        t_input = str(teacher_input).strip() if teacher_input else "请继续思考这个问题。"
        if not t_input: t_input = "请继续思考这个问题。"

        formatted_history = ""
        for msg in history:
            if msg.get("content") is not None and isinstance(msg["content"], str) and msg["content"].strip():
                role_cn = "学生" if msg["role"] == "student" else "老师"
                formatted_history += f"{role_cn}: {msg['content']}\n"

        user_input = f"历史对话记录:\n{formatted_history}\n\n当前老师提问: {t_input}"

        try:
            response = await self.student_client.chat.completions.create(
                model=self.student_model_name,
                messages=[{"role": "system", "content": student_prompt}, {"role": "user", "content": user_input}],
                temperature=self.student_temperature
            )
            content = response.choices[0].message.content
            if not content: raise APICallFailure("Empty Student Content")
            return content
        except Exception as e:
            raise e


    async def process_student_input(self, student_input: str, session_context: dict) -> str:
        """Select guidance and generate a teacher reply using the per-dialogue session context."""
        if not isinstance(student_input, str):
            student_input = str(student_input) if student_input is not None else "我不太确定，老师能再解释一下吗？"
        student_input = student_input.strip()
        if not student_input:
            student_input = "我不太确定，老师能再解释一下吗？"

        session_context["history"].append({"role": "student", "content": student_input})

        consultant_result = await self.socratic_teaching_consultant(
            student_input,
            session_context["history"], 
            session_context["consultant_history"], 
            session_context["solving_info"]
        )

        previous_state = session_context["current_state"]
        state = consultant_result.get("state", previous_state)
        action = self.get_action_for_state(state)
        evaluation = consultant_result.get("evaluation", "无法确定当前状态")

        # Retain the previous state if the advisor proposes an earlier phase.
        if previous_state and state:
            prev_phase = previous_state[0]
            curr_phase = state[0]

            if (prev_phase == 'b' and curr_phase == 'a') or \
               (prev_phase == 'c' and curr_phase in ['a', 'b']) or \
               (prev_phase == 'd' and curr_phase in ['a', 'b', 'c']) or \
               (prev_phase == 'e' and curr_phase in ['a', 'b', 'c', 'd']):
                state = previous_state
                action = self.get_action_for_state(state)
                evaluation = f"防止阶段回退：保持在{state}状态而不是回退到{consultant_result['state']}"

        if previous_state == "a0" and state != "a0":
            session_context["teaching_rounds"] = 1
        elif previous_state != "a0" and state != "a0":
            session_context["teaching_rounds"] += 1

        # Near the round limit, retain e34 or direct the dialogue to d33.
        max_r = self.max_teaching_rounds
        cur_r = session_context["teaching_rounds"]

        if cur_r >= max_r:
            if state == "e34":
                pass
            elif previous_state == "d33" and state != "d33":
                state = "d33"
                action = self.get_action_for_state("d33")
                evaluation = f"已超过教学阶段最大轮数限制({max_r}轮)，强制维持在d33阶段等待正确答案"
            elif state != "d33":
                state = "d33"
                action = self.get_action_for_state("d33")
                evaluation = f"已超过教学阶段最大轮数限制({max_r}轮)，强制转入规则建构阶段"
        elif cur_r == max_r - 1 and state not in ["d33", "e34"]:
            state = "d33"
            action = self.get_action_for_state("d33")
            evaluation = f"将要达到教学阶段最大轮数限制({max_r}轮)，强制转入规则建构阶段"

        session_context["current_state"] = state
        session_context["consultant_history"].append({
            "evaluation": evaluation, "state": state, "action": action, 
            "teaching_rounds": cur_r
        })

        if self.debug_mode:
            print(f"[ID: {session_context['id']}] 状态: {state} | 轮数: {cur_r}")

        teacher_reply = await self.socrates_teacher(
            student_input, evaluation, action,
            session_context["history"], session_context["solving_info"]
        )

        if not teacher_reply:
             print("警告：老师模型返回了空内容")

        session_context["history"].append({"role": "teacher", "content": teacher_reply})
        return session_context["history"][-1]["content"]


    async def generate_one_item_from_seed(self, seed, seed_idx=0):
        # Initialize an independent context for this source question.
        session_context = {
            "id": seed.get("id", seed_idx),
            "history": [],
            "consultant_history": [],
            "current_state": "a0",
            "teaching_rounds": 0,
            "solving_info": ""
        }

        if isinstance(seed, dict):
            question = seed.get("question", "")
            options = seed.get("options", "")
            hint = seed.get("hint", "")
            kp = seed.get("knowledgePoint", "")
            approach = seed.get("problemSolvingApproach", "")
        else:
            question, options, hint, kp, approach = seed, "", "", "", ""

        if isinstance(options, list):
            options_str = f"{options}" if options else ''
        else:
            options_str = options

        full_question = f"{question}{options_str}"
        session_context["solving_info"] = f"##解题信息\n- 提示：{hint}\n- 知识点：{kp}\n- 解题思路：{approach}\n"

        record = {"id": session_context["id"], "dialogue": []}

        try:
            personality = generate_personality()
            record["personality"] = personality

            # Generate the opening student question from the source problem.
            student_first_prompt = f'请按照"{full_question}这道题怎么做"或"帮我解答一下这道题：{full_question}"的格式提出问题。'
            try:
                resp = await self.student_client.chat.completions.create(
                    model=self.student_model_name,
                    messages=[
                        {'role': 'system', 'content': inject_personality_to_prompt(STUDENT_PROMPT, personality)},
                        {'role': 'user', 'content': student_first_prompt}
                    ],
                    temperature=self.student_temperature
                )
                student_first = resp.choices[0].message.content
                if not student_first: raise APICallFailure("Empty Student First Turn")
            except Exception as e:
                raise APICallFailure(f"First student turn failed: {e}")

            teacher_first = await self.process_student_input(student_first, session_context)

            current_eval = ""
            current_state = "a1"
            if session_context["consultant_history"]:
                last_consultant = session_context["consultant_history"][-1]
                current_eval = last_consultant["evaluation"]
                current_state = last_consultant["state"]

            record["dialogue"].append({
                "student": student_first,
                "evaluation": current_eval,
                "state": current_state,
                "action": self.get_action_for_state(current_state),
                "teacher": teacher_first
            })

            last_teacher_msg = teacher_first

            for _ in range(self.max_teaching_rounds - 1):
                student_ans = await self.socrates_student(last_teacher_msg, personality, session_context["history"])

                teacher_ans = await self.process_student_input(student_ans, session_context)

                current_eval = ""
                if session_context["consultant_history"]:
                    current_eval = session_context["consultant_history"][-1]["evaluation"]

                record["dialogue"].append({
                    "student": student_ans,
                    "evaluation": current_eval,
                    "state": session_context["current_state"],
                    "action": self.get_action_for_state(session_context["current_state"]),
                    "teacher": teacher_ans
                })

                last_teacher_msg = teacher_ans

                # Stop after a teacher-summary state.
                if session_context["current_state"].startswith("e"):
                    break

        except APICallFailure as e:
            record["error"] = str(e)
            record["is_incomplete"] = True
            if "dialogue" in record and len(record["dialogue"]) > 0:
                record["dialogue"][-1]["note"] = "Dialogue terminated here due to API failure."
            print(f"⚠️ [ID: {session_context['id']}] 中断: {e}")
        except Exception as e:
            record["error"] = f"Unexpected: {str(e)}"
            record["is_incomplete"] = True
            print(f"⚠️ [ID: {session_context['id']}] 意外错误: {e}")

        return record


    async def generate_dataset_async(self, seed_list, output_file="dialog_dataset.json", concurrency=5):
        """Generate dialogues concurrently and sort the output by record ID."""
        file_exists = os.path.exists(output_file)
        start_sep = False

        if file_exists:
            with open(output_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if content.endswith(']'):
                    content = content[:-1]
                    with open(output_file, 'w', encoding='utf-8') as fw:
                        fw.write(content)
                    start_sep = True
        else:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write('[')

        semaphore = asyncio.Semaphore(concurrency)
        total = len(seed_list)
        completed_count = 0

        async def worker(seed, idx):
            nonlocal completed_count, start_sep
            async with semaphore:
                real_id = seed.get('id', idx)
                print(f"🚀 开始生成 ID: {real_id}")

                item = await self.generate_one_item_from_seed(seed, idx)

                async with self.file_lock:
                    with open(output_file, 'a', encoding='utf-8') as f:
                        prefix = "," if (start_sep or completed_count > 0) else ""
                        f.write(prefix + json.dumps(item, ensure_ascii=False, indent=2))

                    completed_count += 1

                print(f"✅ 完成 ID: {real_id} ({completed_count}/{total})")

        tasks = [worker(seed, i) for i, seed in enumerate(seed_list)]
        await asyncio.gather(*tasks)

        with open(output_file, 'a', encoding='utf-8') as f:
            f.write(']')

        print(f"\n🎉 所有 {total} 题生成完毕！")

        # Restore record order after concurrent generation.
        self.sort_output_file(output_file)

    def sort_output_file(self, output_file: str):
        """Sort the generated JSON array by record ID."""
        print(f"🧹 正在对文件 {output_file} 进行排序整理..." )
        try :
            with open(output_file, 'r', encoding='utf-8') as  f:
                data = json.load(f)

            data.sort(key=lambda x: int(x.get('id', 0)) if isinstance(x.get('id'), (int, str)) and str(x.get('id')).isdigit() else x.get('id', 0 ))

            with open(output_file, 'w', encoding='utf-8') as  f:
                json.dump(data, f, ensure_ascii=False, indent=2 )

            print(f"✨ 文件整理完成！数据已按 ID 顺序排列。" )
        except Exception as  e:
            print(f"⚠️ 文件排序失败（可能是JSON格式不完整）: {e}")


if __name__ == "__main__":
    raise SystemExit("Use run_generation.py for an explicit configured run; no request sent.")
