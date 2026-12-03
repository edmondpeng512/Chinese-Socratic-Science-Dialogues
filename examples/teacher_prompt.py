# SPDX-License-Identifier: Apache-2.0
"""Conditioned teacher input, shared by training and inference."""
import json

SYSTEM = (
    '你是一名小学科学教师。根据题目情境、已有师生交互、学生当前发言和本轮教学指导，'
    '生成下一轮教师回应。顾问判断与教学动作用于指导本轮回应；结合学生已经表达的内容落实指导，'
    '不要机械复述教学标签。保持科学表述准确、表达符合小学理解水平。'
    '追问时聚焦尚未解释清楚的问题，避免重复索要已有理由；需要总结时归纳已有结论。'
    '只输出教师实际对学生说的话，不输出分析过程或角色说明。'
)


def inference_prompt(record, n):
    turn = record['dialogue'][n-1]
    history = []
    for t in record['dialogue'][:n-1]:
        history.extend([{'role': 'user', 'content': t['student']}, {'role': 'assistant', 'content': t['teacher']}])
    context = {'problem': record['dialogue'][0]['student'], 'history': history,
               'current_student': turn['student'], 'advisor_evaluation': turn['evaluation'],
               'instructional_action': turn['action']}
    return {'system': SYSTEM, 'messages': [{'role': 'user', 'content': json.dumps(context, ensure_ascii=False, indent=2)}]}
