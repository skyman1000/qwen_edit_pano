"""Read-only total-scene organization and proposal audit for the v3 gallery."""
from ..common import read
from .anchored_scm_visual_v1 import cell, table, write_explanation as write_base


def write_explanation(state, dest, gallery):
    write_base(state, dest, gallery)
    trace = read(dest/'scm_trace.json'); functional = trace['values']['F']
    completion = state['completion_evaluation']
    page = '<h2>完整周围组织与本次补全决定</h2>'
    page += '<p>'+cell(functional['unseen_organization'])+'</p>'
    page += '<p>可见库存局限：'+cell(functional['observed_limitations'])+'</p>'
    page += table(['功能组', '观测锚实例', '完整组织'],
                  [[g['id'], g['observed_anchor_ids'], g['organization']] for g in functional['groups']])
    page += '<p>结果：'+cell(state['completion_outcome'])+'；场景配置提议已执行：'+cell(completion['proposal_executed'])+'</p>'
    page += '<p>本次决定：'+cell(completion.get('world_reason', completion['source']))+'</p>'
    page += '<p>功能角色是否已满足，不作为隐藏对象生成的开关。数值检查通过不证明场景完整或语义正确。</p>'
    page += table(['功能组', '观测锚实例', '补全解释'],
        [[g['group_id'], g['observed_anchor_ids'], g['completion_reason']] for g in completion.get('groups', [])])
    page += table(['新增实例', '具体名称', '对功能组织的贡献'],
        [[o['id'], o['name'], o['functional_reason']] for o in trace['values']['V']['objects']])
    path = gallery/'scm_explanation.html'
    path.write_text(path.read_text()+page)
