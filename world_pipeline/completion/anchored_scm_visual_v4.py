"""Display entity typing and preserved spatial hypotheses alongside object state."""
from ..common import read
from .anchored_scm_visual_v1 import cell, table
from .anchored_scm_visual_v3 import write_explanation as write_base


def write_explanation(state, dest, gallery):
    write_base(state, dest, gallery)
    audit = read(dest/'scm_trace.json')['mechanism_audits'].get('V', {})
    page = '<h2>对象实体与空间区域</h2><p>类型判断先于训练类别映射。空间区域保留为假设，不构造物体框；类型判断仍是模型解释。</p>'
    page += table(['候选 ID', '实体类型', '判定依据'],
                  [[oid, item['entity_kind'], item['reason']] for oid, item in audit.get('entity_types', {}).items()])
    page += table(['区域假设', '功能解释', '为何不进入对象布局'],
        [[row['candidate']['name'], row['candidate']['functional_reason'], row['type_decision']['reason']]
         for row in audit.get('scene_completion', {}).get('spatial_hypotheses', [])])
    path = gallery/'scm_explanation.html'; path.write_text(path.read_text()+page)
