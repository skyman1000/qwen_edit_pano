"""Read-only explanation of functional organization and the final retained world."""
from ..common import read
from .anchored_scm_visual_v1 import cell, table


def write_explanation(world, gallery):
    trace = read(world/'scm_trace.json'); state = read(world/'G_full.json'); audit = read(world/'final_audit.json')
    functional, configuration = trace['values']['F'], trace['values']['C']
    page = '<!doctype html><meta charset="utf-8"><style>body{font:16px/1.6 system-ui;margin:24px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px;text-align:left}pre{white-space:pre-wrap}</style><h1>功能组织 → 完整对象配置 → 粗略三维状态</h1><p><a href="index.html">返回可视化</a></p>'
    page += '<h2>原始局部证据与一个周围组织假设</h2><p>'+cell(functional['scene_use'])+'</p>'
    page += table(['可见线索', '观测实例'], [[row['cue'], row['observed_ids']] for row in functional['visual_basis']])
    page += '<p>周围组织：'+cell(functional['unseen_organization'])+'</p>'
    page += table(['活动', '完整组织', '观测锚实例'],
                  [[row['activity'],row['organization'],row['observed_anchor_ids']] for row in functional['activity_groups']])
    page += '<p>未验证假设：'+cell(functional['assumptions'])+'</p><p>可见遗漏：'+cell(functional['visible_omissions'])+'</p>'
    page += '<h2>联合提议与一次内容覆盖检查</h2><p>'+cell(trace['initial_configuration']['world_reason'])+'</p>'
    page += '<p>'+cell(configuration['coverage_notes'])+'</p>'
    page += table(['初次新增', '内容补充', '同实例合并', '最终新增', '几何删除'], [[len(trace['initial_configuration']['objects']),
        len(trace['coverage_review']['additional_objects']), len(configuration['aliases']),len(configuration['objects']),0]])
    page += table(['实例', '训练类别', '具体内容', '功能组合', '存在理由', '尺寸', '中心坐标', '朝向'],
        [[o['id'],o['category_id'],o['description'],o['functional_group'],o['reason'],o['size_m'],
          next(row['center_local_m']['value'] for row in state['objects'] if row['track_id']==o['id']),
          next(row['orientation_yaw_camera_deg']['value'] for row in state['objects'] if row['track_id']==o['id'])]
         for o in configuration['objects']])
    page += '<h2>程序关系与几何提示</h2><pre>'+cell(audit)+'</pre>'
    page += '<p>布局是相机坐标中的近似假设。框重叠和视野相交提示不删除对象；未认证地面、重力、墙界或真实支撑面。对象类别和观测冻结已按程序契约检查。</p>'
    (gallery/'scm_explanation.html').write_text(page)
    index = gallery/'index.html'; index.write_text(index.read_text()+'<p><a href="scm_explanation.html">功能组织、内容覆盖及最终实例依据</a></p>')
