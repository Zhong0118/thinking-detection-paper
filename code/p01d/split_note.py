from common import *

def record():
    excluded=overlapping_raid_test_ids()
    held=read(OLD/'splits/RAID-human_test.jsonl')
    cal=read(OLD/'splits/RAID-calibration.jsonl')
    rows=[{'qid':r['qid'],'domain':r['domain'],'title':r['title']} for r in held if r['qid'] in excluded]
    assert {r['domain']:sum(x['domain']==r['domain'] for x in rows) for r in rows}=={'news':5,'books':1}
    table(REPORT/'raid_title_exclusions.csv',rows)
    output=REPORT/'env_p01d.md'
    heading='## RAID 冻结划分与标题去重敏感性分析'
    text=output.read_text()
    text,_,old=text.partition(heading)
    _,separator,tail=old.partition('\n## ')
    text=text.rstrip()
    body=f"""原划分用于复刻。四个集合的 qid 两两互斥。原 RAID 校准集与人写测试集有 6 个完全相同的 (domain, title)，原划分的标题互斥检查未通过。

敏感性分析保留全部 {len(cal)} 条校准文本，仅从 {len(held)} 条人写测试文本中排除上述 6 条（news 5，books 1），余 {len(held)-len(excluded)} 条。已重新断言这两个集合的 (domain, title) 交集为零。W300 等窗口另外按原资格筛选。阈值与 AI 共同题沿用同一规则。实测误报、区间、以人写测试为对照的 AUROC 和低误报平均 TPR 分开计算。标题排除清单见 raid_title_exclusions.csv，M1 网格见 raid_title_sensitivity.csv。

"""
    for name in ('SmolLM3-3B','SmolLM3-3B-Base'):
        rev=(REPORT/(name+'.revision')).read_text().strip()
        card=(MODELS/name/'README.md').read_text()
        assert 'license: apache-2.0' in card
        body+=f'{name}  revision {rev}，Apache-2.0。\n\n'
    body+='SmolLM3 推理模式的偏好对齐数据含 Qwen3-32B 和 Qwen3-0.6B 生成的合成偏好对。两模型家族之间存在后训练数据谱系联系。[Hugging Face 训练说明](https://huggingface.co/blog/smollm3)\n'
    save(output,text+'\n\n'+heading+'\n\n'+body+separator+tail)
if __name__=='__main__':record()
