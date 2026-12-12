"""Render a compact review on the Mac from a verified aggregate export. Stdlib only."""
import argparse,csv,json,math,hashlib,sys
from pathlib import Path

def require(x,msg):
    if not x: raise ValueError(msg)

def verify(d):
    d=d.resolve()
    check=d/'SHA256SUMS'
    require(not check.is_symlink(),'linked checksum file')
    all_files=set()
    for line in check.read_text().splitlines():
        h,rel=line.split(None,1)
        p=d/rel
        require(p.resolve()==p and d in p.parents and p.is_file() and rel not in all_files,'unexpected file')
        require(hashlib.sha256(p.read_bytes()).hexdigest()==h,rel)
        all_files.add(rel)
    require(all_files=={str(p.relative_to(d)) for p in d.rglob('*') if p.is_file()}-{'SHA256SUMS'},'incomplete manifest')
    return json.loads((d/'stage_status.json').read_text())

def rows(p):
    with p.open(encoding="utf8",newline='') as f: return list(csv.DictReader(f))

def one(a,**k):
    z=[v for v in a if all(v.get(s)==u for s,u in k.items())]
    require(len(z)==1, str(k))
    return z[0]

def ci(r,field='estimate',scale=1,precision=2,prefix=''):
    values=[r[field],r[prefix+'lo'],r[prefix+'hi']]
    if not all(values): return '缺失'
    nums=[scale*float(u) for u in values]
    require(all(map(math.isfinite,nums)),'nonfinite')
    a,b,c=[f'{x:.{precision}f}' for x in nums]
    return f'{a} [{b}, {c}]'

def review(d):
    state=verify(d)
    print('# P01f-A 汇总核验\n')
    print('RID',state['rid'],' · ',state['scope'],' · ', '执行阶段完整' if state['all_requested_stages_ok'] else '部分结果')
    print('\n所有新分析均为探索性。方括号为逐项 95% 区间。结果未调整多重比较。\n')
    ok=set()
    for name,s in state['stages'].items():
        if state['scope']=='cpu' and name not in ('check','joint','m4check'): continue
        print('-',name,s['status'])
        if s['status']=='OK': ok.add(name)
    if 'joint' in ok:
        p=d/'joint'
        parity=rows(p/'joint_parity.csv')
        require(len(parity)==720 and all(x['passed']=='1' for x in parity),'old parity')
        a=rows(p/'joint_contrasts.csv')
        print('\n## F1–F7　固定 Qwen 生成的算法对比\n')
        print('除全 AUROC 外均为百分点。J 是 Fast 相对变化减去 LAPD 相对变化。\n')
        print('|样本|上下文|外部参照|指标|RAID|HC3|等权|\n|---|---|---|---|---|---|---|')
        for group,ctx,ref,m,point in [
            ('M2','P0','L','TPR_1pct',17.361761),('M3','P0','L','TPR_1pct',20.988701),
            ('rest','P0','L','TPR_1pct',16.458333),('M2','P1a','L','TPR_1pct',8.020624),
            ('M2','P0_minus_P1a','L','TPR_1pct',9.341137),('M3','P1a','S_minus_L','TPR_1pct',29.4774),
            ('M2','P0','L','TPR_0.5pct',27.216834),('M2','P0','L','avgTPR_0_1pct',25.93704),
            ('M2','P0','L','AUROC',.008945)]:
            z=[one(a,dataset=ds,cohort=group,context=ctx,external=ref,contrast='J',held='original',metric=m)
               for ds in ('RAID','HC3','equal')]
            require(abs(float(z[-1]['estimate'])-point)<.0001,'Historical point mismatch '+str((group,ctx,ref,m)))
            print('|'.join(['',group,ctx,ref,m,*[ci(v,precision=5 if m=='AUROC' else 2) for v in z],'']))
        print('\n### P0 绝对检出率与实际人写误报率（%）\n')
        print('|库|算法|评分器|OFF|ON|原版 FPR|去重 FPR|\n|---|---|---|---|---|---|---|')
        cells=rows(p/'joint_cells.csv')
        for s in cells:
            if (s['held'],s['cohort'],s['context'],s['metric'])!=('original','M2','P0','TPR_1pct'): continue
            q=one(cells,held='title_dedup',**{k:s[k] for k in ('dataset','cohort','context','metric','algorithm','scorer')})
            require(abs(float(q['delta'])-float(s['delta']))<1e-10,'test-only dedup changed TPR')
            print('|'.join(['',s['dataset'],s['algorithm'],s['scorer'],*[f'{float(v)*100:.2f}' for v in
                 [s['off'],s['on'],s['held_fpr'],q['held_fpr']]],'']))
    if 'mechanism' in ok:
        p=d/'mechanism'
        a=rows(p/'f8_decomposition.csv')
        print('\n## F8　原配收益和错配损失\n')
        print('使用共同原题与 OFF 模板、保留原来的计分掩码。以下为算法原量纲。\n')
        print('|算法|条件|原配收益 O−B|错配损失 B−X|原配优势 M|\n|---|---|---|---|---|')
        for alg in ('lapd','fast','w1'):
            for arm in ('think','plan','think_minus_plan'):
                z=[one(a,dataset='all',mask='masked',algorithm=alg,arm=arm,metric=m)
                   for m in ('O_minus_B','B_minus_X','M')]
                v=[float(u['mean']) for u in z]
                require(abs(v[0]+v[1]-v[2])<1e-8,'M identity')
                print('|'.join(['',alg,arm,*[ci(r,'mean',precision=3) for r in z],'']))
        b=rows(p/'f12_association.csv')
        print('\n## F10 与 F12　描述性诊断\n')
        print('前缀长度、字面重合及距离见 f10_prefix.csv。若有下列关联，使用历史 W3 固定判定。\n')
        for r in b:
            if r['dataset']=='all' and not r.get('mask'): print('F12',r['status'])
            if r['dataset']=='all' and r.get('mask')=='masked':
                print('-',r['contrast'],'n =',r['n'],ci(r,'spearman',precision=3),r['status'])
    if 'summary' in ok:
        p=d/'summary'
        a=rows(p/'visible_f9.csv')
        print('\n## F9　只看正文，W150，两库等权\n')
        print('各检测器使用相同题集。OFF、think、plan、FPR 为百分数，差为百分点。J 行报告算法间的差。\n')
        print('|检测器|题数|OFF|think|plan|think−plan|实测 FPR|\n|---|---|---|---|---|---|---|')
        for det in sorted({r['detector'] for r in a}):
            if det=='J_QL':
                continue
            x=[one(a,dataset='equal',detector=det,metric='TPR',contrast=m) for m in ('OFF','think','plan','think_minus_plan')]
            fp=one(a,dataset='equal',detector=det,metric='FPR',contrast='human')
            print('|'.join(['',det,x[0]['n'],*[ci(k,scale=100) for k in x[:3]],ci(x[3]),ci(fp,scale=100),'']))
        for r in a:
            if r['dataset']=='equal' and r['detector']=='J_QL' and r['metric']=='TPR':
                print('\nJ',r['contrast'],ci(r),'个百分点。')
    for src in ('summary','news-summary'):
        if src not in ok: continue
        a=rows(d/src/'visible_f11.csv')
        if 'metric' not in a[0]: continue
        print('\n## F11　S2 新闻域第二次采样\n')
        print('同题复测。检出率变化为百分点，AUROC 差保留原量纲。\n')
        print('|窗口|配对数|A−OFF|B−OFF|B−A|AUROC 的 B−OFF|人写 FP/总数|\n|---|---|---|---|---|---|---|')
        for w in ('W150','W300','full'):
            x=[one(a,window=w,metric='TPR',contrast=m) for m in ('A_minus_OFF','B_minus_OFF','B_minus_A')]
            auc=one(a,window=w,metric='AUROC',contrast='B_minus_OFF')
            fp=one(a,window=w,metric='FPR',contrast='human')
            print('|'.join(['',w,x[0]['n'],*[ci(r) for r in x],ci(auc,precision=3),fp['held_fp']+'/'+fp['n_test'],'']))
    print('\n以上仅为重点表。结合分库、覆盖、阈值距离、未掩码及缺失项完成审查，保留原 A1 判定。')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export',type=Path)
    review(parser.parse_args().export)
