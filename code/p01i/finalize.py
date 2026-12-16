"""Summarize the actual completed stages. Never treat a queued component as scored."""
import datetime as dt
import sys
from base_i import *

def one(rows,**filters):
    r,=[v for v in rows if all(v[k]==str(f) for k,f in filters.items())]
    return r

def percent(r,col):
    return f'{100*float(r[col]):.2f}'
def interval(r):
    return ' '.join([percent(r,'point'),'['+percent(r,'lo')+', '+percent(r,'hi')+']'])

def readout(done):
    choices=csvs(R/'choice_pool.csv')
    diffs=csvs(R/'choice_pool_contrasts.csv')
    rules=['fixed_OFF','fixed_ON','natural1_OFF','natural1_ON']
    def rates(gen,rows,pool):
        return ' / '.join(percent(one(rows,gen=gen,rule=rule,pool=pool),'ON') for rule in rules)
    md=['# P01i · 事后决策诊断','',
        '未生成新文本。SE，前 150 词，各检测器按人写校准 1% 目标独立定阈值。数字为百分比或百分点。四规则依次为固定 OFF、固定 ON、自然首轮 OFF、自然首轮 ON。折外评价只用自然第二轮。','',
        '| 生成器 | 候选池与表示 | 四规则 ON 检出率 | 自然 OFF 减固定 OFF | 固定 OFF 策略实际 FPR |',
        '|---|---|---|---:|---:|']
    tables=[('旧',choices)]
    if done:tables.append(('压平',csvs(R/'expanded_choice.csv')))
    for g in 'SQ':
        for view,rows in tables:
            for pool in dict.fromkeys(r['pool'] for r in rows):
                gap=one(rows,gen=g,pool=pool,rule='natural1_OFF')
                fixed=one(rows,gen=g,pool=pool,rule='fixed_OFF')
                md.append(f"| {g} | {view} {pool} | {rates(g,rows,pool)} | {percent(gap,'gap_ON')} | {percent(fixed,'fpr')} |")
    a,b=[one(diffs,gen='S',rule=r,metric='ON',target=t) for r,t in [('fixed_OFF','pool_uplift'),('natural1_OFF','gap_change')]]
    md+=['',f'Smol 加入已有未加权标准化对齐分数 A 后，固定 OFF 的 ON 检出率提升 {interval(a)}，原规则差直接变化 {interval(b)}。方括号为重新校准和选型的 5,000 次重抽稳定性分位。','']
    if done:
        rep=csvs(R/'representation_effects.csv')
        md+=['## 同题表示对照','',
             '同一组四篇合格题。固定减自然为两种提示下 ON−OFF 之差。方括号为 5,000 次配对重抽的 95% 分位区间。','',
             '| 人写池 | 表示或直接差 | 自然 Δ | 固定 Δ | 固定减自然 |','|---|---|---:|---:|---:|']
        for humans,views in [('full_humans',VIEWS[:2]+['flat-legacy']),('same_humans',VIEWS+['raw-clean','source_raw-legacy','source_clean-legacy'])]:
            for view in views:
                sub=[r for r in rep if r['gen']=='S' and r['view']==view and r['humans']==humans and r['panel']=='four' and r['det']=='fast_S']
                if sub:
                    z=[interval(one(sub,term=m)) for m in ('S-natural-1_delta','S-bridge-1_delta','fixed_minus_natural1')]
                    md.append('| '+' | '.join([humans,view,*z])+' |')
        md+=['','## 补评与人写误报','',
             '| 检测器 | Smol 自然第二轮 OFF → ON | Qwen 自然第二轮 OFF → ON | FP / N |','|---|---:|---:|---:|']
        rr=csvs(R/'detector_rates.csv')
        for det in ['fast_S','A_L',*EXTRA]:
            sub=[r for r in rr if r['det']==det and r['view']=='flat_h1' and r['panel']=='paired' and r['alpha']=='0.01']
            if not sub:
                md.append(f'| {det} | 不可用 | 不可用 | — |')
                continue
            cells=[]
            for g in 'SQ':
                z=one(sub,run=g+'-natural-2')
                cells.append(percent(z,'off')+' → '+percent(z,'on'))
            md.append(f"| {det} | {cells[0]} | {cells[1]} | {z['fp']} / {z['held']} |")
    else:
        md+=['**进度快照**。尚无完整 GPU 重评分，不能据此判断统一空白、原文清洗和新增候选的效果。','']
    md+=['','使用 1,971 道 Qwen 和 1,857 道 Smol 六篇共同合格题。两轮自然采样均已在 H1 使用。旧人写校准、测试分别为 5,037、3,021，恢复结构后排除 8、3。A 是已有基线。H1 原主检验保持不变。']
    return '\n'.join(md)+'\n'

def record(done,queue):
    events=list(lines(P/'events.jsonl'))
    now=time.time()
    start=dt.datetime.fromisoformat(get(R/'inputs.json')['mac']['start']).timestamp()
    spent=sum(e['wall'] for e in events if e['event']=='gpu_exit')
    code={p.name:sha(p) for p in Path('.').iterdir() if p.suffix in ('.py','.sh')}
    put(R/'implementation.json',dict(files=code,checks=get(P/'checks.json'),generation_count=0,
        elapsed_seconds=now-start,completed_card_seconds=spent,queue=queue,events=events))
    md=['# P01i 运行记录','',f'RID 为 `{OUT.name}`。参考 HEAD 与实测 HEAD 均为 `{get(R/"inputs.json")["mac"]["head"]}`。开始时仅执行包未跟踪，相关代码无差异。四份说明与包内旧校验表不同，按实际文件执行，见 inputs.json。所有结果为事后诊断。','',
        f'截至 {dt.datetime.fromtimestamp(now,dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")}，从首次核查起 {(now-start)/3600:.2f} 小时。已结束的 GPU 进程合计 {spent/3600:.3f} 卡时，含加载与校验。新增文本生成 0。','',
        '|阶段|记录|','|---|---|','|I0|原始身份与样本门禁已核对，按文件和模型锁定散列|','|I1|复刻旧表及两候选池统计完成|']
    for stage,names in [('I2','QLS'),('I3',EXTRA)]:
        for f in names:
            p=R/f'progress_{f}.json'
            state='排队' if f in queue['todo'] else '等待输出'
            if f in queue['failures']:state='失败，见日志记录'
            elif f not in get(R/'plans.json'):state='不可用'
            elif p.exists():
                z=get(p);state=f"{z['done']} / {z['n']} 个唯一评分任务"
            md.append(f'|{stage} {f}|{state}|')
    md+=['|I4|'+('统计完成' if done else '等待完整主评分')+'|','',
        '## 实现与命令','',
        '代码位于 code/p01i，Mac 单向同步至 school。使用数据盘原环境、离线加载、按物理 GPU UUID 加锁。Binoculars 逐块先运行 observer 再运行 performer，在同一张空闲卡上调用官方统计函数。','',
        '以下是 school 项目下的命令。运行前将 Mac 状态、执行包和历史依赖的实际散列放入 RID 的 private/mac.json，运行时另存为 inputs.json 的 mac 项。','',
        '```bash','cd ~/projects/thinking-detection-paper/code/p01i','rid='+OUT.name,
        *['bash run.sh "$rid" '+s for s in ('inventory','prepare_views','plan_scores','choice_pool','check_i','diagnose history','gpu_queue')],
        *(['bash run.sh "$rid" diagnose','bash run.sh "$rid" finalize'] if done else []),'```','',
        '代码分工见 inventory、prepare_views、text_views、plan_scores、choice_pool、score、gpu_queue、diagnose、finalize。任务与复用分列于 cache_plan.csv，评分日志与物理卡计时见 implementation.json。分片数不计作样本量。','',
        '## 失败与恢复','',
        '首次准备在比对历史分数时发现内部字典 Fast 和 LAPD 列顺序与旧版相反。改为按旧 ALGS 字段取列后全量复核。首个测试因新调度模块与 Python queue 同名失败，重命名为 gpu_queue 后通过。两者均发生在新 GPU 评分前。']
    save(R/'run_record.md','\n'.join(md)+'\n')

def seal():
    names=sorted(p for p in R.iterdir() if p.name!='SHA256SUMS' and p.suffix in ('.csv','.json','.md'))
    save(R/'SHA256SUMS',''.join(sha(p)+'  '+p.name+'\n' for p in names))

if __name__=='__main__':
    if sys.argv[1:]==['seal']:seal()
    else:
        q=get(P/'queue.json')
        done=q['finished'] and (R/'representation_effects.csv').exists()
        if not done:assert sys.argv[1:]==['snapshot']
        record(done,q)
        save(R/'decision_readout.md',readout(done))
        seal()
