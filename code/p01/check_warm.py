"""Evaluate all available fixed-size warm-up blocks before allowing formal generation."""
import json
import statistics
from datetime import datetime, timedelta
from pathlib import Path

from generate import RUN, rows
from text_ops import clean


def percent(values, q):
    ordered=sorted(values)
    at=(len(values)-1)*q
    k=int(at)
    return ordered[k]+(ordered[min(k+1,len(ordered)-1)]-ordered[k])*(at-k)


def summarize(batch):
    seconds=sum(r.get("batch_seconds",0.) for r in batch)
    total=sum(len(r["generated_ids"]) for r in batch)
    think=[r["think_tokens"] for r in batch]
    words=[len(r["answer"].split()) for r in batch]
    removed=[clean(r["answer"])[1] for r in batch]
    return dict(n=len(batch), abnormal=sum(not r["natural"] for r in batch),
                think_median=statistics.median(think), think_p90=percent(think,.9), think_max=max(think),
                words_median=statistics.median(words),words_p90=percent(words,.9),words_max=max(words),
                removed_median=statistics.median(removed),removed_p90=percent(removed,.9),removed_max=max(removed),
                compliant=sum(x<=.02 for x in removed),tokens=total,tokens_s=total/seconds,
                peak_mib=max(r.get("peak_device_mib",0) for r in batch), seconds=seconds)


def main():
    info={}; stops=[]
    for dataset in ("RAID","HC3"):
        for c in ("OFF","ON100"):
            key=dataset+" "+c
            batch=[r for p in sorted((RUN/f"generations/warm/{dataset}/{c}").glob("*.jsonl")) for r in rows(p)]
            if not batch:continue
            if len({r["qid"] for r in batch})!=len(batch):raise ValueError(key)
            if len(batch)!=30:continue
            d=info[key]=summarize(batch)
            if d["compliant"]<24:stops.append(key+" 格式遵从率低于 80%")
            if c=="ON100" and (d["abnormal"]>3 or d["think_median"]>6000):stops.append(key+" 自然结束或思考长度超限")
    target=RUN/"report/检查点1_预热.md"
    replacements=target.read_text().split("## 替换题")[-1]
    header="|数据集与条件|自然结束|思考 token 中位/P90/最大|答案词数中位/P90/最大|格式遵从|清洗删字比例 中位/P90/最大|token/s|峰值 MiB|生成耗时 s|"
    lines=["# 检查点 1", "",header,"|---|---:|---|---|---:|---|---:|---:|---:|"]
    for key,d in info.items():
        lines.append(f"|{key}|{30-d['abnormal']}/30|{d['think_median']}/{d['think_p90']:.1f}/{d['think_max']}|"
                     f"{d['words_median']}/{d['words_p90']:.1f}/{d['words_max']}|{d['compliant']}/30|"
                     f"{d['removed_median']:.2%}/{d['removed_p90']:.2%}/{d['removed_max']:.2%}|"
                     f"{d['tokens_s']:.2f}|{d['peak_mib']}|{d['seconds']:.2f}|")
    if len(info)==4:
        estimate=0
        for dataset in ("RAID","HC3"):
            off=info[dataset+" OFF"];on=info[dataset+" ON100"]
            estimate+=10*(off["seconds"]*3+on["seconds"]*2)
        lines+=["",f"按各数据集 30 题实测外推，正式生成约 {estimate/3600:.2f} GPU 小时。截断续写按 OFF 的耗时估算，实际前缀预填充耗时会随长度变化。"]
        now=datetime.now().astimezone()
        lines.extend(["", "### 正式生成进度", "", now.isoformat(timespec="minutes"),
                      "", "|数据集|OFF|ON100|ON100-B|ON50|ON25|预计 OFF+ON100 完成|预计五条件完成|",
                      "|---|---:|---:|---:|---:|---:|---|---|"])
        for dataset in ("RAID","HC3"):
            counts=[]
            remaining=0.
            for c in ("OFF","ON100","ON100-B","ON50","ON25"):
                items=[r for p in sorted((RUN/f"generations/test/{dataset}/{c}").glob("*.jsonl")) for r in rows(p)]
                n=len(items)
                ref="ON100" if c.startswith("ON100") else "OFF"
                seconds=sum(r.get("batch_seconds",0.) for r in items)/n if n else info[dataset+" "+ref]["seconds"]/30
                remaining+=(300-n)*seconds
                counts.append(str(n))
                if c=="ON100":primary=(now+timedelta(seconds=remaining)).strftime("%m-%d %H:%M")
            end=(now+timedelta(seconds=remaining)).strftime("%m-%d %H:%M")
            lines.append("|"+"|".join([dataset,*counts,primary,end])+"|")
        lines.append("按各条件已落盘批次均时外推。尚无正式批次时，ON100-B 取 ON100 预热均时，截断续写取 OFF 预热均时。预计时间假设每套数据持续使用一张卡。")
    upper_texts=0
    for path in (RUN/"splits").glob("*-stats.json"):
        for d in json.loads(path.read_text())["domains"]:
            upper_texts += 4*d["test"]+d["human_test"]+d["calibration"]
    for p in sorted((RUN/"smoke").glob("*.json")):
        d=json.loads(p.read_text());lines+=["",f"{p.stem} 冒烟吞吐 {d['texts_s']:.2f} 条/秒，AUROC {d['auroc']:.4f}。按 {upper_texts} 条及实测吞吐估算，W150 部署打分约 {upper_texts*(2 if p.stem.startswith('D') else 1)/d['texts_s']/3600:.2f} GPU 小时（未扣短答）。"]
    lines+=["",*stops,"","## 替换题"+replacements]
    target.write_text("\n".join(lines))
    (RUN/"warm-stats.json").write_text(json.dumps(info,indent=2))
    if stops:
        (RUN/"warm-stop.json").write_text(json.dumps(stops,ensure_ascii=False))
        raise SystemExit(9)
    if len(info)==4:
        (RUN/"warm-pass.json").write_text(json.dumps(info))

if __name__=="__main__":main()
