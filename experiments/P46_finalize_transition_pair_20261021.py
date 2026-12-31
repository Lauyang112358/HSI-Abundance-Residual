from pathlib import Path
import json,hashlib,msvcrt,datetime
R=Path(__file__).resolve().parents[1];O=R/'outputs/P46_细节联合分布配对首屏_20261021'
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def wr(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files=[f'{c}_all32_{h}.png' for c in ['natural','falsecolour'] for h in range(2)]
visual=dict(status='COMPLETE_AI_NONBLIND_ALL64_FOUR_ARMS',actually_viewed=files,sha256={f:sha(O/f) for f in files},sample_count=64,arms=['base','original_Full','regression','distribution'],views_per_sample=['natural56_36_17','falsecolour85_50_18'],observations='Geometry remains dominated by shared base. New regression/distribution outputs are visually close, commonly softer in fine vegetation/roadside texture than original Full. No clear systematic road connectivity/building boundary gain; pre-existing dark regions remain. No new pervasive grid or whole-scene collapse observed. Does not establish semantic superiority or blinded human preference.',human_blind=False,visual_quality_improvement_established=False)
wr(O/'visual_report.json',visual)
a=rd(O/'completion_audit.json');a['visual']=visual['status'];a['visual_report_sha256']=sha(O/'visual_report.json')
lock=R/'work/local_P46_20261011/P46_GPU_experiment.lock'
with lock.open('r+b') as f:
 f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
a['shared_lock_released_verified']=True
paper=Path('assets/reports/research的小论文一（第二遍修改）10.20.pdf');a['paper_sha256']=sha(paper);assert a['paper_sha256']=='86c39183bf366e0da3e932366b1602555745aa2002a8fb65e39cc62e460a1437'
wr(O/'completion_audit.json',a)
decision=dict(final_decision='COMPLETE_PILOT_REJECTED_NO_PROMOTION',reason='Qualified transition signal and completed paired training; adversarial objective slightly beats matched regression, but FD/MMD fail frozen originalFull/Gaussian superiority gates and full64 visual review establishes no clear structural gain.',quality_gates=a['quality_numeric_gates'],all64_visual_review=True,human_blind=False,training_seeds=1,updates_each=3000,train_wall_seconds=rd(O/'train_complete.json')['wall_seconds'],G_updates_total=6000,D_qualification_updates=1000,D_paired_updates_total=6000,new_free_detail_samples=128,base_scenes_reused=64,old_baselines_reused=True,limitations=['One training seed; exposed small development reference36; descriptive local screen, not independent test or significance evidence','Original Full comparison changes clean prediction/stochastic style/schedule/objective together; only paired new-network objective comparison isolates the generator objective','Qualified discriminator can use noisy correspondence; its accuracy is not semantic quality proof','Four-step generation implemented but full pipeline cost benefit not measured; no speed-quality claim'],next='Retain original model; close this exact candidate. No step/LR/gain/schedule sweep or automatic extension; future candidate needs genuinely new evidence and prelaunch review.',paper_changed=False,supervision='PAUSED',GPU_job_running=False)
wr(O/'final_decision.json',decision);wr(O/'status.json',decision)
rows=a['metrics'];lines=['P46 细节联合分布模型修改首屏结果（2026-10-21）','结论：实际改模、训练和64组自由生成已完成；未超过原Full，不升级。','', '实现：保留场景生成与物理解码；细节生成器加入32维随机输入，以4步后验转移生成Haar系数。两组完全同初值/数据/噪声，前300步回归warmup；此后回归组保持L1，分布组softplus(-D)+.1L1。各3000更新，EMA.999；判别器均训练。此方案参考DDGAN转移分布训练机制，不声称新机制家族。','', '预检：CPU合同、实际GPU和确定性恢复通过。资格阶段v1恢复失败原件保留，显式确定性设置修正后阈值仍exact0；未放宽门。正式两臂300warmup参数exact，最终G/D/EMA与恢复文件exact，Adam有限，访问23913次/臂。训练187.656秒，不等于画质提升。','', '全部指标（同64旧主cohort，36开发参考，PCA16）：']
for x in rows:lines.append(f"{x['method']}: FD={x['FD']:.6f}, MMD²={x['MMD2']:.6f}, precision={x['precision']:.6f}, recall={x['recall']:.6f}, density={x['density']:.6f}, coverage={x['coverage']:.6f}, MeanSpec={x['spectrum']:.6f}")
lines+=['','解释：分布目标略胜其同网络回归对照，但原Full与高斯的FD/MMD更低。三项PRC未提升；光谱也未胜原Full。四张全量自然/假彩画册实际查看全部64场景；无明确道路/建筑改善，不依据锐化/低loss宣布成功。','一训练seed，旧暴露dev小样本，不能推广为全部联合分布学习无效。4步采样不是4步训练；实际各3000训练更新。尚未测完整新管线速度，不宣称提速。','下一步出口：保留原模型、全部新权重/样本与失败证据；不延训、不扫LR/gain/步数救同方案。后续须新证据形成有实质差异候选。论文和桌面PDF未改，监督PAUSED，共享锁已释放。','', '证据：protocol/prelaunch_review/history_dedup/cpu_contract/gpu_preflight/train_complete/evaluation_complete/completion_audit/visual_report/final_decision；全指标对照.csv；全部权重与生成样本保留。']
(O/'结果报告.txt').write_text('\n'.join(lines),encoding='utf-8')
html='<!doctype html><meta charset="utf-8"><title>P46 改模首屏</title><style>body{font:16px Arial;max-width:1600px;margin:24px auto}img{width:100%}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:8px}</style><h1>已完成改模，但未超过原Full</h1><p>两臂各3000更新；同64基础场景；一训练seed。AI非盲全量检查，无人工盲评。下方每个场景按Base、原Full、新回归、新分布排列。</p><table><tr>'+''.join('<th>'+x+'</th>' for x in ['设置','FD↓','MMD²↓','Recall↑','MeanSpec↓'])+'</tr>'
for x in rows:html+='<tr>'+''.join('<td>'+str(v)+'</td>' for v in [x['method'],f"{x['FD']:.6f}",f"{x['MMD2']:.6f}",f"{x['recall']:.6f}",f"{x['spectrum']:.6f}"])+'</tr>'
html+='</table>'
for f in files:html+=f'<h2>{f}</h2><a href="{f}"><img src="{f}"></a>'
(O/'全量对比.html').write_text(html,encoding='utf-8')
sfile=R/'outputs/P46_完整验证计划_20261018/execution_state.json';s=rd(sfile);s['transition_distribution_pilot_20261021']=dict(decision,output=str(O),report=str(O/'结果报告.txt'));wr(sfile,s)
with (R/'outputs/P46_CURRENT_HANDOFF.txt').open('a',encoding='utf-8') as f:f.write('\n2026-10-21 新联合转移分布候选已完整首屏并否决升级。资格D1000通过信号门（非语义成功），新同网络两臂各3000G/D、同初始化/300warmup exact/23913访问/臂，实际训练187.656秒；完整保存G/D/EMA/Adam/访问/协议。新128细节输出、共享64旧基础场景，原Full/Gauss/Zero复用。分布FD6.685747/MMD².405518略胜同网络回归6.693108/.408536，但不及原Full6.675399/.398869及Gaussian6.670135/.394592；recall/.precision/.coverage相同，光谱不胜原Full。全64自然/假彩四张全量画册实看，无明确道路/建筑收益；物理/冻结SHA/终点恢复文件审计通过。COMPLETE_PILOT_REJECTED_NO_PROMOTION；保留原模型，不延训不扫LR/gain/步数救。输出outputs/P46_细节联合分布配对首屏_20261021/结果报告.txt与全量对比.html。1seed/暴露小dev限制，不普遍否决所有联合分布方法。GPU任务结束锁已释放，监督PAUSED，论文SHA86c39183...未改。\n')
print(decision['final_decision'])
