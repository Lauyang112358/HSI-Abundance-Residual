from pathlib import Path
import hashlib,json,shutil
R=Path(__file__).resolve().parents[1];O=R/'outputs/P46_细节联合分布配对首屏_20261021';O.mkdir(exist_ok=True)
Q=R/'outputs/P46_细节联合分布候选_20261021'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def wr(n,v):(O/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
sources=[R/'work/P46_transition_detail_candidate_20261021.py',Q/'protocol.json',Q/'qualification_complete.json',Q/'qualification_recovery.pt',R/'outputs/P46_完整采样父条件错配_20261021/final_decision.json']
sources += [R/f'outputs/P46_完整采样父条件错配_20261021/main/batch_{i:02}.pt' for i in range(0,64,16)]
p=dict(version=1,seed=2026102122,sample_seed=2026102122000,updates=3000,batch=8,common_warmup_updates=300,ema=.999,wall_cap_seconds=1800,runner_sha256=sha(R/'work/P46_transition_detail_paired_20261021.py'),sources={str(x):sha(x) for x in sources},
 question='Does conditional transition distribution learning improve free generated detail over both identical-backbone regression and the frozen original Full/Gaussian/zero controls?',
 hypothesis='Conditional joint detail transition learning may help; qualification only demonstrates noisy correspondence discrimination, not semantic roads or generation success.',
 representation='805 original training A64 reconstructed from immutable cached parent/C. Joint abundance D4 before Haar; original12-channel normalization. Parent5x32x32, coefficient12x32x32, unchanged B5x4/Haar64/residual bilinear subtraction/resize128/gain.5/simplex/endmember128-band decoder.',
 models='Two identical 4735500-parameter stochastic generators; two identical qualified331329-parameter critics. Both critics updated identically in design; only generator objective differs after common300updates. No pretrained originalG initialization. Separate original Full is a reference, not the causal objective control.',
 objective='Both G clean-standardized-coefficient L1 for300updates; regression retains L1, distribution switches to softplus(-Dfake)+.1L1. D logistic + lazy16 R1 gamma.05. Adam1e-4 betas(.5,.9), clip1; EMA.999; no LR tuning.',
 sampling='Four posterior transitions at original alpha_bar249/499/749/999. Shared initial Gaussian/style/per-step posterior noise across arms; same64 frozen base scenes. Scene generator unchanged; internally generated parents only. No true scene inputs at inference.',
 controls='Original Full reused previous main-cohort cached outputs; Gaussian/zero metrics reused completed immutable evidence. All seven metrics reported. Original1000step vs new4step is a combined mechanism/schedule comparison; only new regression-vs-distribution isolates objective.',
 seeds='One new training seed2026102122; data order/D4 from qualified seed2026102121 shared both arms. Seed2026102122000+batch for evaluation. n64 reused exposed development cohort, not independent test.',
 gates=dict(FD_and_MMD='Both lower than identical regression AND each of originalFull/Gaussian/zero by at least0.001 absolute; no selecting only favorable metric',precision='>=originalFull-.03',recall='>=originalFull-1/36',coverage='>=originalFull-1/36',spectrum='<=originalFull+.001',physical='nonnegative>=-1e-6 and abundance channel sum error<1e-6',visual='All64 natural+falsecolour four-arm pages actually viewed; no new pervasive grid/fragmentation/collapse; selected crops not sufficient'),
 budget='Exactly3000G/D updates each arm,batch8;300sharedwarmup;1seed. Preflight measured estimate<1200sec; actualtrainwall1800sec;128new details, no base retraining.',
 recovery='Save both G/D/EMA/Adam states,step,history,visits,protocolSHA every500. Perstep explicit RNG/no dropout; deterministic CUDA; actual nextstep losses/parameters exact0 preflight. Resource-only full-state resume; scientific failure stops.',
 stop='Any hash/nonfinite/physical/restore/foreignGPU/time failure preserve+review, no unchanged automatic retry. Any qualitygate failure rejects promotion; no extend training/scan LR,gain,schedule or select endpoint. Passing is pilot only;3seed confirmation needs separate protocol.',paper_changed=False,human_blind=False)
wr('protocol.json',p)
shutil.copyfile(Q/'history_dedup.json',O/'history_dedup.json')
review=dict(decision='PASS_TO_PREFLIGHT',problem=p['question'],mechanism=p['hypothesis'],dedup='Reuse qualification history, raw source/protocol/complete/visual reviews; P81/P82/P146/P148/P168,tail/full4D_RGB/persistentlayout/20261011rollout/20261012replay/S2/S4 included. WaveDiff/DDGAN mechanism-near, not novel family.',difference='Old static10gradient critic failed qualification and never trained G. Qualified29channel joint noisy-transition critic passes held global/tile signal; this permits one pairedGtrial only. It may exploit noisy correspondence and cannot establish semantic quality.',code_audit=p['representation']+' G and D explicit timestep/style; own parent reconstruction; no target leakage at inference. Direct clean L1 rather than epsilon loss is intentional. Static review is not GPUpreflight.',design=p,qualification_evidence=sha(Q/'qualification_complete.json'),decision_scope='CPU then realGPUpreflight; only after both PASS execute frozen3000paired updates; no blanket promotion')
wr('prelaunch_review.json',review)
(O/'启动前六项审查.txt').write_text('\n\n'.join([f'{i+1}. {k}\n{review[k] if not isinstance(review[k],dict) else json.dumps(review[k],ensure_ascii=False,indent=2)}' for i,k in enumerate(['problem','dedup','difference','code_audit','design','decision_scope'])]),encoding='utf-8')
print(O)
