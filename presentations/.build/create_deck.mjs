import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
const req=createRequire(process.execPath), sharp=req('sharp');
const W=1280,H=720;
const build=path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/,'$1'));
const output=path.resolve(build,'../output');
await fs.mkdir(output,{recursive:true});
const colors={bg:'F5F7F8',navy:'102C40',teal:'087F8C',text:'244559',muted:'526C7B',white:'FFFFFF',rule:'D5DEE3'};
const slides=[];
function slide(title,bg=colors.bg){let s={title,bg,objects:[],notes:''};slides.push(s);if(slides.length>1){text(s,title,64,44,1150,64,46,colors.navy,true);text(s,String(slides.length),1180,669,38,26,18,colors.muted,false,'r');}return s}
function text(s,value,x,y,w,h,size=28,color=colors.text,bold=false,align='l'){s.objects.push({kind:'text',value,x,y,w,h,size,color,bold,align});}
function rect(s,x,y,w,h,fill='FFFFFF',stroke=colors.rule){s.objects.push({kind:'rect',x,y,w,h,fill,stroke});}
function line(s,x1,y1,x2,y2,color=colors.teal,arrow=false){s.objects.push({kind:'line',x1,y1,x2,y2,color,arrow});}
function table(s,rows,x,y,width,rowHeight,widths){s.objects.push({kind:'table',rows,x,y,w:width,h:rows.length*rowHeight,rowHeight,widths});}
function para(s,items,x=64,y=157,w=1130,gap=104,size=30){items.forEach((t,i)=>text(s,t,x,y+i*gap,w,gap-14,size));}
let s=slide('Title',colors.navy);
text(s,'GPU-Accelerated\nAutonomous Robot Training\nand Simulation Platform',64,104,1150,264,60,colors.white,true);
text(s,'Using Parallel Reinforcement Learning',68,399,1130,70,34,'75D8CF');
text(s,'University GPU Computing Project',68,556,1130,38,25,'CCDDE7');
s.notes='Project title and scope supplied by the project team. Native Windows desktop research platform. CUDA is the primary architecture.';

s=slide('Team Members');
table(s,[['Member name','Roll number'],['[Member 1]','[Roll number]'],['[Member 2]','[Roll number]'],['[Member 3]','[Roll number]'],['[Member 4]','[Roll number]']],64,151,1150,65,[.65,.35]);
text(s,'Department / University: [Add details]',64,511,1150,44,28);
text(s,'Project Guide: [Add name and designation]',64,575,1150,44,28);
s.notes='Editable placeholders. Replace or remove member rows to match the actual team. No team identities or institutional details have been assumed.';

s=slide('Introduction');
text(s,'Autonomous navigation',64,150,532,52,34,colors.teal,true);
text(s,'A circular robot moves through a 2D world to reach a target while avoiding obstacles and map boundaries.',64,222,530,166,32);
text(s,'Reinforcement learning',680,150,530,52,34,colors.teal,true);
text(s,'PPO learns a movement policy from observations, rewards and completed episodes. Many environments collect experience in parallel.',680,222,530,225,32);
text(s,'The desktop application connects a live robot view to a separate CUDA training process.',64,527,1140,88,30,colors.navy,true);
s.notes='Sources: README.md; docs/architecture.md. PPO background: Schulman et al., Proximal Policy Optimization Algorithms, 2017, https://arxiv.org/abs/1707.06347. The simulated robot has no inertia or heading and uses nine discrete actions.';

s=slide('Problem statement');
text(s,'How does GPU parallel execution improve environment-step throughput and training time compared with CPU execution?',64,155,1138,195,42,colors.navy,true);
text(s,'Simulation comparison',64,404,525,48,30,colors.teal,true);
text(s,'Measure batched CPU and CUDA environments under equivalent workloads.',64,463,525,127,30);
text(s,'Learning comparison',682,404,525,48,30,colors.teal,true);
text(s,'Evaluate policy quality separately from raw simulation throughput.',682,463,525,127,30);
s.notes='Core research question supplied by the user. docs/benchmark_protocol.md separates environment-only, end-to-end PPO, and learning-quality comparisons. Current pilot proves measured environment throughput only. A measured training-time comparison remains pending.';

s=slide('Motivation');
para(s,[
'Collect more robot experience by stepping many independent environments together.',
'Study where parallel simulation outweighs CUDA dispatch overhead.',
'Keep simulation and PPO tensors on the GPU to reduce host transfers.',
'Use a responsive desktop view to explain robot behavior during training.'
],64,149,1130,116,31);
s.notes='Sources: docs/architecture.md and docs/benchmark_protocol.md. Transfer reduction is an architecture goal, not a quantified performance claim. At small batches the supplied pilot records slower CUDA throughput.';

s=slide('Existing system');
text(s,'Comparison baseline',64,147,1120,58,36,colors.teal,true);
para(s,[
'An independent scalar environment provides a correctness oracle.',
'A batched PyTorch CPU environment runs the same navigation rules.',
'A CPU-simulation / GPU-policy arrangement requires observation and action transfers across devices.',
'The measured pilot uses the batched CPU backend with one selected CPU thread.'
],64,229,1130,102,29);
s.notes='Sources: docs/architecture.md, docs/benchmark_protocol.md, config/presentation_pilot.json. The CPU-simulation/GPU-policy arrangement is a comparison pattern and is not claimed as the implemented product training mode or a measured workload. The scalar oracle is not the headline CPU baseline.';

s=slide('Drawbacks');
text(s,'Baseline and comparison limitations',64,146,1130,54,34,colors.teal,true);
para(s,[
'CPU simulation limits sample collection throughput in the measured large-batch pilot.',
'Moving observations and actions between CPU and GPU adds transfer and synchronization work.',
'Small batches do not guarantee acceleration: CUDA is slower at N = 1, 64 and 256 in this pilot.',
'A single-thread CPU comparison does not establish speedup against an optimized multicore baseline.'
],64,222,1130,105,29);
s.notes='Sources: supplied pilot measurements and config/presentation_pilot.json; docs/benchmark_protocol.md. GPU/CPU throughput ratios at N=1,64,256 are 0.270,0.446,0.783. This identifies measured outcomes, not a profiling-based attribution of all overhead.';

s=slide('Proposed system');
para(s,[
'Native PySide6 desktop interface with a separate spawned compute worker.',
'Vectorized PyTorch CUDA simulation keeps robot state, collision checks and masked resets on device.',
'GPU PPO keeps observations, actions, rollout storage, GAE and optimization on CUDA.',
'CPU parity tests and an independent scalar oracle validate shared environment semantics.'
],64,151,1130,119,31);
text(s,'The GUI renders one selected environment while training remains batched.',64,621,1130,35,24,colors.teal,true);
s.notes='Sources: docs/architecture.md, README.md. GUI widgets stay on the main Qt thread. The worker owns CUDA. Transfers for selected previews and aggregate reports occur at bounded reporting intervals. Individual-environment Python loops and per-step host tensor reads are excluded from the CUDA simulation hot path.';

s=slide('Block Diagram');
rect(s,383,160,833,412,'EAF1F3','B9CDD7');
text(s,'Compute worker: CUDA tensors and PPO',410,172,778,42,27,colors.navy,true);
rect(s,64,235,258,170,colors.white,colors.teal);
text(s,'PySide6 GUI\nControls and one\nrobot preview',81,260,225,119,27,colors.navy,true,'ctr');
line(s,322,283,408,283,colors.teal,true);
text(s,'Commands',321,244,87,32,17,colors.muted,false,'ctr');
line(s,408,355,322,355,colors.teal,true);
text(s,'Metrics / preview',311,376,110,55,17,colors.muted,false,'ctr');
const boxes=[
[410,238,'State and\nobservations'],
[687,238,'Actor / critic\nActions'],
[964,238,'Batched\nsimulation step'],
[964,421,'Rewards and\nrollout buffer'],
[687,421,'GAE\nAdvantages'],
[410,421,'PPO update\nPolicy weights']
];
for(const [x,y,t] of boxes){rect(s,x,y,220,105,colors.white,'87AAB7');text(s,t,x+12,y+15,196,75,24,colors.navy,true,'ctr');}
line(s,630,290,687,290,colors.teal,true);line(s,907,290,964,290,colors.teal,true);
line(s,1074,343,1074,421,colors.teal,true);
line(s,964,474,907,474,colors.teal,true);line(s,687,474,630,474,colors.teal,true);
line(s,520,421,520,343,colors.teal,true);
text(s,'Next\nrollout',543,357,120,57,18,colors.muted,false,'ctr');
text(s,'CPU validation and environment benchmarks run separately.',64,598,1135,40,27);
text(s,'File storage: configuration JSON, raw benchmark CSV and policy weights',64,641,1135,33,24);
s.notes='Source: docs/architecture.md. Editable native PowerPoint rectangles, text and directed lines. The snake flow summarizes device-resident collection and optimization. The optimized policy supplies the next rollout inference. CPU validation and headless environment benchmarks are separate workflows, not stages inside CUDA training. GUI snapshots are bounded explicit transfers. Storage operations run outside the per-step simulation loop.';

s=slide('Requirements');
text(s,'Hardware',64,148,510,54,34,colors.teal,true);
text(s,'Windows computer\nNVIDIA GeForce RTX 4060 Laptop GPU\nWorking CUDA-capable driver',64,224,535,184,31);
text(s,'Software',680,148,534,54,34,colors.teal,true);
text(s,'Python 3.11 and existing .venv\nPyTorch with CUDA\nPySide6 and NumPy\npytest and Git',680,224,530,233,31);
text(s,'Research requirements',64,488,1134,48,32,colors.teal,true);
text(s,'Reproducible configurations, CPU/CUDA parity tests, synchronized timing, raw results and honest evaluation metrics.',64,550,1134,89,29);
s.notes='Source: user-supplied local development environment and README.md. Additional configured analysis tools include Pandas, Matplotlib and PyQtGraph. They are not required to explain the scoped presentation prototype. Capacity at each environment count requires measurement. No new package installation or virtual-environment change is proposed.';

s=slide('Methodology / Models');
text(s,'Navigation environment',64,145,552,48,31,colors.teal,true);
text(s,'6 × 6 presentation map with two circular obstacles\nNine discrete actions, including wait\nNormalized robot, target and obstacle observations\nSuccess only within goal radius 0.25',64,210,557,230,26);
text(s,'PPO actor / critic',680,145,532,48,31,colors.teal,true);
text(s,'Two shared 128-unit tanh layers\nCategorical policy and scalar value head\nGAE, normalized advantages and clipped PPO\nValue loss, entropy bonus and gradient clipping',680,210,530,198,26);
text(s,'Validation protocol',64,455,1138,46,31,colors.teal,true);
text(s,'256 environments, 64-step rollouts, 4 PPO epochs, minibatch 1024\nLearning rate 0.0003, entropy coefficient 0.002\nDeterministic evaluation every 4 updates and best-policy saving',64,515,1138,130,27);
text(s,'Benchmark: warmup, repeated blocks, CUDA sync at block boundaries',64,665,1090,30,21,colors.muted);
s.notes='Sources: config/learning_validation.json; src/gpu_robot_platform/rl/network.py; docs/learning_diagnosis.md; https://arxiv.org/abs/1707.06347; https://arxiv.org/abs/1506.02438. Presentation reward = 8 * normalized distance progress - 0.01 + 5 * success - 2 * collision. GAE bootstraps time-limit truncation from the pre-reset final observation, while true termination has no bootstrap. Both episode endings stop recurrence. Validation uses 128 episodes balanced across 16 start/target pairs. Target >=80% is a validation goal, not an achieved result. Environment benchmarking remains separate: paired workloads, setup excluded, warmup, repeats, synchronization at timing-block boundaries, raw CSV and metadata.';

s=slide('Conclusion');
text(s,'Pilot benchmark — single-thread CPU baseline',64,139,1135,46,30,colors.teal,true);
const pilot=JSON.parse(await fs.readFile(path.resolve(build,'../../config/presentation_pilot.json'),'utf8'));
table(s,[['Environments','CPU env steps/s','GPU env steps/s','Speedup'],
...pilot.rows.map(r=>[r.environment_count.toLocaleString('en-US'),r.cpu_steps_per_second.toLocaleString('en-US'),r.gpu_steps_per_second.toLocaleString('en-US'),r.speedup.toFixed(3)+'x'])],64,209,1150,54,[.24,.26,.28,.22]);
text(s,'At 4,096 environments, CUDA reaches 6.569x pilot throughput.',64,552,1142,70,30,colors.navy,true);
text(s,'PPO convergence and training-time speedup still require measured validation.',64,636,1142,35,25,colors.muted);
s.notes='Source: config/presentation_pilot.json, provenance: user-verified environment-only pilot supplied 2026-10-07, NVIDIA GeForce RTX 4060 Laptop GPU, CPU threads=1. Saved original pilot artifact: experiments/environment_benchmark_20261007T011230_387458Z. Numbers preserve user-verified rounding. Speedup is GPU/CPU environment steps per second, or CPU/GPU elapsed time for equivalent work. This is not a multicore CPU or PPO training-speedup claim. Earlier simulation-stage local tests:195 passed,1 skipped,0 failed. The latest presentation learning-validation configuration has no supplied convergence measurement.';

s=slide('References');
const refs=[
['1','Schulman et al. (2017), Proximal Policy Optimization Algorithms','https://arxiv.org/abs/1707.06347'],
['2','Schulman et al. (2015), Generalized Advantage Estimation','https://arxiv.org/abs/1506.02438'],
['3','PyTorch documentation, CUDA semantics','https://docs.pytorch.org/docs/stable/notes/cuda.html'],
['4','Qt for Python documentation','https://doc.qt.io/qtforpython-6/'],
['5','Project architecture and benchmark protocol','docs/architecture.md and docs/benchmark_protocol.md'],
['6','Project pilot results and learning-validation configuration','config/presentation_pilot.json and config/learning_validation.json']
];
refs.forEach(([n,t,u],i)=>{let y=147+i*81;text(s,n,64,y,40,38,25,colors.teal,true);text(s,t,111,y,1098,34,25,colors.navy,true);text(s,u,111,y+36,1098,31,21,colors.muted);});
s.notes='Primary references verified against their official source pages on 2026-10-07. The title of the GAE paper is High-Dimensional Continuous Control Using Generalized Advantage Estimation. Project evidence comes from repository docs and user-verified pilot results. No image assets or external image attribution.';

const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&apos;'}[c]));
const emu=n=>Math.round(n*9525);
const ns='xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"';
const xml=body=>'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'+body;
const xfrm=(x,y,w,h)=>'<a:xfrm><a:off x="'+emu(x)+'" y="'+emu(y)+'"/><a:ext cx="'+emu(w)+'" cy="'+emu(h)+'"/></a:xfrm>';
const fill=c=>c==='none'?'<a:noFill/>':'<a:solidFill><a:srgbClr val="'+c+'"/></a:solidFill>';
function paragraphs(t,size,color,bold,align='l'){
return t.split('\n').map(t=>'<a:p><a:pPr algn="'+align+'"><a:lnSpc><a:spcPct val="110000"/></a:lnSpc><a:spcAft><a:spcPts val="650"/></a:spcAft></a:pPr><a:r><a:rPr lang="en-US" sz="'+Math.round(size*75)+'" b="'+(+bold)+'">'+fill(color)+'<a:latin typeface="Arial"/><a:ea typeface="Arial"/><a:cs typeface="Arial"/></a:rPr><a:t>'+esc(t)+'</a:t></a:r><a:endParaRPr lang="en-US" sz="'+Math.round(size*75)+'"/></a:p>').join('');
}
function shapeXml(o,id){
if(o.kind==='text')return '<p:sp><p:nvSpPr><p:cNvPr id="'+id+'" name="Text '+id+'"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>'+xfrm(o.x,o.y,o.w,o.h)+'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr><p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t"><a:noAutofit/></a:bodyPr><a:lstStyle/>'+paragraphs(o.value,o.size,o.color,o.bold,o.align)+'</p:txBody></p:sp>';
if(o.kind==='rect')return '<p:sp><p:nvSpPr><p:cNvPr id="'+id+'" name="Diagram block '+id+'"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>'+xfrm(o.x,o.y,o.w,o.h)+'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'+fill(o.fill)+'<a:ln w="14000">'+fill(o.stroke)+'</a:ln></p:spPr></p:sp>';
if(o.kind==='line'){
const x=Math.min(o.x1,o.x2),y=Math.min(o.y1,o.y2),w=Math.abs(o.x2-o.x1),h=Math.abs(o.y2-o.y1);
return '<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="'+id+'" name="Directed connection '+id+'"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr><p:spPr><a:xfrm'+(o.x2<o.x1?' flipH="1"':'')+(o.y2<o.y1?' flipV="1"':'')+'><a:off x="'+emu(x)+'" y="'+emu(y)+'"/><a:ext cx="'+emu(w)+'" cy="'+emu(h)+'"/></a:xfrm><a:prstGeom prst="line"><a:avLst/></a:prstGeom><a:ln w="24000">'+fill(o.color)+(o.arrow?'<a:tailEnd type="triangle" w="med" len="med"/>':'')+'</a:ln></p:spPr><p:style><a:lnRef idx="0"><a:srgbClr val="'+o.color+'"/></a:lnRef><a:fillRef idx="0"><a:srgbClr val="'+o.color+'"/></a:fillRef><a:effectRef idx="0"><a:srgbClr val="'+o.color+'"/></a:effectRef><a:fontRef idx="minor"><a:srgbClr val="'+o.color+'"/></a:fontRef></p:style></p:cxnSp>';
}
if(o.kind==='table')return '<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="'+id+'" name="Editable table '+id+'"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x="'+emu(o.x)+'" y="'+emu(o.y)+'"/><a:ext cx="'+emu(o.w)+'" cy="'+emu(o.h)+'"/></p:xfrm><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl><a:tblPr firstRow="1" bandRow="0"><a:tableStyleId>{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}</a:tableStyleId></a:tblPr><a:tblGrid>'+o.widths.map(w=>'<a:gridCol w="'+emu(w*o.w)+'"/>').join('')+'</a:tblGrid>'+o.rows.map((r,i)=>'<a:tr h="'+emu(o.rowHeight)+'">'+r.map(cell=>'<a:tc><a:txBody><a:bodyPr lIns="'+emu(15)+'" rIns="'+emu(12)+'" tIns="'+emu(6)+'" bIns="'+emu(4)+'" anchor="ctr"/><a:lstStyle/>'+paragraphs(cell,i===0?25:27,i===0?colors.white:colors.navy,i===0)+'</a:txBody><a:tcPr marL="'+emu(15)+'" marR="'+emu(12)+'" marT="'+emu(6)+'" marB="'+emu(4)+'">'+'<a:lnL w="0"><a:noFill/></a:lnL><a:lnR w="0"><a:noFill/></a:lnR><a:lnT w="0"><a:noFill/></a:lnT><a:lnB w="8000">'+fill(colors.rule)+'</a:lnB>'+fill(i===0?colors.navy:(i%2?colors.white:'E8EFF2'))+'</a:tcPr></a:tc>').join('')+'</a:tr>').join('')+'</a:tbl></a:graphicData></a:graphic></p:graphicFrame>';
throw Error(o.kind);
}
const group='<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>';
const relns='http://schemas.openxmlformats.org/package/2006/relationships';
const office='http://schemas.openxmlformats.org/officeDocument/2006/relationships/';
function rels(items){return xml('<Relationships xmlns="'+relns+'">'+items.map(([id,type,target])=>'<Relationship Id="'+id+'" Type="'+office+type+'" Target="'+esc(target)+'"/>').join('')+'</Relationships>')}
const parts=new Map();
const put=(name,content)=>parts.set(name,Buffer.from(content));
put('_rels/.rels',rels([['rId1','officeDocument','ppt/presentation.xml'],['rId2','extended-properties','docProps/app.xml'],['rId3','metadata/core-properties','docProps/core.xml']]).replace(office+'metadata/core-properties','http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties'));
put('docProps/core.xml',xml('<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>GPU-Accelerated Autonomous Robot Training and Simulation Platform</dc:title><dc:subject>University project presentation</dc:subject><dc:creator>Project Team</dc:creator><dc:description>13 slides following the requested presentation order. Qualified pilot measurements and editable architecture diagram.</dc:description></cp:coreProperties>'));
put('docProps/app.xml',xml('<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><Application>Project Presentation</Application><PresentationFormat>Widescreen</PresentationFormat><Slides>13</Slides><Notes>13</Notes></Properties>'));
put('ppt/presentation.xml',xml('<p:presentation '+ns+'><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId14"/></p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="rId15"/></p:notesMasterIdLst><p:sldIdLst>'+slides.map((_,i)=>'<p:sldId id="'+(256+i)+'" r:id="rId'+(i+1)+'"/>').join('')+'</p:sldIdLst><p:sldSz cx="'+emu(W)+'" cy="'+emu(H)+'" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle><a:defPPr><a:defRPr lang="en-US"/></a:defPPr></p:defaultTextStyle></p:presentation>'));
put('ppt/_rels/presentation.xml.rels',rels([...slides.map((_,i)=>['rId'+(i+1),'slide','slides/slide'+(i+1)+'.xml']),['rId14','slideMaster','slideMasters/slideMaster1.xml'],['rId15','notesMaster','notesMasters/notesMaster1.xml'],['rId16','theme','theme/theme1.xml']]));
const cmap='<p:clrMap accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" bg1="lt1" bg2="lt2" folHlink="folHlink" hlink="hlink" tx1="dk1" tx2="dk2"/>';
const themeColors=[['dk1',colors.navy],['lt1','FFFFFF'],['dk2',colors.text],['lt2',colors.bg],['accent1',colors.teal],['accent2','137CAC'],['accent3','40AFA4'],['accent4','8CAAB8'],['accent5','E8B15A'],['accent6','7F719B'],['hlink','087F8C'],['folHlink','7F719B']];
put('ppt/theme/theme1.xml',xml('<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Research Navy"><a:themeElements><a:clrScheme name="Research Navy">'+themeColors.map(([k,v])=>'<a:'+k+'><a:srgbClr val="'+v+'"/></a:'+k+'>').join('')+'</a:clrScheme><a:fontScheme name="Arial"><a:majorFont><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme><a:fmtScheme name="Research"><a:fillStyleLst>'+['phClr','phClr','phClr'].map(c=>'<a:solidFill><a:schemeClr val="'+c+'"/></a:solidFill>').join('')+'</a:fillStyleLst><a:lnStyleLst>'+[9525,19050,28575].map(w=>'<a:ln w="'+w+'" cap="flat" cmpd="sng" algn="ctr"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln>').join('')+'</a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements><a:objectDefaults/><a:extraClrSchemeLst/></a:theme>'));
put('ppt/slideMasters/slideMaster1.xml',xml('<p:sldMaster '+ns+'><p:cSld><p:spTree>'+group+'</p:spTree></p:cSld>'+cmap+'<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>'));
put('ppt/slideMasters/_rels/slideMaster1.xml.rels',rels([['rId1','slideLayout','../slideLayouts/slideLayout1.xml'],['rId2','theme','../theme/theme1.xml']]));
put('ppt/slideLayouts/slideLayout1.xml',xml('<p:sldLayout '+ns+' type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>'+group+'</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'));
put('ppt/slideLayouts/_rels/slideLayout1.xml.rels',rels([['rId1','slideMaster','../slideMasters/slideMaster1.xml']]));
put('ppt/notesMasters/notesMaster1.xml',xml('<p:notesMaster '+ns+'><p:cSld><p:spTree>'+group+'</p:spTree></p:cSld>'+cmap+'<p:notesStyle/></p:notesMaster>'));
put('ppt/notesMasters/_rels/notesMaster1.xml.rels',rels([['rId1','theme','../theme/theme1.xml']]));
for(let i=0;i<slides.length;i++){
const s=slides[i];
put('ppt/slides/slide'+(i+1)+'.xml',xml('<p:sld '+ns+'><p:cSld name="'+esc(s.title)+'"><p:bg><p:bgPr>'+fill(s.bg)+'<a:effectLst/></p:bgPr></p:bg><p:spTree>'+group+s.objects.map((o,j)=>shapeXml(o,j+2)).join('')+'</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'));
put('ppt/slides/_rels/slide'+(i+1)+'.xml.rels',rels([['rId1','slideLayout','../slideLayouts/slideLayout1.xml'],['rId2','notesSlide','../notesSlides/notesSlide'+(i+1)+'.xml']]));
put('ppt/notesSlides/notesSlide'+(i+1)+'.xml',xml('<p:notes '+ns+'><p:cSld><p:spTree>'+group+'<p:sp><p:nvSpPr><p:cNvPr id="2" name="Speaker Notes"/><p:cNvSpPr txBox="1"/><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>'+paragraphs(s.notes,18,colors.navy,false)+'</p:txBody></p:sp></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>'));
put('ppt/notesSlides/_rels/notesSlide'+(i+1)+'.xml.rels',rels([['rId1','notesMaster','../notesMasters/notesMaster1.xml'],['rId2','slide','../slides/slide'+(i+1)+'.xml']]));
}
const ctypes={
'ppt/presentation.xml':'presentation.main',
'ppt/slideMasters/slideMaster1.xml':'slideMaster',
'ppt/slideLayouts/slideLayout1.xml':'slideLayout',
'ppt/notesMasters/notesMaster1.xml':'notesMaster',
'ppt/theme/theme1.xml':'theme'
};
for(let i=1;i<=13;i++){ctypes['ppt/slides/slide'+i+'.xml']='slide';ctypes['ppt/notesSlides/notesSlide'+i+'.xml']='notesSlide'}
put('[Content_Types].xml',xml('<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'+Object.entries(ctypes).map(([p,t])=>'<Override PartName="/'+p+'" ContentType="application/vnd.openxmlformats-officedocument.'+(t==='theme'?'theme':('presentationml.'+t))+ '+xml"/>').join('')+'<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/><Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/></Types>'));
const crcTable=Array.from({length:256},(_,n)=>{let c=n;for(let i=0;i<8;i++)c=(c&1)?0xedb88320^(c>>>1):c>>>1;return c>>>0});
function crc32(b){let c=0xffffffff;for(const byte of b)c=crcTable[(c^byte)&255]^(c>>>8);return(c^0xffffffff)>>>0}
const zlib=await import('node:zlib');
const zipParts=[],central=[];let offset=0;
for(const [name,data] of parts){const fname=Buffer.from(name),compressed=zlib.deflateRawSync(data),crc=crc32(data);const h=Buffer.alloc(30);h.writeUInt32LE(0x04034b50);h.writeUInt16LE(20,4);h.writeUInt16LE(0x800,6);h.writeUInt16LE(8,8);h.writeUInt16LE(0x5d47,12);h.writeUInt32LE(crc,14);h.writeUInt32LE(compressed.length,18);h.writeUInt32LE(data.length,22);h.writeUInt16LE(fname.length,26);zipParts.push(h,fname,compressed);const c=Buffer.alloc(46);c.writeUInt32LE(0x02014b50);c.writeUInt16LE(20,4);c.writeUInt16LE(20,6);c.writeUInt16LE(0x800,8);c.writeUInt16LE(8,10);c.writeUInt16LE(0x5d47,14);c.writeUInt32LE(crc,16);c.writeUInt32LE(compressed.length,20);c.writeUInt32LE(data.length,24);c.writeUInt16LE(fname.length,28);c.writeUInt32LE(offset,42);central.push(c,fname);offset+=h.length+fname.length+compressed.length}
const cd=Buffer.concat(central),end=Buffer.alloc(22);end.writeUInt32LE(0x06054b50);end.writeUInt16LE(parts.size,8);end.writeUInt16LE(parts.size,10);end.writeUInt32LE(cd.length,12);end.writeUInt32LE(offset,16);
const final=path.join(output,'GPU_Robot_Training_Project.pptx');
await fs.writeFile(final,Buffer.concat([...zipParts,cd,end]),{flag:'wx'});
// Render from the same positioned slide objects. This is a visual preview,
// not a claim of verification in the installed PowerPoint application.
function measure(line,size,bold){const scaled=sharp({text:{text:(bold?'<b>':'')+esc(line)+(bold?'</b>':''),font:'Arial '+size,rgba:true,dpi:72}});return scaled.metadata()}
async function wrap(value,max,size,bold){let result=[];for(const explicit of value.split('\n')){let row='';for(const word of explicit.split(' ')){let candidate=row?row+' '+word:word;let m=await measure(candidate,size,bold);if(row&&m.width>max){result.push(row);row=word}else row=candidate}result.push(row)}return result}
const previews=[],checks=[];
for(let i=0;i<slides.length;i++){const s=slides[i];let svg='<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720"><defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L8,3 z" fill="#087F8C"/></marker></defs><rect width="1280" height="720" fill="#'+s.bg+'"/>';
for(const o of s.objects){
if(o.kind==='rect')svg+='<rect x="'+o.x+'" y="'+o.y+'" width="'+o.w+'" height="'+o.h+'" fill="#'+o.fill+'" stroke="#'+o.stroke+'"/>';
if(o.kind==='line')svg+='<line x1="'+o.x1+'" y1="'+o.y1+'" x2="'+o.x2+'" y2="'+o.y2+'" stroke="#'+o.color+'" stroke-width="2.5"'+(o.arrow?' marker-end="url(#arrow)"':'')+'/>';
if(o.kind==='text'){const rows=await wrap(o.value,o.w,o.size,o.bold);const lh=o.size*1.1+8.667;checks.push({slide:i+1,text:o.value.slice(0,70),lines:rows.length,height:o.h,estimatedHeight:rows.length*lh-8.667});let anchor=o.align==='ctr'?'middle':o.align==='r'?'end':'start',x=o.align==='ctr'?o.x+o.w/2:o.align==='r'?o.x+o.w:o.x;svg+='<text x="'+x+'" y="'+(o.y+o.size*.88)+'" font-family="Arial" font-size="'+o.size+'" font-weight="'+(o.bold?700:400)+'" fill="#'+o.color+'" text-anchor="'+anchor+'">'+rows.map((r,j)=>'<tspan x="'+x+'" dy="'+(j?lh:0)+'">'+esc(r)+'</tspan>').join('')+'</text>'}
if(o.kind==='table'){for(let r=0;r<o.rows.length;r++){let x=o.x,y=o.y+r*o.rowHeight;for(let c=0;c<o.rows[r].length;c++){let w=o.w*o.widths[c];svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+o.rowHeight+'" fill="#'+(r===0?colors.navy:(r%2?colors.white:'E8EFF2'))+'"/><text x="'+(x+15)+'" y="'+(y+o.rowHeight/2+9)+'" font-family="Arial" font-size="'+(r===0?25:27)+'" font-weight="'+(r===0?700:400)+'" fill="#'+(r===0?colors.white:colors.navy)+'">'+esc(o.rows[r][c])+'</text>';x+=w}}}
}svg+='</svg>';let png=await sharp(Buffer.from(svg)).png().toBuffer();await fs.writeFile(path.join(build,'slide-'+(i+1)+'.png'),png);previews.push(png);}
const thumbs=await Promise.all(previews.map(async(p,i)=>({input:await sharp(p).resize(384,216).toBuffer(),left:(i%3)*384,top:Math.floor(i/3)*216})));
await sharp({create:{width:1152,height:1080,channels:4,background:'#D5DEE3'}}).composite(thumbs).png().toFile(path.join(build,'contact-sheet.png'));
await fs.writeFile(path.join(build,'layout-checks.json'),JSON.stringify(checks,null,2));
await fs.writeFile(path.join(build,'slide-content.json'),JSON.stringify(slides,null,2));
console.log(JSON.stringify({final,slides:slides.length,parts:parts.size,bytes:(await fs.stat(final)).size,possibleTextOverflow:checks.filter(c=>c.estimatedHeight>c.height+2)}));
