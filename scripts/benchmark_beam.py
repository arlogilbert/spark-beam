#!/usr/bin/env python3
"""Beam single-user benchmark: prose/code decode and cold real-text prefill; saves raw SSE.

This is the harness behind every C1 decode and 4K/32K/128K prefill number in
this repo (cleaned: endpoint and profile defaults are now arguments). Example,
thinking off as in our results:

  python3 scripts/benchmark_beam.py --url http://<SPARK1_LAN_IP>:8000 \
    --corpus federalist.txt --output runs/$(date +%Y%m%d-%H%M) \
    --reasoning-effort minimal --request-options configs/thinking-off-request.json \
    --require-zero-reasoning --ignore-eos --repeats 5

Metric notes:
Beam reasons natively. Decode rate counts ALL generated tokens, not answer-only tokens.
Prefill probes cap generation at16 and may finish without visible answer by design.
"""
import argparse,contextlib,hashlib,json,re,statistics,subprocess,time,urllib.request,uuid
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--url',required=True,help='http://<SPARK1_LAN_IP>:8000');p.add_argument('--model',default='beam-nvfp4');p.add_argument('--reasoning-effort',default='low');p.add_argument('--output',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--repeats',type=int,default=5);p.add_argument('--generation-cap',type=int,default=512);p.add_argument('--generation-only',action='store_true');p.add_argument('--generation-kind',choices=['both','prose','code'],default='both');p.add_argument('--stream-client',choices=['curl','urllib'],default='curl');p.add_argument('--runtime-profile',type=Path,help='optional profile JSON, saved with the results');p.add_argument('--request-options',type=Path);p.add_argument('--ignore-eos',action='store_true');p.add_argument('--require-zero-reasoning',action='store_true');p.add_argument('--warmup-cap',type=int,default=256);a=p.parse_args();options=json.loads(a.request_options.read_text()) if a.request_options else {};assert set(options)<= {'chat_template_kwargs','thinking_token_budget','include_reasoning'}, 'Unsupported request override';a.output.mkdir(parents=True,exist_ok=False)
def api(path,body=None):
 req=urllib.request.Request(a.url+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=900) as r:return r.read().decode()
def save(name,obj):(a.output/name).write_text(json.dumps(obj,indent=2)+'\n')
def metrics():
 raw=api('/metrics');v={}
 for line in raw.splitlines():
  m=re.match(r'^([\w:]+)(?:\{[^}]*\})?\s+([-+\deE.]+)(?:\s|$)',line)
  if m:v[m[1]]=v.get(m[1],0)+float(m[2])
 return raw,v
models=json.loads(api('/v1/models'));assert [x['id'] for x in models['data']]==[a.model];save('models.json',models)
save('protocol.json',{'stream_client':a.stream_client,'model':a.model,'reasoning_effort':a.reasoning_effort,'temperature':0,'seed':0,'concurrency':1,'repeats':a.repeats,'generation_kind':a.generation_kind,'generation_cap':a.generation_cap,'prefill_generation_cap':16,'ignore_eos':a.ignore_eos,'request_options':options,'require_zero_reasoning':a.require_zero_reasoning,'warmup_cap':a.warmup_cap,'decode_metric':'all completion tokens after first emitted chunk / first-to-last emitted chunk seconds (reasoning included)','ttft_metric':'first emitted reasoning OR answer token; visible-answer latency saved separately','cold':'warm model/kernels; new per-request salt, cached_tokens must0','runtime_profile':json.loads(a.runtime_profile.read_text()) if a.runtime_profile else None})
functional={'model':a.model,'messages':[{'role':'user','content':'Reply with only the integer result of 17 multiplied by 19.'}],'reasoning_effort':a.reasoning_effort,'temperature':0,'seed':0,'max_tokens':1024,'cache_salt':uuid.uuid4().hex}
functional.update(options)
r=json.loads(api('/v1/chat/completions',functional));save('functional-request.json',functional);save('functional-chat.json',r);assert '323' in (r['choices'][0]['message'].get('content') or ''),r

@contextlib.contextmanager
def open_stream(req,label):
 if a.stream_client=='urllib':
  with urllib.request.urlopen(req,timeout=900) as response:yield response
 else:
  with (a.output/(label+'-curl-stderr.txt')).open('w') as err:
   proc=subprocess.Popen(['curl','--http1.1','--noproxy','*','--no-buffer','--max-time','900','--silent','--show-error','--fail-with-body','-H','Content-Type: application/json','--data-binary','@'+str(a.output/(label+'-request.json')),a.url+'/v1/chat/completions'],stdout=subprocess.PIPE,stderr=err,bufsize=8192)
   try:yield proc.stdout
   finally:
    proc.stdout.close()
    if proc.poll() is None:proc.terminate()
    proc.wait(timeout=10)

def stream(label,prompt,cap):
 body={'model':a.model,'messages':[{'role':'user','content':prompt}],'reasoning_effort':a.reasoning_effort,'temperature':0,'seed':0,'max_tokens':cap,'cache_salt':uuid.uuid4().hex,'stream':True,'stream_options':{'include_usage':True,'continuous_usage_stats':True}}
 body.update(options)
 if a.ignore_eos and not label.startswith('prefill-'):body['ignore_eos']=True
 save(label+'-request.json',body);before,b=metrics();start=time.monotonic();first=None;last=None;first_count=None;first_answer=None;first_answer_count=None;usage={};content='';thought='';done=False;finish=None
 req=urllib.request.Request(a.url+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with (a.output/(label+'-stream.jsonl')).open('w') as log,open_stream(req,label) as f:
  for raw in f:
   line=raw.decode().strip()
   if not line.startswith('data:'):continue
   val=line[5:].strip()
   if val=='[DONE]':done=True;break
   ev=json.loads(val);now=time.monotonic();log.write(json.dumps({'elapsed_s':now-start,'event':ev})+'\n');log.flush();assert 'error' not in ev,ev
   if ev.get('model'):assert ev['model']==a.model
   usage=ev.get('usage') or usage
   for c in ev.get('choices',[]):
    d=c.get('delta',{});text=d.get('content') or '';reason=d.get('reasoning_content') or d.get('reasoning') or '';content+=text;thought+=reason;finish=c.get('finish_reason') or finish
    if text or reason:
     if first is None:first=now;first_count=usage.get('completion_tokens')
     last=now
    if text and first_answer is None:first_answer=now;first_answer_count=usage.get('completion_tokens')
 end=time.monotonic();after,e=metrics();(a.output/(label+'-metrics-before.txt')).write_text(before);(a.output/(label+'-metrics-after.txt')).write_text(after)
 def delta(key):return e[key]-b[key] if key in e and key in b else None
 n=usage.get('completion_tokens');pt=usage.get('prompt_tokens');cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens');assert done and first is not None and (content or thought),(label,'empty/incomplete stream; inspect saved curl stderr and raw SSE');assert cached==0,(label,cached)
 success=delta('vllm:request_success_total');assert success in (None,1),(label,'overlapping request',success)
 prefill=delta('vllm:request_prefill_time_seconds_sum');ttft=first-start;rate=(n-first_count)/(last-first) if n and first_count is not None and last>first else None
 result={'label':label,'model':a.model,'reasoning_effort':a.reasoning_effort,'temperature':0,'seed':0,'concurrency':1,'prompt_tokens':pt,'completion_tokens':n,'max_tokens':cap,'cached_prompt_tokens':cached,'ttft_s':ttft,'first_visible_answer_s':None if first_answer is None else first_answer-start,'first_chunk_tokens':first_count,'first_visible_answer_completion_count':first_answer_count,'generation_tokens_per_s':rate,'visible_answer_generation_tokens_per_s':(n-first_answer_count)/(last-first_answer) if n and first_answer_count is not None and first_answer is not None and last>first_answer else None,'server_prefill_seconds':prefill,'server_prefill_tokens_per_s':pt/prefill if prefill and prefill>0 else None,'effective_prompt_tokens_per_ttft_s':pt/ttft,'wall_s':end-start,'finish_reason':finish,'stream_done':done,'reasoning_tokens_reported':(usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),'reasoning_characters':len(thought),'answer_characters':len(content),'output':content,'reasoning':thought,'all_usage':usage,'spec_drafts':delta('vllm:spec_decode_num_drafts_total'),'spec_draft_tokens':delta('vllm:spec_decode_num_draft_tokens_total'),'spec_accepted_tokens':delta('vllm:spec_decode_num_accepted_tokens_total')}
 if a.require_zero_reasoning:assert result['reasoning_tokens_reported']==0 and result['reasoning_characters']==0,(label,'reasoning present',result['reasoning_tokens_reported'])
 if a.ignore_eos and not label.startswith('prefill-'):assert n==cap,(label,'forced output length violated',n,cap)
 save(label+'-result.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['output','reasoning','all_usage']}),flush=True);return result
stream('warmup','Explain how a database index helps a query locate matching records. Include a concrete example.',a.warmup_cap)
prose='Write a detailed practical guide to designing a reliable backup and restore system for a small organization. Explain recovery objectives, scheduling, retention, verification, and a worked recovery example. Use connected explanatory prose.'
code='Implement a Python standard-library task scheduler with dependency validation, cycle detection, bounded parallel execution, error propagation, and clear examples. Explain the design and provide complete code.'
records=[]
for i in range(a.repeats):
 for kind,prompt in [('prose',prose),('code',code)]:
  if a.generation_kind in ('both',kind):records.append(stream(f'{kind}-{i+1}',prompt,a.generation_cap))
text=a.corpus.read_text();save('corpus-identity.json',{'path':str(a.corpus),'sha256':hashlib.sha256(a.corpus.read_bytes()).hexdigest(),'characters':len(text)})
def prompt_for(n):return 'Read the following source document. Then summarize its main argument briefly.\n\n'+text[:n]
def count(prompt):
 r=json.loads(api('/tokenize',{'model':a.model,'messages':[{'role':'user','content':prompt}],'add_generation_prompt':True,'reasoning_effort':a.reasoning_effort,'chat_template_kwargs':dict({'reasoning_effort':a.reasoning_effort},**options.get('chat_template_kwargs',{}))}));return r.get('count',len(r.get('tokens',[])))
for target in ([] if a.generation_only else [4096,32768,131072]):
 lo,hi=1,min(len(text),target*4)
 while count(prompt_for(hi))<target:
  if hi==len(text):raise RuntimeError('Corpus too short')
  lo,hi=hi,min(len(text),hi*5//4)
 while hi-lo>4:
  mid=(lo+hi)//2
  if count(prompt_for(mid))<target:lo=mid
  else:hi=mid
 prompt=prompt_for(hi);stream(f'prefill-{target}-warmup',prompt,16)
 for i in range(a.repeats):records.append(stream(f'prefill-{target}-{i+1}',prompt,16))
summary=[]
gen_categories=['prose','code'] if a.generation_kind=='both' else [a.generation_kind]
for category in (gen_categories if a.generation_only else gen_categories+['prefill-4096','prefill-32768','prefill-131072']):
 rows=[r for r in records if r['label'].rsplit('-',1)[0]==category];entry={'category':category,'runs':len(rows)}
 for key in ['prompt_tokens','completion_tokens','ttft_s','first_visible_answer_s','generation_tokens_per_s','visible_answer_generation_tokens_per_s','server_prefill_tokens_per_s','effective_prompt_tokens_per_ttft_s','reasoning_characters','answer_characters']:
  vals=[r[key] for r in rows if r[key] is not None];entry[key]=dict(median=statistics.median(vals),min=min(vals),max=max(vals)) if vals else None
 summary.append(entry)
save('summary.json',summary);print('BEAM_BASELINE_COMPLETE',flush=True)
