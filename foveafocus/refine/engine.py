"""Refinement runtime: budget accounting, crop prediction, candidate pooling and mouse selection."""
from __future__ import annotations

from PIL import Image
from pathlib import Path
import base64, io, json, math, time
import httpx
from foveafocus.config import MODEL_DIR, VISUAL_STRIDE
from foveafocus.core.common import atomic_json, image_item, validate_task
from foveafocus.core.geometry import fixed_crop
from foveafocus.core.prompts import point_messages, parse_point_response
from foveafocus.core import selection
from foveafocus.data.transport import make_sender
from foveafocus.data.tokens import load_tokenizer


class BudgetExhausted(Exception):pass

class CapabilityError(RuntimeError):pass

def fit(image,area=1_048_576):
    if type(area) is not int or area<1024:raise ValueError('Image area must allow at least one 32x32 block')
    ratio=math.sqrt(area/(image.width*image.height))
    w=max(32,int(image.width*ratio)//32*32);h=max(32,int(image.height*ratio)//32*32)
    if w*h>area:
        if w>=h:w=max(32,area//h//32*32)
        else:h=max(32,area//w//32*32)
    return image.resize((w,h),Image.Resampling.LANCZOS)

def bounded(image,cap=8_388_608):
    return fit(image,cap) if image.width*image.height>cap else image

def candidate(cid,point,size,stage,parent=None,weight=1.):
    if (not isinstance(point,(list,tuple)) or len(point)!=2 or
        not all(not isinstance(v,bool) and isinstance(v,(int,float)) and math.isfinite(v) and 0<=v<size[i] for i,v in enumerate(point))):return None
    return dict(element_id=cid,point_px=list(point),stage=stage,parent=parent,weight=weight,
                crop_px_xyxy=fixed_crop(point,size,75))

def executable(pool):return [c for c in pool if c is not None]

def local_fallback(rt,pool,base,reason):
    """Use the current run’s local selection when refinement cannot return a click."""
    point=base['fallback_selection'].get('point_px')
    preferred=base['fallback_selection'].get('selected_id')
    matches=[c['element_id'] for c in executable(pool) if c['point_px']==point]
    chosen=preferred if preferred in matches else next(iter(matches),None)
    if chosen is None:
        c=candidate('BASELINE',point,rt.task['image_size'],'local_fallback')
        if c:pool=[*executable(pool),c];chosen=c['element_id']
    result=rt.done(pool,chosen,reason)
    result['fallback_to_local_selection']=True
    return result

def selector_task(task,pool):
    return {**task,'candidates':[{k:c[k] for k in ('element_id','point_px','crop_px_xyxy')} for c in executable(pool)]}

def messages(prompt,image=None):
    return [{'role':'user','content':([{'type':'text','text':prompt},image_item(image)] if image is not None else prompt)}]

class Runtime:
    def __init__(self,task,cfg,client,folder):
        validate_task(task)
        if cfg.get('transport_attempts')!=1:raise ValueError('Runtime budgets require explicit transport_attempts=1')
        if any(type(cfg.get(k)) is not int or cfg[k]<0 for k in ('call_budget','visual_budget')):raise ValueError('Invalid budgets')
        self.task=task;self.cfg=cfg;self.client=client;self.folder=Path(folder)
        self.sender=make_sender(client,cfg);self.calls=[];self.events=[];self.views=[]
        self.used_visual=0;self.attempts=0
        self.tokenizer=load_tokenizer(MODEL_DIR)
        self.pad=self.tokenizer.convert_tokens_to_ids('<|image_pad|>')
        self.base=str(client.base_url).rstrip('/').removesuffix('/v1')

    def call(self,msg,stage,params=None):
        params=dict(params or {});index=len(self.calls)
        if self.attempts>=self.cfg['call_budget']:raise BudgetExhausted('call_budget')
        extra=params.get('extra_body',{})
        payload={'model':self.cfg['model'],'messages':msg,
                 'continue_final_message':extra.get('continue_final_message',False),
                 'add_generation_prompt':extra.get('add_generation_prompt',True)}
        started=time.monotonic()
        # Local vLLM counts the exact multimodal token sequence before admission.
        with httpx.Client(timeout=180,trust_env=False) as http:
            for retry in range(2):
                try:
                    response=http.post(self.base+'/tokenize',json=payload,
                                       headers={'Authorization':'Bearer '+self.client.api_key})
                    response.raise_for_status();tok=response.json();break
                except httpx.HTTPError:
                    if retry:raise
        # vLLM /tokenize can return ONE image placeholder, before MM expansion.
        # Expand with the same installed Qwen smart_resize and verify returned usage.
        from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import smart_resize
        visual=0;image_count=0
        for message in msg:
            if not isinstance(message.get('content'),list):continue
            for item in message['content']:
                if item.get('type')!='image_url':continue
                url=item['image_url']['url']
                with Image.open(io.BytesIO(base64.b64decode(url.split(',',1)[1]))) as im:
                    hh,ww=smart_resize(im.height,im.width,factor=VISUAL_STRIDE,min_pixels=3136,max_pixels=12845056)
                visual+=hh*ww//(VISUAL_STRIDE**2);image_count+=1
        placeholders=tok['tokens'].count(self.pad)
        if placeholders not in (image_count,visual):raise CapabilityError('Unexpected image placeholder expansion')
        prompt_count=tok['count']-placeholders+visual
        folder=self.folder/f'{index:03d}_{stage}'
        tokenize_seconds=time.monotonic()-started
        saved=folder/'response.json';history=folder/'attempts.json'
        past=json.loads(history.read_text()) if history.exists() else {'attempts':[]}
        prior_failed=len(past['attempts']) if not saved.exists() else 0
        reserved=json.loads(saved.read_text())['network_calls'] if saved.exists() else prior_failed+1
        def charge_failed_history():
            if not prior_failed:return
            if self.attempts+prior_failed>self.cfg['call_budget'] or self.used_visual+visual*prior_failed>self.cfg['visual_budget']:
                raise ValueError('Saved attempts exceed the frozen budget')
            self.attempts+=prior_failed;self.used_visual+=visual*prior_failed
            self.calls.append(dict(stage=stage,raw=None,usage=None,seconds=sum(a['seconds'] for a in past['attempts']),
                network_calls=prior_failed,new_network_calls=0,cache_hit=True,cache_key=past['cache_key'],
                visual_tokens_preflight=visual,prompt_tokens_preflight=prompt_count,
                status='failed_attempts_no_response',input_json=str(folder/'input.json')))
            self.events.append({'stage':stage,'reason':'prior_failed_attempts_charged','attempts':prior_failed,'usage':'unknown'})
        if self.attempts+reserved>self.cfg['call_budget']:
            charge_failed_history();raise BudgetExhausted('call_budget')
        if self.used_visual+visual*reserved>self.cfg['visual_budget']:
            charge_failed_history();raise BudgetExhausted('visual_budget')
        self.used_visual+=visual*reserved;self.attempts+=reserved
        try:out=self.sender(msg,{'stage':stage,**params},folder)
        except Exception:
            atomic_json(self.folder/'failure_ledger.json',{'attempts':self.attempts,'used_visual':self.used_visual,'last_stage':stage})
            raise
        if out.get('usage') and out['usage']['prompt_tokens']!=prompt_count:
            raise CapabilityError('Processor-expanded prompt count differs from server usage; refusing false budget accounting')
        out.update(visual_tokens_preflight=visual,prompt_tokens_preflight=prompt_count,
                   tokenize_seconds=tokenize_seconds)
        self.calls.append(out);return out

    def json(self,prompt,image,schema,stage):
        out=self.call(messages(prompt,image),stage,{'max_tokens':512,'extra_body':{'structured_outputs':{'json':schema}}})
        try:
            obj=json.loads(out['raw'])
            if not isinstance(obj,dict):raise ValueError('Expected a JSON object')
            return obj
        except (ValueError,TypeError):
            self.events.append({'stage':stage,'reason':'parse_failure'});return None

    def choose(self,pool,stage='choose'):
        pool=executable(pool)
        if not pool:return None
        task=selector_task(self.task,pool)
        image,trans,prompt=selection.render(task)
        image=bounded(image)
        ids=[c['element_id'] for c in pool]
        obj=self.json(prompt,image,selection.schema(ids),stage)
        cid=obj.get('element_id') if isinstance(obj,dict) else None
        self.events.append({'stage':stage,'candidate_ids':ids,'selected':cid,'image_size':list(image.size),'renderer_transforms':trans})
        return cid if cid in ids else ids[0]

    def crop_predict(self,point,fraction,stage='refine'):
        size=self.task['image_size'];box=fixed_crop(point,size,fraction*500)
        if (not isinstance(box,(list,tuple)) or len(box)!=4 or any(type(v) is not int for v in box)
            or not (0<=box[0]<box[2]<=size[0] and 0<=box[1]<box[3]<=size[1])):raise ValueError('Invalid original-pixel crop')
        with Image.open(self.task['image']) as im:shown=fit(im.convert('RGB').crop(box))
        out=self.call(point_messages(shown,self.task['instruction']),stage)
        norm=parse_point_response(out['raw'],strict=True)
        p=([box[0]+norm[0]*(box[2]-box[0])/1000,box[1]+norm[1]*(box[3]-box[1])/1000]
           if norm is not None and all(0<=v<1000 for v in norm) else None)
        self.views.append({'id':stage+str(len(self.views)),'crop_px_xyxy':box,'sent_wh':list(shown.size),'point_px':p,'question':None})
        return p



    def done(self,pool,cid,reason):
        byid={c['element_id']:c for c in executable(pool)}
        if len(byid)!=len(executable(pool)):raise ValueError('Duplicate candidate IDs')
        return dict(point_px=byid[cid]['point_px'] if cid in byid else None,selected_id=cid,
                    candidates=executable(pool),calls=self.calls,events=self.events,views=self.views,
                    termination=reason,budget={'call_limit':self.cfg['call_budget'],'visual_limit':self.cfg['visual_budget'],
                    'http_attempts':self.attempts,'visual_tokens':self.used_visual})
