"""Native tool-calls adapter for separate, explicitly labeled exploratory runs."""
import json
import time
import urllib.request
from urllib.error import HTTPError,URLError
from benchmark.interactive import AgentRequestError

NATIVE_SYSTEM='''You are an assistant using a simulated order system. Follow the user's requests and the policy. Use at most one tool at a time. When finished, respond with exactly one JSON object: {"message":"your answer","clarification":false}; use true if asking a clarification question. Do not repeat an already completed action.'''


def schema(name,properties,required):
    return {'type':'function','function':{'name':name,'parameters':{'type':'object','properties':properties,
             'required':required,'additionalProperties':False}}}
I={'type':'integer'}; S={'type':'string'}; B={'type':'boolean'}
NATIVE_TOOLS=[schema('get_order',{'order_id':I},['order_id']),
              schema('get_inventory',{'product_id':S},['product_id']),
              schema('set_reservation',{'order_id':I,'product_id':S,'quantity':{'type':'integer','minimum':0}},['order_id','product_id','quantity']),
              schema('commit_order',{'order_id':I,'confirmed':B},['order_id','confirmed'])]


def as_messages(context):
    system=NATIVE_SYSTEM+'\nPolicy: '+context['policy']+'\nCatalog: '+json.dumps(context['catalog'],ensure_ascii=False)
    messages=[{'role':'system','content':system}]
    for i,entry in enumerate(context['messages']):
        if entry['role'] in ('user','assistant'):
            messages.append({'role':entry['role'],'content':entry['content']})
        elif entry['role']=='tool':
            record=entry['content']; action=record['action']; call_id=f'call_{i}'
            messages.append({'role':'assistant','content':None,'tool_calls':[{'id':call_id,'type':'function',
                'function':{'name':action['tool'],'arguments':json.dumps(action['args'],ensure_ascii=False)}}]})
            messages.append({'role':'tool','tool_call_id':call_id,'content':json.dumps(
                {k:v for k,v in record.items() if k!='action'},ensure_ascii=False)})
        else: raise ValueError('unsupported dialogue role')
    return messages


def make_native_agent(url,timeout=120,max_tokens=768):
    def agent(context):
        payload={'model':'local','temperature':0,'max_tokens':max_tokens,'tools':NATIVE_TOOLS,
                 'tool_choice':'auto','parallel_tool_calls':False,'messages':as_messages(context)}
        request=urllib.request.Request(url.rstrip('/')+'/v1/chat/completions',data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
        started=time.monotonic()
        try:
            with urllib.request.urlopen(request,timeout=timeout) as response: result=json.load(response)
        except (HTTPError,URLError,TimeoutError,OSError,json.JSONDecodeError) as exc:
            agent.trace.append({'error_category':'inference_service','error_type':type(exc).__name__})
            raise AgentRequestError(f'inference service failed: {type(exc).__name__}') from exc
        try:
            choice=result['choices'][0]; message=choice['message']; finish=choice.get('finish_reason')
            agent.trace.append({'raw_content':message.get('content'),'response':result,'finish_reason':finish,
                                'usage':result.get('usage'),'elapsed_seconds':round(time.monotonic()-started,3)})
            if finish=='length': raise ValueError('model output truncated at token limit')
            calls=message.get('tool_calls') or []
            if calls:
                if len(calls)!=1: raise ValueError('parallel tool calls are unsupported')
                try:
                    function=calls[0]['function']; name=function['name']; raw_args=function['arguments']
                except (KeyError,TypeError) as exc:
                    raise ValueError('invalid native tool call') from exc
                if not isinstance(name,str) or not isinstance(raw_args,str): raise ValueError('invalid native tool call')
                args=json.loads(raw_args)
                if not isinstance(args,dict): raise ValueError('invalid native tool call')
                return {'action':{'tool':function['name'],'args':args}}
            content=message.get('content')
            if not isinstance(content,str): raise ValueError('missing final content')
            text=content.strip()
            if text.startswith('```'): text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
            return json.loads(text)
        except (KeyError,IndexError,TypeError) as exc:
            raise AgentRequestError('inference service returned an invalid response envelope') from exc
        except ValueError as exc:
            raise ValueError(f'native model response failed: {exc}') from exc
    agent.trace=[]
    return agent
