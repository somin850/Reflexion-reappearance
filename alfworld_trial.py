"""Adapted from https://github.com/ysymyth/ReAct/blob/master/alfworld.ipynb"""

import os
import sys
import json
import yaml
import openai
import importlib
#import alfworld
#import alfworld.agents.environment
from alfworld.agents.environment import get_environment # 추가
import alfworld.agents.modules.generic as generic #추가

from utils import Model, get_chat, get_completion
from env_history import EnvironmentHistory

from typing import List, Dict, Any, Tuple
 
openai.api_key = os.environ["OPENAI_API_KEY"]
FOLDER = './prompts'
PROMPT_FILE = 'alfworld_3prompts.json'
with open(os.path.join(FOLDER, PROMPT_FILE), 'r') as f:
    d = json.load(f)

def llm(prompt: str, model: Model, stop: List[str] = ["\n"]):
    try:
        cur_try = 0
        while cur_try < 6:
            if cur_try == 0:
                print(f"[LLM] model={model} chars={len(prompt)} try={cur_try}")

            if model == "text-davinci-003":
                text = get_completion(prompt=prompt, temperature=cur_try * 0.2, stop_strs=stop)
            else:
                text = get_chat(prompt=prompt, model=model, temperature=cur_try * 0.2, stop_strs=stop)
                print(f"[get_chat] model={model}, temp={cur_try*0.2}, prompt_len={len(prompt)}")

            if len(text.strip()) >= 5:
                return text
            cur_try += 1
        return ""
    except RetryError as e:
        # ★ 재시도 래퍼가 감춘 “진짜” 예외를 꺼내서 출력
        root = getattr(e, "last_attempt", None)
        root_exc = getattr(root, "exception", lambda: None)()
        print("[RetryError] unwrapped:", repr(root_exc))
        if isinstance(root_exc, BadRequestError):
            msg = getattr(root_exc, "message", str(root_exc))
            body = getattr(getattr(root_exc, "response", None), "text", "")
            print("[BadRequest]", msg)
            if body:
                print("[BadRequest][body]", body[:1500])
        # 기존 흐름 유지: 프롬프트도 찍고 종료
        print(prompt)
        import sys; sys.exit(1)
    except BadRequestError as e:
        # tenacity 없이 바로 BadRequest가 올라온 경우
        msg = getattr(e, "message", str(e))
        body = getattr(getattr(e, "response", None), "text", "")
        print("[BadRequest]", msg)
        if body:
            print("[BadRequest][body]", body[:1500])
        print(prompt)
        import sys; sys.exit(1)
    except Exception as e:
        print(prompt)
        print(e)
        import sys; sys.exit(1)

def process_ob(ob):
    if ob.startswith('You arrive at loc '):
        ob = ob[ob.find('. ')+2:]    
    return ob

def alfworld_run(env, base_prompt, memory: List[str], to_print=True, ob='', model: Model = "gpt-5-mini") -> Tuple[EnvironmentHistory, bool]:
    if len(memory) > 3:
        env_history = EnvironmentHistory(base_prompt, ob, memory[-3:], [])
    else:
        env_history = EnvironmentHistory(base_prompt, ob, memory, [])
    env_history.reset()
    if to_print:
        print(ob)
        sys.stdout.flush()
    cur_step = 0
    while cur_step < 49:

        action = llm(str(env_history) + ">", stop=['\n'], model=model).strip()
        env_history.add("action", action)
        observation, reward, done, info = env.step([action]) # LLM이 만든 action을 시뮬레이터에 적용
        observation, reward, done = process_ob(observation[0]), info['won'][0], done[0]
        if action.startswith('think:'): # alfworld에는 반영되지 않고 혼자서 생각만 한 상태, 그래서 그냥 ok처리 
            observation = 'OK.'
        env_history.add("observation", observation)
        if to_print:
            print(f'> {action}\n{observation}')
            sys.stdout.flush()
        if done:
            return env_history, True
        elif env_history.check_is_exhausted():
            return env_history, False
        cur_step += 1
    return env_history, False

PREFIXES = { # alfworld_3prompts.json을 읽고 이중에 고름, LLM이 먼저 행동 스타일을 이해하고 시작
    'pick_and_place': 'put',
    'pick_clean_then_place': 'clean',
    'pick_heat_then_place': 'heat',
    'pick_cool_then_place': 'cool',
    'look_at_obj': 'examine',
    'pick_two_obj': 'puttwo'
}

def run_trial(
        trial_log_path: str,
        world_log_path: str,
        trial_idx: int,
        env_configs: List[Dict[str, Any]],
        use_memory: bool,
        model: Model,
    ) -> List[Dict[str, Any]]:
    #importlib.reload(alfworld)
    #importlib.reload(alfworld.agents.environment)

    with open('base_config.yaml') as reader:
        config = yaml.safe_load(reader)
    split = "eval_out_of_distribution"

    # env = getattr(alfworld.agents.environment, config["env"]["type"])(config, train_eval=split)
    # 교체
    EnvClass = get_environment(config["env"]["type"])
    env = EnvClass(config, train_eval=split)

    env = env.init_env(batch_size=1)

    num_successes: int = 0
    num_additional_successes: int = 0
    num_envs: int = len(env_configs)

    for z, env_config in enumerate(env_configs):
        ob, info = env.reset()
        ob = '\n'.join(ob[0].split('\n\n')[1:])
        name = '/'.join(info['extra.gamefile'][0].split('/')[-3:-1])

        print(f"using {name}")

        if env_config["is_success"]:
            num_successes += 1

            # log to world log
            with open(world_log_path, 'a') as wf:
                wf.write(f'Environment #{z} Trial #{trial_idx}: SUCCESS\n')
            with open(trial_log_path, 'a') as wf:
                wf.write(f'\n#####\n\nEnvironment #{z}: Success\n\n#####\n')
            continue

        for i, (k, v) in enumerate(PREFIXES.items()):
            if name.startswith(k):
                base_prompt = 'Interact with a household to solve a task. Here are two examples.\n' + d[f'react_{v}_1'] + d[f'react_{v}_0']
                mem = env_config.get("memory", [])
                print(f"[MEM][trial={trial_idx}][env={z}] len={len(mem)}  last3={mem[-3:]}")
                final_env_history, is_success = alfworld_run(env, base_prompt, env_config["memory"] if use_memory else [], to_print=True, ob=ob, model=model)

                # update env config
                if is_success:
                    status_str: str = f'Environment #{z} Trial #{trial_idx}: SUCCESS'
                    env_configs[z]['is_success'] = True
                    num_successes += 1
                    num_additional_successes += 1
                else:
                    status_str: str = f'Environment #{z} Trial #{trial_idx}: FAIL'

                # log to world log
                with open(world_log_path, 'a') as f:
                    f.write(status_str + '\n')

                # log env results to trial log
                with open(trial_log_path, 'a') as wf:
                    wf.write(f'\n#####\n\nEnvironment #{z}:\n{str(final_env_history)}\n\nSTATUS: {"OK" if is_success else "FAIL"}\n\n#####\n')

    # close environment object
    env.close()

    # log trial results to trial and world logs
    log_str: str = f"""
-----
SUCCESS: {num_successes}
ADDITIONAL SUCCESS: {num_additional_successes}
FAIL: {num_envs - num_successes}
TOTAL: {num_envs}
ACCURACY: {round(num_successes / num_envs, 2)}
-----"""
    with open(trial_log_path, 'a') as wf:
        wf.write(log_str)
    with open(world_log_path, 'a') as wf:
        wf.write(log_str + '\n')

    return env_configs
