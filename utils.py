"""
https://oai.azure.com/portal/be5567c3dd4d49eb93f58914cccf3f02/deployment
clausa gpt4
"""

import time
import requests
import config
import string


def parse_sectioned_prompt(s):

    result = {}
    current_header = None

    for line in s.split('\n'):
        line = line.strip()

        if line.startswith('# '):
            # first word without punctuation
            current_header = line[2:].strip().lower().split()[0]
            current_header = current_header.translate(str.maketrans('', '', string.punctuation))
            result[current_header] = ''
        elif current_header is not None:
            result[current_header] += line + '\n'

    return result


def chatgpt(prompt, temperature=0.7, n=1, top_p=1, stop=None, max_tokens=1024, 
                  presence_penalty=0, frequency_penalty=0, logit_bias={}, timeout=30):
    messages = [{"role": "user", "content": prompt}]
    payload = {
        "messages": messages,
        # "model": "gpt-3.5-turbo",
        "model": "/model/Qwen3-8B",
        "temperature": temperature,
        "n": n,
        "top_p": top_p,
        "stop": stop,
        "max_tokens": max_tokens,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
        "logit_bias": logit_bias,
        "chat_template_kwargs": {
            "enable_thinking": False,
            "num_concurrent": 20
        }
    }
    retries = 0
    # # while True:
    # try:
    #     r = requests.post('http://10.150.108.30:8000/v1/chat/completions',
    #         headers = {
    #             # "Authorization": f"Bearer {config.OPENAI_KEY}",
    #             "Content-Type": "application/json"
    #         },
    #         json = payload,
    #         timeout=timeout
    #     )
    #     # if r.status_code != 200:
    #     #     retries += 1
    #     #     time.sleep(1)
    #     # else:
    #     #     break
    # except requests.exceptions.ReadTimeout:
    #     time.sleep(1)
    #     retries += 1
    # r = r.json()
    # return [choice['message']['content'] for choice in r['choices']]
    max_retries = 10
    last_error = None
    
    while True:
        try:
            r = requests.post('http://10.150.108.30:8000/v1/chat/completions',
                headers = {
                    # "Authorization": f"Bearer {config.OPENAI_KEY}",
                    "Content-Type": "application/json"
                },
                json = payload,
                timeout=timeout
            )
            if r.status_code == 200:
                result = r.json()
                return [choice['message']['content'] for choice in result['choices']]
            else:
                retries += 1
                last_error = f"HTTP {r.status_code}: {r.text[:200]}"
                if retries < max_retries:
                    time.sleep(min(retries, 5))
        except requests.exceptions.ReadTimeout:
            retries += 1
            last_error = f"请求超时（timeout={timeout}秒）"
            if retries < max_retries:
                time.sleep(min(retries, 5))
        except requests.exceptions.ConnectionError as e:
            retries += 1
            last_error = f"连接错误: {str(e)}"
            if retries < max_retries:
                time.sleep(min(retries, 5))
        except Exception as e:
            retries += 1
            last_error = f"未知错误: {str(e)}"
            if retries < max_retries:
                time.sleep(min(retries, 5))
    
    # 达到最大重试次数
    raise Exception(
        f"API 调用失败，已重试 {max_retries} 次。"
        f"最后错误: {last_error}"
    )


def qwen3_8b(prompt, temperature=0.7, n=1, top_p=1, stop=None, max_tokens=1024, 
              presence_penalty=0, frequency_penalty=0, timeout=10, max_retries=10,
              api_url='https://10.150.108.30:8000/v1/chat/completions', 
              model='/model/Qwen3-8B'):
    """
    调用本地 Qwen3-8B API 进行文本生成
    
    参数:
        prompt (str): 输入的提示文本
        temperature (float): 采样温度，控制输出的随机性，范围 0-2，默认 0.7
        n (int): 生成多少个候选回复，默认 1
        top_p (float): 核采样参数，默认 1.0
        stop (str or list): 停止词，当生成遇到这些词时停止，默认 None
        max_tokens (int): 最大生成 token 数，默认 1024
        presence_penalty (float): 存在惩罚，鼓励模型谈论新话题，默认 0
        frequency_penalty (float): 频率惩罚，减少重复内容，默认 0
        timeout (int): 请求超时时间（秒），默认 10
        max_retries (int): 最大重试次数，默认 10
        api_url (str): API 服务地址，默认 'https://10.150.108.30:8000/v1/chat/completions'
        model (str): 模型路径，默认 '/model/Qwen3-8B'
    
    返回:
        list: 包含生成文本的列表，每个元素是一个候选回复
    
    示例:
        # 基本使用
        response = qwen3_8b("你好，请介绍一下自己")
        print(response[0])
        
        # 使用自定义参数
        response = qwen3_8b(
            prompt="写一首关于春天的诗",
            temperature=0.9,
            max_tokens=200,
            timeout=30
        )
        
        # 使用自定义 API 地址
        response = qwen3_8b(
            prompt="解释一下机器学习",
            api_url='http://localhost:8000/v1/chat/completions'
        )
    
    异常:
        如果达到最大重试次数仍未成功，会抛出 Exception 异常
    """
    messages = [{"role": "user", "content": prompt}]
    payload = {
        "messages": messages,
        "model": model,
        "temperature": temperature,
        "n": n,
        "top_p": top_p,
        "stop": stop,
        "max_tokens": max_tokens,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty
    }
    
    retries = 0
    last_error = None
    
    while retries < max_retries:
        try:
            r = requests.post(
                api_url,
                headers={
                    "Content-Type": "application/json"
                },
                json=payload,
                timeout=timeout,
                verify=False  # 如果使用自签名证书，需要设置为 False
            )
            
            if r.status_code == 200:
                result = r.json()
                return [choice['message']['content'] for choice in result['choices']]
            else:
                retries += 1
                last_error = f"HTTP {r.status_code}: {r.text}"
                if retries < max_retries:
                    time.sleep(min(retries, 5))  # 指数退避，最多等待 5 秒
                    
        except requests.exceptions.ReadTimeout:
            retries += 1
            last_error = f"请求超时（timeout={timeout}秒）"
            if retries < max_retries:
                time.sleep(min(retries, 5))
                
        except requests.exceptions.ConnectionError as e:
            retries += 1
            last_error = f"连接错误: {str(e)}"
            if retries < max_retries:
                time.sleep(min(retries, 5))
                
        except Exception as e:
            retries += 1
            last_error = f"未知错误: {str(e)}"
            if retries < max_retries:
                time.sleep(min(retries, 5))
    
    # 达到最大重试次数
    raise Exception(
        f"Qwen3-8B API 调用失败，已重试 {max_retries} 次。"
        f"最后错误: {last_error}"
    )


def instructGPT_logprobs(prompt, temperature=0.7):
    payload = {
        "prompt": prompt,
        "model": "text-davinci-003",
        "temperature": temperature,
        "max_tokens": 1,
        "logprobs": 1,
        "echo": True
    }
    retries = 0
    while True:
        try:
            r = requests.post('https://api.openai.com/v1/completions',
                headers = {
                    "Authorization": f"Bearer {config.OPENAI_KEY}",
                    "Content-Type": "application/json"
                },
                json = payload,
                timeout=10
            )  
            if r.status_code != 200:
                time.sleep(2)
                retries += 1
            else:
                break
        except requests.exceptions.ReadTimeout:
            time.sleep(5)
            retries += 1
    r = r.json()
    return r['choices']


