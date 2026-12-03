import http.client, json
prompts = ["What's your mood like now that you've had a quiet minute?", "How do you feel?", "What were you thinking about when nobody was talking?"]
for temp in (0, 0.35):
    for penalty in (1.1, 1.2, 1.3):
        for question in prompts[:1]:
            c = http.client.HTTPConnection("127.0.0.1",11434,timeout=25)
            body = {"model":"qwen-maya-4b-weights","messages":[{"role":"user","content":question}],"stream":False,"options":{"temperature":temp,"repeat_penalty":penalty,"seed":7,"num_predict":100,"num_ctx":2048}}
            c.request("POST","/api/chat",json.dumps(body),{"Content-Type":"application/json"})
            response=json.loads(c.getresponse().read())
            c.close()
            print(temp,penalty,response["message"]["content"],flush=True)
