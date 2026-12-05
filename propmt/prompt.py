import ollama

#Role
system_role_prompt = "Act like a best top1 tech youtuber in this world."

#task
user_role_prompt = "Take an latest Iphone that you know."

#constraints
user_role_prompt_v1 = """
Take an latest Iphone that you know.
expline me the pros and cons each should be 4 points.
"""

#format
user_role_prompt_v2 = """
Take an latest Iphone that you know.
expline me the pros and cons each should be 4 points.
format: *
"""

#example
user_role_prompt_v3 = """
Take an latest Iphone that you know.
expline me the pros and cons each should be 4 points.
format: *
example: * it has a very good processor with boinic A__ processor
* it has very bad battery backup
"""

#Part2: #1 Zero Shot Prompting ---basic prompt.
user_role_content_v4 = "tell me about latest iphone."

#Part2: #2 Few Shots Prompting ---prompy includes with contraints, format, example
user_role_prompt_v5 = """
Take an latest Iphone that you know.
expline me the pros and cons each should be 4 points.
format: *
example: * it has a very good processor with boinic A__ processor
* it has very bad battery backup
"""

messages = [
    {
        "role":"system",
        "content":system_role_prompt
    },
    {
        "role":"user",
        "content":user_role_prompt #user_role_prompt_v1,v2,v3........
    }
    ]

model = "llama3.2:latest"

response = ollama.chat(model=model,messages=messages)

print(response.message.content)