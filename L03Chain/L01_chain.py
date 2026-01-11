from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from models import qwen
prompt = ChatPromptTemplate([
    ("system","把用户输入的中文翻译为{language}"),
    ("user","{text}")
])

# 输出解析器
parser = StrOutputParser()

# 链
_chain = prompt | qwen | parser

# 调用执行链

result = _chain.invoke({"text":"请帮我翻译这句话：I love programming.","language":"英文"})
print(result)